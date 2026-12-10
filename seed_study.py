"""Does the localization dissociation survive a change of training seed?

RPTE-D-26-00671 was rejected on 2026-12-06. Reviewer #2's first major comment asks
whether the central contrast -- 79 of 300 particles matched at 1 MHz, full view, 20 dB
reference SNR against 0 of 300 at 40 dB, at candidate-map threshold 0.5 -- persists
across training runs with different random initialisations and minibatch orders, with
the phantom data and the splits held fixed. The manuscript says in section 2.5 that no
additional training seed was introduced, so the study has no answer. This script is the
answer.

WHAT IS HELD FIXED. Everything except the seed: the frozen phantoms, their generated
acquisitions, the train/validation/test split, the train-only normalisation, the
architecture, Adam at 0.001, batch size eight, thirty epochs, validation-best checkpoint
selection, the 150 um matching radius and the 0.5 threshold. The images and targets are
read from results/full-study/ and never written to; `localize` is imported from
evaluate_full_study.py rather than reimplemented, so the matching rule is the same code
that produced the published numbers.

WHAT IS NOT REUSED. `study_budget` is deliberately not imported. Its ledger belongs to
the frozen study the paper cites, and its calendar guard expired on 2026-11-18. This
script keeps its own ledger in results/seed-study/resource.jsonl.

THE SEEDS ARE FIXED BEFORE RUNNING: the published seed 20261115, which is a reproduction
check on this harness, then 1, 2, 3, 4 and 5. Nothing is selected after the fact.

ONLY THE LEARNED-MAP PATHWAY IS RETRAINED. The question is about map localization, and
runbook section 11 (2026-12-06) says not to pad the response with experiments the
reviewer did not ask for. One model per seed is trained on data pooled over all eight
acquisition conditions, exactly as in the study, and evaluated per condition.

    python seed_study.py                 # all seeds
    python seed_study.py --seeds 1 2     # a subset
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import torch  # noqa: E402
from torch.nn import functional as F  # noqa: E402

from evaluate_full_study import localize  # noqa: E402  the published matching rule
from study_models import StudyModel  # noqa: E402

ROOT = Path(__file__).resolve().parent
FROZEN = ROOT / "results/full-study"
OUT = ROOT / "results/seed-study"
METHOD = "xray_sr"
PUBLISHED_SEED = 20261115
SEEDS = (PUBLISHED_SEED, 1, 2, 3, 4, 5)
EPOCHS = 30
THRESHOLD_INDEX = 4          # thresholds are (t+1)/10, so index 4 is 0.5
# condition index -> (frequency, view and reference SNR), from evaluate_full_study.main
CONDITIONS = [("%d MHz" % (1 if c // 4 == 0 else 3),
               ("full 20 dB", "limited 20 dB", "full 40 dB", "limited 40 dB")[c % 4])
              for c in range(8)]
KEY = {0: "1 MHz, full view, 20 dB", 2: "1 MHz, full view, 40 dB"}


def record(phase: str, seconds: float, **meta) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    row = {"at_utc": datetime.now(timezone.utc).isoformat(), "phase": phase,
           "device_seconds": seconds, **meta}
    with (OUT / "resource.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_frozen():
    rows = json.loads((FROZEN / "phantoms.json").read_text(encoding="utf-8"))
    norm = json.loads((FROZEN / "normalization.json").read_text(encoding="utf-8"))
    images = np.load(FROZEN / "images.npy", mmap_mode="r")
    targets = np.load(FROZEN / "targets.npy", mmap_mode="r")
    return rows, norm, images, targets


def dataset(ids, images, targets, labels, norm):
    x = np.asarray(images[ids]).reshape(-1, 1, 128, 128).copy()
    x = np.clip((x - norm["median"]) / norm["iqr"], -5, 5)
    y = np.repeat(labels[ids], 8)
    t = np.repeat(np.asarray(targets[ids], dtype=np.float32), 8, axis=0)[:, None]
    return torch.from_numpy(x), torch.from_numpy(y), torch.from_numpy(t)


def train_one(seed: int, train_data, val_data, out_dir: Path) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = StudyModel(METHOD).cuda()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    rng = torch.Generator().manual_seed(seed)
    best = float("inf")
    history = []
    start = time.perf_counter()
    try:
        for epoch in range(EPOCHS):
            model.train()
            total = 0.0
            for idx in torch.randperm(len(train_data[0]), generator=rng).split(8):
                x, y, t = (a[idx].cuda() for a in train_data)
                opt.zero_grad(set_to_none=True)
                p, s = model(x)
                loss = F.cross_entropy(p, y) + F.binary_cross_entropy_with_logits(s, t)
                loss.backward()
                opt.step()
                total += float(loss.detach()) * len(idx)
            model.eval()
            v = 0.0
            with torch.no_grad():
                for idx in torch.arange(len(val_data[0])).split(8):
                    x, y, t = (a[idx].cuda() for a in val_data)
                    p, s = model(x)
                    v += float(F.cross_entropy(p, y)
                               + F.binary_cross_entropy_with_logits(s, t)) * len(idx)
            v /= len(val_data[0])
            history.append({"epoch": epoch + 1,
                            "train_loss": total / len(train_data[0]),
                            "validation_loss": v})
            if v < best:
                best = v
                torch.save({"state": model.state_dict(), "epoch": epoch + 1,
                            "validation_loss": v, "method": METHOD, "seed": seed},
                           out_dir / "model.pt")
            print("seed %d epoch %d val %.6f" % (seed, epoch + 1, v), flush=True)
        torch.cuda.synchronize()
    finally:
        record("gpu_training", time.perf_counter() - start, seed=seed)
    del model, opt
    return {"seed": seed, "history": history, "best_validation_loss": best,
            "checkpoint_sha256": hashlib.sha256((out_dir / "model.pt").read_bytes()).hexdigest(),
            "test_used_for_selection": False}


def evaluate_one(seed: int, rows, norm, images, out_dir: Path) -> np.ndarray:
    test = [r["id"] for r in rows if r["split"] == "test"]
    model = StudyModel(METHOD).cuda()
    saved = torch.load(out_dir / "model.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(saved["state"])
    model.eval()
    counts = np.zeros((len(test), 8, 9, 3), np.int32)
    start = time.perf_counter()
    try:
        with torch.no_grad():
            for k, i in enumerate(test):
                x = np.asarray(images[i]).reshape(8, 1, 128, 128).copy()
                x = np.clip((x - norm["median"]) / norm["iqr"], -5, 5)
                _, s = model(torch.from_numpy(x).cuda())
                for c, prob in enumerate(s.sigmoid().cpu().numpy()[:, 0]):
                    for t, threshold in enumerate(np.arange(1, 10) / 10):
                        counts[k, c, t] = localize(prob, rows[i], threshold)
        torch.cuda.synchronize()
    finally:
        record("gpu_test_inference_and_localization",
               time.perf_counter() - start, seed=seed)
    del model
    np.save(out_dir / "sr-localization-counts.npy", counts)
    return counts


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", type=int, nargs="*", default=list(SEEDS))
    args = ap.parse_args()

    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)

    rows, norm, images, targets = load_frozen()
    labels = np.array([r["class"] for r in rows])
    train = np.array([r["id"] for r in rows if r["split"] == "train"])
    val = np.array([r["id"] for r in rows if r["split"] == "validation"])
    train_data = dataset(train, images, targets, labels, norm)
    val_data = dataset(val, images, targets, labels, norm)

    per_seed = {}
    for seed in args.seeds:
        out_dir = OUT / ("seed-%d" % seed)
        out_dir.mkdir(parents=True, exist_ok=True)
        if not (out_dir / "training.json").exists():
            info = train_one(seed, train_data, val_data, out_dir)
            (out_dir / "training.json").write_text(json.dumps(info, indent=2),
                                                   encoding="utf-8")
        if (out_dir / "sr-localization-counts.npy").exists():
            counts = np.load(out_dir / "sr-localization-counts.npy")
        else:
            counts = evaluate_one(seed, rows, norm, images, out_dir)
        at_half = counts[:, :, THRESHOLD_INDEX].sum(0)        # (8, 3)
        per_seed[str(seed)] = {
            "matched": at_half[:, 0].tolist(),
            "truth": at_half[:, 1].tolist(),
            "false_candidates": at_half[:, 2].tolist(),
            "best_validation_loss": json.loads(
                (out_dir / "training.json").read_text(encoding="utf-8")
            )["best_validation_loss"],
        }
        print("seed %d  matched at threshold 0.5 by condition: %s"
              % (seed, at_half[:, 0].tolist()), flush=True)

    published = np.load(FROZEN / "sr-localization-counts.npy")[:, :, THRESHOLD_INDEX].sum(0)
    reproduced = None
    if str(PUBLISHED_SEED) in per_seed:
        reproduced = (per_seed[str(PUBLISHED_SEED)]["matched"]
                      == published[:, 0].tolist())

    summary = {
        "question": ("does the matched-particle contrast between 1 MHz full-view 20 dB "
                     "and 40 dB survive a change of training seed? Reviewer #2, major "
                     "comment 1, RPTE-D-26-00671, 2026-12-06"),
        "held_fixed": ("phantoms, acquisitions, splits, train-only normalisation, "
                       "architecture, Adam 0.001, batch 8, 30 epochs, validation-best "
                       "checkpoint, threshold 0.5, 150 um matching radius"),
        "varied": "torch and numpy seed, which sets initialisation and minibatch order",
        "seeds_fixed_before_running": list(SEEDS),
        "conditions": ["%s %s" % c for c in CONDITIONS],
        "published_single_seed": {
            "seed": PUBLISHED_SEED,
            "matched": published[:, 0].tolist(),
            "truth": published[:, 1].tolist(),
            "false_candidates": published[:, 2].tolist(),
        },
        "harness_reproduces_the_published_seed": reproduced,
        "per_seed": per_seed,
    }
    for c, label in KEY.items():
        vals = [per_seed[s]["matched"][c] for s in per_seed]
        summary.setdefault("key_cells", {})[label] = {
            "condition_index": c, "matched_by_seed": vals,
            "min": min(vals), "max": max(vals), "truth": 300,
        }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\nwrote %s" % (OUT / "summary.json"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
