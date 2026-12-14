"""Does removing the input clip recover the localization that was lost?

PRESPECIFIED BEFORE RUNNING, 2026-12-10.

Hypothesis. The headline result of the first submission -- 60/60 positive phantoms
detected and 0/300 particles matched at 1 MHz, full view, 40 dB -- is caused by
the shared preprocessing clip, not by the absence of localization information in
the measurement.

Why that is worth testing. The normalisation uses the median and interquartile
range of the training images pooled over all eight acquisition conditions, then
clips to [-5, 5]. Measured on the held-out positives, 24.0 % of every image in the
1 MHz full-view 40 dB condition sits at the clip ceiling and the unclipped score
reaches 67, thirteen times the clip. Every other condition saturates at most
2.6 %. Five local maxima of the UNCLIPPED score image match 239 of 300 particles
in that condition, against 0 of 300 for the learned map on the clipped input.

Test. Retrain the learned-map pathway once with the clip removed and nothing else
changed: same frozen phantoms, same splits, same train-only median and IQR, same
architecture, Adam 0.001, batch 8, 30 epochs, seed 20261115, validation-best
checkpoint. Evaluate with the published localization rule imported from
evaluate_full_study, at the prespecified threshold 0.5.

The clipped arm is not retrained. It reuses results/seed-study/seed-20261115/
model.pt, which seed_study.py trained with the same train_one function and which
reproduced the published counts exactly. The two arms therefore differ in the clip
and in nothing else.

Decision rule, fixed before the run.
  CONFIRMS the hypothesis if matched particles at 1 MHz full view 40 dB rise
  substantially above 0 while the clipped arm stays at 0.
  REFUTES it if the no-clip arm also matches about 0 there. In that case the
  cause lies elsewhere in the learned pathway, and the unclipped peak-detection
  result shows only that a non-learned reader could have used the same input.
  UNINTERPRETABLE if the no-clip arm fails to train, which the validation loss
  will show. One run, one seed, no retries, and the outcome is reported either
  way.

    python clip_ablation.py
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import torch  # noqa: E402

from evaluate_full_study import localize          # noqa: E402  published rule
from seed_study import train_one                  # noqa: E402  same trainer
from study_models import StudyModel               # noqa: E402

ROOT = Path(__file__).resolve().parent
FROZEN = ROOT / "results/full-study"
CLIPPED_CHECKPOINT = ROOT / "results/seed-study/seed-20261115"
OUT = ROOT / "results/clip-ablation"

METHOD = "xray_sr"
SEED = 20261115
THRESHOLD_INDEX = 4
HEADLINE = 2                     # 1 MHz, full view, 40 dB
CONDITIONS = ["%d MHz %s" % (1 if c // 4 == 0 else 3,
                             ("full 20 dB", "limited 20 dB",
                              "full 40 dB", "limited 40 dB")[c % 4])
              for c in range(8)]


def normalise(x, norm, clip):
    z = (x - norm["median"]) / norm["iqr"]
    return np.clip(z, -5, 5) if clip else z


def dataset(ids, images, targets, labels, norm, clip):
    x = np.asarray(images[ids]).reshape(-1, 1, 128, 128).copy()
    x = normalise(x, norm, clip).astype(np.float32)
    y = np.repeat(labels[ids], 8)
    t = np.repeat(np.asarray(targets[ids], dtype=np.float32), 8, axis=0)[:, None]
    return torch.from_numpy(x), torch.from_numpy(y), torch.from_numpy(t)


def localize_all(model, rows, test, images, norm, clip):
    counts = np.zeros((len(test), 8, 3), np.int32)
    with torch.no_grad():
        for k, r in enumerate(test):
            x = np.asarray(images[r["id"]], dtype=np.float32).reshape(8, 1, 128, 128)
            z = normalise(x, norm, clip).astype(np.float32)
            _, s = model(torch.from_numpy(z).cuda())
            for c, prob in enumerate(s.sigmoid().cpu().numpy()[:, 0]):
                counts[k, c] = localize(prob, r, 0.5)
    return counts


def main() -> int:
    # The frozen evaluation's settings exactly; see export_map_panels.py on why
    # cuDNN TF32 must stay at its default for the counts to reproduce.
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    if not torch.cuda.is_available():
        raise SystemExit("CUDA required; the frozen maps were produced on CUDA.")

    rows = json.loads((FROZEN / "phantoms.json").read_text(encoding="utf-8"))
    norm = json.loads((FROZEN / "normalization.json").read_text(encoding="utf-8"))
    images = np.load(FROZEN / "images.npy", mmap_mode="r")
    targets = np.load(FROZEN / "targets.npy", mmap_mode="r")
    labels = np.array([r["class"] for r in rows])
    train = np.array([r["id"] for r in rows if r["split"] == "train"])
    val = np.array([r["id"] for r in rows if r["split"] == "validation"])
    test = [r for r in rows if r["split"] == "test"]
    frozen = np.load(FROZEN / "sr-localization-counts.npy")[:, :, THRESHOLD_INDEX]

    OUT.mkdir(parents=True, exist_ok=True)
    arms = {}
    for arm, clip, out_dir in (("clipped", True, CLIPPED_CHECKPOINT),
                               ("no_clip", False, OUT / "no-clip")):
        out_dir.mkdir(parents=True, exist_ok=True)
        if not (out_dir / "training.json").exists():
            train_data = dataset(train, images, targets, labels, norm, clip)
            val_data = dataset(val, images, targets, labels, norm, clip)
            info = train_one(SEED, train_data, val_data, out_dir)
            (out_dir / "training.json").write_text(json.dumps(info, indent=2),
                                                   encoding="utf-8")
            del train_data, val_data
        info = json.loads((out_dir / "training.json").read_text(encoding="utf-8"))
        model = StudyModel(METHOD).cuda()
        model.load_state_dict(torch.load(out_dir / "model.pt", map_location="cpu",
                                         weights_only=True)["state"])
        model.eval()
        counts = localize_all(model, rows, test, images, norm, clip)
        del model
        np.save(out_dir / "clip-ablation-counts.npy", counts)
        arms[arm] = {
            "clip": clip,
            "best_validation_loss": info["best_validation_loss"],
            "matched_by_condition": counts[:, :, 0].sum(0).tolist(),
            "candidates_by_condition": (counts[:, :, 0].sum(0)
                                        + counts[:, :, 2].sum(0)).tolist(),
            "true_particles": int(counts[:, 0, 1].sum()),
        }

    reproduces = arms["clipped"]["matched_by_condition"] == frozen[:, :, 0].sum(0).tolist() \
        if frozen.ndim == 3 else arms["clipped"]["matched_by_condition"] == frozen[:, 0].sum(0).tolist()

    headline = {k: v["matched_by_condition"][HEADLINE] for k, v in arms.items()}
    if arms["clipped"]["matched_by_condition"][HEADLINE] != 0:
        verdict = "UNINTERPRETABLE: the clipped arm did not reproduce 0/300"
    elif headline["no_clip"] >= 30:
        verdict = "CONFIRMED: removing the clip recovers localization"
    elif headline["no_clip"] <= 5:
        verdict = "REFUTED: the clip is not the cause"
    else:
        verdict = "PARTIAL: a small recovery, below the prespecified threshold"

    summary = {
        "written_utc": datetime.now(timezone.utc).isoformat(),
        "hypothesis": ("the 0/300 at 1 MHz full view 40 dB is caused by the "
                       "shared [-5, 5] preprocessing clip, not by absence of "
                       "localization information in the measurement"),
        "only_difference_between_arms": "the clip",
        "seed": SEED,
        "retries": 0,
        "conditions": CONDITIONS,
        "clipped_arm_reproduces_published_counts": bool(reproduces),
        "arms": arms,
        "headline_condition": CONDITIONS[HEADLINE],
        "headline_matched_of_300": headline,
        "verdict": verdict,
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2),
                                      encoding="utf-8")

    print("%-22s %12s %12s" % ("condition", "clipped", "no clip"))
    for c, name in enumerate(CONDITIONS):
        print("%-22s %8d/300 %8d/300"
              % (name, arms["clipped"]["matched_by_condition"][c],
                 arms["no_clip"]["matched_by_condition"][c]))
    print("\nvalidation loss  clipped %.6f   no clip %.6f"
          % (arms["clipped"]["best_validation_loss"],
             arms["no_clip"]["best_validation_loss"]))
    print(verdict)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
