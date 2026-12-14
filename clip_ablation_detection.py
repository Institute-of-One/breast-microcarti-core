"""Detection endpoints for the two arms of the clip ablation.

clip_ablation.py answers what removing the preprocessing clip did to particle
localization. It discards the classifier logits, so it never answered what the
same change did to detection -- and detection is the other half of the
dissociation this paper is about. The manuscript then recommended removing the
step while reporting only a validation loss, which is classification
cross-entropy PLUS pixelwise occupancy cross-entropy (Section 2.5), so it
cannot separate the two tasks the paper exists to separate.

Nothing is trained here. Both checkpoints already exist:

  results/seed-study/seed-20261115/model.pt   the clipped arm, which reproduces
                                              the published counts exactly
  results/clip-ablation/no-clip/model.pt      the no-clip arm

This runs each of them over the frozen validation and test phantoms in all
eight acquisition conditions and applies the published endpoint definitions,
imported from evaluate_full_study rather than restated: presence AUC on one
minus the absent-class probability, sensitivity at the validation-negative 95th
percentile score threshold, the actual test false-positive rate at that
threshold, and pattern balanced accuracy.

Inference settings follow the frozen evaluation exactly, including leaving
cuDNN TF32 off, for the same reason export_map_panels.py does.

    python clip_ablation_detection.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from evaluate_full_study import metrics            # noqa: E402  published rule
from study_models import StudyModel                # noqa: E402
from study_budget import record_editorial          # noqa: E402

FROZEN = ROOT / "results/full-study"
OUT = ROOT / "results/clip-ablation"
ARMS = (("clipped", True, ROOT / "results/seed-study/seed-20261115"),
        ("no_clip", False, OUT / "no-clip"))
METHOD = "xray_sr"
HEADLINE = 2                     # 1 MHz, full view, 40 dB
CONDITIONS = ["%d MHz %s" % (1 if c // 4 == 0 else 3,
                             ("full 20 dB", "limited 20 dB",
                              "full 40 dB", "limited 40 dB")[c % 4])
              for c in range(8)]
METRIC_ORDER = ["presence_auc", "sensitivity_at_validation_5pct_fpr",
                "test_fpr", "pattern_balanced_accuracy"]


def normalise(x, norm, clip):
    z = (x - norm["median"]) / norm["iqr"]
    return np.clip(z, -5, 5) if clip else z


def probabilities(model, rows, split_rows, images, norm, clip):
    """Class probabilities for every phantom of a split, in all 8 conditions."""
    out = np.zeros((len(split_rows), 8, 3), np.float64)
    with torch.no_grad():
        for k, r in enumerate(split_rows):
            x = np.asarray(images[r["id"]], dtype=np.float32).reshape(8, 1, 128, 128)
            z = normalise(x, norm, clip).astype(np.float32)
            logits, _ = model(torch.from_numpy(z).cuda())
            out[k] = torch.softmax(logits, dim=1).cpu().numpy()
    return out


def main() -> int:
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    if not torch.cuda.is_available():
        raise SystemExit("CUDA required; the frozen predictions were produced on CUDA.")

    start = time.perf_counter()
    rows = json.loads((FROZEN / "phantoms.json").read_text(encoding="utf-8"))
    norm = json.loads((FROZEN / "normalization.json").read_text(encoding="utf-8"))
    images = np.load(FROZEN / "images.npy", mmap_mode="r")
    val_rows = [r for r in rows if r["split"] == "validation"]
    test_rows = [r for r in rows if r["split"] == "test"]
    vy = np.array([r["class"] for r in val_rows])
    y = np.array([r["class"] for r in test_rows])

    arms = {}
    for arm, clip, checkpoint in ARMS:
        model = StudyModel(METHOD).cuda()
        model.load_state_dict(torch.load(checkpoint / "model.pt", map_location="cpu",
                                         weights_only=True)["state"])
        model.eval()
        vp = probabilities(model, rows, val_rows, images, norm, clip)
        p = probabilities(model, rows, test_rows, images, norm, clip)
        del model
        by_condition = []
        for c in range(8):
            threshold = float(np.quantile(1 - vp[vy == 0, c, 0], .95))
            m = metrics(y, p[:, c], threshold)
            by_condition.append(dict(zip(METRIC_ORDER, [float(v) for v in m]),
                                     condition=CONDITIONS[c],
                                     validation_threshold=threshold))
        arms[arm] = {"clip": clip, "checkpoint": str(checkpoint.relative_to(ROOT)),
                     "by_condition": by_condition}

    published = json.loads((FROZEN / "evaluation.json").read_text(encoding="utf-8"))
    agree = [abs(arms["clipped"]["by_condition"][c]["presence_auc"]
                 - published["conditions"][c]["models"][METHOD]["metrics"][0])
             for c in range(8)]
    summary = {
        "written_utc": time.strftime("%Y-%m-%dT%H:%M:%S+00:00", time.gmtime()),
        "question": "what did removing the preprocessing clip do to detection, "
                    "the endpoint the localization result is contrasted against",
        "trained": False,
        "note": "inference only, over the two existing checkpoints; no retraining",
        "metric_order": METRIC_ORDER,
        "clipped_arm_reproduces_published_auc": bool(max(agree) < 5e-9),
        "max_auc_difference_from_published": max(agree),
        "arms": arms,
        "headline_condition": CONDITIONS[HEADLINE],
        "headline_presence_auc": {k: v["by_condition"][HEADLINE]["presence_auc"]
                                  for k, v in arms.items()},
    }
    (OUT / "detection.json").write_text(json.dumps(summary, indent=2) + "\n",
                                        encoding="utf-8")
    record_editorial("cpu_clip_ablation_detection", time.perf_counter() - start)

    print("published AUC reproduced by the clipped arm: %s (max difference %.2g)"
          % (summary["clipped_arm_reproduces_published_auc"], max(agree)))
    print()
    print("%-22s %>s" % ("condition", "") if False else
          "%-22s %14s %14s" % ("condition", "AUC with clip", "AUC no clip"))
    for c in range(8):
        print("%-22s %14.3f %14.3f"
              % (CONDITIONS[c],
                 arms["clipped"]["by_condition"][c]["presence_auc"],
                 arms["no_clip"]["by_condition"][c]["presence_auc"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
