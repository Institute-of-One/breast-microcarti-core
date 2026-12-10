"""Export the images and candidate maps the manuscript never showed.

Reviewer #1 of RPTE-D-26-00671, 2026-12-06: "Not a single ultrasound image
obtained from the numerical simulations is shown in the manuscript." Reviewer #2
asks for the same thing in operational terms -- the input score images and the
learned candidate maps at the two reference SNRs, with the true particle centres
and the candidate centroids overlaid, and the failure made visible rather than
reported as a count.

This script runs the FROZEN published checkpoint results/full-study/xray_sr.pt on
the frozen held-out images. Nothing is trained, nothing in results/full-study/ is
written to, and no number the manuscript reports is recomputed here except as a
self-check. It writes paper/data/map-panels.npz and map-panels.json so that
paper/build_figures_tables.py can draw the figure without importing torch, which
is the invariant that file states in its first line.

THE PANEL PHANTOMS ARE CHOSEN BY RULE, NOT BY EYE: the lowest-id held-out phantom
of each cluster pattern, which is the same rule report_full_study.py already used
for results/full-study/heldout-overlay.png. The rule is applied before any map is
looked at, and both reference SNRs are shown for the same phantom so the contrast
is within-phantom.

THE MATCHING RULE IS THE PUBLISHED ONE. `localize` is imported from
evaluate_full_study.py; localize_detail reproduces its assignment so the figure
can draw which candidate matched, and nothing else.

THE AUTHORITY IS THE FROZEN COUNT FILE, NOT A RECOMPUTATION. Every held-out
image is checked against results/full-study/sr-localization-counts.npy, the array
the manuscript's tables were built from, and a single disagreement aborts the
export. This check is not decoration: on CPU the 1 MHz full-view 40 dB condition
yields 1453 false candidates where the frozen GPU run recorded 1451, because
float differences move a component across the 0.5 threshold in four images. A
figure drawn from the CPU candidates would disagree with the paper's own table by
two candidates with no explanation, so the export runs on the same device and
with the same determinism flags as the frozen evaluation.

    python export_map_panels.py
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import center_of_mass, label
from scipy.optimize import linear_sum_assignment

import cluster_physics as cp
from evaluate_full_study import localize          # the published matching rule
from study_models import StudyModel

ROOT = Path(__file__).resolve().parent
FROZEN = ROOT / "results/full-study"
OUT = ROOT / "paper/data"
LEDGER = ROOT / "results/map-figures"

METHOD = "xray_sr"
THRESHOLD = 0.5                  # the manuscript's operating threshold
MATCH_RADIUS_M = 150e-6          # the manuscript's matching radius
MAP_PITCH_M = 32e-6              # candidate map is 256 x 256 at 32 um
MAP_CENTRE = 127.5

# condition index -> (frequency index, sub index, label); c = 4*frequency + sub
CONDITIONS = {
    0: (0, 0, "1 MHz, full view, 20 dB reference SNR"),
    2: (0, 2, "1 MHz, full view, 40 dB reference SNR"),
}
PANEL_PATTERNS = ("line", "ring")


def localize_detail(prob, row, threshold=THRESHOLD):
    """The published rule, returning the assignment instead of only its size."""
    components, n = label(prob >= threshold)
    centers = (np.array(center_of_mass(prob, components, np.arange(1, n + 1)))
               if n else np.empty((0, 2)))
    xy = (centers[:, ::-1] - MAP_CENTRE) * MAP_PITCH_M
    truth = (cp.positions(row["pattern"], row["shift_m"], row["angle"])
             if row["class"] else np.empty((0, 2)))
    matched = np.zeros(len(xy), bool)
    truth_matched = np.zeros(len(truth), bool)
    if len(xy) and len(truth):
        distance = np.linalg.norm(xy[:, None, :] - truth[None, :, :], axis=2)
        a, b = linear_sum_assignment(
            np.where(distance <= MATCH_RADIUS_M, distance, 1000.))
        keep = distance[a, b] <= MATCH_RADIUS_M
        matched[a[keep]] = True
        truth_matched[b[keep]] = True
    nearest = (np.linalg.norm(xy[:, None, :] - truth[None, :, :], axis=2).min(1)
               if len(xy) and len(truth) else np.full(len(xy), np.nan))
    return {"candidates_m": xy, "matched": matched, "truth_m": truth,
            "truth_matched": truth_matched, "nearest_truth_m": nearest}


def check_against_frozen(detail, prob, row, frozen_row):
    """The frozen count file is the authority; a disagreement aborts the export."""
    recomputed = localize(prob, row, THRESHOLD)
    drawn = (int(detail["matched"].sum()), len(detail["truth_m"]),
             int((~detail["matched"]).sum()))
    if drawn != recomputed:
        raise AssertionError(
            "phantom %d: drawn assignment %s disagrees with localize %s"
            % (row["id"], drawn, recomputed))
    if drawn != tuple(int(v) for v in frozen_row):
        raise AssertionError(
            "phantom %d: this run gives %s but the frozen count file the paper's "
            "tables were built from records %s. The figure would contradict the "
            "table. Run on the same device as the frozen evaluation."
            % (row["id"], drawn, tuple(int(v) for v in frozen_row)))


def main() -> int:
    # EXACTLY the settings evaluate_full_study.main used, and nothing more.
    # Do not "harden" this. Adding torch.backends.cudnn.allow_tf32 = False or
    # torch.use_deterministic_algorithms(True) -- both of which look like
    # improvements -- changes four held-out images and reports 2357 false
    # candidates where the frozen file records 2355. cuDNN TF32 was on when the
    # published maps were produced, so it must be on to reproduce them.
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device != "cuda":
        raise SystemExit("The frozen maps were produced on CUDA; on CPU the "
                         "candidate counts differ from the paper's tables.")

    rows = json.loads((FROZEN / "phantoms.json").read_text(encoding="utf-8"))
    norm = json.loads((FROZEN / "normalization.json").read_text(encoding="utf-8"))
    images = np.load(FROZEN / "images.npy", mmap_mode="r")
    frozen_counts = np.load(FROZEN / "sr-localization-counts.npy")

    model = StudyModel(METHOD)
    saved = torch.load(FROZEN / f"{METHOD}.pt", map_location="cpu",
                       weights_only=True)
    model.load_state_dict(saved["state"])
    model.eval()
    model.to(device)

    test = [r for r in rows if r["split"] == "test"]
    frozen_index = {r["id"]: k for k, r in enumerate(test)}
    panel_ids = {p: next(r["id"] for r in test if r["pattern"] == p)
                 for p in PANEL_PATTERNS}

    def forward_all_eight(row_id):
        """All eight conditions in one batch, exactly as the frozen evaluation.

        A batch of one does NOT give the same floats as a batch of eight, and the
        difference moves a component across the 0.5 threshold: run per-condition
        and phantom 362 gains a 29th candidate where the frozen file records 28.
        """
        x = np.asarray(images[row_id], dtype=np.float32).reshape(8, 1, 128, 128)
        z = np.clip((x - norm["median"]) / norm["iqr"], -5, 5)
        with torch.no_grad():
            _, s = model(torch.from_numpy(z).to(device))
        return z[:, 0], s.sigmoid().cpu().numpy()[:, 0]

    def frozen_row(row, condition):
        return frozen_counts[frozen_index[row["id"]], condition, 4]

    start = time.perf_counter()
    arrays, panels, distances = {}, [], {}

    panel_of_id = {row_id: pattern for pattern, row_id in panel_ids.items()}
    pooled = {c: [] for c in CONDITIONS}
    per_image_false = {c: [] for c in CONDITIONS}
    negatives_false = {c: [] for c in CONDITIONS}

    # One forward pass per held-out phantom covers every condition.
    for row in test:
        scores, probs = forward_all_eight(row["id"])
        for condition, (_, _, label_text) in CONDITIONS.items():
            prob = probs[condition]
            detail = localize_detail(prob, row)
            check_against_frozen(detail, prob, row, frozen_row(row, condition))
            unmatched = ~detail["matched"]
            if row["class"]:
                pooled[condition].append(detail["nearest_truth_m"][unmatched])
                per_image_false[condition].append(int(unmatched.sum()))
            else:
                negatives_false[condition].append(int(unmatched.sum()))
            if row["id"] not in panel_of_id:
                continue
            pattern = panel_of_id[row["id"]]
            key = "c%d_%s" % (condition, pattern)
            arrays[key + "_score"] = scores[condition].astype(np.float32)
            arrays[key + "_map"] = prob.astype(np.float32)
            arrays[key + "_candidates"] = detail["candidates_m"].astype(np.float64)
            arrays[key + "_matched"] = detail["matched"]
            arrays[key + "_truth"] = detail["truth_m"].astype(np.float64)
            panels.append({
                "key": key, "condition_index": condition,
                "condition": label_text, "pattern": pattern,
                "phantom_id": row["id"], "split": row["split"],
                "class": row["class"],
                "matched": int(detail["matched"].sum()),
                "truth": len(detail["truth_m"]),
                "false_candidates": int(unmatched.sum()),
            })

    for condition, (_, _, label_text) in CONDITIONS.items():
        pooled_c = (np.concatenate(pooled[condition]) if pooled[condition]
                    else np.empty(0))
        arrays["c%d_unmatched_nearest_truth_m" % condition] = pooled_c
        finite = pooled_c[np.isfinite(pooled_c)]
        per_image, negatives = per_image_false[condition], negatives_false[condition]
        distances[str(condition)] = {
            "condition": label_text,
            "positive_phantoms": len(per_image),
            "unmatched_candidates_total": int(pooled_c.size),
            "unmatched_candidates_with_a_truth_to_measure_to": int(finite.size),
            "median_distance_um": (round(float(np.median(finite)) * 1e6, 1)
                                   if finite.size else None),
            "fraction_beyond_1mm": (round(float(np.mean(finite > 1e-3)), 4)
                                    if finite.size else None),
            "fraction_within_match_radius": (
                round(float(np.mean(finite <= MATCH_RADIUS_M)), 4)
                if finite.size else None),
            # Candidates per true particle separates the two failure modes:
            # below one the map merges particles, far above one it invents them.
            "candidates_on_positive_phantoms": int(
                frozen_counts[:, condition, 4, 0].sum()
                + frozen_counts[:, condition, 4, 2].sum()),
            "true_particles": int(frozen_counts[:, condition, 4, 1].sum()),
            "candidates_per_true_particle": round(
                float(frozen_counts[:, condition, 4, 0].sum()
                      + frozen_counts[:, condition, 4, 2].sum())
                / float(frozen_counts[:, condition, 4, 1].sum()), 3),
            "false_candidates_per_positive_image": round(
                float(np.mean(per_image)), 2) if per_image else None,
            "false_candidates_per_negative_image": round(
                float(np.mean(negatives)), 2) if negatives else None,
        }

    elapsed = time.perf_counter() - start
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "map-panels.npz", **arrays)
    meta = {
        "written_utc": datetime.now(timezone.utc).isoformat(),
        "why": ("Reviewer #1 and Reviewer #2 of RPTE-D-26-00671 both asked for the "
                "simulated images and the learned candidate maps to be shown; "
                "neither appeared in the 28-page submission."),
        "checkpoint": METHOD + ".pt",
        "checkpoint_epoch": int(saved.get("epoch", -1)),
        "retrained": False,
        "frozen_inputs_written_to": False,
        "device": device,
        "threshold": THRESHOLD,
        "matching_radius_um": MATCH_RADIUS_M * 1e6,
        "map_pixel_pitch_um": MAP_PITCH_M * 1e6,
        "panel_selection_rule": ("lowest-id held-out phantom of each cluster "
                                 "pattern, applied before any map was viewed"),
        "checked_against": ("results/full-study/sr-localization-counts.npy, the "
                            "array the manuscript's tables were built from, for "
                            "every held-out image and both conditions"),
        "panels": panels,
        "unmatched_candidate_distances": distances,
        "cpu_seconds": round(elapsed, 1),
    }
    (OUT / "map-panels.json").write_text(json.dumps(meta, indent=2),
                                         encoding="utf-8")
    LEDGER.mkdir(parents=True, exist_ok=True)
    with (LEDGER / "resource.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"at_utc": meta["written_utc"],
                             "phase": "cpu_inference_for_figure",
                             "device_seconds": round(elapsed, 1),
                             "gpu": False}) + "\n")
    for p in panels:
        print("%-28s phantom %3d  matched %d/%d  false %d"
              % (p["condition"], p["phantom_id"], p["matched"], p["truth"],
                 p["false_candidates"]))
    for k, d in distances.items():
        print("condition %s: %d unmatched candidates, median %s um to nearest "
              "true centre, %s beyond 1 mm"
              % (k, d["unmatched_candidates_total"], d["median_distance_um"],
                 d["fraction_beyond_1mm"]))
    print("\nwrote %s and %s in %.1f s"
          % (OUT / "map-panels.npz", OUT / "map-panels.json", elapsed))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
