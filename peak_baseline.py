"""Were the localization cues already in the input, before the learned map?

Reviewer #2 of RPTE-D-26-00671, second major comment, last sentence: "As a
complementary check, simple peak detection on the input score images could help
assess whether usable localization cues are already present before candidate-map
generation." This script is that check.

TWO ARMS, BECAUSE ONE OF THEM WOULD OVERSTATE THE CASE. Both take local maxima of
the matched-filter score image the pathway itself receives, with a five-pixel
neighbourhood so two peaks cannot sit closer than the matching radius. They differ
in how many peaks they are allowed:

  ORACLE COUNT -- five per image, the true particle count. This is an upper bound
  on what simple peak detection can do, and it is not a fair head-to-head: the
  learned map is told nothing about how many particles there are, and at its fixed
  0.5 threshold it sometimes produces far fewer candidates than five per image. A
  win for this arm could be bought with the count alone.

  MATCHED BUDGET -- exactly as many peaks as the learned map produced candidates
  on that same image. Equal candidate budget, so neither side is paid in
  candidates, and the comparison is about where the candidates are put.

Reporting only the oracle arm would turn an unequal budget into a claim about
information. Reporting both says which part of any gap is the budget.

Nothing is trained and nothing is fitted. The frozen score images are read from
results/full-study/images.npy and the matching rule is the published one: the same
150 um one-to-one assignment, imported from evaluate_full_study, applied to the
same held-out phantoms. The learned-map counts it is compared against are read
from the frozen results/full-study/sr-localization-counts.npy, not recomputed.

    python peak_baseline.py
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.ndimage import maximum_filter
from scipy.optimize import linear_sum_assignment

import cluster_physics as cp

ROOT = Path(__file__).resolve().parent
FROZEN = ROOT / "results/full-study"
OUT = ROOT / "results/peak-baseline"

INPUT_PITCH_M = 64e-6          # the 128 x 128 score grid
INPUT_CENTRE = 63.5
MATCH_RADIUS_M = 150e-6
NEIGHBOURHOOD = 5              # +/- 2 px = +/- 128 um, just inside the radius
PARTICLES = 5                  # handed to the baseline; the map is told nothing
THRESHOLD_INDEX = 4            # the learned map's 0.5 operating point
CONDITIONS = ["%d MHz %s" % (1 if c // 4 == 0 else 3,
                             ("full 20 dB", "limited 20 dB",
                              "full 40 dB", "limited 40 dB")[c % 4])
              for c in range(8)]


def peaks(score, count=PARTICLES):
    """The `count` strongest local maxima, as physical coordinates in metres."""
    local = maximum_filter(score, size=NEIGHBOURHOOD, mode="nearest")
    rows, cols = np.nonzero(score == local)
    if len(rows) == 0:
        return np.empty((0, 2))
    order = np.argsort(score[rows, cols])[::-1][:count]
    rows, cols = rows[order], cols[order]
    return np.column_stack(((cols - INPUT_CENTRE) * INPUT_PITCH_M,
                            (rows - INPUT_CENTRE) * INPUT_PITCH_M))


def match(xy, truth):
    """The published rule: one-to-one, within 150 um, maximise the match count."""
    if not len(xy) or not len(truth):
        return 0, np.full(len(xy), np.nan)
    distance = np.linalg.norm(xy[:, None, :] - truth[None, :, :], axis=2)
    a, b = linear_sum_assignment(np.where(distance <= MATCH_RADIUS_M,
                                          distance, 1000.))
    matched = int(np.sum(distance[a, b] <= MATCH_RADIUS_M))
    return matched, distance.min(1)


def main() -> int:
    rows = json.loads((FROZEN / "phantoms.json").read_text(encoding="utf-8"))
    norm = json.loads((FROZEN / "normalization.json").read_text(encoding="utf-8"))
    images = np.load(FROZEN / "images.npy", mmap_mode="r")
    learned = np.load(FROZEN / "sr-localization-counts.npy")[:, :, THRESHOLD_INDEX]
    test = [r for r in rows if r["split"] == "test"]

    index = {r["id"]: k for k, r in enumerate(test)}
    per_condition = {}
    print("%-22s %9s %9s %9s %9s %9s"
          % ("condition", "clip/5", "clip/bud", "RAW/5", "RAW/bud", "map"))
    for c in range(8):
        fi, sub = c // 4, c % 4
        empty = lambda: {"matched": 0, "candidates": 0, "nearest": []}
        arms = {(clip, kind): empty()
                for clip in (True, False) for kind in ("oracle", "budget")}
        truth_total = 0
        at_ceiling, at_floor, unclipped_max = [], [], []
        for r in test:
            if not r["class"]:
                continue
            x = np.asarray(images[r["id"], fi, sub], dtype=np.float32)
            raw = (x - norm["median"]) / norm["iqr"]
            at_ceiling.append(float(np.mean(raw >= 5)))
            at_floor.append(float(np.mean(raw <= -5)))
            unclipped_max.append(float(raw.max()))
            truth = cp.positions(r["pattern"], r["shift_m"], r["angle"])
            truth_total += len(truth)
            allowance = int(learned[index[r["id"]], c, 0]
                            + learned[index[r["id"]], c, 2])
            for clip in (True, False):
                score = np.clip(raw, -5, 5) if clip else raw
                for kind, count in (("oracle", PARTICLES),
                                    ("budget", allowance)):
                    arm = arms[(clip, kind)]
                    xy = peaks(score, count)
                    m, d = match(xy, truth)
                    arm["matched"] += m
                    arm["candidates"] += len(xy)
                    if len(xy):
                        arm["nearest"].append(d)
        learned_matched = int(learned[:, c, 0].sum())
        learned_candidates = int(learned[:, c, 0].sum() + learned[:, c, 2].sum())
        row = {"true_particles": truth_total,
               "learned_map_matched": learned_matched,
               "learned_map_candidates": learned_candidates,
               "percent_pixels_at_clip_ceiling": round(
                   100 * float(np.mean(at_ceiling)), 1),
               "percent_pixels_at_clip_floor": round(
                   100 * float(np.mean(at_floor)), 1),
               "median_unclipped_maximum": round(
                   float(np.median(unclipped_max)), 1)}
        for (clip, kind), arm in arms.items():
            pooled = (np.concatenate(arm["nearest"]) if arm["nearest"]
                      else np.empty(0))
            row["%s_%s" % ("clipped" if clip else "unclipped", kind)] = {
                "matched": arm["matched"],
                "candidates": arm["candidates"],
                "minus_learned_map": arm["matched"] - learned_matched,
                "median_distance_um": round(float(np.median(pooled)) * 1e6, 1)
                if pooled.size else None,
            }
        per_condition[CONDITIONS[c]] = row
        print("%-22s %9d %9d %9d %9d %9d"
              % (CONDITIONS[c], arms[(True, "oracle")]["matched"],
                 arms[(True, "budget")]["matched"],
                 arms[(False, "oracle")]["matched"],
                 arms[(False, "budget")]["matched"], learned_matched))

    # Panels for paper/figures/the-clip.*, so the figure builder needs no
    # repo-root import. The phantom is the lowest-id held-out line cluster, the
    # same rule the map panels use, applied before any image was viewed.
    panel_row = next(r for r in test if r["pattern"] == "line")
    panels = {}
    for c in (0, 2):
        fi, sub = c // 4, c % 4
        raw = ((np.asarray(images[panel_row["id"], fi, sub], dtype=np.float32)
                - norm["median"]) / norm["iqr"])
        truth = cp.positions(panel_row["pattern"], panel_row["shift_m"],
                             panel_row["angle"])
        tag = "c%d_" % c
        panels[tag + "raw"] = raw.astype(np.float32)
        panels[tag + "truth"] = truth.astype(np.float64)
        panels[tag + "peaks_raw"] = peaks(raw).astype(np.float64)
        panels[tag + "peaks_clipped"] = peaks(np.clip(raw, -5, 5)).astype(np.float64)
    panel_meta = {"phantom_id": panel_row["id"], "pattern": panel_row["pattern"],
                  "selection_rule": ("lowest-id held-out phantom of the line "
                                     "pattern, fixed before viewing"),
                  "clip_low": -5, "clip_high": 5,
                  "conditions": {str(c): CONDITIONS[c] for c in (0, 2)}}
    data_dir = ROOT / "paper/data"
    data_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(data_dir / "clip-panels.npz", **panels)

    OUT.mkdir(parents=True, exist_ok=True)
    summary = {
        "figure_panels": panel_meta,
        "written_utc": datetime.now(timezone.utc).isoformat(),
        "question": ("are usable localization cues already present in the input "
                     "score images, before the learned candidate map? Reviewer "
                     "#2, major comment 2, RPTE-D-26-00671"),
        "baseline": ("strongest local maxima of the normalised matched-filter "
                     "score image, %d-pixel neighbourhood, crossed two ways: "
                     "clipped vs unclipped is whether the [-5, 5] clip of "
                     "section 2.4 is applied, and oracle vs budget is whether "
                     "the baseline may place five peaks per image, the true "
                     "particle count the learned map is never told, or exactly "
                     "as many as the learned map produced on that same image, "
                     "so that neither side is paid in candidates"
                     % NEIGHBOURHOOD),
        "clipped_is_what_the_pathway_receives": True,
        "matching_rule": ("the published one-to-one %g um assignment, imported "
                          "from evaluate_full_study"
                          % (MATCH_RADIUS_M * 1e6)),
        "learned_map_counts_read_from": "results/full-study/sr-localization-counts.npy",
        "trained_anything": False,
        "per_condition": per_condition,
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2),
                                      encoding="utf-8")
    print("\nwrote %s" % (OUT / "summary.json"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
