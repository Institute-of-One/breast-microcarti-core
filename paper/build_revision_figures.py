"""Figures added at revision: the images the submission never showed.

Both reviewers of RPTE-D-26-00671 converged on one absence. Reviewer #1: "Not a
single ultrasound image obtained from the numerical simulations is shown in the
manuscript." Reviewer #2 asked for the input score images and the learned
candidate maps at the two reference SNRs with the true particle centres and the
candidate centroids overlaid. The submission's four figures were a borrowed
clinical mammogram, a schematic, bar charts and FROC curves.

This script draws from paper/data/map-panels.npz, written by export_map_panels.py
at the repository root, and does not import torch. It also does not import
study_budget: that ledger and its 2026-11-18 calendar guard belong to the frozen
study the published figures came from, and this is a later phase. The published
builder, build_figures_tables.py, is left exactly as it was, because it is the
record of how Figures 1 to 4 of the submitted version were produced.

Outputs are named by content, not by number, so that figure order can be decided
when the manuscript is assembled:

    figures/maps-and-images.{png,pdf}
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patheffects as pe      # noqa: E402
import matplotlib.pyplot as plt          # noqa: E402
import numpy as np                       # noqa: E402
from scipy.optimize import linear_sum_assignment   # noqa: E402

P = Path(__file__).resolve().parent
ROOT = P.parent
F = P / "figures"
D = P / "data"
R = ROOT / "results"

FOV_MM = 128 * 64e-3                     # 8.192 mm, both grids cover it
HALF = FOV_MM / 2
EXTENT = (-HALF, HALF, HALF, -HALF)      # imshow origin at top-left
TRUTH = "#00E5FF"
MATCHED = "#FFFFFF"
UNMATCHED = "#FF3B30"


def scale_bar(ax, length_mm=1.0):
    """Outlined, because the 40 dB reconstructions saturate white."""
    outline = [pe.withStroke(linewidth=2.6, foreground="black")]
    y = HALF - 0.55
    x0 = -HALF + 0.5
    ax.plot([x0, x0 + length_mm], [y, y], color="white", lw=1.6,
            solid_capstyle="butt", path_effects=outline)
    ax.text(x0 + length_mm / 2, y - 0.22, "%g mm" % length_mm, color="white",
            ha="center", va="bottom", fontsize=5.5,
            path_effects=[pe.withStroke(linewidth=1.6, foreground="black")])


def draw_overlay(ax, candidates_m, matched, truth_m):
    if len(truth_m):
        ax.plot(truth_m[:, 0] * 1e3, truth_m[:, 1] * 1e3, "o", mfc="none",
                mec=TRUTH, mew=1.0, ms=7, label="True particle centre")
    if len(candidates_m):
        for keep, colour, marker, size, name in (
                (matched, MATCHED, "+", 6, "Matched candidate"),
                (~matched, UNMATCHED, "x", 4.5, "Unmatched candidate")):
            if keep.any():
                ax.plot(candidates_m[keep, 0] * 1e3,
                        candidates_m[keep, 1] * 1e3, marker, color=colour,
                        mew=1.1, ms=size, label=name)


def clip_figure() -> None:
    """Where the localization information went: the clip, not the measurement."""
    panels = np.load(D / "clip-panels.npz")
    peak = json.loads((R / "peak-baseline/summary.json").read_text(encoding="utf-8"))
    ablation = json.loads((R / "clip-ablation/summary.json").read_text(encoding="utf-8"))
    seeds = json.loads((R / "seed-study/summary.json").read_text(encoding="utf-8"))

    condition = peak["figure_panels"]["conditions"]["2"]
    raw = panels["c2_raw"]
    truth = panels["c2_truth"]
    row = peak["per_condition"][condition]

    def hits(marks):
        if not len(marks):
            return 0
        d = np.linalg.norm(marks[:, None, :] - truth[None, :, :], axis=2)
        a, b = linear_sum_assignment(np.where(d <= 150e-6, d, 1000.))
        return int(np.sum(d[a, b] <= 150e-6))

    fig, axes = plt.subplots(2, 2, figsize=(7.1, 5.9), layout="constrained")
    letters = iter("abcd")

    # The display windows differ on purpose, and the caption says so: the whole
    # point is that one image has structure above 5 and the other cannot.
    for ax, image, marks, window, title in (
            (axes[0, 0], raw, panels["c2_peaks_raw"],
             (-5, float(np.percentile(raw, 99.0))), "score as reconstructed"),
            (axes[0, 1], np.clip(raw, -5, 5), panels["c2_peaks_clipped"],
             (-5, 5), "the same image after the [-5, 5] clip")):
        ax.imshow(image, cmap="gray", vmin=window[0], vmax=window[1],
                  extent=EXTENT)
        ax.plot(truth[:, 0] * 1e3, truth[:, 1] * 1e3, "o", mfc="none", mec=TRUTH,
                mew=1.1, ms=9)
        # In the clipped panel the five strongest maxima are five adjacent
        # pixels in a single row on the saturated border: once 24 % of the image
        # sits at the ceiling there is no peak left to find, so the detector
        # returns a run of tied pixels at the edge. Drawn as overlapping crosses
        # hanging off the frame that reads as a rendering fault -- the author
        # reported it as one -- so they are kept inside the axes and the panel
        # says in words what the run of markers is.
        y_mm = marks[:, 1] * 1e3 if len(marks) else np.array([])
        edge = bool(len(marks)) and float(np.max(np.abs(y_mm))) > HALF - 0.1
        if edge:
            # The five maxima are one row of adjacent pixels pinned to the
            # border. At true scale that is a few pixels of red against the
            # frame, which reads as a rendering fault. Mark the run with a bar
            # at its real position and label it just inside the panel.
            x_mm = marks[:, 0] * 1e3
            maxima_y = float(np.mean(y_mm))
            # Clear of the "n of 5 within 150 um" line, which sits in the same
            # band at the other side of the panel.
            inside = maxima_y + (0.62 if maxima_y < 0 else -0.62)
            ax.plot([float(np.min(x_mm)) - 0.08, float(np.max(x_mm)) + 0.08],
                    [maxima_y, maxima_y], "-", color=UNMATCHED, lw=2.2,
                    solid_capstyle="butt", clip_on=True)
            ax.plot([float(np.mean(x_mm))] * 2, [inside, maxima_y], "-",
                    color=UNMATCHED, lw=0.8, clip_on=True)
            ax.text(float(np.mean(x_mm)), inside,
                    "all 5 maxima lie here:\nadjacent pixels on the\nsaturated border",
                    color=UNMATCHED, fontsize=6.2, ha="center",
                    va="top" if maxima_y < 0 else "bottom",
                    path_effects=[pe.withStroke(linewidth=1.6, foreground="black")])
        else:
            ax.plot(marks[:, 0] * 1e3, y_mm, "x", color=UNMATCHED,
                    mew=1.1, ms=4.5, clip_on=True)
        scale_bar(ax)
        ax.text(-HALF + 0.25, -HALF + 0.35, "%d of 5 within 150 µm" % hits(marks),
                color="white", fontsize=6.5, va="top", ha="left",
                path_effects=[pe.withStroke(linewidth=1.5, foreground="black")])
        ax.set_title("(%s) %s" % (next(letters), title), fontsize=8)
        ax.set_xticks([])
        ax.set_yticks([])

    ax = axes[1, 0]
    ax.hist(raw.ravel(), bins=np.linspace(-20, 60, 81), color=".35")
    ax.set_yscale("log")
    ax.axvspan(-5, 5, color=UNMATCHED, alpha=.18, lw=0)
    ax.axvline(5, color=UNMATCHED, ls="--", lw=.9)
    ax.set_xlabel("Normalised matched-filter score", fontsize=7.5)
    ax.set_ylabel("Pixels (log)", fontsize=7.5)
    ax.tick_params(labelsize=6.5)
    ax.text(.97, .95, "this image reaches %.0f\n%.1f%% of every image in this "
                      "condition\nsits at the ceiling; the condition's\nmedian "
                      "maximum is %.0f, %.0f times the clip"
            % (raw.max(), row["percent_pixels_at_clip_ceiling"],
               row["median_unclipped_maximum"],
               row["median_unclipped_maximum"] / 5.0),
            transform=ax.transAxes, fontsize=6, va="top", ha="right")
    ax.set_title("(%s) the clip truncates this condition" % next(letters),
                 fontsize=8)

    ax = axes[1, 1]
    names = ablation["conditions"]
    short = [n.replace(" MHz ", "").replace("full ", "F").replace("limited ", "L")
             .replace(" dB", "") for n in names]
    x = np.arange(len(names))
    clipped = ablation["arms"]["clipped"]["matched_by_condition"]
    no_clip = ablation["arms"]["no_clip"]["matched_by_condition"]
    spread = [seeds["per_seed"][s]["matched"] for s in seeds["per_seed"]]
    low = np.min(spread, axis=0)
    high = np.max(spread, axis=0)
    ax.bar(x - .2, clipped, .4, color=".55", label="with the clip (as published)")
    ax.bar(x + .2, no_clip, .4, color="#0072B2", label="clip removed, retrained")
    # The six-seed spread is a range, not a symmetric interval about the bar:
    # draw it as the segment it is, so no one reads it as mean plus or minus.
    for xi, lo, hi in zip(x - .2, low, high):
        ax.plot([xi, xi], [lo, hi], color="black", lw=1.0, zorder=3)
        ax.plot([xi - .09, xi + .09], [lo, lo], color="black", lw=1.0, zorder=3)
        ax.plot([xi - .09, xi + .09], [hi, hi], color="black", lw=1.0, zorder=3)
    ax.plot([], [], color="black", lw=1.0,
            label="six seeds with the clip: full range")
    # A bar of height zero is indistinguishable from a missing bar: say "0".
    for xi, value in list(zip(x - .2, clipped)) + list(zip(x + .2, no_clip)):
        if value == 0:
            ax.text(xi, 4, "0", fontsize=5.5, ha="center", va="bottom",
                    color=".35")
    ax.set_xticks(x, short, fontsize=6.5)
    ax.set_ylabel("Matched particles of 300", fontsize=7.5)
    ax.set_xlabel("Frequency / view / reference SNR (dB)", fontsize=7.5)
    ax.tick_params(axis="y", labelsize=6.5)
    ax.grid(axis="y", alpha=.2)
    ax.legend(fontsize=6, loc="upper left", frameon=False)
    ax.set_title("(%s) removing the clip, against seed variation" % next(letters),
                 fontsize=8)

    F.mkdir(exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(F / ("the-clip." + ext),
                    dpi=600 if ext == "png" else None, bbox_inches="tight",
                    metadata=None if ext == "png" else {"CreationDate": None})
    plt.close(fig)
    print("wrote %s  (phantom %d, %s)"
          % (F / "the-clip.png", peak["figure_panels"]["phantom_id"], condition))


def main() -> int:
    # clip_figure() was defined and never called: the clip figure had been made
    # by hand once and no build regenerated it, so an edit to its code changed
    # nothing on disk and the reproducibility check never exercised it.
    clip_figure()
    data = np.load(D / "map-panels.npz")
    meta = json.loads((D / "map-panels.json").read_text(encoding="utf-8"))
    panels = {(p["condition_index"], p["pattern"]): p for p in meta["panels"]}
    distances = meta["unmatched_candidate_distances"]
    conditions = [0, 2]
    patterns = ["line", "ring"]

    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42,
                         "svg.fonttype": "none", "axes.spines.top": False,
                         "axes.spines.right": False})

    fig = plt.figure(figsize=(7.1, 3.5), layout="constrained")
    grid = fig.add_gridspec(2, 5, width_ratios=[1, 1, 1, 1, 1.35])
    letters = iter("abcdefghij")
    titles = ["Line cluster: input", "learned candidate map",
              "Ring cluster: input", "learned candidate map",
              "unmatched candidates"]
    far = max(float(np.max(data["c%d_unmatched_nearest_truth_m" % c])) * 1e3
              for c in conditions)
    edges = np.arange(0, np.ceil(far * 4) / 4 + 0.25, 0.25)

    for r, condition in enumerate(conditions):
        for k, pattern in enumerate(patterns):
            key = "c%d_%s" % (condition, pattern)
            info = panels[(condition, pattern)]
            score = data[key + "_score"]
            prob = data[key + "_map"]
            truth_m = data[key + "_truth"]
            cands = data[key + "_candidates"]
            matched = data[key + "_matched"]

            ax = fig.add_subplot(grid[r, 2 * k])
            ax.imshow(score, cmap="gray", vmin=-5, vmax=5, extent=EXTENT)
            if len(truth_m):
                ax.plot(truth_m[:, 0] * 1e3, truth_m[:, 1] * 1e3, "o",
                        mfc="none", mec=TRUTH, mew=1.0, ms=7)
            scale_bar(ax)
            ax.set_title("(%s) %s" % (next(letters), titles[2 * k]),
                         fontsize=6.8)
            if k == 0:
                ax.set_ylabel("%s reference SNR"
                              % ("20 dB" if condition == 0 else "40 dB"),
                              fontsize=7.5)

            ax2 = fig.add_subplot(grid[r, 2 * k + 1])
            ax2.imshow(prob, cmap="magma", vmin=0, vmax=1, extent=EXTENT)
            draw_overlay(ax2, cands, matched, truth_m)
            ax2.set_title("(%s) %s" % (next(letters), titles[2 * k + 1]),
                          fontsize=6.8)
            ax2.text(-HALF + 0.25, -HALF + 0.35,
                     "%d/%d matched\n%d unmatched"
                     % (info["matched"], info["truth"],
                        info["false_candidates"]),
                     color="white", fontsize=5.8, va="top", ha="left",
                     path_effects=[pe.withStroke(linewidth=1.4,
                                                 foreground="black")])
            for a in (ax, ax2):
                a.set_xticks([])
                a.set_yticks([])
                for s in a.spines.values():
                    s.set_visible(True)
                    s.set_linewidth(.5)
                    s.set_color(".4")

        ax3 = fig.add_subplot(grid[r, 4])
        pooled = data["c%d_unmatched_nearest_truth_m" % condition] * 1e3
        d = distances[str(condition)]
        ax3.hist(pooled, bins=edges, color=UNMATCHED, edgecolor="white", lw=.3)
        ax3.axvline(0.15, color="black", ls="--", lw=.8)
        ax3.set_xlim(0, edges[-1])
        top = ax3.get_ylim()[1]
        ax3.text(0.97, 0.97, "%d unmatched candidates\nmedian %.2f mm from the\n"
                             "nearest true centre\n%.0f%% beyond 1 mm"
                 % (d["unmatched_candidates_total"],
                    d["median_distance_um"] / 1000.0,
                    100 * d["fraction_beyond_1mm"]),
                 transform=ax3.transAxes, fontsize=5.8, va="top", ha="right")
        ax3.annotate("150 µm matching radius", xy=(0.15, top * .45),
                     xytext=(1.1, top * .45), fontsize=5.5, va="center",
                     arrowprops=dict(arrowstyle="->", lw=.6, color=".3"))
        ax3.set_xlabel("Distance to nearest true centre (mm)", fontsize=6.8)
        ax3.set_ylabel("Unmatched candidates", fontsize=6.8)
        ax3.tick_params(labelsize=6.2)
        ax3.grid(axis="y", alpha=.2)
        ax3.set_title("(%s) %s" % (next(letters), titles[4]), fontsize=6.8)

    # The legend sits on black so the cyan and white markers read as drawn.
    handles = [plt.Line2D([], [], marker="o", mfc="none", mec=TRUTH, mew=1.0,
                          ms=7, ls="none", label="True particle centre"),
               plt.Line2D([], [], marker="+", color=MATCHED, mew=1.1, ms=6,
                          ls="none", label="Matched candidate centroid"),
               plt.Line2D([], [], marker="x", color=UNMATCHED, mew=1.1, ms=4.5,
                          ls="none", label="Unmatched candidate centroid")]
    legend = fig.legend(handles=handles, loc="outside lower center", ncol=3,
                        fontsize=7, handletextpad=.3, columnspacing=1.6,
                        facecolor="black", edgecolor="none", framealpha=1,
                        labelcolor="white")
    legend.get_frame().set_boxstyle("square,pad=0.35")

    F.mkdir(exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(F / ("maps-and-images." + ext),
                    dpi=600 if ext == "png" else None, bbox_inches="tight",
                    metadata=None if ext == "png" else {"CreationDate": None})
    plt.close(fig)
    print("wrote %s" % (F / "maps-and-images.png"))
    print("rows: 1 MHz full view at 20 dB (top) and 40 dB (bottom); "
          "phantoms %s, chosen by the rule %r"
          % (sorted({p["phantom_id"] for p in meta["panels"]}),
             meta["panel_selection_rule"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
