"""Placeholders and tables for the revision, resolved from saved outputs only.

Every number the revision adds to the manuscript comes from here, so that no
figure in the text is typed by hand. CPU only; no model imports. The sources are
results/seed-study/summary.json      (six training seeds, seed_study.py)
results/peak-baseline/summary.json   (peak detection, four arms, peak_baseline.py)
results/clip-ablation/summary.json   (the causal test, clip_ablation.py)
results/clip-ablation/detection.json (what the test did to detection,
                                      clip_ablation_detection.py)

The peak-detection arms are crossed two ways and the distinction matters, so the
names keep both axes: clipped/unclipped is whether section 2.4's [-5, 5] clip is
applied, oracle/budget is whether the baseline may place the true particle count
or only as many candidates as the learned map produced on that image.
"""

from __future__ import annotations

import json
from pathlib import Path

P = Path(__file__).resolve().parent
R = P.parent / "results"

HEAD = "1 MHz full 40 dB"        # the condition the paper's headline is about
HIGH = "3 MHz full 40 dB"        # the condition where localization works


def _read(p):
    return json.loads(p.read_text(encoding="utf-8"))


def _sources():
    return (_read(R / "seed-study/summary.json"),
            _read(R / "peak-baseline/summary.json"),
            _read(R / "clip-ablation/summary.json"),
            _read(R / "clip-ablation/detection.json"))


def _det(detection, arm, condition):
    """One arm's detection endpoints for one condition, by its printed name."""
    for row in detection["arms"][arm]["by_condition"]:
        if row["condition"] == condition:
            return row
    raise KeyError(condition)


def _auc_moves(detection):
    """How presence AUC moved when the clip was removed, to three decimals.

    Three decimals is the manuscript's own reporting precision for AUC, so the
    counts here are counts of changes a reader of Table 2 could see.
    """
    unchanged = up = 0
    down = []
    for a, b in zip(detection["arms"]["clipped"]["by_condition"],
                    detection["arms"]["no_clip"]["by_condition"]):
        x, y = round(a["presence_auc"], 3), round(b["presence_auc"], 3)
        if y == x:
            unchanged += 1
        elif y > x:
            up += 1
        else:
            down.append((a["condition"], x, y))
    worst = min(down, key=lambda d: d[2] - d[1]) if down else ("", 0.0, 0.0)
    return (unchanged, up, len(down), (worst[1], worst[2]), worst[0])


def release_check():
    """Does the PUBLISHED archive contain, and correctly describe, this paper?

    A promise of reproducibility is only worth the files a reader can download.
    Checking that a file sits in the publishing checkout's working tree is not
    that check: staging a release puts every file there while nothing has been
    published, and the gate would turn green on work that only exists locally.
    So this asks git what is in the committed tree, and whether that commit has
    reached the public remote.

    Presence is still not enough. v0.2.0 contained every script this manuscript
    describes and passed a presence check on all of it, while its .zenodo.json
    and CITATION.cff said version 0.1.0 with the previous title, its CITATION
    file pointed readers at the previous version's DOI, its README said no DOI
    had been issued and no submission made, and its manuscript source carried
    the title the paper had before the rename. A reader holding the archive has
    only those files to go on. So the archive is also read for what it says.
    """
    import re
    import subprocess

    meta = _read(P / "release.json")
    export = P.parent / meta["cited_release_export"]
    if not (export / ".git").exists():
        return meta, ["the publishing checkout is not a git repository"]

    def git(*args):
        # encoding is explicit: the default is the console codepage, which is
        # cp932 here, and decoding a UTF-8 file with it raised inside
        # subprocess' reader thread and handed back an empty string. An empty
        # string reads as "the file is not in the archive", so a read failure
        # became a false finding in one place and a false pass in another.
        done = subprocess.run(["git", "-C", str(export), *args],
                              capture_output=True, text=True,
                              encoding="utf-8", errors="strict")
        return done.stdout if done.returncode == 0 else None

    # The DOI archives the tag, not the branch tip. Checking HEAD would pass
    # while a required file was added after the tag was cut, so the tag is what
    # is read, and the tag must exist on the remote for the archive to exist.
    tag = meta["cited_tag"]
    tracked = git("ls-tree", "-r", "--name-only", tag)
    if tracked is None:
        return meta, ["the publishing checkout has no tag %s" % tag]
    archived = set(tracked.strip().splitlines())
    missing = [name for name in meta["must_contain"] if name not in archived]

    if not git("ls-remote", "--tags", "origin", tag):
        missing.append("tag %s is not on the public remote, so nothing was "
                       "archived from it" % tag)

    # A version DOI is minted when Zenodo archives a release, so it cannot be
    # written inside that release. It can still be paired with the wrong tag,
    # which is how the manuscript would come to cite the previous archive.
    issued_for = meta.get("cited_version_doi_issued_for")
    if issued_for != tag:
        missing.append("cited_version_doi was issued for %s, but the manuscript "
                       "cites %s; record the DOI Zenodo issued for %s"
                       % (issued_for, tag, tag))

    def archived_text(name):
        return git("show", "%s:%s" % (tag, name))

    version = tag.lstrip("v")
    want_title = meta["archive_title"]

    zen = archived_text(".zenodo.json")
    if zen is None:
        missing.append(".zenodo.json is not in the archive, so Zenodo had "
                       "nothing to take the record's metadata from")
    else:
        z = json.loads(zen)
        # Zenodo copies these onto the record at archive time and they cannot
        # be corrected in the archive afterwards.
        for field, want in (("version", version),
                            ("publication_date", meta["release_date"]),
                            ("title", want_title)):
            if z.get(field) != want:
                missing.append(".zenodo.json at %s has %s %r, not %r"
                               % (tag, field, z.get(field), want))

    cff = archived_text("CITATION.cff")
    if cff is None:
        missing.append("CITATION.cff is not in the archive")
    else:
        def cff_field(key):
            found = re.search(r'^%s:\s*"?(.*?)"?\s*$' % key, cff, re.M)
            return found.group(1) if found else None
        for key, want in (("version", version),
                          ("date-released", meta["release_date"]),
                          ("title", want_title),
                          ("doi", meta["concept_doi"])):
            if cff_field(key) != want:
                missing.append("CITATION.cff at %s has %s %r, not %r"
                               % (tag, key, cff_field(key), want))
        # The identifiers block is where a previous version's DOI survives and
        # tells a reader of this archive to cite the wrong thing.
        stale = [d for d in re.findall(r'value:\s*"([^"]+)"', cff)
                 if d != meta["concept_doi"]]
        if stale:
            missing.append("CITATION.cff at %s lists version DOI %s, which was "
                           "not issued for %s; the archive cannot name its own "
                           "version DOI, so list only the concept DOI"
                           % (tag, ", ".join(stale), tag))

    # The archive ships the manuscript's build source. If that source predates
    # the current title, rebuilding from the archive produces a different paper.
    source = archived_text("paper/manuscript.template.md")
    here = (P / "manuscript.template.md").read_text(encoding="utf-8")
    here_title = here.splitlines()[0].lstrip("# ").strip()
    if source is None:
        missing.append("paper/manuscript.template.md is not in the archive")
    else:
        there_title = source.splitlines()[0].lstrip("# ").strip()
        if there_title != here_title:
            missing.append("the archived manuscript source at %s is titled %r, "
                           "but the paper is titled %r" % (tag, there_title,
                                                           here_title))

    readme = archived_text("README.md")
    if readme is None:
        # Not "the README makes no false claim": the README could not be read,
        # which must never be reported as a clean result.
        missing.append("README.md could not be read out of %s" % tag)
    else:
        for claim in meta["forbidden_in_archive"]:
            if claim in readme:
                missing.append("the archived README at %s still claims %r"
                               % (tag, claim))
        if meta["concept_doi"] not in readme:
            missing.append("the archived README at %s does not give the "
                           "concept DOI %s, the only DOI it can state"
                           % (tag, meta["concept_doi"]))
    return meta, missing


def _device_hours(name):
    """Summed from the run's own ledger, never from a number typed here."""
    path = R / name / "resource.jsonl"
    seconds = sum(json.loads(line)["device_seconds"]
                  for line in path.read_text(encoding="utf-8").splitlines()
                  if line.strip())
    return seconds / 3600


def _spread(seed):
    """min, max and the published seed's rank, per condition."""
    runs = [v["matched"] for v in seed["per_seed"].values()]
    published = seed["published_single_seed"]["matched"]
    out = []
    for c, value in enumerate(published):
        column = sorted((r[c] for r in runs), reverse=True)
        out.append({"low": min(column), "high": max(column),
                    "rank": column.index(value) + 1, "n": len(column),
                    "published": value})
    return out


def revision_values() -> dict:
    seed, peak, ablation, detection = _sources()
    panels = _read(P / "data/map-panels.json")["unmatched_candidate_distances"]
    release, _ = release_check()
    # The headline condition's detection AUC: evaluation index 2 is 1 MHz, full
    # view, 40 dB. The original endpoints reported the 3 MHz block separately.
    headline_auc = _read(R / "full-study/evaluation.json")["conditions"][2][
        "models"]["xray_sr"]["metrics"][0]
    conditions = ablation["conditions"]
    spread = _spread(seed)
    s = {c: spread[i] for i, c in enumerate(conditions)}
    head, high = peak["per_condition"][HEAD], peak["per_condition"][HIGH]
    clipped = ablation["arms"]["clipped"]["matched_by_condition"]
    no_clip = ablation["arms"]["no_clip"]["matched_by_condition"]

    def band(c):
        v = s[c]
        return str(v["low"]) if v["low"] == v["high"] else "%d to %d" % (v["low"],
                                                                         v["high"])

    # How the no-clip arm sits against the clipped six-seed spread, per condition.
    outside = [c for i, c in enumerate(conditions)
               if no_clip[i] > s[c]["high"] or no_clip[i] < s[c]["low"]]
    invariant = [c for i, c in enumerate(conditions)
                 if s[c]["low"] == s[c]["high"] == 0 and no_clip[i] == 0]
    inside = [c for c in conditions if c not in outside and c not in invariant]

    # Unclipped peaks at a matched candidate budget, against the learned map.
    # A margin of one particle is not a win. Count the conditions where the
    # baseline is ahead by more than ten, separately from those where it is
    # merely not behind, so the prose cannot turn a tie into a victory.
    margin = {c: (peak["per_condition"][c]["unclipped_budget"]["matched"]
                  - peak["per_condition"][c]["learned_map_matched"])
              for c in conditions}
    better = [c for c in conditions if margin[c] > 10]
    worse = [c for c in conditions if margin[c] < 0]
    level = [c for c in conditions if 0 <= margin[c] <= 10]

    ceilings = {c: peak["per_condition"][c]["percent_pixels_at_clip_ceiling"]
                for c in conditions}
    others = max(v for c, v in ceilings.items() if c != HEAD)

    v = {
        # --- six training seeds -----------------------------------------
        "full40_1mhz_sr_auc": "%.3f" % headline_auc,
        "seed_n": str(len(seed["per_seed"])),
        # Spelled out for prose, so the count cannot drift from the runs.
        "seed_n_word": {2: "two", 3: "three", 4: "four", 5: "five", 6: "six",
                        7: "seven", 8: "eight"}[len(seed["per_seed"])],
        "seed_hours": "%.2f" % _device_hours("seed-study"),
        "seed_1f20_band": band("1 MHz full 20 dB"),
        "seed_1f20_rank": "%d of %d" % (s["1 MHz full 20 dB"]["rank"],
                                        s["1 MHz full 20 dB"]["n"]),
        "seed_3f40_band": band(HIGH),
        "seed_3f40_rank": "%d of %d" % (s[HIGH]["rank"], s[HIGH]["n"]),
        "seed_1l20_band": band("1 MHz limited 20 dB"),
        "seed_1l40_band": band("1 MHz limited 40 dB"),
        "seed_3l40_band": band("3 MHz limited 40 dB"),
        "seed_zero_cells": str(sum(1 for c in conditions
                                   if s[c]["low"] == s[c]["high"] == 0)),

        # --- peak detection on the input score image --------------------
        "peak_clipped_head": str(head["clipped_oracle"]["matched"]),
        "peak_unclipped_head": str(head["unclipped_oracle"]["matched"]),
        "peak_unclipped_head_pct": "%.1f" % (
            100 * head["unclipped_oracle"]["matched"] / head["true_particles"]),
        "peak_unclipped_high": str(high["unclipped_oracle"]["matched"]),
        "peak_budget_better": str(len(better)),
        "peak_budget_worse": str(len(worse)),
        "peak_budget_level": str(len(level)),
        "peak_budget_margin_head": str(margin[HEAD]),
        "map_candidates_3l40": str(
            peak["per_condition"]["3 MHz limited 40 dB"]["learned_map_candidates"]),
        "peak_oracle_3l40": str(
            peak["per_condition"]["3 MHz limited 40 dB"]["clipped_oracle"]["matched"]),
        "peak_budget_3l40": str(
            peak["per_condition"]["3 MHz limited 40 dB"]["clipped_budget"]["matched"]),

        # --- saturation, the mechanism ----------------------------------
        "ceiling_head": "%.1f" % ceilings[HEAD],
        "ceiling_others_max": "%.1f" % others,
        "unclipped_max_head": "%.0f" % head["median_unclipped_maximum"],
        "unclipped_max_ratio": "%.0f" % (head["median_unclipped_maximum"] / 5.0),

        # --- the causal test --------------------------------------------
        "clip_head_matched": str(clipped[conditions.index(HEAD)]),
        "noclip_head_matched": str(no_clip[conditions.index(HEAD)]),
        "noclip_head_pct": "%.1f" % (100 * no_clip[conditions.index(HEAD)] / 300),
        "noclip_outside_seed_range": str(len(outside)),
        "noclip_inside_seed_range": str(len(inside)),
        "noclip_invariant_cells": str(len(invariant)),
        "clip_validation_loss": "%.3f" % ablation["arms"]["clipped"][
            "best_validation_loss"],
        "noclip_validation_loss": "%.3f" % ablation["arms"]["no_clip"][
            "best_validation_loss"],
        "ablation_verdict_seed": str(ablation["seed"]),

        # --- what the causal test did to the OTHER endpoint --------------
        # The paper exists to separate detection from localization, so the
        # intervention has to be read on both. Inference only, same two
        # checkpoints; the clipped arm reproduces the published AUC exactly.
        "noclip_auc_head": "%.3f" % _det(detection, "no_clip", HEAD)["presence_auc"],
        "clip_auc_head": "%.3f" % _det(detection, "clipped", HEAD)["presence_auc"],
        "noclip_sens_head": "%.3f" % _det(detection, "no_clip", HEAD)[
            "sensitivity_at_validation_5pct_fpr"],
        "clip_sens_head": "%.3f" % _det(detection, "clipped", HEAD)[
            "sensitivity_at_validation_5pct_fpr"],
        "noclip_fpr_head": "%.3f" % _det(detection, "no_clip", HEAD)["test_fpr"],
        "clip_fpr_head": "%.3f" % _det(detection, "clipped", HEAD)["test_fpr"],
        "auc_unchanged_cells": str(_auc_moves(detection)[0]),
        "auc_up_cells": str(_auc_moves(detection)[1]),
        "auc_down_cells": str(_auc_moves(detection)[2]),
        "auc_down_worst": "%.3f to %.3f" % _auc_moves(detection)[3],
        "auc_down_where": _auc_moves(detection)[4],
        "release_tag": release["cited_tag"],
        "release_doi": release["cited_version_doi"],
    }

    # The two failure modes, from the map/input panels.
    for tag, index in (("low", "0"), ("head", "2")):
        d = panels[index]
        v.update({
            "unmatched_median_%s" % tag: "%.1f" % d["median_distance_um"],
            "beyond_1mm_%s" % tag: ("%.2f" % (100 * d["fraction_beyond_1mm"])
                                    ).rstrip("0").rstrip("."),
            "candidates_%s" % tag: str(d["candidates_on_positive_phantoms"]),
            "per_particle_%s" % tag: "%.2f" % d["candidates_per_true_particle"],
        })

    # Per-condition counts quoted in the prose, so none of them is typed.
    short = {"1 MHz full 20 dB": "1f20", "1 MHz limited 20 dB": "1l20",
             "1 MHz full 40 dB": "1f40", "1 MHz limited 40 dB": "1l40",
             "3 MHz full 20 dB": "3f20", "3 MHz limited 20 dB": "3l20",
             "3 MHz full 40 dB": "3f40", "3 MHz limited 40 dB": "3l40"}
    for c, tag in short.items():
        row = peak["per_condition"][c]
        i = conditions.index(c)
        v["peak_clip5_%s" % tag] = str(row["clipped_oracle"]["matched"])
        v["peak_raw5_%s" % tag] = str(row["unclipped_oracle"]["matched"])
        v["map_%s" % tag] = str(row["learned_map_matched"])
        v["clip_%s" % tag] = str(clipped[i])
        v["noclip_%s" % tag] = str(no_clip[i])
        v["ceiling_%s" % tag] = "%.1f" % ceilings[c]
    return v


def revision_tables() -> list:
    """Two tables, appended after the three the frozen study already produced."""
    seed, peak, ablation, detection = _sources()
    conditions = ablation["conditions"]
    spread = _spread(seed)

    peaks = {
        "title": ("Peak detection on the input score image, against the learned "
                  "candidate map, on the 60 held-out positive phantoms of each "
                  "acquisition condition"),
        "headers": ["Condition", "Clipped, 5 peaks", "Clipped, matched budget",
                    "Unclipped, 5 peaks", "Unclipped, matched budget",
                    "Learned map", "Map candidates"],
        "rows": [],
        "note": ("Matched particles of 300, one-to-one assignment within 150 µm. "
                 "Clipped is the input the pathways receive, after normalisation "
                 "by the pooled training median and interquartile range and "
                 "truncation to [−5, 5]; unclipped omits only the truncation. "
                 "Five peaks per image is the true particle count, which the "
                 "learned map is never given; the matched budget allows the "
                 "baseline exactly as many candidates as the map produced on the "
                 "same image, so that neither is favoured by candidate count. "
                 "Nothing in either baseline arm is trained."),
    }
    for c in conditions:
        r = peak["per_condition"][c]
        peaks["rows"].append([
            c, r["clipped_oracle"]["matched"], r["clipped_budget"]["matched"],
            r["unclipped_oracle"]["matched"], r["unclipped_budget"]["matched"],
            r["learned_map_matched"], r["learned_map_candidates"]])

    clip = {
        "title": ("Removing the preprocessing clip, against the variation across "
                  "six training seeds"),
        "headers": ["Condition", "Pixels at the clip ceiling (%)",
                    "With the clip", "Six seeds with the clip",
                    "Clip removed", "Outside the seed range",
                    "Presence AUC with the clip", "Presence AUC clip removed"],
        "rows": [],
        "note": ("Matched particles of 300 at the prespecified threshold 0.5. "
                 "The clipped arm reuses the seed-%d checkpoint, which reproduces "
                 "the published counts exactly; the no-clip arm was trained once "
                 "with the same seed, data, splits, normalisation statistics, "
                 "architecture and schedule, and differs only in the clip. The "
                 "six-seed range is the reference distribution: an effect inside "
                 "it is not distinguishable from the variation a change of seed "
                 "produces. Best validation loss was %s with the clip and %s "
                 "without it. The two AUC columns are the same two checkpoints "
                 "evaluated for presence detection, by inference only and under "
                 "the published definition; the clipped arm reproduces the "
                 "published AUC of Table 2 exactly, so the comparison is "
                 "between the arms and not between two evaluations."
                 % (ablation["seed"],
                    "%.3f" % ablation["arms"]["clipped"]["best_validation_loss"],
                    "%.3f" % ablation["arms"]["no_clip"]["best_validation_loss"])),
    }
    for i, c in enumerate(conditions):
        lo, hi = spread[i]["low"], spread[i]["high"]
        value = ablation["arms"]["no_clip"]["matched_by_condition"][i]
        band = str(lo) if lo == hi else "%d to %d" % (lo, hi)
        if lo == hi == 0 and value == 0:
            verdict = "invariant at zero"
        elif value > hi or value < lo:
            verdict = "yes"
        else:
            verdict = "no"
        clip["rows"].append([
            c, "%.1f" % peak["per_condition"][c]["percent_pixels_at_clip_ceiling"],
            ablation["arms"]["clipped"]["matched_by_condition"][i], band,
            value, verdict,
            "%.3f" % _det(detection, "clipped", c)["presence_auc"],
            "%.3f" % _det(detection, "no_clip", c)["presence_auc"]])

    return [peaks, clip]


if __name__ == "__main__":
    print(json.dumps(revision_values(), indent=2, ensure_ascii=False))
    for t in revision_tables():
        print("\n" + t["title"])
        print(" | ".join(t["headers"]))
        for row in t["rows"]:
            print(" | ".join(str(x) for x in row))
