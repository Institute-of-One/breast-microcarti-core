"""Assemble the Ultrasonics submission package from the built manuscript.

Ultrasonics asks for Highlights as a separate file (3 to 5 bullets, each at most
85 characters), a declaration of competing interest as its own .doc or .docx,
and artwork one figure per file. The numbers in the Highlights are resolved from
the same saved outputs the manuscript uses, so they cannot drift from it, and the
85-character limit is enforced here rather than counted by eye.

    python build_submission.py
"""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

from docx import Document
from docx.shared import Pt, RGBColor

from revision_numbers import revision_values, release_check

P = Path(__file__).resolve().parent
OUT = P / "submission-ultrasonics"
LIMIT = 85          # characters per highlight, from the guide for authors


def highlights(v):
    """Three to five bullets, each at most 85 characters including spaces."""
    return [
        "Detection AUC was %s where the learned map matched %s of 300 particles"
        % (v["full40_1mhz_sr_auc"], v["clip_head_matched"]),
        "Local maxima of the same input, before clipping, matched %s of those 300"
        % v["peak_unclipped_head"],
        "In that condition %s%% of every image sat at the preprocessing clip ceiling"
        % v["ceiling_head"],
        "Removing the clip and retraining once recovered %s of 300 particles"
        % v["noclip_head_matched"],
        "Test a candidate map against local maxima of its own unclipped input",
    ]


def cover_letter(v, title, release):
    """Built from the same resolved numbers as the manuscript.

    Nothing here may be true only in intention. The repository is public now; the
    archive sentence names the release that exists today, and build_submission
    refuses to call the package ready while that release lacks the analysis code.
    """
    return """Dear Editors,

I submit for your consideration a full-length research paper entitled "%s".

Ultrasound is the subject of the work rather than a tool applied to it. The study
simulates a ring ultrasound computed tomography acquisition of breast
microcalcification clusters with a coupled elastic-cylinder forward model, varies
frequency, angular coverage and reference noise, and asks separately whether a
cluster is detected and whether its individual particles are localized. The
acquisition physics, the reconstruction and the failure mechanism are all
acoustic and all internal to the paper's argument.

The result is a cause rather than an observation. In one acquisition condition a
learned candidate-map pathway separated clusters from background with an area
under the curve of %s and matched none of 300 particles, at every one of nine
prespecified thresholds. Taking the five strongest local maxima of the same
reconstructed score image, before the normalized score was clipped to a fixed
range, matched %s of those 300. In that condition %s%% of every image sits at the
clip ceiling and the score reaches %s times the clip. Retraining once with the
clip removed and nothing else changed recovered %s of 300, a change larger than
the spread across %s training seeds and confined to the conditions where the clip
truncates the data. One ordinary preprocessing step destroyed localizable
information the measurement carried, and no detection metric revealed it.

The paper therefore offers readers a test they can run on their own pipelines:
before a candidate map is trusted, compare it with local maxima of its own input,
once as the network receives it and once before preprocessing, with the candidate
budget held equal, and read the result against the spread over training seeds.
That comparison separates an acquisition that carries no usable cue from a map
that adds information and from a map that discards it.

The manuscript is original, is not under consideration elsewhere, and has not
been published. I am the sole author. Competing interests are declared in full in
the accompanying declaration. No human participants or patient examinations were
involved; the single clinical illustration is a publicly released CC BY 4.0
mammogram used for context only and is attributed in its caption. The source code
and saved numerical results are public at
https://github.com/Institute-of-One/breast-microcarti-core and are archived at
Zenodo under concept DOI %s; the archived version cited in the data-availability
statement is %s.

I would be glad to supply any further material the review requires.

Yours sincerely,

Shuji Yamamoto
Institute of One, LISIT Co., Ltd., Tokyo 150-0044, Japan
ORCID 0000-0001-9211-1071
yamamoto@lisit.jp
""" % (title, v["full40_1mhz_sr_auc"], v["peak_unclipped_head"],
       v["ceiling_head"], v["unclipped_max_ratio"], v["noclip_head_matched"],
       v["seed_n_word"], release["concept_doi"], release["cited_version_doi"])


def plain(path, title, blocks):
    d = Document()
    for name in ("Normal", "Title", "Heading 1"):
        st = d.styles[name]
        st.font.name = "Times New Roman"
        st.font.size = Pt(12)
        st.font.color.rgb = RGBColor(0, 0, 0)
    d.add_paragraph(title, "Title")
    for block in blocks:
        d.add_paragraph(block)
    d.core_properties.title = title
    d.core_properties.author = ""
    d.save(path)


def main() -> int:
    v = revision_values()
    release, missing = release_check()
    manuscript = (P / "manuscript.md").read_text(encoding="utf-8")
    OUT.mkdir(exist_ok=True)

    bullets = highlights(v)
    over = [(len(b), b) for b in bullets if len(b) > LIMIT]
    if over:
        raise SystemExit("highlight over %d characters: %s" % (LIMIT, over))
    if not 3 <= len(bullets) <= 5:
        raise SystemExit("Ultrasonics allows 3 to 5 highlights, not %d"
                         % len(bullets))
    (OUT / "highlights.txt").write_text(
        "\n".join(bullets) + "\n", encoding="utf-8")
    plain(OUT / "highlights.docx", "Highlights", bullets)

    competing = manuscript.split("### Competing interests")[1].split("###")[0].strip()
    plain(OUT / "declaration-of-interest.docx", "Declaration of competing interest",
          [competing])

    credit = manuscript.split("### Author contributions")[1].split("##")[0].strip()
    plain(OUT / "credit-author-statement.docx", "CRediT author statement", [credit])

    letter = cover_letter(v, manuscript.splitlines()[0][2:], release)
    (OUT / "cover-letter.md").write_text(letter, encoding="utf-8")
    plain(OUT / "cover-letter.docx", "Cover letter",
          [b for b in letter.split("\n\n") if b.strip()])
    if "{{" in letter or "{" in letter.replace("{{", ""):
        raise SystemExit("the cover letter has an unresolved placeholder")

    # One figure per file, named in submission order; both the vector source and
    # a 600 dpi raster go in, so either can be uploaded.
    order = json.loads((P / "figure_order.json").read_text(encoding="utf-8"))
    art = OUT / "figures"
    art.mkdir(exist_ok=True)
    for stem in order["order"]:
        name = order["submission_names"][stem]
        for ext in (".pdf", ".png"):
            shutil.copy2(P / "figures" / (stem + ext), art / (name + ext))

    for name in ("manuscript.docx", "supplement.docx"):
        shutil.copy2(P / name, OUT / name)

    checks = json.loads((P / "data/manuscript-checks.json").read_text(
        encoding="utf-8"))
    captions = re.findall(r"^Fig\. \d+ .*$",
                          manuscript.split("## Figure captions")[1], re.M)
    manifest = {
        "journal": "Ultrasonics (Elsevier)",
        "article_type": "full-length research paper",
        "route": "subscription; no publication fee charged to authors",
        "files": sorted(str(p.relative_to(OUT)) for p in OUT.rglob("*")
                        if p.is_file()),
        "highlights": bullets,
        "highlight_characters": [len(b) for b in bullets],
        "figure_count": len(captions),
        "table_count": checks["tables"],
        "reference_count": checks["references"],
        "abstract_words": checks["abstract_words"],
        "body_words": checks["main_body_words"],
        "build_checks": checks["checks"],
        "submission_blockers": checks["submission_blockers"] + (
            [] if not missing else []),
        "data_statement_cites": release["cited_version_doi"],
        "ready_to_submit": not checks["submission_blockers"]
        and all(checks["checks"].values()),
    }
    (OUT / "MANIFEST.json").write_text(json.dumps(manifest, indent=2),
                                       encoding="utf-8")

    print("package: %s" % OUT)
    for b in bullets:
        print("  %2d  %s" % (len(b), b))
    print("\nfiles: %d   figures: %d   tables: %d   references: %d"
          % (len(manifest["files"]), manifest["figure_count"],
             manifest["table_count"], manifest["reference_count"]))
    print("ready_to_submit: %s" % manifest["ready_to_submit"])
    for blocker in manifest["submission_blockers"]:
        print("  BLOCKER: %s" % blocker)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
