"""Append Crossref-verified references to sources/references.json.

Answers Reviewer #1's first point on RPTE-D-26-00671: "the literature review is
insufficient". Each DOI below was found through a Crossref title search and is
fetched here from Crossref itself, so the stored record is the registry's, not a
transcription. A DOI that does not resolve, or whose record is missing a title or
an author list, is refused rather than stored with status VERIFIED_CROSSREF.

The file's last entry must stay 10.1186/s41747-021-00238-w: assemble_manuscript
finds it by DOI and places it second, after the clinical dataset. New entries go
before it, so that the 1-based positions the template cites do not shift.

    python add_references.py            # dry run, prints what it would add
    python add_references.py --write
"""

from __future__ import annotations

import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

SOURCES = Path(__file__).resolve().parent / "sources/references.json"
PINNED_LAST = "10.1186/s41747-021-00238-w"

WANTED = [
    # clinical relevance of microcalcifications and why localization matters
    ("10.1259/bjr.20160594",
     "why the spatial arrangement of a cluster, not only its presence, drives "
     "clinical interpretation and biopsy"),
    # ultrasound detection of microcalcifications in real tissue
    ("10.1016/j.ultrasmedbio.2018.02.009",
     "ultrasound detection of microcalcifications in surgical breast specimens"),
    ("10.1118/1.4821098",
     "automatic detection of microcalcifications in clinical breast ultrasound"),
    # ultrasound computed tomography, the acquisition this study simulates
    ("10.1016/j.ultrasmedbio.2009.05.011",
     "in vivo breast sound-speed imaging with ultrasound tomography"),
    # the evaluation framework for detection with localization
    ("10.1118/1.596358",
     "free-response analysis, the established framework for scoring detection "
     "together with location"),
]


def fetch(doi):
    url = "https://api.crossref.org/works/" + urllib.parse.quote(doi, safe="")
    request = urllib.request.Request(
        url, headers={"User-Agent": "reference-check/1.0"})
    for attempt in range(5):
        try:
            with urllib.request.urlopen(request, timeout=45) as response:
                return json.loads(response.read())["message"]
        except urllib.error.HTTPError as error:
            if error.code == 404:
                raise SystemExit("%s is not in Crossref; not storing it" % doi)
            time.sleep(6 * (attempt + 1))
        except Exception:
            time.sleep(6 * (attempt + 1))
    raise SystemExit("Crossref did not answer for %s; nothing written" % doi)


def record(doi):
    message = fetch(doi)
    title = message.get("title") or []
    authors = message.get("author") or []
    if not title or not title[0].strip():
        raise SystemExit("%s has no title in Crossref; refusing to store it" % doi)
    if not authors:
        raise SystemExit("%s has no author list in Crossref; refusing" % doi)
    # A replacement character means the registry's own record is corrupt; storing
    # it would put U+FFFD in the reference list. Refuse rather than guess the
    # character it stands for. Typographic hyphens such as U+2010 are legitimate
    # and are normalised to ASCII only when the manuscript is rendered.
    if any("�" in line for line in title):
        raise SystemExit("%s has a replacement character in its Crossref title; "
                         "refusing to store it" % doi)
    entry = {"doi": message["DOI"], "status": "VERIFIED_CROSSREF", "title": title,
             "author": authors}
    for key in ("container-title", "volume", "issue", "page", "article-number",
                "published-print", "published-online", "published", "issued",
                "type"):
        if key in message:
            entry["journal" if key == "container-title" else key] = message[key]
    return entry


def main() -> int:
    import urllib.parse  # noqa: F401  (used by fetch through the module name)

    existing = json.loads(SOURCES.read_text(encoding="utf-8"))
    have = {r["doi"].lower() for r in existing}
    if existing[-1]["doi"] != PINNED_LAST:
        raise SystemExit("the last entry is %s, not the pinned %s; the ordering "
                         "assemble_manuscript relies on has changed"
                         % (existing[-1]["doi"], PINNED_LAST))

    added = []
    for doi, why in WANTED:
        if doi.lower() in have:
            print("already present: %s" % doi)
            continue
        entry = record(doi)
        entry["why"] = why
        added.append(entry)
        year = (entry.get("published-print") or entry.get("issued")
                or {}).get("date-parts", [[None]])[0][0]
        print("verified %-36s %s  %s" % (entry["doi"], year, entry["title"][0][:60]))
        time.sleep(3)

    if not added:
        print("nothing to add")
        return 0
    if "--write" not in sys.argv:
        print("\ndry run; pass --write to append %d entries" % len(added))
        return 0

    merged = existing[:-1] + added + [existing[-1]]
    SOURCES.write_text(json.dumps(merged, indent=1, ensure_ascii=False) + "\n",
                       encoding="utf-8")
    print("\nwrote %s, now %d entries, last is %s"
          % (SOURCES, len(merged), merged[-1]["doi"]))
    for i, r in enumerate(merged, 1):
        print("  [%d] %s" % (i, r["doi"]))
    return 0


if __name__ == "__main__":
    import urllib.parse
    raise SystemExit(main())
