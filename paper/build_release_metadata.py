"""Write the archive's own metadata files from release.json.

.zenodo.json and CITATION.cff used to be hand-edited in the publishing
checkout, which is how v0.2.0 came to be archived with both of them still
reading version 0.1.0, the previous title, and a version DOI issued for
v0.1.0: the corrections were typed after the tag was cut, so the archive and
the Zenodo record it fed described the previous release. Zenodo copies
.zenodo.json onto the record at archive time and that cannot be undone from
inside the archive afterwards.

Generating both from release.json removes the step where they can disagree
with it. Run it before tagging; stage_public_release calls it.

A version DOI does not exist until Zenodo archives the release, so neither
file states its own. CITATION.cff cites the concept DOI, which always
resolves to the newest version, and lists the version DOIs already issued.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

P = Path(__file__).resolve().parent


# SCIENTIFIC_FILES_SHA256.json pinned these four as well as the scientific
# inputs and the code. They are the release's description of itself and they
# change with every DOI and every title, which is why README.md already
# disagreed with its own pinned hash inside the v0.2.0 archive. The generator
# that first wrote the ledger said it "binds scientific inputs, not future DOI
# badge edits"; this is that intent, enforced.
NOT_PINNED = ["README.md", ".zenodo.json", "CITATION.cff", "NOTICE.md",
              "SCIENTIFIC_FILES_SHA256.json"]


def ledger(checkout: Path) -> list[Path]:
    """Recompute the integrity ledger for the release being cut.

    Call this after the release's files are in place, never before: a ledger
    computed over the previous contents describes the previous release.

    Nothing verified it, so it drifted: 9 of its 64 entries disagreed with the
    files in front of it, every one of them a file that had been legitimately
    edited since the ledger was last written. A record that is wrong and
    unchecked is worse than no record. tools/check_saved_release.py verifies it
    in CI now, and it is written here so a release cannot ship a stale one.
    """
    import hashlib

    target = checkout / "SCIENTIFIC_FILES_SHA256.json"
    if not target.exists():
        return []
    old = json.loads(target.read_text(encoding="utf-8"))
    names = [n for n in old if n not in NOT_PINNED]
    absent = [n for n in names if not (checkout / n).exists()]
    if absent:
        raise SystemExit("the integrity ledger pins files that are not in the "
                         "release: %s" % ", ".join(absent))
    fresh = {n: hashlib.sha256((checkout / n).read_bytes()).hexdigest()
             for n in names}
    target.write_bytes((json.dumps(fresh, indent=2) + "\n").encode("utf-8"))
    return [target]


def build(checkout: Path) -> list[Path]:
    meta = json.loads((P / "release.json").read_text(encoding="utf-8"))
    version = meta["cited_tag"].lstrip("v")
    issued = ", ".join("%s %s" % (tag, doi)
                       for tag, doi in meta["issued_version_dois"].items())

    zenodo = {
        "title": meta["archive_title"],
        "upload_type": "software",
        "version": version,
        "publication_date": meta["release_date"],
        "description": meta["archive_description"],
        "creators": [{
            "name": "Yamamoto, Shuji",
            "affiliation": "Institute of One, LISIT Co., Ltd., "
                           "Tokyo 150-0044, Japan",
            "orcid": "0000-0001-9211-1071",
        }],
        "license": "mit",
        "access_right": "open",
        "keywords": meta["archive_keywords"],
    }

    citation = """cff-version: 1.2.0
message: "Please cite the concept DOI below, which always resolves to the newest version, or the version DOI of the release you used. Zenodo issues a version DOI at the moment it archives a release, so a release cannot state its own; issued so far: %s."
type: software
title: "%s"
authors:
  - family-names: Yamamoto
    given-names: Shuji
    affiliation: "Institute of One, LISIT Co., Ltd., Tokyo 150-0044, Japan"
    orcid: "https://orcid.org/0000-0001-9211-1071"
version: %s
date-released: %s
license: MIT
repository-code: "https://github.com/Institute-of-One/breast-microcarti-core"
doi: "%s"
""" % (issued, meta["archive_title"], version, meta["release_date"],
       meta["concept_doi"])

    # pyproject is the one version a reader can see with pip, and it is the one
    # nothing generated: it still said 0.1.0 at v0.2.0, v0.2.1 and, until this
    # was added, v0.2.2, while .zenodo.json derived its version from the tag.
    # Zenodo cannot correct a minted record, so the two must not drift.
    written = []
    pyproject = checkout / "pyproject.toml"
    if pyproject.exists():
        text = pyproject.read_text(encoding="utf-8")
        patched, n = re.subn(r'(?m)^version\s*=\s*"[^"]*"',
                             'version = "%s"' % version, text, count=1)
        if n != 1:
            raise SystemExit("pyproject.toml has no single version line to set")
        if patched != text:
            pyproject.write_text(patched, encoding="utf-8")
        written.append(pyproject)
    target = checkout / ".zenodo.json"
    target.write_bytes((json.dumps(zenodo, indent=2, ensure_ascii=False)
                        + "\n").encode("utf-8"))
    written.append(target)
    target = checkout / "CITATION.cff"
    target.write_bytes(citation.encode("utf-8"))
    written.append(target)
    return written


def main() -> int:
    meta = json.loads((P / "release.json").read_text(encoding="utf-8"))
    checkout = P.parent / meta["cited_release_export"]
    if not (checkout / ".git").exists():
        raise SystemExit("the publishing checkout is not at %s" % checkout)
    for path in build(checkout) + ledger(checkout):
        print("wrote %s" % path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
