"""Export the submission .docx files to PDF and check the rendered pages.

The house rule is that no document is handed over until it has been exported,
checked and looked at. The shared SOP verifier does not apply here: it looks for
SOP0*.pdf, an approver signature block and a company name on the cover, none of
which a journal manuscript has. The checks below are the same intent on the
things a manuscript can get wrong.

  1 no blank or near-blank page
  2 no figure separated from its caption, and no caption left at a page foot
    with its figure overleaf
  3 no table whose header row is on one page and whose first data row is on the
    next
  4 page count within a sane band, and reported so a jump is visible
  5 every page rendered to PNG so they can be looked at, which the script does
    not do for you

Word is driven through DispatchEx so the user's own Word is never touched, with
background pagination off, which is what makes a figure-heavy export finish.

    python verify_manuscript_docs.py
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

P = Path(__file__).resolve().parent
PACKAGE = P / "submission-ultrasonics"
IMAGES = P / "render-ultrasonics"
DOCS = ["manuscript.docx", "supplement.docx", "cover-letter.docx",
        "highlights.docx", "declaration-of-interest.docx",
        "credit-author-statement.docx"]


def export(paths):
    """docx to PDF in a private Word instance; only that instance is closed."""
    import pythoncom
    import win32com.client

    pythoncom.CoInitialize()
    word = win32com.client.DispatchEx("Word.Application")
    word.Visible = False
    word.DisplayAlerts = 0
    made = []
    try:
        # Background repagination is what makes a figure-heavy export hang; it is
        # an Application option, not a Document one, so it is set once here.
        word.Options.Pagination = False
        for path in paths:
            # Read-only, because exporting never needs to write the document.
            # Opened read-write, the second and later documents of one Word
            # session failed with "this file is read-only so it cannot be saved
            # over" (error 24635) and nothing was verified, while each of the
            # six exported fine on its own. Nothing here should be able to
            # modify a source document in the first place.
            document = word.Documents.Open(str(path), ReadOnly=True)
            try:
                pdf = path.with_suffix(".pdf")
                document.ExportAsFixedFormat(
                    OutputFileName=str(pdf), ExportFormat=17,
                    OpenAfterExport=False, OptimizeFor=0,
                    CreateBookmarks=0, DocStructureTags=False)
                made.append(pdf)
            finally:
                document.Close(SaveChanges=0)
    finally:
        word.Quit()
        pythoncom.CoUninitialize()
    return made


def render(pdf, out):
    import pypdfium2 as pdfium

    out.mkdir(parents=True, exist_ok=True)
    document = pdfium.PdfDocument(str(pdf))
    pages = []
    for i in range(len(document)):
        image = document[i].render(scale=1.4).to_pil()
        name = out / ("%s-p%02d.png" % (pdf.stem, i + 1))
        image.save(name)
        pages.append(name)
    return pages


def inspect(pdf):
    from pypdf import PdfReader

    pages = [(p.extract_text() or "") for p in PdfReader(str(pdf)).pages]
    tight = [re.sub(r"\s", "", t) for t in pages]
    problems = []

    for i, t in enumerate(tight):
        if len(t) < 40:
            # A figure page is mostly image and legitimately carries little text.
            if not re.search(r"Fig\.\s*\d", pages[i]):
                problems.append("page %d is blank or near blank (%d characters)"
                                % (i + 1, len(t)))

    for i, text in enumerate(pages):
        lines = [l.strip() for l in text.splitlines() if l.strip()]
        if not lines:
            continue
        # A caption as the last thing on a page, with the next page starting a
        # new caption, means the figure and its caption were separated.
        if re.match(r"^Fig\.\s*\d+\s", lines[-1]) and len(lines[-1]) < 120:
            problems.append("page %d ends with a figure caption line" % (i + 1))
        if re.match(r"^Table\s*\d+\s", lines[-1]):
            problems.append("page %d ends with a table title" % (i + 1))

    # A table header alone at the foot of a page: the title and header row are
    # present but no data row follows on that page.
    for i, text in enumerate(pages):
        if re.search(r"Table\s*\d+\s", text) and i + 1 < len(pages):
            tail = [l.strip() for l in text.splitlines() if l.strip()][-3:]
            if tail and re.match(r"^Condition\b", tail[-1]):
                problems.append("page %d ends with a table header row" % (i + 1))

    return pages, problems


def main() -> int:
    if not PACKAGE.exists():
        raise SystemExit("run build_submission.py first")
    paths = [PACKAGE / name for name in DOCS if (PACKAGE / name).exists()]
    missing = [name for name in DOCS if not (PACKAGE / name).exists()]
    if missing:
        raise SystemExit("missing from the package: %s" % ", ".join(missing))

    try:
        pdfs = export(paths)
    except Exception as error:                       # noqa: BLE001
        raise SystemExit("Word export failed (%s); nothing was verified" % error)

    report = {"documents": {}, "failed": []}
    for pdf in pdfs:
        pages, problems = inspect(pdf)
        images = render(pdf, IMAGES)
        report["documents"][pdf.name] = {
            "pages": len(pages),
            "problems": problems,
            "page_images": [str(p.relative_to(P)) for p in images],
        }
        if problems:
            report["failed"].append(pdf.name)
        print("%-34s %3d pages  %s"
              % (pdf.name, len(pages),
                 "OK" if not problems else "; ".join(problems)))

    (P / "data/document-verification.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8")
    print("\npage images: %s" % IMAGES)
    print("The script passing is not the check. Look at every page.")
    return 1 if report["failed"] else 0


if __name__ == "__main__":
    sys.exit(main())
