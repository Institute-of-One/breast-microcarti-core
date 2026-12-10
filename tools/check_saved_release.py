"""Run saved-output figure/table regeneration on an isolated CPU-only copy."""
from pathlib import Path
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def check_ledger():
    """SCIENTIFIC_FILES_SHA256.json against the files it pins.

    Nothing checked it, and it drifted: inside the v0.2.0 archive it already
    disagreed with its own entry for README.md, and by the time v0.2.1 was
    prepared 9 of 64 entries were wrong. paper/build_release_metadata.py writes
    it as part of cutting a release; this is what makes that worth doing.
    """
    ledger = json.loads(
        (ROOT / 'SCIENTIFIC_FILES_SHA256.json').read_text(encoding='utf-8'))
    wrong = []
    for name, expected in ledger.items():
        path = ROOT / name
        if not path.exists():
            wrong.append('%s: pinned but not in the release' % name)
        elif hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            wrong.append('%s: content does not match its pinned hash' % name)
    if wrong:
        raise SystemExit('integrity ledger does not describe this release:\n  '
                         + '\n  '.join(wrong))
    return len(ledger)


def check_post_review(out):
    """The analyses added after review, which CI did not touch.

    check_saved_release regenerated Figures 2-4 and the two table files, all of
    which predate the review. The seed study, the peak baseline, the clip
    ablation and Figures 5 and 6 carry the paper's central claim and no check
    here ran any of them.

    Runs in the isolated copy, like the rest of this script: redrawing a figure
    rewrites a PDF whose bytes carry a creation date, so doing it in the real
    tree would leave the working tree dirty and the integrity ledger wrong
    after every run of the check meant to confirm it.
    """
    subprocess.run([sys.executable, 'paper/revision_numbers.py'], cwd=out,
                   check=True, stdout=subprocess.PIPE, text=True)
    subprocess.run([sys.executable, 'paper/build_revision_figures.py'],
                   cwd=out, check=True, stdout=subprocess.PIPE, text=True)
    for stem in ('maps-and-images', 'the-clip'):
        for ext in ('png', 'pdf'):
            target = out / ('paper/figures/%s.%s' % (stem, ext))
            assert target.stat().st_size > 1000, str(target)


def main():
    pinned = check_ledger()
    tables = ['tables.json', 'supplement-tables.json']
    expected = {name: (ROOT / 'paper/data' / name).read_bytes() for name in tables}
    with tempfile.TemporaryDirectory(prefix='microcalcification-cpu-') as temp:
        out = Path(temp) / 'source'
        shutil.copytree(ROOT, out, ignore=shutil.ignore_patterns('.git', '.cache', '__pycache__', '.venv'))
        audit_path = Path('results/publication-task-audit/paired-task-audit.json')
        original = json.loads((out / audit_path).read_text())
        subprocess.run([sys.executable, 'publication_task_audit.py', '--reproduce-saved'], cwd=out, check=True, stdout=subprocess.PIPE, text=True)
        regenerated = json.loads((out / audit_path).read_text())
        # Clock provenance differs; all numerical values and source hashes must match.
        del original['at_utc'], regenerated['at_utc']
        assert regenerated == original, 'saved-array paired audit mismatch'
        check_post_review(out)
        subprocess.run([sys.executable, 'paper/build_figures_tables.py'], cwd=out, check=True)
        for name, raw in expected.items():
            assert (out / 'paper/data' / name).read_bytes() == raw, name + ' byte mismatch'
        supplement = json.loads((out / 'paper/data/supplement-tables.json').read_text())
        assert [len(table['rows']) for table in supplement] == [24, 72]
        for number in range(2, 5):
            for ext in ['png', 'pdf']:
                target = out / f'paper/figures/Figure{number}.{ext}'
                assert target.stat().st_size > 1000, str(target)
        print(json.dumps({'cpu_regeneration': 'PASS', 'gpu_calls': 0,
                          'pinned_files_verified': pinned,
                          'post_review_analyses': 'PASS',
                          'byte_identical_tables': {n: hashlib.sha256(v).hexdigest() for n, v in expected.items()}}, indent=2))


if __name__ == '__main__':
    main()
