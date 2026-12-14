"""Assemble the deterministic, local-only saved-result package without model execution.

The manuscript's data-availability statement says what this archive contains.
It said the seed-study, peak-detection and clip-ablation results and scripts
were in here while none of them were: the file list below was written before
those analyses existed and was never revisited, and nothing compared the list
against the sentence. PROMISED names what the manuscript promises, and main()
refuses to write the archive when any of it is absent.

The header text is built from release.json and the manuscript's own title for
the same reason. Typed in by hand, it still named the previous title, the
journal it was then with, v0.1.0's DOI as the only DOI, and said the
manuscript had not been submitted.
"""
from pathlib import Path
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED
import hashlib
import json

ROOT = Path(__file__).resolve().parents[1]

# The analyses the data-availability statement names. Grouped so the failure
# message can say which promise is broken, not just which path is missing.
PROMISED = {
    "seed-study": ["seed_study.py", "results/seed-study/summary.json",
                   "results/seed-study/FINDING.md"],
    "peak-detection": ["peak_baseline.py", "results/peak-baseline/summary.json"],
    "clip-ablation": ["clip_ablation.py", "results/clip-ablation/summary.json"],
    "scripts reproducing the reported summaries": [
        "paper/revision_numbers.py", "paper/build_revision_figures.py",
        "export_map_panels.py", "paper/data/map-panels.json",
        "paper/release.json"],
}


def main():
    names = ['README.md', 'LICENSE', 'requirements.txt', 'pilot.py', 'cluster_physics.py',
             'cluster_fast.py', 'gpu_reconstruct.py', 'study_reconstruct.py', 'study_models.py',
             'study_budget.py', 'generate_full_study.py', 'train_full_study.py',
             'evaluate_full_study.py', 'publication_task_audit.py',
             'test_publication_task_audit.py', 'configs/pilot-v1.json',
             'docs/PUBLICATION_SCOPE_PLAN_20261115.md',
             'paper/build_figures_tables.py', 'paper/build_saved_result_package.py',
             'paper/supplement_tables.py',
             'paper/FIGURE_PROVENANCE.md', 'paper/sources/clinical-illustration-provenance.json',
             'paper/data/tables.json', 'paper/data/supplement-tables.json',
             'results/publication-task-audit/paired-task-audit.json']
    names += ['results/full-study/' + n for n in ['evaluation.json', 'phantoms.json',
              'sr-localization-counts.npy', 'direct-test-predictions.npy',
              'enhanced-test-predictions.npy', 'xray_sr-test-predictions.npy',
              'normalization.json', 'freeze.json', 'analysis-freeze.json', 'final-tests.json',
              'final-integrity.json', 'resource.jsonl', 'interruption-20261115.json']]
    names += [f'paper/figures/Figure{i}.{ext}' for i in range(1, 5) for ext in ['png', 'pdf']]
    names += [f'paper/figures/{stem}.{ext}'
              for stem in ['maps-and-images', 'the-clip'] for ext in ['png', 'pdf']]
    for promise in PROMISED.values():
        names += promise

    absent = {promise: [n for n in paths if not (ROOT / n).exists()]
              for promise, paths in PROMISED.items()}
    absent = {k: v for k, v in absent.items() if v}
    if absent:
        raise SystemExit(
            "the data-availability statement promises these and they are not "
            "here:\n" + "\n".join("  %s: %s" % (k, ", ".join(v))
                                  for k, v in absent.items()))

    seen = set()
    names = [n for n in names if not (n in seen or seen.add(n))]
    manifest = {n: hashlib.sha256((ROOT/n).read_bytes()).hexdigest() for n in names}

    release = json.loads((ROOT / 'paper/release.json').read_text(encoding='utf-8'))
    title = (ROOT / 'paper/manuscript.template.md').read_text(
        encoding='utf-8').splitlines()[0].lstrip('# ').strip()
    # This archive is submitted with the paper AND published on Zenodo, so
    # anything written here reaches the journal and the public. The earlier
    # version named a journal and what it had decided,
    # which is the author's submission history and not a fact about the data.
    instructions = f'''Saved-result reproducibility package

Article: {title}
Status: prepared for journal submission; not yet accepted
Author: Shuji Yamamoto
Institute of One, LISIT Co., Ltd., Tokyo 150-0044, Japan
Corresponding author: yamamoto@lisit.jp

Software: MIT (LICENSE). Original documentation, numerical outputs and figures:
CC BY 4.0, https://creativecommons.org/licenses/by/4.0/ . Figure 1 is adapted
from Loizidou et al., Zenodo version 3, DOI 10.5281/zenodo.14859694, CC BY 4.0;
see paper/FIGURE_PROVENANCE.md for attribution and modifications.

This archive reproduces analyses from saved results, not raw RF/model training.
Install requirements.txt in a separate environment. CPU checks:
  python -m unittest test_publication_task_audit.py -v
Numerical figure/table generation from saved JSON:
  python paper/build_figures_tables.py
Every number the post-review sections report, from the saved summaries:
  python paper/revision_numbers.py
Figure 6, redrawn from the saved panels without a GPU:
  python paper/build_revision_figures.py
These overwrite generated figure/table files and append CPU timing locally.
Use an extracted copy. It does not execute a neural network or GPU simulation.
Forward/training code is supplied for method inspection; do not run those files
to reproduce the saved-result paper summaries. PyTorch is needed for new training,
but is not needed by the two commands above and is not installed automatically.

Original clinical DICOM, raw RF and reconstructed image arrays, model checkpoints,
credentials, private AI reviews and human approval records are excluded.
Known experimental accounting for the original study is 17.18 + U device-hours;
U remains unknown. The post-review analyses are ledgered separately at 0.33
device-hours for the six-seed study plus one additional training run.
Public software/results: https://github.com/Institute-of-One/breast-microcarti-core
Concept DOI (always the newest version): https://doi.org/{release["concept_doi"]}
Archived release {release["cited_tag"]} version DOI: {release["cited_version_doi"]}
This supplementary archive is a companion subset of that release.
'''
    target = ROOT/'paper/Online_Resource_2.zip'
    with ZipFile(target, 'w', ZIP_DEFLATED) as z:
        contents = {n: (ROOT/n).read_bytes() for n in names}
        contents['MANIFEST.json'] = json.dumps(manifest, indent=2).encode()
        contents['REPRODUCING.txt'] = instructions.encode()
        for name, data in contents.items():
            info = ZipInfo(name, (2026, 11, 16, 0, 0, 0))
            info.compress_type = ZIP_DEFLATED
            z.writestr(info, data)
    with ZipFile(target) as z:
        assert z.testzip() is None
        for n, h in manifest.items():
            assert hashlib.sha256(z.read(n)).hexdigest() == h
        assert not any(n.endswith('.dcm') or '/reviews/' in n or 'credentials' in n
                       for n in z.namelist())
    print({'files': len(manifest)+2, 'bytes': target.stat().st_size,
           'sha256': hashlib.sha256(target.read_bytes()).hexdigest()})

if __name__ == '__main__':
    main()
