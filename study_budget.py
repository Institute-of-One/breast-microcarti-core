"""Append-only compute allocation ledger; no external calls."""
from datetime import datetime,timezone
import json
from pathlib import Path
import time

ROOT=Path(__file__).resolve().parent
FOLDER=ROOT/'results/full-study'
# Drawing the figures and assembling the document are not study compute, and
# they must not be written into the study's ledger. They were: every build
# appended a cpu_* phase to results/full-study/resource.jsonl, which
# assemble_manuscript.py reads to report the study's own compute budget, so
# each rebuild raised the number the manuscript reports about itself and made
# the manuscript irreproducible. The study ledger is evidence and is closed;
# editorial work goes here instead.
EDITORIAL=ROOT/'results/editorial'


def entries():
    p=FOLDER/'resource.jsonl'
    return [json.loads(x) for x in p.read_text(encoding='utf-8').splitlines() if x.strip()] if p.exists() else []


def consumed(): return 1800+sum(r['device_seconds'] for r in entries())


def check(reserve=0,ongoing=0):
    if datetime.now(timezone.utc)>=datetime.fromisoformat('2026-11-18T18:00:00+09:00'):
        raise TimeoutError('Calendar deadline reached')
    if consumed()+ongoing+reserve>=86400:
        raise TimeoutError('24 device-hour total cap/reserved completion budget reached')


def _append(folder,phase,seconds,**metadata):
    folder.mkdir(parents=True,exist_ok=True)
    row={'at_utc':datetime.now(timezone.utc).isoformat(),'phase':phase,'device_seconds':seconds,**metadata}
    with (folder/'resource.jsonl').open('a',encoding='utf-8') as f:
        f.write(json.dumps(row,ensure_ascii=False)+'\n'); f.flush()
    return row


def record(phase,seconds,**metadata):
    """Study compute. Goes into the evidence ledger the manuscript reports."""
    return _append(FOLDER,phase,seconds,**metadata)


def record_editorial(phase,seconds,**metadata):
    """Document and figure building. Kept out of the study's ledger."""
    return _append(EDITORIAL,phase,seconds,**metadata)
