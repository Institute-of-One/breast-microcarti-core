"""Resolve manuscript claims from saved outputs; CPU only, no model imports."""
import json,re,sys,collections,hashlib
from supplement_tables import build_supplement_tables
from revision_numbers import revision_values,revision_tables,release_check
from pathlib import Path
# The clinical dataset has no Crossref record, so the template cites it as [0].
# Every other citation [k] is the 1-based position in sources/references.json.
# The rendered list leads with the dataset, then the paper that accompanies it.
PINNED_SECOND='10.1186/s41747-021-00238-w'
P=Path(__file__).resolve().parent; ROOT=P.parent
def read(p): return json.loads(p.read_text(encoding='utf-8'))
def table_md(t):
    return '**'+t['title']+'**\n\n| '+' | '.join(t['headers'])+' |\n| '+' | '.join(['---']*len(t['headers']))+' |\n'+''.join('| '+' | '.join(map(str,r))+' |\n' for r in t['rows'])+'\n'+t['note']+'\n'
def main():
    e=read(ROOT/'results/full-study/evaluation.json'); a=read(ROOT/'results/publication-task-audit/paired-task-audit.json'); pf=read(ROOT/'results/full-study/preflight.json')
    # The accounting below is the ORIGINAL study's compute budget, and the
    # manuscript says so: all reported numerical comparisons for the original
    # endpoints were completed before 18 November 2026. The ledger, however, is
    # still appended to -- build_figures_tables and build_clinical_figure write
    # their own cpu_* phases into it on every run -- and this function reads the
    # whole file. So each rebuild of the manuscript raised the compute the
    # manuscript reports about itself: 17.18 became 17.19 device-hours and the
    # 24-hour ceiling margin fell from 6.82 to 6.81, purely from drawing the
    # figures again. It also meant the manuscript was not reproducible, so no
    # review could ever stay bound to a snapshot of it.
    # Honouring the stated cutoff fixes both: it reproduces the published 17.18
    # exactly, and editorial work done later cannot inflate it.
    ORIGINAL_STUDY_CUTOFF='2026-11-18'
    ledger=[json.loads(s) for s in (ROOT/'results/full-study/resource.jsonl').read_text(encoding='utf-8').splitlines() if s.strip()]
    ledger=[r for r in ledger if r['at_utc']<ORIGINAL_STUDY_CUTOFF]
    phases=collections.defaultdict(float)
    for r in ledger: phases[r['phase']]+=r['device_seconds']
    # A flat allowance for host work that was never ledgered. It is a fixed
    # reserve, not a measurement, and the manuscript now says so and says how
    # big it is: a reader adding up Section 3.3 cannot otherwise reach the
    # total Section 2.8 reports.
    UNLEDGERED_RESERVE_SECONDS=1800
    recorded=sum(phases.values())
    accounted=(UNLEDGERED_RESERVE_SECONDS+recorded)/3600
    t={}; t['preflight_full_error']=f"{pf['full20_vs_prior_relative_l2']:.2g}"; t['preflight_limited_error']=f"{pf['limited20_vs_cpu_relative_l2']:.2g}"
    for m in ('direct','enhanced','xray_sr'):
        tr=read(ROOT/f'results/full-study/{m}-training.json'); name='sr' if m=='xray_sr' else m
        t[f'train_{name}_seconds']=f"{tr['wall_seconds']:.1f}"
        t[f'{name}_parameters']=str(tr['parameters'])
    t.update(ledger_recorded_hours=f'{recorded/3600:.2f}',
             reserve_minutes=f'{UNLEDGERED_RESERVE_SECONDS//60:d}',
             accounted_hours=f'{accounted:.2f}',nominal_remaining=f'{24-accounted:.2f}',gpu_hours=f"{phases['gpu_reconstruction']/3600:.2f}",forward_hours=f"{phases['cpu_forward']/3600:.2f}",inference_seconds=f"{phases['gpu_test_inference_and_localization']:.1f}",statistics_seconds=f"{phases['cpu_statistics']:.1f}")
    for label,i in [('full20',4),('limited20',5),('full40',6),('limited40',7)]:
        c=e['conditions'][i]
        for m in ('direct','enhanced','xray_sr'):
            name='sr' if m=='xray_sr' else m
            t[f'{label}_{name}_auc']=f"{c['models'][m]['metrics'][0]:.3f}"
            t[f'{label}_{name}_ba']=f"{100*c['models'][m]['metrics'][3]:.1f}"
    delta=e['conditions'][6]['paired_differences']['xray_sr-direct']; t['full40_delta_ba']=f"{100*delta['metrics'][3]:.1f}"; t['full40_delta_low']=f"{100*delta['ci95'][3][0]:.1f}"; t['full40_delta_high']=f"{100*delta['ci95'][3][1]:.1f}"
    lo=a['conditions'][2]; hi=a['conditions'][6]['fixed_05']; lim=a['conditions'][7]['fixed_05']
    t.update(low_fp_positive=f"{lo['fixed_05']['fp_per_positive_image']:.3f}",low_fp_ci_lo=f"{lo['ci95_05']['fp_per_positive_image']['ci95'][0]:.3f}",low_fp_ci_hi=f"{lo['ci95_05']['fp_per_positive_image']['ci95'][1]:.3f}",high_matched=str(hi['matched_particles']),high_sensitivity=f"{100*hi['localization_sensitivity']:.1f}",high_allfive=str(round(hi['fraction_detected_positive_with_all_five_matched']*60)),limited_detected=str(lim['detected_positive_cases']),limited_nomatch=str(lim['detected_positive_with_no_matched_particle']),limited_matched=str(lim['matched_particles']))
    t.update(revision_values())
    source=read(P/'sources/references.json')
    refs=[]
    for r in source:
        assert r['status']=='VERIFIED_CROSSREF'
        authors=', '.join(x.get('family','')+' '+''.join(w[0] for w in x.get('given','').replace('-',' ').split()) for x in r.get('author',[])[:6])
        if len(r.get('author',[]))>6: authors+=', et al'
        date=r.get('published-print') or r.get('published') or r.get('issued') or r.get('published-online') or {}
        year=date.get('date-parts',[[None]])[0][0]
        journal='; '.join(r.get('journal',r.get('container-title',[]))); vol=r.get('volume') or ''; issue=r.get('issue') or ''; page=r.get('page') or r.get('article-number') or ''
        refs.append(f"{authors}. {r['title'][0]}. {journal}. {year};{vol}"+(f'({issue})' if issue else '')+(f':{page}' if page else '')+f". https://doi.org/{r['doi']}")
    clinical='Loizidou K, Skouroumouni G, Nikolaou C, Pitris C. Breast Micro-Calcifications Dataset with Precisely Annotated Sequential Mammograms. Version 3. Zenodo. https://doi.org/10.5281/zenodo.14859694'
    second=[r['doi'] for r in source].index(PINNED_SECOND)+1
    # Rendered order: the dataset, the paper that accompanies it, then the rest
    # in file order. The map is derived, so inserting a reference cannot silently
    # renumber a citation.
    final={0:1,second:2}
    rest=[k for k in range(1,len(source)+1) if k!=second]
    for n,k in enumerate(rest): final[k]=n+3
    refs=[clinical,refs[second-1]]+[refs[k-1] for k in rest]
    s=(P/'manuscript.template.md').read_text(encoding='utf-8')
    def renumber(m):
        out=[]
        for v in m.group(1).split(','):
            k=int(v.strip()); assert k in final,'citation [%d] has no reference'%k
            out.append(str(final[k]))
        return '['+', '.join(out)+']'
    s=re.sub(r'\[(\d+(?:,\s*\d+)*)\]',renumber,s)
    cited={int(v) for m in re.finditer(r'\[(\d+(?:,\s*\d+)*)\]',(P/'manuscript.template.md').read_text(encoding='utf-8')) for v in m.group(1).split(',')}
    assert cited=={0}|set(range(1,len(source)+1)),'uncited or missing: %s'%(cited^({0}|set(range(1,len(source)+1))))
    t['references']='\n\n'.join(f'{i+1}. {r}' for i,r in enumerate(refs))
    tables=read(P/'data/tables.json')+revision_tables(); t['tables']='\n\n'.join(table_md(dict(x,title=f'Table {i+1} '+x['title'])) for i,x in enumerate(tables))
    keys=set(re.findall(r'\{\{(.*?)\}\}',s)); assert not keys-set(t),keys-set(t)
    for k in keys: s=s.replace('{{'+k+'}}',t[k])
    s=re.sub(r'(?<![A-Za-z0-9])-(?=\d)','−',s)
    # Crossref stores typographic hyphens (U+2010/U+2011) in some titles; render
    # them as ASCII so the .docx and plain-text outputs carry no exotic dashes.
    s=s.replace('‐','-').replace('‑','-')
    assert '�' not in s,'a replacement character reached the manuscript'
    assert '{{' not in s
    (P/'manuscript.md').write_text(s,encoding='utf-8')
    body=s.split('## 1 Introduction')[1].split('## Supplementary information')[0].split('## Declarations')[0]
    abstract=s.split('## Abstract')[1].split('**Keywords:')[0]
    count=lambda text:len(re.findall(r'\S+',text))
    figures=read(P/'figure_order.json')['order']
    on_disk=sorted(p.stem for p in (P/'figures').glob('*.pdf'))
    keywords=[k.strip() for k in s.split('**Keywords:**')[1].split('\n')[0].split(';') if k.strip()]
    # A real check, not a vacuous one: every caption must have a figure file and
    # a citation in the body, and the numbering must run 1..n with no gap.
    _,missing_from_archive=release_check()
    captions=sorted(int(m) for m in re.findall(r'^Fig\. (\d+) ',s.split('## Figure captions')[1],re.M))
    cited_figs=sorted({int(m) for m in re.findall(r'(?:Fig\.|Figure) (\d+)',body)})
    figure_checks={'captions_numbered_1_to_n':captions==list(range(1,len(captions)+1)),
                   'one_caption_per_ordered_figure':len(figures)==len(captions),
                   'ordered_figures_exist_as_pdf_and_png':all((P/'figures'/(n+e)).exists() for n in figures for e in ('.pdf','.png')),
                   'no_figure_file_left_out_of_the_order':sorted(figures)==on_disk,
                   'every_caption_cited_in_body':cited_figs==captions}
    # Ultrasonics states no length limit on a full-length research paper, so the
    # 4000-word gate the previous venue imposed is gone; the abstract cap is 250.
    qc={'main_body_words':count(body),'abstract_words':count(abstract),'title_words':count(s.splitlines()[0][2:]),'keywords':len(keywords),'figures':len(figures),'figure_names':figures,'tables':len(tables),'references':len(refs),'additional_gpu_seconds':0,'accounted_hours_at_assembly':accounted,'unrecorded_hours':'U, not imputed','journal':'Ultrasonics','checks':{'abstract_max_250':count(abstract)<=250,'keywords_1_to_7':1<=len(keywords)<=7,'no_unresolved_tokens':True,'all_dois_crossref_verified_except_zenodo_dataset':True,'no_replacement_characters':'�' not in s,**figure_checks}}
    # Separate from the build checks on purpose: these do not stop the manuscript
    # being produced, and they do stop it being submitted. Keeping them in the
    # same dictionary would mean either blocking every draft or quietly letting
    # a failing check pass.
    # One blocker per finding. They used to be joined into a sentence that
    # assumed every finding was a filename, so a finding phrased as a sentence
    # read as nonsense exactly when it mattered most.
    qc['submission_blockers']=[
        'the published release, which is both the public repository tree and '
        'the Zenodo archive, is not yet what the data-availability statement '
        'and the cover letter describe: %s'%f for f in missing_from_archive]
    (P/'data/manuscript-checks.json').write_text(json.dumps(qc,indent=2),encoding='utf-8')
    supp=build_supplement_tables(e,a)
    (P/'data/supplement-tables.json').write_text(json.dumps(supp,indent=2),encoding='utf-8',newline='\r\n')
    # Generated, not typed. This header carried the pre-rename title and the
    # name of the journal that rejected the paper for as long as it was a
    # literal, and supplement.docx ships in the submission package, so the
    # rejecting journal's name would have gone to the next one. The title
    # comes from the manuscript and the journal from the same qc entry.
    (P/'supplement.md').write_text('# Supplementary material\n\n'+s.splitlines()[0][2:]+'\n\n'+qc['journal']+' | Shuji Yamamoto\n\nInstitute of One, LISIT Co., Ltd., Tokyo 150-0044, Japan\n\nCorresponding author: yamamoto@lisit.jp\n\nComplete saved-output endpoints for the same 90 held-out phantoms in each acquisition condition. No additional model inference or training was performed for these tables.\n\n'+ '\n\n'.join(table_md(dict(v,title=f'Table S{i+1} '+v['title'])) for i,v in enumerate(supp)),encoding='utf-8')
    print(json.dumps(qc,indent=2))
    assert all(qc['checks'].values())
if __name__=='__main__':main()
