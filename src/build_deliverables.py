"""Render measured audit tables and create the experiment ledger/notebook.
Run after audit.py and diagnostics.py. Does not train models or submit files.
"""
import csv,hashlib,json,sys
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
D=ROOT/'artifacts/audit'
def pct(x,n=1): return f'{100*x/n:.3f}%'
def main():
    a=json.loads((D/'audit.json').read_text()); d=json.loads((D/'diagnostics.json').read_text()); t=a['truth']
    lines=['# Dataset findings — full supplied data audit','',
        'Measured from the supplied local TSVs. No business identity was looked up externally. All six source files and all training truth rows were processed; no test labels exist. Counts and SHA256 are in `artifacts/audit/audit.json`; runnable code is `src/audit.py` and `src/diagnostics.py`.','',
        '## Counts and field quality','',
        '| Split/source | Country | Rows | Blank name/address | Non-ASCII name/address | Digit-bearing address | Duplicate full signatures, raw / normalized | Repeated-name affected rows |',
        '|---|---|---:|---:|---:|---:|---:|---:|']
    for fn,f in a['files'].items():
        for country,v in f['countries'].items():
            c=v['counts']; n=c['rows']
            lines.append(f"| {fn} | {country} | {n:,} | {pct(c['name_blank'],n)} / {pct(c['address_blank'],n)} | {pct(c['name_non_ascii'],n)} / {pct(c['address_non_ascii'],n)} | {pct(c['address_digits'],n)} | {pct(v['raw_duplicates']['excess_rows'],n)} / {pct(v['normalized_duplicates']['excess_rows'],n)} | {pct(v['normalized_name_duplicates']['affected_rows'],n)} |")
    lines+=['','Blank = whitespace-only; sentinel checks also cover null/none/n/a/nan/unknown. Exact duplicates exclude entity_id and compare name+address+country; normalized signatures use NFKC, casefold, punctuation→spaces and collapsed whitespace, retaining accents. Duplicate rates above count excess rows beyond one/group; repeated-name rates count all rows belonging to a repeated-name group. Country blank values appear as their own group if present. Primary ID uniqueness is checked independently. Hash-based signature comparisons use 64-bit BLAKE2; collisions are extremely unlikely but raw-string confirmation is needed before manually declaring label errors.','',
        '## Match graph and labels','',
        f"- Training reference/truth rows: **{t['entities']:,}**; labeled positive edges: **{t['edges']:,}**.",
        f"- Singleton rate: **{pct(t['singleton_rate'])}**. The all-empty baseline macro F0.5 is **{d['empty_only_macro_f05']:.6f}**.",
        f"- Matches in both secondary sources: **{pct(t['both_source_rate'])}** of all references (not only nonsingletons).",
        f"- Secondary IDs with more than one labeled owner: **{t['secondary_multiple_owners']:,}**. Country disagreements on true edges: **{t['country_disagreements']:,}**.",
        f"- Unknown truth targets: {t['unknown_truth_targets']:,}; truth queries missing from S1: {t['truth_queries_missing_source']:,}; S1 without truth: {t['source1_without_truth']:,}; duplicate IDs inside truth lists: {t['duplicate_ids_within_truth_lists']:,}.",
        f"- On true links, normalized name equality={pct(t['normalized_name_equal_rate'])}, address equality={pct(t['normalized_address_equal_rate'])}, complete numeric-token-set equality={pct(t['numeric_signature_equal_rate'])}. Numeric disagreement is therefore not automatically a semantic contradiction.",
        '', '| True matches | Reference entities | Share |','|---:|---:|---:|']
    for k,n in sorted(t['cardinality'].items(),key=lambda x:int(x[0])): lines.append(f'| {k} | {n:,} | {pct(n,t["entities"])} |')
    lines+=['','| Country | References | Singletons | Both secondary sources |','|---|---:|---:|---:|']
    for country,c in t['by_country'].items():
        if c['entities']: lines.append(f"| {country} | {c['entities']:,} | {pct(c['singletons'],c['entities'])} | {pct(c['both_sources'],c['entities'])} |")
    lines+=['','Ownership interpretation: absence of multiple labeled owners supports testing exclusivity, but does not prove it on test. Use the global-policy ablation. A nonzero count forbids a universal exclusivity constraint without explicitly modeling exceptions. Cardinality limits must cover the observed tail; do not hardcode one match/source.','',
        '## Text length, Unicode, suffixes and numeric evidence','',
        '| Split/source | Country | Name chars p50 / p95 / max | Address chars p50 / p95 / max | Accent-bearing name/address | Devanagari name/address |','|---|---|---:|---:|---:|---:|']
    for fn,f in a['files'].items():
        for country,v in f['countries'].items():
            c=v['counts']; n=c['rows']; nl=v['length_quantiles']['name']; al=v['length_quantiles']['address']
            lines.append(f"| {fn} | {country} | {nl['0.5']} / {nl['0.95']} / {nl['1']} | {al['0.5']} / {al['0.95']} / {al['1']} | {pct(c['name_accent'],n)} / {pct(c['address_accent'],n)} | {pct(c['name_devanagari'],n)} / {pct(c['address_devanagari'],n)} |")
    lines+=['','The column labeled accent-bearing is operationally NFD decomposition containing a combining mark: it includes Indic marks and must not be interpreted as a Latin-accent rate. Script probes cover Devanagari and Cyrillic, not a complete Unicode script taxonomy; non-ASCII counts capture the remaining non-ASCII population. Transliteration equivalence cannot be inferred from script alone. However, the substantial Devanagari secondary-name population against entirely ASCII Indian reference names is direct evidence for testing a script-transliteration retrieval view immediately.','',
        'Terminal token frequencies are empirical, not proof that a token is a legal suffix. The suffix probe counts selected tokens anywhere in the name; production suffix removal must be terminal-only.','',
        '| Reference split/country | Top probed suffix tokens, count (% of rows) | Most frequent terminal tokens |','|---|---|---|']
    for fn in ['train_source1','test_source1']:
        for country,v in a['files'][fn]['countries'].items():
            n=v['counts']['rows']; suf=sorted(v['suffix_record_counts'].items(),key=lambda x:-x[1])[:5]
            lines.append(f"| {fn}/{country} | "+'; '.join(f'{x}: {c:,} ({pct(c,n)})' for x,c in suf)+' | '+', '.join(f'{x} ({c:,})' for x,c in v['top_name_final_tokens'][:7])+' |')
    lines+=['','## Drift and construction/leakage checks','',
        '| Source | Shared train/test IDs | Shared normalized full signatures |','|---|---:|---:|']
    for src,x in a['cross_split'].items(): lines.append(f"| {src} | {x['shared_ids']:,} | {x['shared_normalized_signatures']:,} |")
    train=a['files']['train_source1']; test=a['files']['test_source1']
    lines+=['','| Reference country | Train share | Test share |','|---|---:|---:|']
    for country in a['countries']:
        ntr=train['countries'].get(country,{}).get('counts',{}).get('rows',0); nte=test['countries'].get(country,{}).get('counts',{}).get('rows',0)
        lines.append(f"| {country} | {pct(ntr,train['rows'])} | {pct(nte,test['rows'])} |")
    lines+=['',f"France contributes {test['countries'].get('France',{}).get('counts',{}).get('rows',0):,} reference records with no labeled training-country counterpart. Its observed text length/suffix/Unicode distribution is above. These are unsupervised facts; no French accuracy, singleton rate or threshold is inferable from them.",
        '',f"ID-to-cardinality Pearson correlation: {d['id_cardinality_pearson']:.6f}. True-pair numeric-ID correlation: {d['pair_numeric_id_correlation']:.6f}. Mean true cardinalities by ascending reference-ID decile: {', '.join(f'{v:.4f}' for v in d['id_decile_cardinality'])}.",
        '', 'File-order versus numeric-ID correlations: '+', '.join(f"{fn}={v['id_order_correlation']:.6f}" for fn,v in a['files'].items())+'.',
        '', 'These simple diagnostics do not establish absence of every leakage mechanism. IDs and row order are excluded from production features. Any future construction hypothesis needs complete-component folds, a name/address signature stress split and ID permutation/renumbering tests before consideration. No suspected ID leak is used here.',
        '', '## Exact-key candidate ceilings and baseline','',
        '| Diagnostic candidate rule | True-edge recall | Perfect scorer macro F0.5 | All links recovered among nonsingletons |','|---|---:|---:|---:|']
    for label in ['exact_name','exact_address','exact_name_or_address','exact_full']:
        v=d[label]; lines.append(f"| {label} | {pct(v['candidate_edge_recall'])} | {v['candidate_oracle_f05']:.6f} | {pct(v['all_links_recovered_nonsingleton'])} |")
    x=d['exact_full']; lines+=['',f"Predicting every exact normalized full-signature candidate gives **{x['predict_all_exact_macro_f05']:.6f} macro F0.5**, precision **{x['pair_precision']:.6f}**, singleton accuracy **{x['singleton_accuracy']:.6f}**, across **{x['candidate_pairs']:,} pairs**; reduction ratio **{x['reduction_ratio']:.10f}** against all S1×(S2+S3) pairs. False-positive exact-signature edges: **{x['false_positive_edges']:,}**.",
        '', 'Empirical fixed-rule bootstrap 95% interval: '+str(x.get('iid_query_bootstrap_95ci','not computed: component grouping required'))+'. Paired delta versus empty-only 95% interval: '+str(x.get('paired_delta_vs_empty_95ci','not computed'))+'. These condition on observed queries and the fixed rule, and do not quantify France or learned-model uncertainty.',
        '', 'This is a fixed-rule full-training diagnostic, not a learned classifier or an independently tuned OOF score. It can expose text-indistinguishable negative pairs but does not prove labels are wrong. Exact-name/address-union recall shows what equality channels miss; fuzzy/dense retrieval remains an unrun experiment. Calibration, learned ranking, threshold/source-threshold oracles and learned-decoder performance remain unmeasured.',
        '', '## Findings, severity and next checks','',
        '- **High, observed:** repeated names make name-only acceptance unsafe; require rare/address evidence and realistic same-name hard negatives.',
        '- **High, observed:** France is absent from training and changes the country mixture; use held-out-country stress tests and pooled fallback rather than a guessed French threshold.',
        '- **High, observed:** Devanagari secondary records versus ASCII Indian reference names require cross-script retrieval tests; accent removal is insufficient.',
        '- **Medium, observed:** secondary train/test full-signature overlap exists despite disjoint IDs. Do not use it as presumed labels; use signature-grouped sensitivity splits and keep test analysis unsupervised.',
        '- **High, engineering:** millions of references and secondary rows require indexed retrieval, candidate quotas, streamed features and exact candidate provenance.',
        '- **Medium, interpretation:** differences in numeric signatures among true links mean digit-disagreement vetoes need role-confidence and ablations.',
        '- **Potential label ambiguity:** exact-text false positives and duplicate signatures are investigation queues, not permission to correct supplied labels. Inspect only supplied records, preserve labels in official evaluation and report ambiguity separately.',
        '- **Unresolved:** true transliteration prevalence, semantic label correctness, French match prevalence, full fuzzy-blocking ceiling and trained-model uncertainty require further model/error experiments; they cannot be manufactured from this audit.',
        '', 'Source provenance: the profile SHA256 fields bind results to each supplied TSV. The archive was extracted locally; research corpus files were never joined to these records. A memory failure during the first pass was corrected by disk-backed arrays; resumed elapsed time is not a valid end-to-end hardware benchmark.']
    (ROOT/'reports/DATASET_FINDINGS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    # A compact inspectable notebook displays results and invokes exact same audit source.
    cells=[{'cell_type':'markdown','metadata':{},'source':['# Supplied-data audit\n','All data local; no external identity lookup. Run the scripts below to reproduce. Full scan can take substantial time.']},
        {'cell_type':'code','metadata':{},'execution_count':None,'outputs':[],'source':['from pathlib import Path\n','import json, subprocess, sys\n',f'root = Path({str(ROOT)!r})\n',"audit = json.loads((root / 'artifacts/audit/audit.json').read_text())\n","diagnostics = json.loads((root / 'artifacts/audit/diagnostics.json').read_text())\n","audit['truth'], diagnostics\n"]},
        {'cell_type':'code','metadata':{},'execution_count':None,'outputs':[],'source':['# Explicitly enable to rerun the full audit into a new immutable output directory.\n','RERUN = False\n','if RERUN:\n',"    subprocess.run([sys.executable, 'src/audit.py', '--data', 'student_resource/dataset', '--out', 'artifacts/audit_reproduced'], cwd=root, check=True)\n"]}]
    nb={'cells':cells,'metadata':{'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'}},'nbformat':4,'nbformat_minor':5}
    (ROOT/'reports/AUDIT_NOTEBOOK.ipynb').write_text(json.dumps(nb,indent=2),encoding='utf-8')
    # Ledger contains no invented trained-model measurements.
    hypotheses=['Integrity/metric/folds','Sparse candidate union','Boosted baseline','Numeric contradictions','Hard negatives','Calibration comparison','Cardinality utility','Ownership conflicts','Dense residual retrieval','Learned blocking','Compact reranker','Complementary booster ensemble','Two-branch evidence','Set model','Country robustness']
    fields=['experiment_id','hypothesis','single_controlled_change','compute_required','cv_mean','cv_std','worst_fold','segment_metrics','expected_opportunity','actual_delta','ci_low','ci_high','public_score','decision','code_version','artifact_version','matching_sha256','candidate_sha256']
    with (ROOT/'experiments.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader()
        for i,title in enumerate(hypotheses): w.writerow({'experiment_id':f'E{i:02}','hypothesis':title,'single_controlled_change':'See corresponding experiment in reports/VALIDATION_AND_EXPERIMENTS.md','compute_required':'See roadmap','expected_opportunity':'Measure corresponding oracle gap first','decision':'audit/reference checks complete; learned experiments pending' if i==0 else 'planned'})
    # Code/document checksums bind this design package, not a competition submission.
    files=list((ROOT/'src').glob('*.py'))+list((ROOT/'reports').glob('*.md'))+list((ROOT/'configs').glob('*.json'))+list((ROOT/'tests').glob('*.py'))
    manifest={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    (ROOT/'deliverable_sha256.json').write_text(json.dumps(manifest,indent=2))
    print('Wrote dataset findings, notebook, ledger and design-package checksums')
if __name__=='__main__': main()
