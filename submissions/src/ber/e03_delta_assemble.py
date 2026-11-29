"""Stream a validated hybrid overlay into complete output_v3 files."""
from __future__ import annotations
import argparse
import csv
import json
import time
from pathlib import Path
from .core import SOURCE_HEADER,read_tsv,sha256

def run(a):
    a.out.mkdir(parents=True,exist_ok=True);a.scores.parent.mkdir(parents=True,exist_ok=True)
    if any((a.out/name).exists() for name in ("matching_results.tsv","candidate_pairs.tsv")):
        raise ValueError("final output exists; refuse overwrite")
    delta_handles=[p.open(encoding="utf-8",newline="") for p in a.delta]
    delta_readers=[csv.DictReader(f,delimiter="\t") for f in delta_handles]
    heads=[next(r,None) for r in delta_readers]
    count=routed=pairs=matches=0;start=time.perf_counter()
    matching_tmp=a.out/"matching_results.tsv.tmp";candidate_tmp=a.out/"candidate_pairs.tsv.tmp";score_tmp=a.scores.with_suffix(".tsv.tmp")
    with (a.base/"matching_results.tsv").open(encoding="utf-8",newline="") as mf,(a.base/"candidate_pairs.tsv").open(encoding="utf-8",newline="") as cf,a.base_scores.open(encoding="utf-8",newline="") as sf,matching_tmp.open("w",encoding="utf-8",newline="") as mo,candidate_tmp.open("w",encoding="utf-8",newline="") as co,score_tmp.open("w",encoding="utf-8",newline="") as so:
        matching=csv.reader(mf,delimiter="\t");candidates=csv.reader(cf,delimiter="\t");scored=csv.reader(sf,delimiter="\t")
        mw,cw,sw=(csv.writer(f,delimiter="\t",lineterminator="\n") for f in (mo,co,so))
        mh,ch,sh=next(matching),next(candidates),next(scored)
        mw.writerow(mh);cw.writerow(ch);sw.writerow(sh)
        for qid,name,address,country in read_tsv(a.test_dir/"test_source1.tsv",SOURCE_HEADER):
            m,c=next(matching),next(candidates)
            if m[0]!=qid or c[0]!=qid:raise ValueError("baseline query coverage differs")
            old_ids=c[1].split(",") if c[1] else []
            old_scores=[]
            for eid in old_ids:
                s=next(scored)
                if s[:2]!=[qid,eid]:raise ValueError("baseline scored pairs differ from candidate manifest")
                old_scores.append(s)
            positions=[i for i,h in enumerate(heads) if h is not None and h["query_id"]==qid]
            if len(positions)>1:raise ValueError("duplicate delta query")
            if positions:
                i=positions[0];d=heads[i]
                ids=d["candidate_ids"].split(",") if d["candidate_ids"] else []
                ps=json.loads(d["scores"]);selected=d["matched_ids"].split(",") if d["matched_ids"] else []
                threshold=.96 if country in {"US","India"} else .97
                if d["country"]!=country or float(d["threshold"])!=threshold or len(ids)!=len(ps):raise ValueError("delta metadata mismatch")
                if ids!=sorted(set(ids)) or not set(old_ids)<=set(ids):raise ValueError("delta discarded baseline candidates or has duplicates")
                if any(not 0<=p<=1 for p in ps) or selected!=[eid for eid,p in zip(ids,ps) if p>=threshold]:raise ValueError("delta scores or decisions invalid")
                mw.writerow((qid,",".join(selected)));cw.writerow((qid,",".join(ids)))
                sw.writerows((qid,eid,repr(p)) for eid,p in zip(ids,ps))
                heads[i]=next(delta_readers[i],None);routed+=1
            else:
                ids=old_ids;selected=m[1].split(",") if m[1] else []
                mw.writerow(m);cw.writerow(c);sw.writerows(old_scores)
            count+=1;pairs+=len(ids);matches+=len(selected)
            if count%200000==0:print(f"assembled {count:,} queries; {routed:,} routed",flush=True)
        if next(matching,None) is not None or next(candidates,None) is not None or next(scored,None) is not None or any(h is not None for h in heads):raise ValueError("trailing or unmerged rows")
    for f in delta_handles:f.close()
    if count!=a.expected_queries:raise ValueError("incomplete test rows")
    matching_tmp.replace(a.out/"matching_results.tsv");candidate_tmp.replace(a.out/"candidate_pairs.tsv");score_tmp.replace(a.scores)
    result={"queries":count,"routed_queries":routed,"candidate_pairs":pairs,"matches":matches,"seconds":time.perf_counter()-start,
            "matching_sha256":sha256(a.out/"matching_results.tsv"),"candidate_sha256":sha256(a.out/"candidate_pairs.tsv"),"scored_sha256":sha256(a.scores),
            "base_matching_sha256":sha256(a.base/"matching_results.tsv"),"base_candidate_sha256":sha256(a.base/"candidate_pairs.tsv"),
            "delta_sha256":{str(p):sha256(p) for p in a.delta}}
    (a.out/"assembly.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps(result,indent=2))

def main():
    p=argparse.ArgumentParser();p.add_argument("--base",type=Path,default=Path("output_v2"));p.add_argument("--base-scores",type=Path,default=Path("artifacts/e02_inference/scored_pairs.tsv"));p.add_argument("--test-dir",type=Path,default=Path("../student_resource/dataset/test"));p.add_argument("--delta",type=Path,nargs="+",required=True);p.add_argument("--out",type=Path,default=Path("output_v3"));p.add_argument("--scores",type=Path,default=Path("artifacts/e03_delta_output/scored_pairs.tsv"));p.add_argument("--expected-queries",type=int,default=1732544);run(p.parse_args())
if __name__=="__main__":main()
