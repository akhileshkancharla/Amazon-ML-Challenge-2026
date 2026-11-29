"""Independent complete hybrid stream and routing consistency validation."""
from __future__ import annotations
import argparse
import csv
import json
from contextlib import ExitStack
from pathlib import Path
from .core import SOURCE_HEADER,read_tsv,sha256,views
import unicodedata as ud
from .fast_residual import connect
from .pair_features import features

def run(a):
    counts={"queries":0,"routed_queries":0,"candidate_pairs":0,"matches":0}
    with ExitStack() as stack:
        blocks=connect(a.blocks/"blocks.sqlite") if a.weak_gate else None
        if blocks is not None:stack.callback(blocks.close)
        def reader(path):return csv.reader(stack.enter_context(path.open(encoding="utf-8",newline="")),delimiter="\t",strict=True)
        bm=reader(a.base/"matching_results.tsv");bc=reader(a.base/"candidate_pairs.tsv");bs=reader(a.base_scores)
        fm=reader(a.out/"matching_results.tsv");fc=reader(a.out/"candidate_pairs.tsv");fs=reader(a.scores)
        for left,right in ((bm,fm),(bc,fc),(bs,fs)):
            if next(left)!=next(right):raise ValueError("output headers differ")
        dr=[csv.DictReader(stack.enter_context(p.open(encoding="utf-8",newline="")),delimiter="\t") for p in a.delta]
        heads=[next(r,None) for r in dr]
        for qid,name,address,country in read_tsv(a.test_dir/"test_source1.tsv",SOURCE_HEADER):
            bmr,bcr,fmr,fcr=next(bm),next(bc),next(fm),next(fc)
            if any(len(r)!=2 or r[0]!=qid for r in (bmr,bcr,fmr,fcr)):raise ValueError("query coverage/order invalid")
            old_ids=bcr[1].split(",") if bcr[1] else [];ids=fcr[1].split(",") if fcr[1] else [];matches=fmr[1].split(",") if fmr[1] else []
            old_ps=[]
            for eid in old_ids:
                r=next(bs)
                if r[:2]!=[qid,eid]:raise ValueError("baseline score manifest mismatch")
                old_ps.append(float(r[2]))
            ps=[]
            for eid in ids:
                r=next(fs)
                if len(r)!=3 or r[:2]!=[qid,eid]:raise ValueError("final score manifest mismatch")
                p=float(r[2])
                if not 0<=p<=1:raise ValueError("invalid final probability")
                ps.append(p)
            if a.weak_gate:
                best=max(old_ps,default=0.0);ordered=sorted(old_ps,reverse=True)
                routed=best<.85 or len(old_ids)<12 or not name.strip() or not address.strip() or (len(ordered)>1 and best<.95 and best-ordered[1]<.15)
                if not routed:routed=any(c.isalpha() and "LATIN" not in ud.name(c,"") for c in name+address)
                if not routed and best<.98:
                    eid=old_ids[old_ps.index(best)];row=blocks.execute("SELECT name,address,country FROM records WHERE entity_id=?",(eid,)).fetchone()
                    if row is None:raise ValueError("best E02 target missing")
                    item={"entity_id":eid,"name":row[0],"address":row[1],"country":row[2],"source":int(eid[1]),"channels":{}}
                    evidence=features((name,address,country),item);routed=abs(evidence[0]-evidence[1])>.35
            else:routed=(a.route_country=="all" or country==a.route_country) and max(old_ps,default=0.0)<a.best_max and any(len(n)>=2 for n in views("",address)["numbers"])
            positions=[i for i,h in enumerate(heads) if h is not None and h["query_id"]==qid]
            if routed:
                if len(positions)!=1:raise ValueError("required routed query has no unique delta")
                i=positions[0];d=heads[i]
                if d["candidate_ids"]!=fcr[1] or json.loads(d["scores"])!=ps or d["matched_ids"]!=fmr[1]:raise ValueError("final differs from delta provenance")
                if not set(old_ids)<=set(ids):raise ValueError("baseline candidates discarded")
                threshold=.96 if country in {"India","US"} else .97
                heads[i]=next(dr[i],None)
            else:
                if positions or fmr!=bmr or fcr!=bcr or old_ps!=ps:raise ValueError("ordinary query changed")
                threshold=.93
            if ids!=sorted(set(ids)) or matches!=sorted(set(matches)) or not set(matches)<=set(ids) or any(not eid.startswith(("S2-","S3-")) for eid in ids):raise ValueError("invalid IDs/subset/duplicates")
            if matches!=[eid for eid,p in zip(ids,ps) if p>=threshold]:raise ValueError("threshold decoding inconsistent")
            counts["queries"]+=1;counts["routed_queries"]+=routed;counts["candidate_pairs"]+=len(ids);counts["matches"]+=len(matches)
            if counts["queries"]%200000==0:print(f"checked {counts['queries']:,} hybrid rows",flush=True)
        if any(next(r,None) is not None for r in (bm,bc,bs,fm,fc,fs)) or any(h is not None for h in heads):raise ValueError("trailing rows")
    if counts["queries"]!=a.expected_queries or counts["routed_queries"]!=a.expected_routed:raise ValueError("expected query counts differ")
    result={"passed":True,**counts,"matching_sha256":sha256(a.out/"matching_results.tsv"),"candidate_sha256":sha256(a.out/"candidate_pairs.tsv"),"scored_sha256":sha256(a.scores)}
    (a.out/"stream_validation.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps(result,indent=2))
def main():
    p=argparse.ArgumentParser();p.add_argument("--base",type=Path,default=Path("output_v2"));p.add_argument("--base-scores",type=Path,default=Path("artifacts/e02_inference/scored_pairs.tsv"));p.add_argument("--test-dir",type=Path,default=Path("../student_resource/dataset/test"));p.add_argument("--delta",type=Path,nargs="+",required=True);p.add_argument("--out",type=Path,default=Path("output_v3"));p.add_argument("--scores",type=Path,default=Path("artifacts/e03_delta_output/scored_pairs.tsv"));p.add_argument("--best-max",type=float,default=.70);p.add_argument("--expected-routed",type=int,default=90995);p.add_argument("--route-country",default="India");p.add_argument("--weak-gate",action="store_true");p.add_argument("--blocks",type=Path,default=Path("artifacts/e02_test_blocks"));p.add_argument("--expected-queries",type=int,default=1732544);run(p.parse_args())
if __name__=="__main__":main()
