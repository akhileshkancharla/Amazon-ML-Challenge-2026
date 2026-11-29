"""Stream label-free confidence/numeric routing counts and persist query shards."""
from __future__ import annotations
import argparse
import csv
import json
import time
import unicodedata as ud
from collections import Counter
from pathlib import Path
from .core import SOURCE_HEADER, read_tsv, views, sha256
from .fast_residual import connect
from .pair_features import features

def run(a):
    a.out.mkdir(parents=True,exist_ok=True)
    handles=[(a.out/f"queries_{i}.tsv").open("w",encoding="utf-8",newline="") for i in range(a.shards)]
    writers=[csv.writer(f,delimiter="\t",lineterminator="\n") for f in handles]
    for w in writers:w.writerow(("query_id","name","address","country","tier","base_candidate_ids","best_score"))
    counts=Counter();country=Counter();n=selected=0;start=time.perf_counter()
    blocks=connect(a.blocks/"blocks.sqlite") if a.all_weak else None
    with a.candidates.open(encoding="utf-8",newline="") as cf,a.scores.open(encoding="utf-8",newline="") as sf:
        cr,sr=csv.reader(cf,delimiter="\t"),csv.reader(sf,delimiter="\t")
        next(cr);next(sr)
        for qid,name,address,ctry in read_tsv(a.test_dir/"test_source1.tsv",SOURCE_HEADER):
            row=next(cr);ids=row[1].split(",") if row[1] else []
            if row[0]!=qid:raise ValueError("candidate query mismatch")
            values=[]
            for eid in ids:
                score=next(sr)
                if score[:2]!=[qid,eid]:raise ValueError("scored candidate mismatch")
                values.append((float(score[2]),eid))
            values.sort(key=lambda pair:-pair[0]);best=values[0][0] if values else 0.0
            routed=False
            if a.all_weak:
                routed=best<.85 or len(ids)<12 or not name.strip() or not address.strip() or (len(values)>1 and best<.95 and best-values[1][0]<.15)
                if not routed:routed=any(c.isalpha() and "LATIN" not in ud.name(c,"") for c in name+address)
                if not routed and best<.98:
                    eid=values[0][1];target=blocks.execute("SELECT name,address,country FROM records WHERE entity_id=?",(eid,)).fetchone()
                    if target is None:raise ValueError("best target missing")
                    item={"entity_id":eid,"name":target[0],"address":target[1],"country":target[2],"source":int(eid[1]),"channels":{}}
                    evidence=features((name,address,ctry),item)
                    routed=abs(evidence[0]-evidence[1])>.35
            elif best<.85:routed=any(len(x)>=2 for x in views("",address)["numbers"])
            if routed:
                tier=0 if ctry=="India" else (1 if ctry=="US" else 2)
                counts[str(tier)]+=1;country[ctry]+=1
                writers[selected%a.shards].writerow((qid,name,address,ctry,tier,row[1],repr(best)))
                selected+=1
            n+=1
            if n%200000==0:print(f"routed {n:,} queries; selected {selected:,}",flush=True)
        if next(cr,None) is not None or next(sr,None) is not None:raise ValueError("trailing manifest")
    for f in handles:f.close()
    if blocks is not None:blocks.close()
    result={"queries":n,"selected":selected,"tiers":dict(counts),"countries":dict(country),"seconds":time.perf_counter()-start,
            "rule":"existing complete label-free E02 weak gate" if a.all_weak else "best preserved E02 probability <0.85 and address contains a numeric span of at least two digits; priority India, then US, then unseen countries",
            "shards":{f"queries_{i}.tsv":sha256(a.out/f"queries_{i}.tsv") for i in range(a.shards)}}
    (a.out/"scan.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps(result,indent=2))

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--test-dir",type=Path,default=Path("../student_resource/dataset/test"))
    p.add_argument("--candidates",type=Path,default=Path("output/candidate_pairs.tsv"))
    p.add_argument("--scores",type=Path,default=Path("artifacts/e02_inference/scored_pairs.tsv"))
    p.add_argument("--out",type=Path,default=Path("artifacts/e03_routed_test"))
    p.add_argument("--shards",type=int,default=2)
    p.add_argument("--all-weak",action="store_true")
    p.add_argument("--blocks",type=Path,default=Path("artifacts/e02_test_blocks"))
    run(p.parse_args())
if __name__=="__main__":main()
