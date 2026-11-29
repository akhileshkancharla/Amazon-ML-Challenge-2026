"""Build a conservative E02-derived output from the persisted scored-pair manifest."""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import time
from collections import Counter
from functools import lru_cache
from pathlib import Path

from .core import SOURCE_HEADER, read_tsv, sha256, views
from .fast_blocks import open_index
from .policy_diagnose import choose


def run(args: argparse.Namespace)->dict:
    start=time.perf_counter()
    prior=json.loads(args.e02_identity.read_text(encoding="utf-8"))["files"]
    for key,path in (("matching",args.e02_matching),("candidate",args.e02_candidates),("scored",args.e02_scores)):
        if sha256(path)!=prior[key]["sha256"]:
            raise ValueError(f"E02 {key} hash mismatch")
    args.out.mkdir(parents=True,exist_ok=True)
    matching=args.out/"matching_results.tsv"
    candidates=args.out/"candidate_pairs.tsv"
    if matching.exists() or candidates.exists():
        raise ValueError("output directory already has submission files")
    con=open_index(args.test_index) if args.reject_numeric else None
    @lru_cache(maxsize=20000)
    def numbers(eid:str)->set[str]:
        row=con.execute("SELECT name,address FROM records WHERE entity_id=?",(eid,)).fetchone()
        if row is None:
            raise ValueError(f"candidate missing from complete test index: {eid}")
        return set(views(row[0],row[1])["numbers"])
    cutoff=min(args.threshold,args.source2_threshold or args.threshold,args.source3_threshold or args.threshold)
    by_country=Counter()
    queries_by_country=Counter()
    selected=queries=score_pairs=0
    temp=Path(str(matching)+".tmp")
    with args.e02_scores.open(encoding="utf-8",newline="") as sf, temp.open("w",encoding="utf-8",newline="") as mf:
        reader=csv.reader(sf,delimiter="\t")
        if next(reader)!=["source1_entity_id","candidate_entity_id","score"]:
            raise ValueError("invalid E02 scored-pair header")
        next_pair=next(reader,None)
        writer=csv.writer(mf,delimiter="\t",lineterminator="\n")
        writer.writerow(("source1_entity_id","matched_entity_ids"))
        for qid,name,address,country in read_tsv(args.test_dir/"test_source1.tsv",SOURCE_HEADER):
            query_numbers=set(views(name,address)["numbers"]) if args.reject_numeric else set()
            pairs=[]
            while next_pair is not None and next_pair[0]==qid:
                _,eid,value=next_pair
                p=float(value)
                target_numbers=numbers(eid) if args.reject_numeric and query_numbers and p>=cutoff else set()
                conflict=bool(query_numbers and target_numbers and not query_numbers&target_numbers)
                pairs.append((eid,p,int(eid[1]),conflict))
                score_pairs+=1
                next_pair=next(reader,None)
            unseen=args.unseen_threshold is not None and country not in args.known_countries
            threshold=max(args.threshold,args.unseen_threshold) if unseen else args.threshold
            thresholds=(args.source2_threshold,args.source3_threshold) if args.source2_threshold is not None else None
            if unseen and thresholds is not None:
                thresholds=(max(thresholds[0],args.unseen_threshold),max(thresholds[1],args.unseen_threshold))
            picked=sorted(choose(pairs,threshold,thresholds,args.reject_numeric,args.cap,
                                 args.margin_requirement,args.ambiguous_extra))
            writer.writerow((qid,",".join(picked)))
            queries+=1; selected+=len(picked); by_country[country]+=len(picked); queries_by_country[country]+=1
            if queries%100000==0:
                print(f"re-decoded {queries:,} queries",flush=True)
        if next_pair is not None:
            raise ValueError("scored-pair manifest has queries beyond Source-1 input")
    if con is not None:
        con.close()
    temp.replace(matching)
    candidate_temp=Path(str(candidates)+".tmp")
    shutil.copyfile(args.e02_candidates,candidate_temp)
    candidate_temp.replace(candidates)
    result={"queries":queries,"scored_pairs":score_pairs,"selected_matches":selected,
            "selected_per_query":selected/queries,"selected_by_country":dict(by_country),
            "queries_by_country":dict(queries_by_country),
            "selected_per_query_by_country":{k:by_country[k]/n for k,n in sorted(queries_by_country.items())},
            "seconds":time.perf_counter()-start,
            "policy":{"threshold":args.threshold,"source2_threshold":args.source2_threshold,
                      "source3_threshold":args.source3_threshold,"reject_numeric":args.reject_numeric,
                      "cap":args.cap,"margin_requirement":args.margin_requirement,
                      "ambiguous_extra":args.ambiguous_extra,"unseen_threshold":args.unseen_threshold,
                      "known_countries":sorted(args.known_countries)},
            "inputs":{"e02_matching_sha256":prior["matching"]["sha256"],
                      "e02_scored_sha256":prior["scored"]["sha256"],
                      "e02_candidate_sha256":prior["candidate"]["sha256"]},
            "outputs":{"matching":{"sha256":sha256(matching),"bytes":matching.stat().st_size},
                       "candidate":{"sha256":sha256(candidates),"bytes":candidates.stat().st_size}}}
    (args.out/"e02_delta_config.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    return result


def main()->None:
    p=argparse.ArgumentParser()
    p.add_argument("--test-dir",type=Path,default=Path("../student_resource/dataset/test"))
    p.add_argument("--e02-scores",type=Path,default=Path("artifacts/e02_inference/scored_pairs.tsv"))
    p.add_argument("--e02-matching",type=Path,default=Path("output/matching_results.tsv"))
    p.add_argument("--e02-candidates",type=Path,default=Path("output/candidate_pairs.tsv"))
    p.add_argument("--e02-identity",type=Path,default=Path("artifacts/e02_inference/inference.json"))
    p.add_argument("--test-index",type=Path,default=Path("artifacts/e02_test_blocks"))
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--threshold",type=float,required=True)
    p.add_argument("--source2-threshold",type=float)
    p.add_argument("--source3-threshold",type=float)
    p.add_argument("--reject-numeric",action="store_true")
    p.add_argument("--cap",type=int)
    p.add_argument("--margin-requirement",type=float,default=0.0)
    p.add_argument("--ambiguous-extra",type=float,default=0.0)
    p.add_argument("--unseen-threshold",type=float)
    p.add_argument("--known-countries",nargs="*",default=["US","India"])
    a=p.parse_args()
    if (a.source2_threshold is None)!=(a.source3_threshold is None):
        raise ValueError("both source thresholds must be provided together")
    if a.cap is not None and a.cap<1:
        raise ValueError("cap must be positive")
    print(json.dumps(run(a),indent=2))


if __name__=="__main__":
    main()
