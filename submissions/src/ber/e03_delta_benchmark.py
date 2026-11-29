"""Measure two disjoint full-pipeline workers with one synchronized wall clock."""
from __future__ import annotations
import argparse
import csv
import json
import subprocess
import sys
import time
from pathlib import Path

def main():
    p=argparse.ArgumentParser();p.add_argument("--samples",type=Path,default=Path("artifacts/e03_all_weak_benchmark"));p.add_argument("--out",type=Path,default=Path("artifacts/e03_readonly_benchmark"));p.add_argument("--best-max",type=float,default=1.01);a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True);jobs=[];start=time.perf_counter()
    for i in (0,1):
        log=(a.out/f"worker_{i}.log").open("w",encoding="utf-8")
        command=[sys.executable,"-m","src.ber.e03_delta_worker","--sample",str(a.samples/f"sample_{i}.tsv"),"--out",str(a.out/f"delta_{i}.tsv"),"--best-max",str(a.best_max),"--max-tier","2","--numeric-words","2","--numeric-spans","1","--word-operator","AND","--channels","larger_limits,rare_numeric"]
        jobs.append((subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0)),log))
    for proc,log in jobs:
        code=proc.wait();log.close()
        if code:raise RuntimeError(f"benchmark worker failed ({code}); inspect logs")
    wall=time.perf_counter()-start
    workers=[json.loads((a.out/f"delta_{i}.json").read_text(encoding="utf-8")) for i in (0,1)]
    n=sum(r["queries"]+r["resumed_queries"] for r in workers)
    if n!=1000 or any(r["resumed_queries"] for r in workers):raise ValueError("required benchmark must be a fresh complete 1000-query run")
    result={"queries":n,"workers":2,"wall_seconds":wall,"wall_seconds_per_query":wall/n,
            "retrieval_worker_seconds":sum(r["retrieval_seconds"] for r in workers),"pair_feature_worker_seconds":sum(r["pair_feature_seconds"] for r in workers),"scoring_worker_seconds":sum(r["scoring_seconds"] for r in workers),
            "peak_worker_working_set_bytes":max(r["peak_working_set_bytes"] for r in workers),"worker_measurements":workers,
            "projected_268643_query_hours":wall/n*268643/3600,"projected_174368_query_hours":wall/n*174368/3600,
            "projection_excludes":"assembly and strict/official validation, separately reserved at least three hours"}
    (a.out/"benchmark.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps(result,indent=2))
if __name__=="__main__":main()
