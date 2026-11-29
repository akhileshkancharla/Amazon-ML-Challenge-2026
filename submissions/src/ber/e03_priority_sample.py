"""Choose a representative deterministic benchmark sample within a fixed route."""
from __future__ import annotations
import argparse
import csv
import heapq
import json
from collections import Counter
from pathlib import Path
from .core import stable_int,sha256

def run(a):
    heap=[];counts=Counter();fields=None
    for path in sorted(a.work.glob("queries_*.tsv")):
        with path.open(encoding="utf-8",newline="") as f:
            reader=csv.DictReader(f,delimiter="\t");fields=reader.fieldnames
            for row in reader:
                counts[f"tier{row['tier']}_lt085"]+=1
                if float(row["best_score"])<.70:counts[f"tier{row['tier']}_lt070"]+=1
                if int(row["tier"])>a.max_tier or float(row["best_score"])>=a.best_max:continue
                counts["eligible"]+=1
                key=-stable_int(row["query_id"],37)
                item=(key,row["query_id"],row)
                if len(heap)<a.count:heapq.heappush(heap,item)
                elif key>heap[0][0]:heapq.heapreplace(heap,item)
    if len(heap)!=a.count:raise ValueError("insufficient benchmark rows")
    a.out.mkdir(parents=True,exist_ok=True)
    rows=[r for _,_,r in sorted(heap,key=lambda x:x[1])]
    for i in range(a.shards):
        with (a.out/f"sample_{i}.tsv").open("w",encoding="utf-8",newline="") as f:
            w=csv.DictWriter(f,fieldnames=fields,delimiter="\t",lineterminator="\n");w.writeheader();w.writerows(rows[i::a.shards])
    result={"counts":dict(counts),"sample_queries":len(rows),"max_tier":a.max_tier,"best_max":a.best_max,
            "sample_shards":{f"sample_{i}.tsv":sha256(a.out/f"sample_{i}.tsv") for i in range(a.shards)}}
    (a.out/"sample.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps(result,indent=2))
def main():
    p=argparse.ArgumentParser();p.add_argument("--work",type=Path,default=Path("artifacts/e03_routed_test"));p.add_argument("--out",type=Path,default=Path("artifacts/e03_priority_benchmark"))
    p.add_argument("--count",type=int,default=1000);p.add_argument("--shards",type=int,default=2);p.add_argument("--max-tier",type=int,default=0);p.add_argument("--best-max",type=float,default=.70)
    run(p.parse_args())
if __name__=="__main__":main()
