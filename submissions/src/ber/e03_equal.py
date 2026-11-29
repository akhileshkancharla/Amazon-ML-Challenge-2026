"""Check exact candidate and feature equality for the retained numeric channel."""
from __future__ import annotations
import csv
import json
import sqlite3
from pathlib import Path
from .fast_residual import connect,LexicalCache,numeric_candidates,fast_features
from .fast_blocks import open_index
from .residual import channel_candidates,residual_features

def main():
    old_blocks=open_index(Path("artifacts/e02_test_blocks"))
    old_lexical=sqlite3.connect("file:artifacts/e03_test_slim/gallery.sqlite?mode=ro",uri=True)
    new_blocks=connect(Path("artifacts/e02_test_blocks/blocks.sqlite"))
    new_lexical=LexicalCache(connect(Path("artifacts/e03_test_slim/gallery.sqlite")))
    pairs=queries=0
    with Path("artifacts/e03_weak_benchmark/weak_sample.tsv").open(encoding="utf-8",newline="") as f:
        for row in csv.DictReader(f,delimiter="\t"):
            query=row["name"],row["address"],row["country"]
            old=channel_candidates(old_blocks,old_lexical,query,"rare_numeric")
            new=numeric_candidates(new_blocks,new_lexical,query)
            if old!=new:raise ValueError("candidate content or order changed")
            if [residual_features(query,x) for x in old]!=[fast_features(query,x) for x in new]:raise ValueError("pair features changed")
            queries+=1;pairs+=len(old)
            if queries==20:break
    result={"queries":queries,"candidate_pairs":pairs,"exact_candidate_and_feature_equality":True,
            "channel":"rare_numeric","changes":"persistent immutable read-only connection, prepared statement cache, bounded file temporary storage; original retrieval SQL and channel logic"}
    Path("artifacts/e03_accelerated/equality.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps(result,indent=2))
if __name__=="__main__":main()
