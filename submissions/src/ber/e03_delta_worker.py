"""Resumable bounded E03 numeric delta scoring; ordinary E02 rows are untouched."""
from __future__ import annotations
import argparse
import csv
import json
import time
import datetime as dt
from pathlib import Path
import lightgbm as lgb
import numpy as np
from .core import sha256
from .fast_residual import connect,LexicalCache,numeric_candidates,fast_features
from .fast_blocks import retrieve
from .residual import channel_candidates, residual_features, union
from .e03_experiment import peak_working_set

def run(a):
    a.out.parent.mkdir(parents=True,exist_ok=True)
    identity={"query_shard_sha256":sha256(a.sample),"model_sha256":sha256(a.model),"max_tier":a.max_tier,
              "best_max":a.best_max,"numeric_words":a.numeric_words,"numeric_spans":a.numeric_spans,"word_operator":a.word_operator,"channels":a.channels}
    identity_path=a.out.with_suffix(".identity.json")
    if identity_path.exists():
        if json.loads(identity_path.read_text(encoding="utf-8"))!=identity:raise ValueError("delta resume configuration differs")
    elif a.out.exists():
        raise ValueError("existing delta has no immutable identity; refuse unverified resume")
    else:identity_path.write_text(json.dumps(identity,indent=2),encoding="utf-8")
    model=lgb.Booster(model_file=str(a.model))
    blocks=connect(a.blocks/"blocks.sqlite");lexical=LexicalCache(connect(a.lexical),a.numeric_words,a.numeric_spans,a.word_operator)
    done=0
    if a.out.exists():
        with a.out.open(encoding="utf-8",newline="") as f:
            reader=csv.reader(f,delimiter="\t");next(reader)
            for row in reader:
                if len(row)!=6:raise ValueError("partial delta output; resume requires complete rows")
                done+=1
    processed=skipped=0;retrieval_seconds=feature_seconds=score_seconds=0.0;start=time.perf_counter()
    mode="a" if done else "w"
    with a.sample.open(encoding="utf-8",newline="") as f,a.out.open(mode,encoding="utf-8",newline="") as outf:
        w=csv.writer(outf,delimiter="\t",lineterminator="\n")
        if not done:w.writerow(("query_id","country","candidate_ids","scores","matched_ids","threshold"))
        for row in csv.DictReader(f,delimiter="\t"):
            if int(row.get("tier",0))>a.max_tier:continue
            if float(row.get("best_score",0))>=a.best_max:continue
            if skipped<done:skipped+=1;continue
            if a.count and processed>=a.count:break
            if time.perf_counter()-start>a.max_hours*3600:raise TimeoutError("eight-hour worker budget exhausted")
            if a.stop_at_utc and dt.datetime.now(dt.timezone.utc)>=dt.datetime.fromisoformat(a.stop_at_utc):raise TimeoutError("deadline reserve reached")
            query=row["name"],row["address"],row["country"]
            t=time.perf_counter()
            try:
                base=retrieve(blocks,*query)
            except Exception as error:
                print(f"base retrieval error query={row['query_id']} code={getattr(error,'sqlite_errorcode',None)} name={getattr(error,'sqlite_errorname',None)}",flush=True)
                raise
            if "base_candidate_ids" in row:
                expected=set(row["base_candidate_ids"].split(",")) if row["base_candidate_ids"] else set()
                if {x["entity_id"] for x in base}!=expected:raise ValueError("E02 candidate retrieval differs from preserved manifest")
            try:
                extra=[x for channel in a.channels.split(",") for x in (numeric_candidates(blocks,lexical,query) if channel=="rare_numeric" else channel_candidates(blocks,lexical,query,channel))]
            except Exception as error:
                print(f"retrieval error query={row['query_id']} code={getattr(error,'sqlite_errorcode',None)} name={getattr(error,'sqlite_errorname',None)}",flush=True)
                raise
            expanded=union(base,extra)
            retrieval_seconds+=time.perf_counter()-t
            t=time.perf_counter();matrix=[fast_features(query,x) for x in expanded]
            feature_seconds+=time.perf_counter()-t
            t=time.perf_counter();scores=model.predict(np.asarray(matrix,dtype=np.float32),num_threads=1).tolist() if matrix else []
            score_seconds+=time.perf_counter()-t
            threshold=.96 if query[2] in {"US","India"} else .97
            ids=[x["entity_id"] for x in expanded]
            matched=[eid for eid,p in zip(ids,scores) if p>=threshold]
            w.writerow((row["query_id"],query[2],",".join(ids),json.dumps(scores,separators=(",",":")),",".join(matched),repr(threshold)))
            processed+=1
            if processed%100==0:
                outf.flush();print(f"delta {processed+done}; {time.perf_counter()-start:.1f}s",flush=True)
    blocks.close();lexical.close()
    result={"queries":processed,"resumed_queries":done,"seconds":time.perf_counter()-start,"retrieval_seconds":retrieval_seconds,
            "pair_feature_seconds":feature_seconds,"scoring_seconds":score_seconds,"peak_working_set_bytes":peak_working_set(),
            "numeric_words":a.numeric_words,"numeric_spans":a.numeric_spans,"model_sha256":sha256(a.model),"query_shard_sha256":sha256(a.sample),"delta_sha256":sha256(a.out)}
    a.out.with_suffix(".json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps(result,indent=2))

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--sample",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--blocks",type=Path,default=Path("artifacts/e02_test_blocks"))
    p.add_argument("--lexical",type=Path,default=Path("artifacts/e03_test_slim/gallery.sqlite"))
    p.add_argument("--model",type=Path,default=Path("trained/e03_validation_model.txt"))
    p.add_argument("--max-tier",type=int,default=0)
    p.add_argument("--count",type=int,default=0)
    p.add_argument("--best-max",type=float,default=.85)
    p.add_argument("--numeric-words",type=int,default=8)
    p.add_argument("--numeric-spans",type=int,default=4)
    p.add_argument("--word-operator",choices=("OR","AND"),default="OR")
    p.add_argument("--channels",default="rare_numeric")
    p.add_argument("--max-hours",type=float,default=8.0)
    p.add_argument("--stop-at-utc")
    run(p.parse_args())
if __name__=="__main__":main()
