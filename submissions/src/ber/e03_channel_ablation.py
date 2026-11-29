"""Evaluate new residual channel subsets using the saved full-gallery fold."""
from __future__ import annotations
import argparse
import csv
import json
import time
from pathlib import Path
import lightgbm as lgb
import numpy as np
from .e03_route_analysis import load_scores, utility
from .fast_residual import connect,LexicalCache,numeric_candidates,fast_features
from .fast_blocks import retrieve
from .residual import channel_candidates, residual_features, union
from .retrieval import select_queries, selected_truth

def run(a):
    base=load_scores(a.work/"e02_scored_pairs.tsv")
    queries=select_queries(Path("../student_resource/dataset/train"),5000,17)
    truth=selected_truth(Path("../student_resource/dataset/train/train_ground_truth.tsv"),set(base))
    with (a.work/"weak_queries.tsv").open(encoding="utf-8",newline="") as f:
        weak={r["query_id"]:bool(r["weak_reasons"]) for r in csv.DictReader(f,delimiter="\t")}
    blocks=connect(a.blocks/"blocks.sqlite");lexical=LexicalCache(connect(a.lexical),a.numeric_words,a.numeric_spans,a.word_operator)
    model=lgb.Booster(model_file=str(a.model))
    channels=tuple(a.channels.split(","))
    start=time.perf_counter();seconds=0;rows=[]
    a.out.mkdir(parents=True,exist_ok=True)
    with (a.out/"scored_pairs.tsv").open("w",encoding="utf-8",newline="") as f:
        w=csv.writer(f,delimiter="\t",lineterminator="\n")
        w.writerow(("query_id","candidate_id","country","source","is_true","score","name_ratio","address_ratio","numeric_conflict","truth_count"))
        for qid,b in base.items():
            items=b["items"]
            if weak[qid]:
                query=queries[qid]; candidates=retrieve(blocks,*query)
                t=time.perf_counter()
                candidates=union(candidates,[x for c in channels for x in (numeric_candidates(blocks,lexical,query) if c=="rare_numeric" else channel_candidates(blocks,lexical,query,c))])
                seconds+=time.perf_counter()-t
                matrix=[residual_features(query,x) for x in candidates]
                probabilities=model.predict(np.asarray(matrix,dtype=np.float32),num_threads=1)
                items=[(x["entity_id"],float(p),int(x["entity_id"] in truth[qid]),v[0],v[1]) for x,p,v in zip(candidates,probabilities,matrix)]
                for x,p,v in zip(candidates,probabilities,matrix):
                    w.writerow((qid,x["entity_id"],query[2],x["source"],int(x["entity_id"] in truth[qid]),repr(float(p)),v[0],v[1],int(v[13]),b["truth_count"]))
            else:
                for x in items: w.writerow((qid,x[0],b["country"],int(x[0][1]),x[2],repr(x[1]),x[3],x[4],0,b["truth_count"]))
            eb=utility(b["items"],b["truth_count"],.93)
            eh=utility(items,b["truth_count"],.96) if weak[qid] else eb
            rows.append({"query_id":qid,"country":b["country"],"weak":weak[qid],"e02_f05":eb,"new_f05":eh,"gain":eh-eb,
                         "retrieved_truth":sum(x[2] for x in items),"candidate_count":len(items)})
    blocks.close();lexical.close()
    result={"channels":channels,"numeric_words":a.numeric_words,"numeric_spans":a.numeric_spans,"word_operator":a.word_operator,"queries":len(rows),"retrieval_seconds":seconds,"seconds":time.perf_counter()-start,
            "macro_f05":sum(r["new_f05"] for r in rows)/len(rows),
            "macro_gain":sum(r["gain"] for r in rows)/len(rows),
            "candidate_recall":sum(r["retrieved_truth"] for r in rows)/sum(b["truth_count"] for b in base.values()),
            "per_query":rows}
    (a.out/"metrics.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps({k:v for k,v in result.items() if k!="per_query"},indent=2))

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--work",type=Path,default=Path("artifacts/full_gallery_both"))
    p.add_argument("--blocks",type=Path,default=Path("artifacts/e02_full_train_blocks"))
    p.add_argument("--lexical",type=Path,default=Path("artifacts/e03_full_train_slim/gallery.sqlite"))
    p.add_argument("--model",type=Path,default=Path("trained/e03_validation_model.txt"))
    p.add_argument("--channels",default="rare_numeric")
    p.add_argument("--out",type=Path,default=Path("artifacts/e03_numeric_validation"))
    p.add_argument("--numeric-words",type=int,default=8)
    p.add_argument("--numeric-spans",type=int,default=4)
    p.add_argument("--word-operator",choices=("OR","AND"),default="OR")
    run(p.parse_args())
if __name__=="__main__": main()
