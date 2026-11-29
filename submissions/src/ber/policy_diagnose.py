"""Grouped full-gallery threshold, contradiction, margin, and cap diagnostics."""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

from .core import f05


def load(path: Path) -> dict:
    rows = {}
    with path.open(encoding="utf-8",newline="") as f:
        for row in csv.DictReader(f,delimiter="\t"):
            qid = row["query_id"]
            obj = rows.setdefault(qid,{"country":row["country"],"truth":set(),"pairs":[],"truth_count":int(row["truth_count"])})
            eid = row["candidate_id"]
            if not eid:
                continue
            if row["is_true"] == "1":
                obj["truth"].add(eid)
            obj["pairs"].append((eid,float(row["score"]),int(row["source"]),bool(int(row["numeric_conflict"]))))
    return rows


def choose(pairs: list[tuple[str,float,int,bool]], threshold: float,
           source_thresholds: tuple[float,float] | None = None, reject_numeric: bool = False,
           cap: int | None = None, margin_requirement: float = 0.0,
           ambiguous_extra: float = 0.0) -> list[str]:
    top = sorted((p for _,p,_,_ in pairs),reverse=True)
    margin = top[0]-top[1] if len(top)>1 else 1.0
    boost = ambiguous_extra if margin < margin_requirement else 0.0
    chosen = [(eid,p) for eid,p,s,conflict in pairs
              if p >= ((source_thresholds[s-2] if source_thresholds else threshold)+boost)
              and not (reject_numeric and conflict)]
    chosen.sort(key=lambda x:(-x[1],x[0]))
    if cap is not None:
        chosen = chosen[:cap]
    return [eid for eid,_ in chosen]


def evaluate(rows: dict, truth_by_query: dict[str,set[str]], threshold: float,
             source_thresholds: tuple[float,float] | None = None, reject_numeric: bool = False,
             cap: int | None = None, margin_requirement: float = 0.0,
             ambiguous_extra: float = 0.0, country: str | None = None) -> dict:
    score = tp = fp = fn = singleton_ok = singleton_n = count = selected_sum = 0
    by_country = defaultdict(lambda:{"queries":0,"score_sum":0.0,"tp":0,"fp":0,"fn":0,"selected":0})
    for qid,row in rows.items():
        if country is not None and row["country"] != country:
            continue
        truth = truth_by_query[qid]
        pred = set(choose(row["pairs"],threshold,source_thresholds,reject_numeric,cap,
                          margin_requirement,ambiguous_extra))
        utility = f05(pred,truth)
        score += utility
        t,f,n = len(pred&truth),len(pred-truth),len(truth-pred)
        tp += t; fp += f; fn += n; count += 1; selected_sum += len(pred)
        if not truth:
            singleton_n += 1; singleton_ok += not pred
        b=by_country[row["country"]]
        b["queries"]+=1; b["score_sum"]+=utility; b["tp"]+=t; b["fp"]+=f; b["fn"]+=n; b["selected"]+=len(pred)
    if not count:
        raise ValueError("empty evaluation subset")
    return {"queries":count,"macro_f05":score/count,
            "precision":tp/(tp+fp) if tp+fp else 0.0,"recall":tp/(tp+fn) if tp+fn else 0.0,
            "tp":tp,"fp":fp,"fn":fn,"matches_per_query":selected_sum/count,
            "singleton_accuracy":singleton_ok/singleton_n if singleton_n else None,
            "by_country":{k:{"macro_f05":v["score_sum"]/v["queries"],
                             "precision":v["tp"]/(v["tp"]+v["fp"]) if v["tp"]+v["fp"] else 0.0,
                             "recall":v["tp"]/(v["tp"]+v["fn"]) if v["tp"]+v["fn"] else 0.0,
                             "matches_per_query":v["selected"]/v["queries"],"queries":v["queries"]}
                          for k,v in sorted(by_country.items())}}


def run(scored:Path, truth_file:Path, out:Path) -> dict:
    rows=load(scored)
    # Query truth counts come from full-gallery validation; there is no label in model features.
    truth_by_query={}
    with truth_file.open(encoding="utf-8",newline="") as f:
        for qid,values in csv.reader(f,delimiter="\t"):
            if qid == "source1_entity_id":
                continue
            if qid in rows:
                truth_by_query[qid]=set(values.split(",")) if values else set()
    if truth_by_query.keys()!=rows.keys():
        raise ValueError("truth and scored query coverage differ")
    if any(len(truth_by_query[qid])!=row["truth_count"] for qid,row in rows.items()):
        raise ValueError("truth counts differ from scored manifest")
    grid=[i/100 for i in range(60,100)]
    global_curve={f"{t:.2f}":evaluate(rows,truth_by_query,t) for t in grid}
    best_global=max(grid,key=lambda t:(global_curve[f"{t:.2f}"]["macro_f05"],t))
    source_grid=sorted({i/100 for i in range(60,100,2)}|{.99})
    best_source=None
    for t2 in source_grid:
        for t3 in source_grid:
            result=evaluate(rows,truth_by_query,best_global,(t2,t3))
            if best_source is None or (result["macro_f05"],min(t2,t3))>(best_source["result"]["macro_f05"],min(best_source["thresholds"])):
                best_source={"thresholds":[t2,t3],"result":result}
    base=global_curve[f"{best_global:.2f}"]
    variants={"numeric_rejection":evaluate(rows,truth_by_query,best_global,reject_numeric=True)}
    for cap in (3,4,5,6):
        variants[f"cap_{cap}"]=evaluate(rows,truth_by_query,best_global,cap=cap)
    for margin in (.02,.05,.10,.20):
        for extra in (.05,.10):
            variants[f"margin_{margin:.2f}_extra_{extra:.2f}"]=evaluate(rows,truth_by_query,best_global,
                margin_requirement=margin,ambiguous_extra=extra)
    variants["numeric_and_cap_5"]=evaluate(rows,truth_by_query,best_global,reject_numeric=True,cap=5)
    holdout={}
    for train_country,held_country in (("US","India"),("India","US")):
        best=max(grid,key=lambda t:(evaluate(rows,truth_by_query,t,country=train_country)["macro_f05"],t))
        holdout[f"{train_country}_to_{held_country}"]={"selected_threshold":best,
            "train":evaluate(rows,truth_by_query,best,country=train_country),
            "holdout":evaluate(rows,truth_by_query,best,country=held_country)}
    conservative=max(best_global,*[x["selected_threshold"] for x in holdout.values()])
    result={"scored_file":str(scored),"queries":len(rows),"global_curve_060_099":global_curve,
            "best_global":{"threshold":best_global,"result":base},
            "best_source_thresholds":best_source,"variants_at_best_global":variants,
            "country_holdout":holdout,"unseen_country_conservative_threshold":conservative,
            "unseen_country_stress":{"US":evaluate(rows,truth_by_query,conservative,country="US"),
                                     "India":evaluate(rows,truth_by_query,conservative,country="India")}}
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(result,indent=2),encoding="utf-8")
    return result


def main()->None:
    p=argparse.ArgumentParser()
    p.add_argument("--scored",type=Path,required=True)
    p.add_argument("--truth",type=Path,default=Path("../student_resource/dataset/train/train_ground_truth.tsv"))
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    r=run(a.scored,a.truth,a.out)
    print(json.dumps({"best_global":r["best_global"],"best_source":r["best_source_thresholds"],
                      "country_holdout":r["country_holdout"],"unseen_threshold":r["unseen_country_conservative_threshold"]},indent=2))


if __name__=="__main__":
    main()
