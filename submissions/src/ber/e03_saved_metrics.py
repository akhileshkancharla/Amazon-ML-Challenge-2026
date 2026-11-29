"""Complete metrics for the new hybrid variant from saved scored validation rows."""
from __future__ import annotations
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from .core import f05
from .e03_route_analysis import load_scores
from .retrieval import selected_truth

def main():
    p=argparse.ArgumentParser();p.add_argument("--scores",type=Path,default=Path("artifacts/e03_bounded_combination_validation/scored_pairs.tsv"));p.add_argument("--out",type=Path,default=Path("artifacts/e03_bounded_combination_validation/complete_metrics.json"));a=p.parse_args()
    rows=load_scores(a.scores);truth=selected_truth(Path("../student_resource/dataset/train/train_ground_truth.tsv"),set(rows))
    with Path("artifacts/full_gallery_both/weak_queries.tsv").open(encoding="utf-8",newline="") as f:weak={r["query_id"]:bool(r["weak_reasons"]) for r in csv.DictReader(f,delimiter="\t")}
    def summarize(qids):
        oracle=macro=0.0;tp=predicted=hits=links=count=alllinks=nonempty=single=singleok=0
        sources=defaultdict(lambda:{"truth":0,"retrieved":0,"selected":0,"tp":0})
        for qid in qids:
            row=rows[qid];items=row["items"];true=truth[qid]
            ids={x[0] for x in items};chosen={x[0] for x in items if x[1]>=(.96 if weak[qid] else .93)}
            oracle+=f05(ids&true,true);macro+=f05(chosen,true)
            tp+=len(chosen&true);predicted+=len(chosen);hits+=len(ids&true);links+=len(true);count+=len(ids)
            nonempty+=bool(true);alllinks+=bool(true) and true<=ids;single+=not true;singleok+=not true and not chosen
            for eid in true:sources[eid[1]]["truth"]+=1
            for eid in ids&true:sources[eid[1]]["retrieved"]+=1
            for eid in chosen:sources[eid[1]]["selected"]+=1;sources[eid[1]]["tp"]+=eid in true
        return {"queries":len(qids),"candidate_recall":hits/links,"candidate_oracle_macro_f05":oracle/len(qids),"all_links_recovered_rate":alllinks/nonempty,
                "macro_f05":macro/len(qids),"pair_precision":tp/predicted,"pair_recall":tp/links,"candidate_pairs":count,"candidates_per_query":count/len(qids),
                "true_links_retrieved":hits,"true_links":links,"selected_matches":predicted,"singleton_accuracy":singleok/single if single else None,"singletons":single,"correct_singletons":singleok,
                "sources":{s:{**r,"candidate_recall":r["retrieved"]/r["truth"],"pair_precision":r["tp"]/r["selected"],"pair_recall":r["tp"]/r["truth"]} for s,r in sources.items()}}
    result={"overall":summarize(list(rows)),"countries":{c:summarize([qid for qid,row in rows.items() if row["country"]==c]) for c in sorted({r["country"] for r in rows.values()})},
            "thresholds":{"ordinary_e02":.93,"weak_e03_seen":.96,"weak_e03_unseen":.97},"model_retrained":False,"gallery_rebuilt":False,"routing":"existing complete E02 weak gate"}
    a.out.write_text(json.dumps(result,indent=2),encoding="utf-8");print(json.dumps(result,indent=2))
if __name__=="__main__":main()
