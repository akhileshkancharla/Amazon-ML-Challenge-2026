"""Fixed grouped validation against every training target, with no forced gallery rows."""
from __future__ import annotations

import argparse
import csv
import json
import sqlite3
import time
from collections import Counter, defaultdict
from pathlib import Path

import lightgbm as lgb
import numpy as np

from .baseline_model import fold_roles, score_report
from .core import f05, sha256
from .e03_experiment import peak_working_set
from .fast_blocks import open_index, retrieve
from .pair_features import FEATURE_NAMES, features
from .residual import RESIDUAL_FEATURE_NAMES, channel_candidates, residual_features, union, weak_reasons
from .retrieval import select_queries, selected_truth

E03_CHANNELS = ("transliteration", "address_ngrams", "rare_numeric")


def quantiles(values: list[float]) -> dict:
    if not values:
        return {"count": 0}
    a = np.asarray(values, dtype=np.float64)
    return {"count": len(a), "mean": float(a.mean()), "p01": float(np.quantile(a, .01)),
            "p10": float(np.quantile(a, .1)), "p50": float(np.quantile(a, .5)),
            "p90": float(np.quantile(a, .9)), "p99": float(np.quantile(a, .99)),
            "above_090": float((a >= .9).mean()), "above_099": float((a >= .99).mean())}


def candidate_metrics(rows: dict) -> dict:
    ntruth = retrieved = nonempty = all_recovered = total_candidates = 0
    counts = []
    truth_counts = []
    by_country = defaultdict(lambda: {"truth": 0, "retrieved": 0, "all_links": 0, "nonempty_queries": 0,
                                    "oracle_sum": 0.0, "queries": 0, "candidate_sum": 0})
    by_source = defaultdict(lambda: {"truth": 0, "retrieved": 0, "candidate_sum": 0})
    oracle = 0.0
    for row in rows.values():
        truth = row["truth"]
        items = row["candidates"]
        ids = {x["entity_id"] for x in items}
        hit = truth & ids
        ntruth += len(truth); retrieved += len(hit)
        nonempty += bool(truth)
        all_recovered += bool(truth) and truth <= ids
        total_candidates += len(ids); counts.append(len(ids)); truth_counts.append(len(truth))
        utility = f05(hit, truth)
        oracle += utility
        country = row["query"][2]
        b = by_country[country]
        b["truth"] += len(truth); b["retrieved"] += len(hit)
        b["all_links"] += bool(truth) and truth <= ids
        b["nonempty_queries"] += bool(truth)
        b["oracle_sum"] += utility; b["queries"] += 1; b["candidate_sum"] += len(ids)
        for eid in truth:
            s = eid[1]; by_source[s]["truth"] += 1; by_source[s]["retrieved"] += eid in ids
        for item in items:
            by_source[str(item["source"])]["candidate_sum"] += 1
    return {"queries": len(rows), "truth_edges": ntruth, "retrieved_truth_edges": retrieved,
            "candidate_recall": retrieved/ntruth, "all_links_recovered_rate": all_recovered/nonempty,
            "all_links_recovered_queries": all_recovered, "nonempty_queries": nonempty,
            "candidate_oracle_macro_f05": oracle/len(rows), "candidate_pairs": total_candidates,
            "candidate_counts": quantiles(counts), "truth_counts":quantiles(truth_counts),
            "by_country": {k: {"candidate_recall": v["retrieved"]/v["truth"],
                               "all_links_recovered_rate": v["all_links"]/v["nonempty_queries"],
                               "candidate_oracle_macro_f05": v["oracle_sum"]/v["queries"],
                               "candidates_per_query": v["candidate_sum"]/v["queries"], **v}
                           for k,v in sorted(by_country.items())},
            "by_source": {k: {**v, "candidate_recall": v["retrieved"]/v["truth"]}
                          for k,v in sorted(by_source.items())}}


def run(args: argparse.Namespace) -> dict:
    start = time.perf_counter()
    args.out.mkdir(parents=True, exist_ok=True)
    selected = select_queries(args.data, 5000, 17)
    roles = fold_roles(args.folds, set(selected))
    truth = selected_truth(args.data / "train_ground_truth.tsv", set(selected))
    validation = {qid: selected[qid] for qid in sorted(selected) if roles[qid] == "fold0"}
    if len(validation) != 893:
        raise ValueError(f"fixed validation changed: {len(validation)} queries")
    e02_config = json.loads(args.e02_config.read_text(encoding="utf-8"))
    e03_config = json.loads(args.e03_config.read_text(encoding="utf-8"))
    for config in (e02_config, e03_config):
        if config["validation_role"] != "fold0" or config["training_roles"] != ["fold1","fold2","fold3","fold4"] or config["lockbox_role"] != "excluded":
            raise ValueError("model role provenance does not match fixed grouped split")
        if config["fold_sha256"] != sha256(args.folds):
            raise ValueError("fold hash differs from model provenance")
    if list(FEATURE_NAMES) != e02_config["feature_names"] or list(FEATURE_NAMES)+list(RESIDUAL_FEATURE_NAMES) != e03_config["feature_names"]:
        raise ValueError("model feature schema mismatch")
    if sha256(args.e03_model)!=e03_config["model_sha256"]:
        raise ValueError("E03 validation model hash mismatch")
    blocks = open_index(args.blocks)
    total_rows = blocks.execute("SELECT count(*) FROM records").fetchone()[0]
    if total_rows != args.expected_gallery_rows:
        raise ValueError(f"incomplete full training gallery: {total_rows}")
    for qid in validation:
        for eid in truth[qid]:
            if blocks.execute("SELECT 1 FROM records WHERE entity_id=?",(eid,)).fetchone() is None:
                raise ValueError(f"truth target absent from complete gallery: {eid}")
    e02 = lgb.Booster(model_file=str(args.e02_model))
    e03 = lgb.Booster(model_file=str(args.e03_model)) if args.mode == "both" else None
    if e02.num_feature()!=len(FEATURE_NAMES) or (e03 is not None and e03.num_feature()!=len(FEATURE_NAMES)+len(RESIDUAL_FEATURE_NAMES)):
        raise ValueError("model feature count differs from saved schema")
    lexical = None
    if args.mode == "both":
        lexical = sqlite3.connect(f"file:{args.lexical.resolve().as_posix()}?mode=ro", uri=True)
        lexical.execute("PRAGMA cache_size=-131072")
        for source in (2,3):
            count = lexical.execute(f"SELECT count(*) FROM records{source}").fetchone()[0]
            expected = args.expected_source2_rows if source == 2 else args.expected_source3_rows
            if count != expected:
                raise ValueError(f"incomplete E03 lexical gallery S{source}: {count}")
    rows2, rows3, rows_hybrid = {}, {}, {}
    probs2, probs3, probs_hybrid = {}, {}, {}
    weak_counts = Counter()
    weak_query_count = 0
    scored_files = {"e02": args.out/"e02_scored_pairs.tsv"}
    if args.mode == "both":
        scored_files["e03"] = args.out/"e03_scored_pairs.tsv"
        scored_files["hybrid"] = args.out/"hybrid_scored_pairs.tsv"
    handles = {k: p.open("w", encoding="utf-8", newline="") for k,p in scored_files.items()}
    writers = {k: csv.writer(f, delimiter="\t", lineterminator="\n") for k,f in handles.items()}
    for w in writers.values():
        w.writerow(("query_id","candidate_id","country","source","is_true","score","name_ratio","address_ratio","numeric_conflict","truth_count"))
    weak_file = (args.out/"weak_queries.tsv").open("w",encoding="utf-8",newline="") if args.mode == "both" else None
    weak_writer = csv.writer(weak_file,delimiter="\t",lineterminator="\n") if weak_file else None
    if weak_writer:
        weak_writer.writerow(("query_id","weak_reasons"))
    try:
        for i, (qid, query) in enumerate(validation.items(), 1):
            base = retrieve(blocks, *query, e02_config["per_key_limit"], e02_config["candidate_cap_per_source"])
            matrix2 = [features(query, item) for item in base]
            p2 = e02.predict(np.asarray(matrix2, dtype=np.float32), num_threads=1).tolist() if base else []
            rows2[qid] = {"query":query,"truth":truth[qid],"candidates":base}
            probs2[qid] = p2
            if not base:
                writers["e02"].writerow((qid,"",query[2],"",0,"","","","",len(truth[qid])))
            for item, feat, p in zip(base, matrix2, p2):
                writers["e02"].writerow((qid,item["entity_id"],query[2],item["source"],int(item["entity_id"] in truth[qid]),repr(float(p)),feat[0],feat[1],int(feat[13]),len(truth[qid])))
            if args.mode == "both":
                reasons = weak_reasons(query, base, p2)
                weak_counts.update(reasons)
                weak_query_count += bool(reasons)
                weak_writer.writerow((qid,",".join(reasons)))
                extra = [x for c in E03_CHANNELS for x in channel_candidates(blocks, lexical, query, c)] if reasons else []
                expanded = union(base, extra)
                matrix3 = [residual_features(query, item) for item in expanded]
                p3 = e03.predict(np.asarray(matrix3, dtype=np.float32), num_threads=1).tolist() if expanded else []
                rows3[qid] = {"query":query,"truth":truth[qid],"candidates":expanded}
                probs3[qid] = p3
                if not expanded:
                    writers["e03"].writerow((qid,"",query[2],"",0,"","","","",len(truth[qid])))
                for item, feat, p in zip(expanded, matrix3, p3):
                    writers["e03"].writerow((qid,item["entity_id"],query[2],item["source"],int(item["entity_id"] in truth[qid]),repr(float(p)),feat[0],feat[1],int(feat[13]),len(truth[qid])))
                chosen_items, chosen_matrix, chosen_probs = (expanded,matrix3,p3) if reasons else (base,matrix2,p2)
                rows_hybrid[qid] = {"query":query,"truth":truth[qid],"candidates":chosen_items}
                probs_hybrid[qid] = chosen_probs
                if not chosen_items:
                    writers["hybrid"].writerow((qid,"",query[2],"",0,"","","","",len(truth[qid])))
                for item, feat, p in zip(chosen_items, chosen_matrix, chosen_probs):
                    writers["hybrid"].writerow((qid,item["entity_id"],query[2],item["source"],int(item["entity_id"] in truth[qid]),repr(float(p)),feat[0],feat[1],int(feat[13]),len(truth[qid])))
            if i % 100 == 0:
                print(f"validated {i}/{len(validation)} queries", flush=True)
    finally:
        for f in handles.values():
            f.close()
        if weak_file is not None:
            weak_file.close()
        blocks.close()
        if lexical is not None:
            lexical.close()
    output = {"gallery_rows": total_rows, "validation_queries": len(validation),
              "roles": {"train": ["fold1","fold2","fold3","fold4"], "validation":"fold0", "lockbox":"excluded"},
              "labels_used_only_for_evaluation_and_policy_selection": True, "no_forced_targets": True, "models_retrained": False,
              "calibration_fit": "none", "threshold_selection_role": "fold0",
              "threshold_selection_and_report_same_fold": True,
              "block_index_sha256": sha256(args.blocks/"blocks.sqlite"),
              "fold_sha256": sha256(args.folds), "e02_model_sha256": sha256(args.e02_model),
              "input_sha256": {name:sha256(args.data/name) for name in
                               ("train_source1.tsv","train_source2.tsv","train_source3.tsv","train_ground_truth.tsv")},
              "code_sha256": {name:sha256(Path(__file__).with_name(name)) for name in
                              ("full_gallery_validate.py","fast_blocks.py","residual.py","slim_lexical.py")},
              "seconds": time.perf_counter()-start, "peak_working_set_bytes": peak_working_set(), "models": {}}
    for key, rows, probs in (("e02",rows2,probs2),("e03",rows3,probs3),("hybrid",rows_hybrid,probs_hybrid)):
        if not rows:
            continue
        positive = [p for qid,row in rows.items() for item,p in zip(row["candidates"],probs[qid]) if item["entity_id"] in row["truth"]]
        negative = [p for qid,row in rows.items() for item,p in zip(row["candidates"],probs[qid]) if item["entity_id"] not in row["truth"]]
        country_scores = defaultdict(lambda:{"true":[],"false":[]})
        source_scores = defaultdict(lambda:{"true":[],"false":[]})
        for qid,row in rows.items():
            for item,p in zip(row["candidates"],probs[qid]):
                label = "true" if item["entity_id"] in row["truth"] else "false"
                country_scores[row["query"][2]][label].append(p)
                source_scores[str(item["source"])][label].append(p)
        thresholds = {f"{i/100:.2f}": score_report(rows,probs,i/100) for i in range(60,100)}
        output["models"][key] = {"candidate":candidate_metrics(rows), "thresholds":thresholds,
                                   "extreme_thresholds":{str(t):score_report(rows,probs,t) for t in (.995,.999,.9999)},
                                   "best_threshold_060_099": max(thresholds, key=lambda k:(thresholds[k]["macro_f05"],float(k))),
                                   "true_score_distribution":quantiles(positive),
                                   "false_score_distribution":quantiles(negative),
                                   "score_distributions_by_country":{k:{label:quantiles(values) for label,values in v.items()} for k,v in sorted(country_scores.items())},
                                   "score_distributions_by_source":{k:{label:quantiles(values) for label,values in v.items()} for k,v in sorted(source_scores.items())},
                                   "scored_pairs_sha256":sha256(scored_files[key])}
    if rows3:
        output["weak_reason_counts"] = dict(weak_counts)
        output["weak_queries"] = weak_query_count
        output["e03_model_sha256"] = sha256(args.e03_model)
        output["lexical_index_sha256"] = sha256(args.lexical)
    output["seconds"] = time.perf_counter()-start
    output["peak_working_set_bytes"] = peak_working_set()
    (args.out/"metrics.json").write_text(json.dumps(output,indent=2),encoding="utf-8")
    return output


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data",type=Path,default=Path("../student_resource/dataset/train"))
    p.add_argument("--folds",type=Path,default=Path("artifacts/e00_folds/folds_seed17.tsv"))
    p.add_argument("--blocks",type=Path,default=Path("artifacts/e02_full_train_blocks"))
    p.add_argument("--lexical",type=Path,default=Path("artifacts/e03_full_train_lexical/gallery.sqlite"))
    p.add_argument("--e02-config",type=Path,default=Path("artifacts/e02_baseline/config.json"))
    p.add_argument("--e03-config",type=Path,default=Path("configs/e03_residual_retrieval.json"))
    p.add_argument("--e02-model",type=Path,default=Path("trained/e02_validation_model.txt"))
    p.add_argument("--e03-model",type=Path,default=Path("trained/e03_validation_model.txt"))
    p.add_argument("--expected-gallery-rows",type=int,default=10320219)
    p.add_argument("--expected-source2-rows",type=int,default=5034616)
    p.add_argument("--expected-source3-rows",type=int,default=5285603)
    p.add_argument("--mode",choices=("e02","both"),default="both")
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    result=run(args)
    print(json.dumps({k:{"candidate_recall":v["candidate"]["candidate_recall"],
                           "oracle":v["candidate"]["candidate_oracle_macro_f05"],
                           "best_threshold":v["best_threshold_060_099"],
                           "best_f05":v["thresholds"][v["best_threshold_060_099"]]["macro_f05"]}
                      for k,v in result["models"].items()},indent=2),flush=True)


if __name__ == "__main__":
    main()
