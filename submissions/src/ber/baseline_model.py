"""One grouped LightGBM baseline from bounded E01 sparse candidates."""
from __future__ import annotations

import argparse
import csv
import json
import time
from collections import Counter, defaultdict
from pathlib import Path

import lightgbm as lgb
import numpy as np

from .core import f05, sha256
from .fast_blocks import open_index, retrieve
from .pair_features import FEATURE_NAMES, features
from .retrieval import select_queries, selected_truth


PARAMS = {"objective": "binary", "metric": "binary_logloss", "learning_rate": 0.07,
          "num_leaves": 31, "min_data_in_leaf": 30, "feature_fraction": 1.0,
          "bagging_fraction": 1.0, "verbosity": -1, "num_threads": 8, "seed": 17,
          "deterministic": True, "force_col_wise": True}
ROUNDS = 120


def fold_roles(path: Path, selected: set[str]) -> dict[str, str]:
    roles = {}
    with path.open(encoding="utf-8", newline="") as f:
        reader = csv.reader(f, delimiter="\t")
        next(reader)
        for qid, _, role, _, _ in reader:
            if qid in selected:
                roles[qid] = role
    if roles.keys() != selected:
        raise ValueError("selected query missing grouped fold role")
    return roles


def score_report(rows: dict, probabilities: dict[str, list[float]], threshold: float) -> dict:
    total = 0.0
    tp = fp = fn = singleton_correct = singleton_total = 0
    counts = Counter()
    countries = defaultdict(lambda: {"queries": 0, "score_sum": 0.0, "tp": 0, "fp": 0, "fn": 0})
    sources = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0})
    for qid, row in rows.items():
        truth = row["truth"]
        predicted = {item["entity_id"] for item, p in zip(row["candidates"], probabilities[qid]) if p >= threshold}
        total += f05(predicted, truth)
        counts[str(len(predicted)) if len(predicted) < 10 else "10+"] += 1
        t, f, n = len(predicted & truth), len(predicted-truth), len(truth-predicted)
        tp += t; fp += f; fn += n
        if not truth:
            singleton_total += 1
            singleton_correct += not predicted
        bucket = countries[row["query"][2]]
        bucket["queries"] += 1; bucket["score_sum"] += f05(predicted, truth)
        bucket["tp"] += t; bucket["fp"] += f; bucket["fn"] += n
        for source_no in (2, 3):
            bucket = sources[str(source_no)]
            bucket["tp"] += sum(x[1] == str(source_no) for x in predicted & truth)
            bucket["fp"] += sum(x[1] == str(source_no) for x in predicted-truth)
            bucket["fn"] += sum(x[1] == str(source_no) for x in truth-predicted)
    def enrich(b):
        return {**b, "precision": b["tp"]/(b["tp"]+b["fp"]) if b["tp"]+b["fp"] else 0.0,
                "recall": b["tp"]/(b["tp"]+b["fn"]) if b["tp"]+b["fn"] else None}
    return {"queries": len(rows), "threshold": threshold, "macro_f05": total/len(rows),
            "precision": tp/(tp+fp) if tp+fp else 0.0, "recall": tp/(tp+fn) if tp+fn else 0.0,
            "tp": tp, "fp": fp, "fn": fn, "singleton_accuracy": singleton_correct/singleton_total if singleton_total else None,
            "singleton_queries": singleton_total, "predicted_match_count": dict(sorted(counts.items())),
            "by_country": {k: {**enrich(v), "macro_f05": v["score_sum"]/v["queries"]} for k,v in sorted(countries.items())},
            "by_source": {k: enrich(v) for k,v in sorted(sources.items())}}


def run(data: Path, fold_manifest: Path, index: Path, out: Path, sample: int = 1000) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    queries = select_queries(data, sample, 17)
    truth = selected_truth(data / "train_ground_truth.tsv", set(queries))
    roles = fold_roles(fold_manifest, set(queries))
    con = open_index(index)
    rows = {}
    Xtrain, ytrain, Xall, yall = [], [], [], []
    train_queries = val_queries = 0
    with (out / "train_candidate_pairs.tsv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(("source1_entity_id", "candidate_entity_ids"))
        for qid in sorted(queries):
            if roles[qid] == "lockbox":
                continue
            query = queries[qid]
            candidates = retrieve(con, *query)
            w.writerow((qid, ",".join(x["entity_id"] for x in candidates)))
            role = "validation" if roles[qid] == "fold0" else "train"
            train_queries += role == "train"; val_queries += role == "validation"
            truth_set = truth[qid]
            matrix = [features(query, item) for item in candidates]
            rows[qid] = {"query": query, "truth": truth_set, "candidates": candidates, "matrix": matrix, "role": role}
            # Keep every retrieved positive and only the strongest 25 false candidates.
            hard = sorted((j for j,x in enumerate(candidates) if x["entity_id"] not in truth_set),
                          key=lambda j: (-matrix[j][22], candidates[j]["entity_id"]))[:25]
            keep = sorted(set(hard) | {j for j,x in enumerate(candidates) if x["entity_id"] in truth_set})
            for j in keep:
                label = int(candidates[j]["entity_id"] in truth_set)
                Xall.append(matrix[j]); yall.append(label)
                if role == "train":
                    Xtrain.append(matrix[j]); ytrain.append(label)
    con.close()
    val = {qid: row for qid,row in rows.items() if row["role"] == "validation"}
    if not val or not Xtrain or sum(ytrain) == 0:
        raise ValueError("insufficient grouped training or validation candidates")
    xtrain = np.asarray(Xtrain, dtype=np.float32); ytrain_arr = np.asarray(ytrain, dtype=np.int8)
    model = lgb.train(PARAMS, lgb.Dataset(xtrain, label=ytrain_arr, feature_name=list(FEATURE_NAMES)), num_boost_round=ROUNDS)
    model.save_model(str(out / "validation_model.txt"))
    probabilities = {qid: model.predict(np.asarray(row["matrix"], dtype=np.float32)).tolist() if row["matrix"] else [] for qid,row in val.items()}
    thresholds = [i/100 for i in range(1, 100)]
    best = max((score_report(val, probabilities, t) for t in thresholds), key=lambda r: (r["macro_f05"], r["threshold"]))
    truth_edges = sum(len(row["truth"]) for row in val.values())
    retrieved = sum(len(row["truth"] & {x["entity_id"] for x in row["candidates"]}) for row in val.values())
    oracle = sum(f05(row["truth"] & {x["entity_id"] for x in row["candidates"]}, row["truth"]) for row in val.values())/len(val)
    best["candidate_recall"] = retrieved/truth_edges if truth_edges else None
    best["candidate_oracle_macro_f05"] = oracle
    best["truth_edges"] = truth_edges
    best["retrieved_edges"] = retrieved
    best["all_positive_candidate_pairs_train"] = int(sum(ytrain))
    best["bounded_negative_pairs_train"] = len(ytrain)-int(sum(ytrain))
    (out / "validation_metrics.json").write_text(json.dumps(best, indent=2), encoding="utf-8")
    final = lgb.train(PARAMS, lgb.Dataset(np.asarray(Xall, dtype=np.float32), label=np.asarray(yall, dtype=np.int8),
                                           feature_name=list(FEATURE_NAMES)), num_boost_round=ROUNDS)
    final.save_model(str(out / "final_model.txt"))
    config = {"seed": 17, "validation_role": "fold0", "training_roles": ["fold1", "fold2", "fold3", "fold4"],
              "lockbox_role": "excluded", "sample_queries": sample, "per_key_limit": 40,
              "candidate_cap_per_source": 20, "max_hard_negatives_per_query": 25,
              "threshold_grid": thresholds, "selected_threshold": best["threshold"],
              "lightgbm_params": PARAMS, "boosting_rounds": ROUNDS, "feature_names": FEATURE_NAMES,
              "train_queries": train_queries, "validation_queries": val_queries,
              "seconds": time.perf_counter()-start,
              "fold_sha256": sha256(fold_manifest), "block_index_sha256": sha256(index / "blocks.sqlite"),
              "final_model_sha256": sha256(out / "final_model.txt")}
    (out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    return {"validation": best, "config": config}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--fold-manifest", type=Path, required=True)
    p.add_argument("--index", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--sample", type=int, default=1000)
    a = p.parse_args()
    print(json.dumps(run(a.data, a.fold_manifest, a.index, a.out, a.sample)["validation"], indent=2))


if __name__ == "__main__":
    main()
