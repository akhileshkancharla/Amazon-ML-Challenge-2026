"""Validation-only channel overlap and marginal oracle accounting."""
from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np

from .baseline_model import fold_roles
from .core import f05
from .fast_blocks import open_index, retrieve
from .pair_features import features
from .residual import CHANNELS, channel_candidates, weak_reasons
from .retrieval import select_queries, selected_truth


def main() -> None:
    start = time.perf_counter()
    data = Path("../student_resource/dataset/train")
    queries = select_queries(data, 5000, 17)
    roles = fold_roles(Path("artifacts/e00_folds/folds_seed17.tsv"), set(queries))
    truth = selected_truth(data / "train_ground_truth.tsv", set(queries))
    blocks = open_index(Path("artifacts/e02_train_blocks"))
    lexical = sqlite3.connect("file:artifacts/e01_10k/gallery.sqlite?mode=ro", uri=True)
    model = lgb.Booster(model_file="artifacts/e02_baseline/validation_model.txt")
    rows = {}
    for qid, query in queries.items():
        if roles[qid] != "fold0":
            continue
        base = retrieve(blocks, *query)
        p = model.predict(np.asarray([features(query, x) for x in base], dtype=np.float32)).tolist() if base else []
        weak = weak_reasons(query, base, p)
        base_ids = {x["entity_id"] for x in base}
        channel_ids = {c: {x["entity_id"] for x in channel_candidates(blocks, lexical, query, c)} if weak else set()
                       for c in CHANNELS}
        rows[qid] = (truth[qid], base_ids, channel_ids, query[2])
    candidates = CHANNELS[:-1]
    def evaluate(channels):
        recovered = oracle = added = 0
        by_country = {}
        by_source = {}
        for truth_ids, base_ids, channel_ids, country in rows.values():
            ids = set(base_ids)
            for c in channels:
                ids.update(channel_ids[c])
            hits = truth_ids & ids
            recovered += len(hits)
            oracle += f05(hits, truth_ids)
            added += len(ids - base_ids)
            b = by_country.setdefault(country, [0, 0, 0.0, 0])
            b[0] += len(truth_ids); b[1] += len(hits); b[2] += f05(hits, truth_ids); b[3] += 1
            for eid in truth_ids:
                s = eid[1]; b = by_source.setdefault(s, [0, 0]); b[0] += 1; b[1] += eid in hits
        return {"retrieved_edges": recovered, "oracle": oracle/len(rows),
                "added_per_query": added/len(rows),
                "by_country": {k: {"candidate_recall": x[1]/x[0], "oracle": x[2]/x[3]}
                               for k, x in by_country.items()},
                "by_source": {k: {"candidate_recall": x[1]/x[0]} for k, x in by_source.items()}}
    full = evaluate(candidates)
    result = {"validation_queries": len(rows), "all": full,
              "without": {c: evaluate([x for x in candidates if x != c]) for c in candidates},
              "transliteration_address": evaluate(["transliteration", "address_ngrams"]),
              "transliteration_address_larger": evaluate(["transliteration", "address_ngrams", "larger_limits"]),
              "seconds": time.perf_counter()-start}
    Path("artifacts/e03_final_v2/channel_overlap.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({"all": full, "without": {c: {"marginal_edges": full["retrieved_edges"]-m["retrieved_edges"],
                  "marginal_oracle": full["oracle"]-m["oracle"]} for c, m in result["without"].items()},
                  "transliteration_address": result["transliteration_address"], "seconds": result["seconds"]}, indent=2))


if __name__ == "__main__":
    main()
