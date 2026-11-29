"""Fixed E02 split: exhaustive miss audit, residual ablations, and LightGBM validation."""
from __future__ import annotations

import argparse
import csv
import ctypes
import json
import os
import sqlite3
import time
import tracemalloc
from collections import Counter, defaultdict
from pathlib import Path

import lightgbm as lgb
import numpy as np
from rapidfuzz import fuzz

from .baseline_model import PARAMS, ROUNDS, fold_roles, score_report
from .core import detected_script, f05, sha256, views
from .fast_blocks import open_index, retrieve
from .pair_features import FEATURE_NAMES, features
from .residual import CHANNELS, RESIDUAL_FEATURE_NAMES, channel_candidates, residual_features, union, weak_reasons
from .retrieval import select_queries, selected_truth

ABBREVIATIONS = {"st": "street", "rd": "road", "ave": "avenue", "blvd": "boulevard",
                 "dr": "drive", "ln": "lane", "ste": "suite", "fl": "floor", "nagar": "ngr"}


def peak_working_set() -> int | None:
    if os.name != "nt":
        return None
    class Counters(ctypes.Structure):
        _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong),
                    ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]
    c = Counters(); c.cb = ctypes.sizeof(c)
    ctypes.windll.kernel32.GetCurrentProcess.restype = ctypes.c_void_p
    ctypes.windll.psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong]
    ok = ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.windll.kernel32.GetCurrentProcess(),
                                                   ctypes.byref(c), c.cb)
    return int(c.PeakWorkingSetSize) if ok else None


def categories(query: tuple[str, str, str], target: dict, cap_hit: bool) -> list[str]:
    qn, qa, _ = query
    tn, ta = target["name"], target["address"]
    q, t = views(qn, qa), views(tn, ta)
    qname, tname = str(q["name"]), str(t["name"])
    qaddr, taddr = str(q["address"]), str(t["address"])
    name_ratio = fuzz.ratio(qname, tname) / 100
    addr_ratio = fuzz.ratio(qaddr, taddr) / 100
    found = []
    if detected_script(qn+qa) != detected_script(tn+ta) or (
            q["translit_name"] != q["name"] or t["translit_name"] != t["name"]):
        found.append("transliteration_or_writing_script_mismatch")
    if qname and tname and .45 <= name_ratio < .90 and q["suffix_name"] != t["suffix_name"]:
        found.append("spelling_corruption")
    if qname != tname and q["name_sorted"] == t["name_sorted"]:
        found.append("token_reordering")
    if qname != tname and q["suffix_name"] == t["suffix_name"]:
        found.append("legal_suffix_variation")
    if not qa.strip() or not ta.strip() or (qaddr and taddr and (qaddr in taddr or taddr in qaddr) and qaddr != taddr):
        found.append("missing_or_partial_address")
    if any(a in qaddr.split() and b in taddr.split() or b in qaddr.split() and a in taddr.split()
           for a, b in ABBREVIATIONS.items()):
        found.append("address_abbreviation")
    qnums, tnums = set(q["numbers"]), set(t["numbers"])
    if qnums and tnums and qnums & tnums:
        found.append("strong_numeric_agreement")
    if cap_hit:
        found.append("candidate_cap_truncation")
    if name_ratio < .60 and addr_ratio >= .75:
        found.append("weak_name_but_strong_address")
    if addr_ratio < .60 and name_ratio >= .75:
        found.append("weak_address_but_strong_name")
    if not tn.strip() or not ta.strip():
        found.append("source_specific_pattern")
    return found or ["other"]


def measures(rows: dict, ids_by_query: dict[str, set[str]]) -> dict:
    edges = sum(len(r["truth"]) for r in rows.values())
    hits = sum(len(r["truth"] & ids_by_query[qid]) for qid, r in rows.items())
    oracle = sum(f05(r["truth"] & ids_by_query[qid], r["truth"]) for qid, r in rows.items()) / len(rows)
    by_country = defaultdict(lambda: [0, 0, 0.0, 0])
    by_source = defaultdict(lambda: [0, 0])
    for qid, r in rows.items():
        truth, got = r["truth"], ids_by_query[qid]
        b = by_country[r["query"][2]]
        b[0] += len(truth); b[1] += len(truth & got)
        b[2] += f05(truth & got, truth); b[3] += 1
        for eid in truth:
            s = eid[1]; by_source[s][0] += 1; by_source[s][1] += eid in got
    return {"candidate_recall": hits/edges, "candidate_oracle_macro_f05": oracle,
            "retrieved_truth_edges": hits, "truth_edges": edges,
            "by_country": {k: {"candidate_recall": v[1]/v[0] if v[0] else None,
                               "candidate_oracle_macro_f05": v[2]/v[3], "truth_edges": v[0]}
                           for k, v in sorted(by_country.items())},
            "by_source": {k: {"candidate_recall": v[1]/v[0], "truth_edges": v[0]}
                          for k, v in sorted(by_source.items())}}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("../student_resource/dataset/train"))
    ap.add_argument("--folds", type=Path, default=Path("artifacts/e00_folds/folds_seed17.tsv"))
    ap.add_argument("--blocks", type=Path, default=Path("artifacts/e02_train_blocks"))
    ap.add_argument("--lexical", type=Path, default=Path("artifacts/e01_10k/gallery.sqlite"))
    ap.add_argument("--out", type=Path, default=Path("artifacts/e03_residual"))
    ap.add_argument("--retain", type=str, default="")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    selected = select_queries(args.data, 5000, 17)
    truth = selected_truth(args.data / "train_ground_truth.tsv", set(selected))
    roles = fold_roles(args.folds, set(selected))
    blocks = open_index(args.blocks)
    lexical = sqlite3.connect(f"file:{args.lexical.resolve().as_posix()}?mode=ro", uri=True)
    baseline_model = lgb.Booster(model_file="artifacts/e02_baseline/validation_model.txt")
    rows = {}
    for qid in sorted(selected):
        if roles[qid] == "lockbox":
            continue
        query = selected[qid]
        base = retrieve(blocks, *query)
        if roles[qid] == "fold0":
            X = np.asarray([features(query, x) for x in base], dtype=np.float32)
            p = baseline_model.predict(X).tolist() if len(base) else []
            weak = weak_reasons(query, base, p)
        else:
            weak = []
        rows[qid] = {"query": query, "truth": truth[qid], "role": roles[qid],
                     "base": base, "weak": weak}
    validation = {qid: r for qid, r in rows.items() if r["role"] == "fold0"}
    base_ids = {qid: {x["entity_id"] for x in r["base"]} for qid, r in validation.items()}
    baseline = measures(validation, base_ids)
    # Audit every missed edge, even when its query is not routed to residual search.
    audit = []
    with (args.out / "missed_true_links.tsv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, delimiter="\t", lineterminator="\n")
        writer.writerow(("query_id", "target_id", "country", "source", "query_name", "query_address",
                         "target_name", "target_address", "weak_reasons", "categories"))
        for qid, r in validation.items():
            enlarged = {x["entity_id"] for x in retrieve(blocks, *r["query"], per_key=120, cap_per_source=45)} if r["truth"] - base_ids[qid] else set()
            for eid in sorted(r["truth"] - base_ids[qid]):
                target = blocks.execute("SELECT name,address,country FROM records WHERE entity_id=?", (eid,)).fetchone()
                if target is None:
                    raise ValueError(f"truth target absent from forced gallery: {eid}")
                item = {"name": target[0], "address": target[1]}
                cats = categories(r["query"], item, eid in enlarged)
                writer.writerow((qid, eid, r["query"][2], eid[1], r["query"][0], r["query"][1],
                                 item["name"], item["address"], ",".join(r["weak"]), ",".join(cats)))
                audit.append(cats)
    counts = Counter(c for cats in audit for c in cats)
    all_categories = ("transliteration_or_writing_script_mismatch", "spelling_corruption", "token_reordering",
                      "legal_suffix_variation", "missing_or_partial_address", "address_abbreviation",
                      "strong_numeric_agreement", "candidate_cap_truncation", "weak_name_but_strong_address",
                      "weak_address_but_strong_name", "source_specific_pattern", "other")
    audit_summary = {"missed_edges": len(audit), "multi_label": True,
                     "categories": {c: {"count": counts[c], "proportion": counts[c]/len(audit)} for c in all_categories}}
    (args.out / "audit_summary.json").write_text(json.dumps(audit_summary, indent=2), encoding="utf-8")
    weak_count = sum(bool(r["weak"]) for r in validation.values())
    print(f"Baseline ready; {len(validation)} validation queries, {len(audit)} misses, {weak_count} weak", flush=True)

    # Independent ablations. Only weak queries enter residual search; fallback is tried last.
    additions = {channel: {} for channel in CHANNELS}
    channel_perf = {}
    for channel in CHANNELS:
        begin = time.perf_counter()
        for qid, r in validation.items():
            if not r["weak"]:
                additions[channel][qid] = []
                continue
            if channel == "lexical_fallback" and any(
                    x["entity_id"] not in base_ids[qid] for c in CHANNELS[:-1] for x in additions[c].get(qid, [])):
                additions[channel][qid] = []
                continue
            additions[channel][qid] = channel_candidates(blocks, lexical, r["query"], channel)
        ids = {qid: base_ids[qid] | {x["entity_id"] for x in additions[channel][qid]}
               for qid in validation}
        m = measures(validation, ids)
        m.update({"added_candidates_per_query": sum(len(ids[qid]-base_ids[qid]) for qid in ids)/len(ids),
                  "true_links_recovered": m["retrieved_truth_edges"]-baseline["retrieved_truth_edges"],
                  "searched_queries": weak_count, "seconds": time.perf_counter()-begin,
                  "peak_working_set_bytes": peak_working_set()})
        channel_perf[channel] = m
        print(f"{channel}: +{m['true_links_recovered']} edges, oracle {m['candidate_oracle_macro_f05']:.6f}, {m['seconds']:.1f}s", flush=True)
    retained = [c for c in CHANNELS if c != "lexical_fallback" and
                channel_perf[c]["candidate_oracle_macro_f05"]-baseline["candidate_oracle_macro_f05"] >= .0005 and
                channel_perf[c]["added_candidates_per_query"] <= 35]
    if channel_perf["lexical_fallback"]["candidate_oracle_macro_f05"]-baseline["candidate_oracle_macro_f05"] >= .0005:
        retained.append("lexical_fallback")
    if args.retain:
        retained = args.retain.split(",")
        if not retained or any(c not in CHANNELS for c in retained) or len(set(retained)) != len(retained):
            raise ValueError("invalid --retain channel list")
    combined_ids = {qid: set(base_ids[qid]) for qid in validation}
    for channel in retained:
        for qid in validation:
            combined_ids[qid].update(x["entity_id"] for x in additions[channel][qid])
    combined = measures(validation, combined_ids)
    combined["added_candidates_per_query"] = sum(len(combined_ids[qid]-base_ids[qid]) for qid in validation)/len(validation)
    combined["true_links_recovered"] = combined["retrieved_truth_edges"]-baseline["retrieved_truth_edges"]
    combined["retained_channels"] = retained
    # Training uses the same label-free gate, with E02 model scores, for hard-negative mining.
    Xtrain, ytrain = [], []
    expanded_val = {}
    for j, (qid, r) in enumerate(rows.items(), 1):
        base = r["base"]
        if r["role"] == "fold0":
            extra = [x for c in retained for x in additions[c][qid]]
        else:
            p = baseline_model.predict(np.asarray([features(r["query"], x) for x in base], dtype=np.float32)).tolist() if base else []
            weak = weak_reasons(r["query"], base, p)
            extra = []
            if weak:
                for c in retained:
                    extra.extend(channel_candidates(blocks, lexical, r["query"], c))
        candidates = union(base, extra)
        matrix = [residual_features(r["query"], x) for x in candidates]
        if r["role"] == "fold0":
            expanded_val[qid] = {"query": r["query"], "truth": r["truth"], "candidates": candidates, "matrix": matrix}
        else:
            negatives = sorted((i for i, x in enumerate(candidates) if x["entity_id"] not in r["truth"]),
                               key=lambda i: (-matrix[i][22], candidates[i]["entity_id"]))[:50]
            keep = set(negatives) | {i for i, x in enumerate(candidates) if x["entity_id"] in r["truth"]}
            for i in keep:
                Xtrain.append(matrix[i]); ytrain.append(int(candidates[i]["entity_id"] in r["truth"]))
        if j % 1000 == 0:
            print(f"Expanded {j}/{len(rows)}", flush=True)
    model = lgb.train(PARAMS, lgb.Dataset(np.asarray(Xtrain, dtype=np.float32),
                      label=np.asarray(ytrain, dtype=np.int8),
                      feature_name=list(FEATURE_NAMES) + list(RESIDUAL_FEATURE_NAMES)), num_boost_round=ROUNDS)
    model.save_model(str(args.out / "validation_model.txt"))
    probs = {qid: model.predict(np.asarray(r["matrix"], dtype=np.float32)).tolist() if r["matrix"] else []
             for qid, r in expanded_val.items()}
    selection = max((score_report(expanded_val, probs, t/100) for t in range(1, 100)),
                    key=lambda m: (m["macro_f05"], m["threshold"]))
    selection.update({"candidate_recall": combined["candidate_recall"],
                      "candidate_oracle_macro_f05": combined["candidate_oracle_macro_f05"]})
    fixed_selection = score_report(expanded_val, probs, .70)
    metrics = {"baseline": baseline, "audit": audit_summary, "channels": channel_perf,
               "combined": combined, "retrained": selection, "retrained_fixed_e02_threshold": fixed_selection,
               "weak_validation_queries": weak_count,
               "training_positive_pairs": sum(ytrain), "training_negative_pairs": len(ytrain)-sum(ytrain),
               "runtime_seconds": time.perf_counter()-start,
               "peak_working_set_bytes": peak_working_set()}
    (args.out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    config = {"baseline_commit": "c45b160", "seed": 17, "sample_queries": 5000,
              "validation_role": "fold0", "training_roles": ["fold1", "fold2", "fold3", "fold4"],
              "lockbox_role": "excluded", "weak_thresholds": {"selection": .70, "best_probability": .85,
              "neighborhood": 12, "name_address_gap": .35, "top_margin": .15,
              "disagreement_max_probability": .98, "margin_max_probability": .95},
              "channels_tested": CHANNELS, "channels_retained": retained,
              "retention_basis": "validation leave-one-out marginal oracle; see channel_overlap.json" if args.retain else "standalone oracle and candidate cost",
              "lexical_candidate_cap_per_source": 12,
              "material_oracle_gain_minimum": .0005, "added_candidates_per_query_maximum": 35,
              "lightgbm_params": PARAMS, "boosting_rounds": ROUNDS,
              "max_hard_negatives_per_query": 50,
              "feature_names": list(FEATURE_NAMES) + list(RESIDUAL_FEATURE_NAMES),
              "fold_sha256": sha256(args.folds), "block_index_sha256": sha256(args.blocks / "blocks.sqlite"),
              "lexical_index_sha256": sha256(args.lexical), "model_sha256": sha256(args.out / "validation_model.txt"),
              "baseline_model_sha256": sha256(Path("artifacts/e02_baseline/validation_model.txt")),
              "experiment_code_sha256": sha256(Path(__file__)),
              "retrieval_code_sha256": sha256(Path(__file__).with_name("residual.py")),
              "feature_code_sha256": sha256(Path(__file__).with_name("pair_features.py")),
              "audit_sha256": sha256(args.out / "missed_true_links.tsv"),
              "metrics_sha256": sha256(args.out / "metrics.json")}
    (args.out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(json.dumps({"combined": combined, "retrained": selection, "runtime_seconds": metrics["runtime_seconds"]}, indent=2), flush=True)
    lexical.close(); blocks.close()


if __name__ == "__main__":
    main()
