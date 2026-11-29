"""Measure label-free weak-query routing gains on the saved full-gallery fold."""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

from .core import views
from .fast_blocks import open_index
from .retrieval import select_queries


def load_scores(path: Path) -> dict[str, dict]:
    rows = defaultdict(lambda: {"items": [], "truth_count": None, "country": None})
    with path.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            record = rows[row["query_id"]]
            record["truth_count"] = int(row["truth_count"])
            record["country"] = row["country"]
            if row["candidate_id"]:
                record["items"].append((row["candidate_id"], float(row["score"]), int(row["is_true"]),
                                        float(row["name_ratio"]), float(row["address_ratio"])))
    return rows


def utility(items: list[tuple], truth_count: int, threshold: float) -> float:
    chosen = [r for r in items if r[1] >= threshold]
    tp = sum(r[2] for r in chosen)
    if truth_count == 0 and not chosen:
        return 1.0
    fp = len(chosen) - tp
    denom = tp + 0.25 * truth_count + fp
    return 1.25 * tp / denom if denom else 0.0


def analyze(work: Path, train_blocks: Path, out: Path, scores: Path | None = None) -> dict:
    base = load_scores(work / "e02_scored_pairs.tsv")
    hybrid = load_scores(scores or work / "hybrid_scored_pairs.tsv")
    reasons = {}
    with (work / "weak_queries.tsv").open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            reasons[row["query_id"]] = set(row["weak_reasons"].split(",")) if row["weak_reasons"] else set()
    if base.keys() != hybrid.keys() or base.keys() != reasons.keys() or len(base) != 893:
        raise ValueError("full-gallery query sets changed")
    blocks = open_index(train_blocks)
    queries = select_queries(Path("../student_resource/dataset/train"), 5000, 17)
    target_cache = {}
    rows = []
    try:
        for qid in sorted(base):
            b, h = base[qid], hybrid[qid]
            if b["truth_count"] != h["truth_count"]:
                raise ValueError(f"truth count differs for {qid}")
            ordered = sorted(b["items"], key=lambda item: -item[1])
            best = ordered[0][1] if ordered else 0.0
            margin = best - ordered[1][1] if len(ordered) > 1 else 1.0
            flags = reasons[qid]
            numeric_shared = False
            if ordered and flags:
                # Numeric evidence for the best candidate is computed from the
                # same available fields at validation and test inference.
                eid = ordered[0][0]
                if eid not in target_cache:
                    target_cache[eid] = blocks.execute("SELECT name,address FROM records WHERE entity_id=?", (eid,)).fetchone()
                target = target_cache[eid]
                if target:
                    q = queries[qid]
                    numeric_shared = bool(set(views(q[0],q[1])["numbers"]) & set(views(*target)["numbers"]))
            tags = set(flags)
            query=queries[qid]
            if any(len(x)>=2 for x in views("",query[1])["numbers"]): tags.add("address_numeric")
            country = b["country"]
            if country == "India": tags.add("india")
            elif country == "US": tags.add("us")
            if best < .70: tags.add("best_lt_070")
            elif best < .85: tags.add("best_070_085")
            elif best < .93: tags.add("best_085_093")
            elif best < .98: tags.add("best_093_098")
            else: tags.add("best_ge_098")
            if margin < .05: tags.add("margin_lt_005")
            elif margin < .15: tags.add("margin_005_015")
            if len(b["items"]) < 12: tags.add("candidates_lt_12")
            elif len(b["items"]) < 25: tags.add("candidates_12_24")
            else: tags.add("candidates_ge_25")
            if numeric_shared: tags.add("best_numeric_shared")
            eb = utility(b["items"], b["truth_count"], .93)
            eh = utility(h["items"], h["truth_count"], .96) if flags else eb
            rows.append({"query_id": qid, "country": country, "weak": bool(flags), "tags": sorted(tags),
                         "e02_f05": eb, "hybrid_f05": eh, "gain": eh-eb,
                         "candidate_count": len(b["items"]), "best_score": best, "margin": margin,
                         "truth_count": b["truth_count"]})
    finally:
        blocks.close()
    groups = {}
    all_tags = sorted({tag for row in rows for tag in row["tags"]})
    for tag in all_tags:
        selected = [row for row in rows if tag in row["tags"] and row["weak"]]
        if selected:
            groups[tag] = {"queries": len(selected), "gain_sum": sum(r["gain"] for r in selected),
                           "gain_per_query": sum(r["gain"] for r in selected)/len(selected),
                           "improved": sum(r["gain"] > 0 for r in selected),
                           "worsened": sum(r["gain"] < 0 for r in selected)}
    combinations = {}
    combinations_to_test = [
        ("india", "no_selected_matches"), ("india", "name_address_disagreement"),
        ("india", "non_latin_script"), ("india", "best_lt_070"),
        ("non_latin_script", "no_selected_matches"),
        ("small_neighborhood", "no_selected_matches"),
        ("name_address_disagreement", "best_093_098"),
        ("low_best_second_margin", "india"),
    ]
    for pair in combinations_to_test:
        selected = [row for row in rows if row["weak"] and set(pair) <= set(row["tags"])]
        if selected:
            combinations["&".join(pair)] = {"queries": len(selected),
                "gain_sum": sum(r["gain"] for r in selected),
                "gain_per_query": sum(r["gain"] for r in selected)/len(selected)}
    weak = [row for row in rows if row["weak"]]
    # Fixed rule curves use only observable tags, never individual outcomes.
    rules = {
        "all_weak": lambda r: True,
        "india": lambda r: "india" in r["tags"],
        "no_selected": lambda r: "no_selected_matches" in r["tags"],
        "non_latin": lambda r: "non_latin_script" in r["tags"],
        "india_or_non_latin": lambda r: "india" in r["tags"] or "non_latin_script" in r["tags"],
        "low_best_or_non_latin": lambda r: "low_best_probability" in r["tags"] or "non_latin_script" in r["tags"],
        "india_low_best_or_non_latin": lambda r: ("india" in r["tags"] and "low_best_probability" in r["tags"]) or "non_latin_script" in r["tags"],
        "india_low_best_numeric": lambda r: {"india","low_best_probability","address_numeric"} <= set(r["tags"]),
        "low_best_numeric": lambda r: {"low_best_probability","address_numeric"} <= set(r["tags"]),
        "no_selected_numeric": lambda r: {"no_selected_matches","address_numeric"} <= set(r["tags"]),
        "india_no_selected_numeric": lambda r: {"india","no_selected_matches","address_numeric"} <= set(r["tags"]),
    }
    curves = {}
    for name, predicate in rules.items():
        selected = [r for r in weak if predicate(r)]
        gain = sum(r["gain"] for r in selected)
        curves[name] = {"validation_weak_queries": len(selected), "fraction_of_weak": len(selected)/len(weak),
                        "macro_gain": gain/len(rows), "gain_per_routed_query": gain/len(selected) if selected else 0,
                        "selected_query_ids_for_audit": [r["query_id"] for r in selected]}
    result = {"queries": len(rows), "weak_queries": len(weak), "baseline_macro_f05": sum(r["e02_f05"] for r in rows)/len(rows),
              "groups": groups, "combinations": combinations, "curves": curves, "per_query": rows}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--work", type=Path, default=Path("artifacts/full_gallery_both"))
    p.add_argument("--blocks", type=Path, default=Path("artifacts/e02_full_train_blocks"))
    p.add_argument("--out", type=Path, default=Path("artifacts/e03_priority/validation_routes.json"))
    p.add_argument("--scores",type=Path)
    a = p.parse_args()
    result = analyze(a.work, a.blocks, a.out,a.scores)
    print(json.dumps({"queries": result["queries"], "weak_queries": result["weak_queries"],
                      "baseline_macro_f05": result["baseline_macro_f05"],
                      "groups": result["groups"], "combinations": result["combinations"],
                      "curves": {k:{x:v for x,v in d.items() if x!="selected_query_ids_for_audit"} for k,d in result["curves"].items()}}, indent=2))


if __name__ == "__main__":
    main()
