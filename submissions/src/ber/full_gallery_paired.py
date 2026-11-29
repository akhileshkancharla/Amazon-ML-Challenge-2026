"""Paired grouped uncertainty for the fixed full-gallery E02/E03 comparison."""
from __future__ import annotations

import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np

from .core import f05, read_truth, sha256
from .policy_diagnose import choose, load


def run(e02: Path, e03: Path, folds: Path, truth_path: Path, out: Path) -> dict:
    a, b = load(e02), load(e03)
    if a.keys() != b.keys():
        raise ValueError("E02/E03 query coverage differs")
    truth = {qid: set(ids) for qid, ids in read_truth(truth_path) if qid in a}
    components = {}
    with folds.open(encoding="utf-8", newline="") as f:
        for qid, component, role, _, _ in csv.reader(f, delimiter="\t"):
            if qid in a:
                if role != "fold0": raise ValueError("nonvalidation query")
                components[qid] = component
    if truth.keys() != a.keys() or components.keys() != a.keys():
        raise ValueError("truth/component coverage differs")
    deltas = {}
    by_country = defaultdict(list)
    grouped = defaultdict(list)
    for qid in a:
        old = f05(set(choose(a[qid]["pairs"], .93)), truth[qid])
        new = f05(set(choose(b[qid]["pairs"], .96)), truth[qid])
        d = new - old
        deltas[qid] = d
        by_country[a[qid]["country"]].append(d)
        grouped[components[qid]].append(d)
    rng = random.Random(71)
    groups = list(grouped.values())
    boots = []
    for _ in range(2000):
        chosen = rng.choices(groups, k=len(groups))
        boots.append(sum(sum(x) for x in chosen) / sum(len(x) for x in chosen))
    result = {"queries": len(a), "components": len(groups), "paired_delta_macro_f05": sum(deltas.values()) / len(deltas),
              "component_bootstrap_seed": 71, "component_bootstrap_replicates": 2000,
              "component_bootstrap_95pct": [float(np.quantile(boots,.025)),float(np.quantile(boots,.975))],
              "positive_query_differences": sum(v>0 for v in deltas.values()),
              "negative_query_differences": sum(v<0 for v in deltas.values()),
              "unchanged_queries": sum(v==0 for v in deltas.values()),
              "by_country": {k:{"queries":len(v),"paired_delta_macro_f05":sum(v)/len(v)} for k,v in sorted(by_country.items())},
              "comparison": "E02 threshold 0.93 versus E03 threshold 0.96, both selected on this validation fold",
              "limitation": "bootstrap conditions on fixed models and reused policy-selection fold; it does not cover France shift or test labels",
              "sha256": {"e02_scored":sha256(e02),"e03_scored":sha256(e03),"folds":sha256(folds),"truth":sha256(truth_path)}}
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(result,indent=2),encoding="utf-8")
    return result


def main() -> None:
    p=argparse.ArgumentParser()
    p.add_argument("--e02",type=Path,default=Path("artifacts/full_gallery_both/e02_scored_pairs.tsv"))
    p.add_argument("--e03",type=Path,default=Path("artifacts/full_gallery_both/e03_scored_pairs.tsv"))
    p.add_argument("--folds",type=Path,default=Path("artifacts/e00_folds/folds_seed17.tsv"))
    p.add_argument("--truth",type=Path,default=Path("../student_resource/dataset/train/train_ground_truth.tsv"))
    p.add_argument("--out",type=Path,default=Path("reports/metrics/full_gallery_paired.json"))
    a=p.parse_args()
    print(json.dumps(run(a.e02,a.e03,a.folds,a.truth,a.out),indent=2))


if __name__=="__main__": main()
