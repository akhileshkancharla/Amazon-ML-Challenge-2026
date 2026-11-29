"""Materialize a selected top-k/cap policy from immutable raw retrieval rows."""
from __future__ import annotations

import argparse
import csv
import dataclasses
import json
import shutil
from itertools import zip_longest
from pathlib import Path

from .core import Config, sha256
from .evaluate import evaluate
from .retrieval import prune


def replay(parent: Path, out: Path, config: Config, scale: float, cap: int) -> dict:
    if out.exists() and any(out.iterdir()):
        raise ValueError("output directory must be empty")
    out.mkdir(parents=True, exist_ok=True)
    maxks = {"name": config.max_name_k, "address": config.max_address_k, "combined": config.max_combined_k,
             "suffix": config.max_suffix_k, "translit": config.max_translit_k, "rare": config.max_rare_k,
             "numeric": config.max_numeric_k, "exact": config.max_exact_k, "rescue": config.rescue_k}
    pairs = queries = 0
    with open(parent / "raw_candidates.jsonl", encoding="utf-8") as rf, open(parent / "query_summary.jsonl", encoding="utf-8") as sf, \
         open(out / "candidate_manifest.tsv", "w", encoding="utf-8", newline="") as mf, open(out / "query_summary.jsonl", "w", encoding="utf-8") as dest:
        writer = csv.writer(mf, delimiter="\t", lineterminator="\n")
        writer.writerow(("source1_entity_id", "candidate_entity_id", "source", "channel_membership", "channel_ranks_json", "retrieval_scores_json"))
        for rawline, summaryline in zip_longest(rf, sf):
            if rawline is None or summaryline is None:
                raise ValueError("raw and summary query counts differ")
            raw, summary = json.loads(rawline), json.loads(summaryline)
            if raw["query"] != summary["query"]:
                raise ValueError("raw and summary query mismatch")
            filtered = {}
            for eid, entry in raw["raw"].items():
                channels = {ch: info for ch, info in entry["channels"].items() if info["rank"] <= max(1, round(maxks[ch]*scale))}
                if channels:
                    filtered[eid] = {"source": entry["source"], "channels": channels}
            kept, reasons = prune(filtered, config, cap)
            for eid, entry in sorted(kept.items()):
                channels = entry["channels"]
                writer.writerow((raw["query"], eid, entry["source"], ",".join(sorted(channels)),
                                 json.dumps({k:x["rank"] for k,x in sorted(channels.items())}, separators=(",", ":")),
                                 json.dumps({k:x["score"] for k,x in sorted(channels.items())}, separators=(",", ":"))))
            summary["candidates"] = sorted(kept)
            summary["raw_count"] = len(filtered)
            summary["pruning"] = reasons
            dest.write(json.dumps(summary, separators=(",", ":")) + "\n")
            pairs += len(kept)
            queries += 1
    for filename in ("raw_candidates.jsonl", "gallery.sqlite"):
        (out / filename).hardlink_to(parent / filename)
    shutil.copy2(parent / "index.json", out / "index.json")
    result = {"parent_manifest_sha256": sha256(parent / "candidate_manifest.tsv"), "scale": scale, "cap_per_source": cap,
              "queries": queries, "candidate_pairs": pairs, "selected_config": {**dataclasses.asdict(config), "selected_topk_multiplier": scale, "selected_cap_per_source": cap},
              "candidate_manifest_sha256": sha256(out / "candidate_manifest.tsv")}
    (out / "selection.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    evaluation = evaluate(out, config)
    result["evaluation"] = evaluation["overall"]
    (out / "selection.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--parent", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--topk-multiplier", type=float, required=True)
    p.add_argument("--cap-per-source", type=int, required=True)
    a = p.parse_args()
    print(json.dumps(replay(a.parent, a.out, Config.load(a.config), a.topk_multiplier, a.cap_per_source), indent=2))


if __name__ == "__main__":
    main()
