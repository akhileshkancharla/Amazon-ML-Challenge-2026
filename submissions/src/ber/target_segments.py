"""Secondary-record script and missing-field edge recall from saved candidates."""
from __future__ import annotations

import argparse
import json
import sqlite3
from collections import defaultdict
from pathlib import Path

from .core import detected_script, sha256


def evaluate_target_segments(out: Path) -> dict:
    con = sqlite3.connect(out / "gallery.sqlite")
    buckets = defaultdict(lambda: {"truth_edges": 0, "retrieved_edges": 0})
    missing_from_gallery = 0
    with open(out / "query_summary.jsonl", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            chosen = set(row["candidates"])
            for target in row["truth"]:
                source = int(target[1])
                found = con.execute(f"SELECT name,address,country FROM records{source} WHERE entity_id=?", (target,)).fetchone()
                if found is None:
                    missing_from_gallery += 1
                    continue
                name, address, country = found
                segments = (f"source:{source}", f"country:{country}", f"target_name_script:{detected_script(name)}",
                            f"target_address_script:{detected_script(address)}", f"target_missing_name:{not bool(name.strip())}",
                            f"target_missing_address:{not bool(address.strip())}")
                for segment in segments:
                    buckets[segment]["truth_edges"] += 1
                    buckets[segment]["retrieved_edges"] += target in chosen
    con.close()
    result = {"missing_truth_targets_from_gallery": missing_from_gallery,
              "segments": {key: {**v, "edge_recall": v["retrieved_edges"]/v["truth_edges"]} for key,v in sorted(buckets.items())},
              "summary_sha256": sha256(out / "query_summary.jsonl")}
    (out / "target_segments.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    print(json.dumps(evaluate_target_segments(a.out), indent=2))


if __name__ == "__main__":
    main()
