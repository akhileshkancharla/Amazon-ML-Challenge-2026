"""Join locally saved missed-link samples to their supplied query text."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .core import SOURCE_HEADER, read_tsv


def enrich(data: Path, run: Path) -> dict:
    path = run / "missed_links.json"
    rows = json.loads(path.read_text(encoding="utf-8"))
    ids = {x["query"] for x in rows}
    queries = {}
    for qid, name, address, country in read_tsv(data / "train_source1.tsv", SOURCE_HEADER):
        if qid in ids:
            queries[qid] = {"name": name, "address": address, "country": country}
    if queries.keys() != ids:
        raise ValueError("a missed-link query is absent from source1")
    for row in rows:
        row["query_record"] = queries[row["query"]]
    out = run / "missed_links_detailed.json"
    out.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"samples": len(rows), "queries": len(queries), "path": str(out)}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--run", type=Path, required=True)
    a = p.parse_args()
    print(json.dumps(enrich(a.data, a.run), indent=2))


if __name__ == "__main__":
    main()
