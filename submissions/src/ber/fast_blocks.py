"""Disk-backed E01 sparse blocks for complete-gallery inference."""
from __future__ import annotations

import argparse
import json
import sqlite3
import time
from collections import defaultdict
from pathlib import Path

from .core import SOURCE_HEADER, grams, read_tsv, sha256, stable_int, views


def block_keys(name: str, address: str, country: str) -> list[tuple[str, str]]:
    v = views(name, address)
    keys: list[tuple[str, str]] = []
    def put(channel: str, value: str) -> None:
        if value:
            keys.append((channel, f"{channel}|{country}|{value}"))
    n, a = str(v["name"]), str(v["address"])
    suffix = str(v["suffix_name"])
    put("exact_name", n)
    put("exact_address", a)
    if suffix != n:
        put("suffix", suffix)
    words = sorted({w for w in suffix.split() if len(w) >= 4}, key=lambda w: (-len(w), w))
    for w in words[:2]:
        put("name_token", w)
    nums = sorted({w for w in v["numbers"] if len(w) >= 2}, key=lambda w: (-len(w), w))
    addrwords = sorted({w for w in a.split() if len(w) >= 4}, key=lambda w: (-len(w), w))
    if nums and addrwords:
        put("number_address", nums[0] + "|" + addrwords[0])
    name_grams = sorted(grams(suffix, (4,)), key=lambda g: stable_int(g))
    for g in name_grams[:2]:
        put("name_gram", g)
    return list(dict.fromkeys(keys))


def build(source: Path, out: Path, from_gallery: bool = False, dataset_kind: str = "test") -> dict:
    out.mkdir(parents=True, exist_ok=True)
    db = out / "blocks.sqlite"
    con = sqlite3.connect(db)
    con.execute("PRAGMA journal_mode=WAL")
    con.execute("PRAGMA synchronous=NORMAL")
    con.execute("PRAGMA cache_size=-65536")
    con.execute("CREATE TABLE IF NOT EXISTS records(id INTEGER PRIMARY KEY, entity_id TEXT UNIQUE, name TEXT, address TEXT, country TEXT)")
    con.execute("CREATE TABLE IF NOT EXISTS blocks(key TEXT, record_id INTEGER)")
    con.execute("CREATE TABLE IF NOT EXISTS progress(source INTEGER PRIMARY KEY, seen INTEGER, done INTEGER)")
    start = time.perf_counter()
    counts = {}
    for source_no in (2, 3):
        previous = con.execute("SELECT seen,done FROM progress WHERE source=?", (source_no,)).fetchone() or (0, 0)
        seen, done = previous
        if done:
            counts[str(source_no)] = seen
            continue
        if from_gallery:
            src = sqlite3.connect(f"file:{source.resolve().as_posix()}?mode=ro", uri=True)
            iterator = src.execute(f"SELECT entity_id,name,address,country FROM records{source_no} ORDER BY rowid")
        else:
            src = None
            if dataset_kind not in {"train", "test"}:
                raise ValueError("dataset_kind must be train or test")
            iterator = read_tsv(source / f"{dataset_kind}_source{source_no}.tsv", SOURCE_HEADER)
        for line_no, (eid, name, address, country) in enumerate(iterator, 1):
            if line_no <= seen:
                continue
            record_id = con.execute("INSERT INTO records(entity_id,name,address,country) VALUES (?,?,?,?)", (eid, name, address, country)).lastrowid
            con.executemany("INSERT INTO blocks VALUES (?,?)", ((key, record_id) for _, key in block_keys(name, address, country)))
            if line_no % 10000 == 0:
                con.execute("INSERT INTO progress VALUES (?,?,0) ON CONFLICT(source) DO UPDATE SET seen=excluded.seen", (source_no, line_no))
                con.commit()
            seen = line_no
        con.execute("INSERT INTO progress VALUES (?,?,1) ON CONFLICT(source) DO UPDATE SET seen=excluded.seen,done=1", (source_no, seen))
        con.commit()
        counts[str(source_no)] = seen
        if src is not None:
            src.close()
    con.execute("CREATE INDEX IF NOT EXISTS blocks_key ON blocks(key,record_id)")
    con.execute("CREATE INDEX IF NOT EXISTS records_entity_id ON records(entity_id)")
    con.commit()
    con.close()
    result = {"source_rows": counts, "seconds": time.perf_counter()-start, "index_bytes": db.stat().st_size,
              "source": str(source), "from_gallery": from_gallery, "dataset_kind": dataset_kind}
    (out / "index.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def open_index(out: Path) -> sqlite3.Connection:
    con = sqlite3.connect(f"file:{(out/'blocks.sqlite').resolve().as_posix()}?mode=ro", uri=True)
    con.execute("PRAGMA cache_size=-131072")
    return con


def retrieve(con: sqlite3.Connection, name: str, address: str, country: str, per_key: int = 40,
             cap_per_source: int = 20) -> list[dict]:
    hits: dict[int, dict] = {}
    keys = block_keys(name, address, country)
    for channel, key in keys:
        rows = con.execute("SELECT record_id FROM blocks WHERE key=? ORDER BY record_id LIMIT ?", (key, per_key)).fetchall()
        for rank, (record_id,) in enumerate(rows, 1):
            item = hits.setdefault(record_id, {"channels": {}})
            previous = item["channels"].get(channel)
            if previous is None or rank < previous["rank"]:
                item["channels"][channel] = {"rank": rank, "score": 1.0 / rank}
    if not hits:
        return []
    record_ids = list(hits)
    for offset in range(0, len(record_ids), 500):
        part = record_ids[offset:offset+500]
        placeholders = ",".join("?" for _ in part)
        for record_id, eid, target_name, target_address, target_country in con.execute(
            f"SELECT id,entity_id,name,address,country FROM records WHERE id IN ({placeholders})", part):
            hits[record_id].update({"entity_id": eid, "name": target_name, "address": target_address,
                                    "country": target_country, "source": int(eid[1])})
    grouped: dict[int, list[dict]] = defaultdict(list)
    for item in hits.values():
        grouped[item["source"]].append(item)
    result = []
    for source_no in (2, 3):
        ordered = sorted(grouped[source_no], key=lambda x: (-sum(1/(10+c["rank"]) for c in x["channels"].values()), x["entity_id"]))
        mandatory = {x["entity_id"] for x in ordered if any(c["rank"] <= 2 for c in x["channels"].values())}
        selected = [x for x in ordered if x["entity_id"] in mandatory]
        selected.extend(x for x in ordered if x["entity_id"] not in mandatory and len(selected) < cap_per_source)
        result.extend(selected)
    return sorted(result, key=lambda x: x["entity_id"])


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--from-gallery", action="store_true")
    p.add_argument("--dataset-kind", choices=("train", "test"), default="test")
    a = p.parse_args()
    print(json.dumps(build(a.source, a.out, a.from_gallery, a.dataset_kind), indent=2))


if __name__ == "__main__":
    main()
