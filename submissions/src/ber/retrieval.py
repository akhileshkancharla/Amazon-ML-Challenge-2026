"""Bounded-memory, disk-backed multi-view sparse retrieval and candidate manifests."""
from __future__ import annotations

import csv
import heapq
import json
import os
import sqlite3
import time
from collections import defaultdict
from pathlib import Path
from typing import Iterable

from .core import Config, SOURCE_HEADER, detected_script, grams, norm, read_truth, read_tsv, sha256, stable_int, views

CHANNELS = ("name", "address", "combined", "suffix", "translit", "rare", "numeric", "exact", "rescue")


def select_queries(data: Path, count: int, seed: int) -> dict[str, tuple[str, str, str]]:
    heap: list[tuple[int, str, str, str, str]] = []
    for qid, name, address, country in read_tsv(data / "train_source1.tsv", SOURCE_HEADER):
        key = -stable_int(qid, seed)
        item = (key, qid, name, address, country)
        if len(heap) < count:
            heapq.heappush(heap, item)
        elif key > heap[0][0]:
            heapq.heapreplace(heap, item)
    return {qid: (name, address, country) for _, qid, name, address, country in sorted(heap, key=lambda x: x[1])}


def selected_truth(path: Path, selected: set[str]) -> dict[str, set[str]]:
    result = {}
    for qid, ids in read_truth(path):
        if qid in selected:
            result[qid] = set(ids)
    if result.keys() != selected:
        raise ValueError("selected queries missing truth")
    return result


def _tokens(text: str, prefix: str) -> list[str]:
    return [prefix + x.encode("utf-8").hex() for x in text.split() if len(x) >= 3]


def _gram_text(text: str) -> str:
    return " ".join(grams(text))


def _fts_fields(v: dict) -> tuple[str, ...]:
    return (
        _gram_text(str(v["name"])), _gram_text(str(v["address"])),
        " ".join(_tokens(str(v["name"]), "n") + _tokens(str(v["address"]), "a")),
        _gram_text(str(v["suffix_name"])),
        _gram_text(str(v["translit_name"])) + " " + _gram_text(str(v["translit_address"])),
        " ".join(_tokens(str(v["name"]), "n") + _tokens(str(v["address"]), "a")),
        " ".join("d" + n for n in v["numbers"]),
    )


def build_index(data: Path, out: Path, config: Config, forced: set[str]) -> dict:
    """Sample by stable hash, always include selected truth targets; resumable per row."""
    out.mkdir(parents=True, exist_ok=True)
    dbpath = out / "gallery.sqlite"
    con = sqlite3.connect(dbpath)
    con.execute("PRAGMA journal_mode=WAL")
    con.execute("PRAGMA synchronous=NORMAL")
    con.execute("PRAGMA temp_store=FILE")
    con.execute("PRAGMA cache_size=-65536")
    con.execute("CREATE TABLE IF NOT EXISTS progress(source INTEGER PRIMARY KEY, rows_seen INTEGER, rows_indexed INTEGER, complete INTEGER)")
    counts = {}
    start = time.perf_counter()
    for source in (2, 3):
        r, f = f"records{source}", f"fts{source}"
        con.execute(f"CREATE TABLE IF NOT EXISTS {r}(rowid INTEGER PRIMARY KEY, entity_id TEXT UNIQUE, name TEXT, address TEXT, country TEXT, name_key TEXT, address_key TEXT, suffix_key TEXT, translit_key TEXT, numeric_key TEXT)")
        con.execute(f"CREATE VIRTUAL TABLE IF NOT EXISTS {f} USING fts5(namegrams,addrgrams,combined,suffixgrams,translitgrams,rarewords,numericwords,content='')")
        previous = con.execute("SELECT rows_seen,rows_indexed,complete FROM progress WHERE source=?", (source,)).fetchone() or (0, 0, 0)
        if previous[2]:
            counts[str(source)] = {"seen": previous[0], "indexed": previous[1]}
            continue
        seen, indexed = previous[:2]
        file = data / f"train_source{source}.tsv"
        for line_no, (eid, name, address, country) in enumerate(read_tsv(file, SOURCE_HEADER), 1):
            if line_no <= seen:
                continue
            if eid not in forced and stable_int(eid, config.seed) / 2**64 >= config.gallery_fraction:
                seen = line_no
                continue
            v = views(name, address)
            numeric_key = "|".join(v["numbers"])
            cursor = con.execute(f"INSERT INTO {r}(entity_id,name,address,country,name_key,address_key,suffix_key,translit_key,numeric_key) VALUES (?,?,?,?,?,?,?,?,?)",
                                 (eid, name, address, country, v["name"], v["address"], v["suffix_name"], v["translit_name"], numeric_key))
            con.execute(f"INSERT INTO {f}(rowid,namegrams,addrgrams,combined,suffixgrams,translitgrams,rarewords,numericwords) VALUES (?,?,?,?,?,?,?,?)", (cursor.lastrowid, *_fts_fields(v)))
            indexed += 1
            seen = line_no
            if indexed % 5000 == 0:
                con.execute("INSERT INTO progress VALUES (?,?,?,0) ON CONFLICT(source) DO UPDATE SET rows_seen=excluded.rows_seen,rows_indexed=excluded.rows_indexed", (source, seen, indexed))
                con.commit()
        con.execute("INSERT INTO progress VALUES (?,?,?,1) ON CONFLICT(source) DO UPDATE SET rows_seen=excluded.rows_seen,rows_indexed=excluded.rows_indexed,complete=1", (source, seen, indexed))
        con.commit()
        for col in ("name_key", "address_key", "suffix_key", "numeric_key"):
            con.execute(f"CREATE INDEX IF NOT EXISTS ix_{source}_{col} ON {r}(country,{col})")
        con.commit()
        counts[str(source)] = {"seen": seen, "indexed": indexed}
    con.close()
    result = {"gallery": counts, "seconds": time.perf_counter() - start, "disk_bytes": dbpath.stat().st_size,
              "gallery_fraction": config.gallery_fraction, "forced_truth_targets": len(forced)}
    (out / "index.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def _terms(v: dict, channel: str, maximum: int) -> list[str]:
    if channel == "name":
        tokens = list(grams(str(v["name"]), (4, 5)))
    elif channel == "address":
        tokens = list(grams(str(v["address"]), (4, 5)))
    elif channel == "suffix":
        tokens = list(grams(str(v["suffix_name"]), (4, 5)))
    elif channel == "translit":
        tokens = list(grams(str(v["translit_name"]), (4, 5))) + list(grams(str(v["translit_address"]), (5,)))
    elif channel == "combined":
        tokens = _tokens(str(v["name"]), "n") + _tokens(str(v["address"]), "a")
    elif channel == "numeric":
        tokens = ["d" + x for x in v["numbers"]]
    else:
        tokens = _tokens(str(v["name"]), "n") + _tokens(str(v["address"]), "a")
    # Spread terms across long fields; retain stable order and avoid a huge OR query.
    tokens = sorted(set(tokens))
    if len(tokens) > maximum:
        tokens = [tokens[int(i * (len(tokens)-1) / (maximum-1))] for i in range(maximum)]
    return tokens


def _search(con: sqlite3.Connection, source: int, channel: str, terms: list[str], country: str | None, k: int, gram_pairing: bool = False) -> list[tuple[str, float]]:
    if not terms or k <= 0:
        return []
    f, r = f"fts{source}", f"records{source}"
    column = {"name": "namegrams", "address": "addrgrams", "combined": "combined", "suffix": "suffixgrams", "translit": "translitgrams", "rare": "rarewords", "numeric": "numericwords", "rescue": "namegrams"}[channel]
    if gram_pairing and channel in {"name", "address", "suffix", "translit", "rescue"} and len(terms) >= 4:
        pairs = [f"({terms[i]} AND {terms[i+1]})" for i in range(0, len(terms)-1, 2)]
        expression = f"{column}: (" + " OR ".join(pairs) + ")"
    else:
        expression = f"{column}: (" + " OR ".join(terms) + ")"
    country_sql = "AND r.country=?" if country is not None else ""
    args = (expression, country, k) if country is not None else (expression, k)
    rows = con.execute(f"SELECT r.entity_id,bm25({f}) FROM {f} JOIN {r} r ON r.rowid={f}.rowid WHERE {f} MATCH ? {country_sql} ORDER BY bm25({f}),r.entity_id LIMIT ?", args).fetchall()
    return [(eid, -score) for eid, score in rows]


def _numeric_block(con: sqlite3.Connection, source: int, v: dict, country: str, k: int) -> list[tuple[str, float]]:
    nums = sorted({"d"+x for x in v["numbers"] if len(x) >= 2}, key=lambda x: (-len(x), x))[:4]
    words = sorted(set(_tokens(str(v["name"]), "n") + _tokens(str(v["address"]), "a")), key=lambda x: (-len(x), x))[:8]
    if not nums or not words:
        return []
    f, r = f"fts{source}", f"records{source}"
    expression = "numericwords: (" + " OR ".join(nums) + ") AND rarewords: (" + " OR ".join(words) + ")"
    rows = con.execute(f"SELECT r.entity_id,bm25({f}) FROM {f} JOIN {r} r ON r.rowid={f}.rowid WHERE {f} MATCH ? AND r.country=? ORDER BY bm25({f}),r.entity_id LIMIT ?", (expression, country, k)).fetchall()
    return [(eid, -score) for eid, score in rows]


def _exact(con: sqlite3.Connection, source: int, key: str, value: str, country: str, k: int) -> list[tuple[str, float]]:
    if not value:
        return []
    r = f"records{source}"
    return [(eid, 1.0) for (eid,) in con.execute(f"SELECT entity_id FROM {r} WHERE country=? AND {key}=? ORDER BY entity_id LIMIT ?", (country, value, k))]


def candidates_for(con: sqlite3.Connection, name: str, address: str, country: str, config: Config) -> tuple[dict[str, dict], dict]:
    v = views(name, address)
    result: dict[str, dict] = {}
    attempted = {}
    for source in (2, 3):
        maxks = {"name": config.max_name_k, "address": config.max_address_k, "combined": config.max_combined_k,
                 "suffix": config.max_suffix_k, "translit": config.max_translit_k, "rare": config.max_rare_k,
                 "numeric": config.max_numeric_k, "exact": config.max_exact_k, "rescue": config.rescue_k}
        for channel in CHANNELS:
            k = maxks[channel]
            if channel == "exact":
                hits = _exact(con, source, "name_key", str(v["name"]), country, k) + _exact(con, source, "address_key", str(v["address"]), country, k)
                hits = hits[:k]
            elif channel == "rare":
                words = _tokens(str(v["name"]), "n") + _tokens(str(v["address"]), "a")
                # Longest tokens are usually most selective; query their intersection.
                words = sorted(set(words), key=lambda x: (-len(x), x))[:2]
                hits = _search(con, source, channel, words, country, k)
            elif channel == "numeric":
                hits = _numeric_block(con, source, v, country, k)
            else:
                terms = _terms(v, "name" if channel == "rescue" else channel, config.max_query_grams)
                hits = _search(con, source, channel, terms, None if channel == "rescue" else country, k, config.gram_pairing)
            attempted[f"S{source}:{channel}"] = len(hits)
            for rank, (eid, score) in enumerate(hits, 1):
                row = result.setdefault(eid, {"source": source, "channels": {}})
                old = row["channels"].get(channel)
                if old is None or rank < old["rank"]:
                    row["channels"][channel] = {"rank": rank, "score": round(score, 6)}
    return result, attempted


def prune(raw: dict[str, dict], config: Config, cap: int | None = None) -> tuple[dict[str, dict], dict]:
    cap = config.total_cap_per_source if cap is None else cap
    kept = {}
    reasons = defaultdict(int)
    for source in (2, 3):
        part = {eid: row for eid, row in raw.items() if row["source"] == source}
        mandatory = {eid for eid, row in part.items() if any(x["rank"] <= config.preserve_top for x in row["channels"].values())}
        if len(mandatory) > cap:
            # Preserve every channel guarantee and log explicit cap overflow.
            reasons[f"S{source}:mandatory_spill"] += len(mandatory) - cap
        ranking = sorted(part, key=lambda eid: (-sum(1 / (60 + x["rank"]) for x in part[eid]["channels"].values()), eid))
        budget = max(cap, len(mandatory)) - len(mandatory)
        chosen = mandatory | set(eid for eid in ranking if eid not in mandatory) if budget >= len(part)-len(mandatory) else mandatory | set([eid for eid in ranking if eid not in mandatory][:budget])
        for eid in chosen:
            kept[eid] = part[eid]
        reasons[f"S{source}:cap_pruned"] += len(part) - len(chosen)
    return kept, dict(reasons)


def write_candidates(out: Path, data: Path, config: Config, queries: dict[str, tuple[str, str, str]], truth: dict[str, set[str]], gallery_path: Path | None = None) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(f"file:{(gallery_path or out / 'gallery.sqlite').resolve().as_posix()}?mode=ro", uri=True)
    con.execute("PRAGMA temp_store=FILE")
    start = time.perf_counter()
    manifest = out / "candidate_manifest.tsv"
    query_summary = out / "query_summary.jsonl"
    raw_path = out / "raw_candidates.jsonl"
    n_pairs = 0
    with open(manifest, "w", encoding="utf-8", newline="") as mf, open(query_summary, "w", encoding="utf-8") as sf, open(raw_path, "w", encoding="utf-8") as rf:
        writer = csv.writer(mf, delimiter="\t", lineterminator="\n")
        writer.writerow(("source1_entity_id", "candidate_entity_id", "source", "channel_membership", "channel_ranks_json", "retrieval_scores_json"))
        for j, (qid, (name, address, country)) in enumerate(sorted(queries.items())):
            raw, attempted = candidates_for(con, name, address, country, config)
            rf.write(json.dumps({"query": qid, "raw": raw}, separators=(",", ":")) + "\n")
            kept, reasons = prune(raw, config)
            for eid, row in sorted(kept.items()):
                ch = row["channels"]
                writer.writerow((qid, eid, row["source"], ",".join(sorted(ch)),
                                 json.dumps({k: x["rank"] for k, x in sorted(ch.items())}, separators=(",", ":")),
                                 json.dumps({k: x["score"] for k, x in sorted(ch.items())}, separators=(",", ":"))))
            n_pairs += len(kept)
            sf.write(json.dumps({"query": qid, "country": country, "script": detected_script(name+address),
                                 "missing_name": not bool(name.strip()), "missing_address": not bool(address.strip()),
                                 "truth": sorted(truth[qid]), "candidates": sorted(kept), "raw_count": len(raw),
                                 "attempted": attempted, "pruning": reasons}, separators=(",", ":")) + "\n")
            if (j + 1) % 1000 == 0:
                mf.flush(); sf.flush()
    con.close()
    result = {"queries": len(queries), "candidate_pairs": n_pairs, "seconds": time.perf_counter()-start,
              "manifest_sha256": sha256(manifest), "summary_sha256": sha256(query_summary),
              "raw_sha256": sha256(raw_path), "raw_bytes": raw_path.stat().st_size,
              "manifest_bytes": manifest.stat().st_size, "summary_bytes": query_summary.stat().st_size}
    (out / "retrieval.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result
