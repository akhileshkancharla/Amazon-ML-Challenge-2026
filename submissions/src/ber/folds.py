"""Disk-backed edge grouping and deterministic component-safe folds."""
from __future__ import annotations

import array
import csv
import json
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path

from .core import Config, SOURCE_HEADER, norm, read_truth, read_tsv, sha256, stable_int


def make_folds(data: Path, out: Path, config: Config, seeds: tuple[int, ...] = (17, 43)) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    dbpath = out / "fold_work.sqlite"
    con = sqlite3.connect(dbpath)
    con.execute("PRAGMA journal_mode=OFF")
    con.execute("PRAGMA synchronous=OFF")
    con.execute("PRAGMA temp_store=FILE")
    if con.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='edges'").fetchone():
        raise ValueError("unfinished fold_work.sqlite exists; move it aside before a fresh build")
    con.execute("CREATE TABLE edges(target TEXT NOT NULL, q INTEGER NOT NULL)")
    con.execute("CREATE TABLE signatures(sig TEXT NOT NULL, q INTEGER NOT NULL)")
    qids: list[str] = []
    countries: list[str] = []
    qmap: dict[str, int] = {}
    parent = array.array("I")
    size = array.array("I")
    for qid, name, address, country in read_tsv(data / "train_source1.tsv", SOURCE_HEADER):
        if not qid.startswith("S1-") or qid in qmap:
            raise ValueError(f"duplicate or invalid S1 ID {qid}")
        i = len(qids)
        qmap[qid] = i
        qids.append(qid)
        countries.append(country)
        parent.append(i)
        size.append(1)
        sig = "\x1f".join((norm(name), norm(address), norm(country)))
        if name.strip() and address.strip():
            con.execute("INSERT INTO signatures VALUES (?,?)", (sig, i))
        if i % 100000 == 0:
            con.commit()
    con.commit()

    def root(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        a, b = root(a), root(b)
        if a == b:
            return
        if size[a] < size[b]:
            a, b = b, a
        parent[b] = a
        size[a] += size[b]

    cardinality = array.array("B", [255]) * len(qids)
    seen = bytearray(len(qids))
    edge_count = 0
    for qid, targets in read_truth(data / "train_ground_truth.tsv"):
        if qid not in qmap:
            raise ValueError(f"truth query unknown: {qid}")
        i = qmap[qid]
        if seen[i]:
            raise ValueError(f"duplicate truth query: {qid}")
        seen[i] = 1
        cardinality[i] = min(len(targets), 254)
        con.executemany("INSERT INTO edges VALUES (?,?)", ((target, i) for target in targets))
        edge_count += len(targets)
        if edge_count % 100000 < len(targets):
            con.commit()
    if sum(seen) != len(qids):
        raise ValueError("truth does not cover every S1 record")
    con.commit()
    con.execute("CREATE INDEX edges_target ON edges(target)")
    con.execute("CREATE INDEX signatures_sig ON signatures(sig)")
    con.commit()
    grouped_duplicates = {}
    for table, key in (("edges", "target"), ("signatures", "sig")):
        last, first = None, None
        duplicate_count = 0
        for value, i in con.execute(f"SELECT {key},q FROM {table} ORDER BY {key},q"):
            if value == last:
                union(first, i)
                duplicate_count += 1
            else:
                last, first = value, i
        grouped_duplicates[table] = duplicate_count
    leakage = {}
    for table, key in (("edges", "target"), ("signatures", "sig")):
        last, first_root, bad = None, None, 0
        for value, i in con.execute(f"SELECT {key},q FROM {table} ORDER BY {key},q"):
            this_root = root(i)
            if value == last and this_root != first_root:
                bad += 1
            elif value != last:
                last, first_root = value, this_root
        leakage[table] = bad
    if any(leakage.values()):
        raise AssertionError(f"component leakage: {leakage}")
    canonical: dict[int, str] = {}
    for i, qid in enumerate(qids):
        r = root(i)
        if r not in canonical or qid < canonical[r]:
            canonical[r] = qid
    component_count = len(canonical)
    stats: dict[str, dict] = {}
    for seed in seeds:
        filename = out / f"folds_seed{seed}.tsv"
        counts: dict[str, Counter] = defaultdict(Counter)
        assigned: dict[int, str] = {}
        with open(filename, "w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f, delimiter="\t", lineterminator="\n")
            writer.writerow(("source1_entity_id", "component_id", "role", "country", "truth_cardinality"))
            for i, qid in enumerate(qids):
                r = root(i)
                if r not in assigned:
                    cid = canonical[r]
                    u = stable_int(cid, config.lockbox_seed) / 2**64
                    assigned[r] = "lockbox" if u < config.lockbox_fraction else f"fold{stable_int(cid, seed) % config.folds}"
                role = assigned[r]
                writer.writerow((qid, canonical[r], role, countries[i], cardinality[i]))
                bucket = "0" if cardinality[i] == 0 else "1" if cardinality[i] == 1 else "2" if cardinality[i] == 2 else "3-4" if cardinality[i] < 5 else "5+"
                counts[role]["queries"] += 1
                counts[role][f"country:{countries[i]}"] += 1
                counts[role][f"cardinality:{bucket}"] += 1
        # Every positive edge and duplicate reference signature was unioned before assignment.
        stats[str(seed)] = {"manifest": str(filename), "sha256": sha256(filename), "roles": {k: dict(v) for k, v in counts.items()}, "components": component_count}
    con.close()
    dbpath.unlink()
    result = {"queries": len(qids), "edges": edge_count, "components": component_count,
              "grouped_duplicate_rows": grouped_duplicates, "component_leakage_checks": leakage, "seeds": stats,
              "source1_sha256": sha256(data / "train_source1.tsv"), "truth_sha256": sha256(data / "train_ground_truth.tsv")}
    (out / "folds.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result
