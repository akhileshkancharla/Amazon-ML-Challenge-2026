"""Resumable full-gallery FTS5 index for retained E03 residual channels."""
from __future__ import annotations

import argparse
import json
import re
import sqlite3
import time
from pathlib import Path

from .core import SOURCE_HEADER, grams, norm, read_tsv, transliterate
from .retrieval import _tokens


def fields(name: str, address: str) -> tuple[str,...]:
    # These are the exact fields from views(), computed without its unused
    # sorted, suffix, and accent-normalized views on every gallery record.
    n,a=norm(name),norm(address)
    address_grams=" ".join(grams(a,(4,5)))
    translit_grams=" ".join(grams(transliterate(name),(4,5)))+" "+" ".join(grams(transliterate(address),(5,)))
    rare_words=" ".join(_tokens(n,"n")+_tokens(a,"a"))
    numeric_words=" ".join("d"+n for n in re.findall(r"\d+",n+" "+a))
    return ("",address_grams,"","",translit_grams,rare_words,numeric_words)


def build(data:Path,out:Path,dataset_kind:str="train")->dict:
    if dataset_kind not in {"train","test"}:
        raise ValueError("dataset_kind must be train or test")
    out.mkdir(parents=True,exist_ok=True)
    db=out/"gallery.sqlite"
    con=sqlite3.connect(db)
    con.execute("PRAGMA journal_mode=WAL")
    con.execute("PRAGMA synchronous=NORMAL")
    con.execute("PRAGMA cache_size=-65536")
    con.execute("CREATE TABLE IF NOT EXISTS progress(source INTEGER PRIMARY KEY,seen INTEGER,done INTEGER)")
    start=time.perf_counter()
    counts={}
    for source in (2,3):
        r,f=f"records{source}",f"fts{source}"
        con.execute(f"CREATE TABLE IF NOT EXISTS {r}(rowid INTEGER PRIMARY KEY,entity_id TEXT UNIQUE,country TEXT)")
        con.execute(f"CREATE VIRTUAL TABLE IF NOT EXISTS {f} USING fts5(namegrams,addrgrams,combined,suffixgrams,translitgrams,rarewords,numericwords,content='')")
        # Bulk loading millions of rows with FTS5's default incremental merges
        # makes later inserts progressively slower. Keep segments separate until
        # the complete, resumable load has finished.
        con.execute(f"INSERT INTO {f}({f},rank) VALUES ('automerge',0)")
        con.execute(f"INSERT INTO {f}({f},rank) VALUES ('crisismerge',256)")
        seen,done=con.execute("SELECT seen,done FROM progress WHERE source=?",(source,)).fetchone() or (0,0)
        if done:
            counts[str(source)]=seen
            continue
        for line_no,(eid,name,address,country) in enumerate(read_tsv(data/f"{dataset_kind}_source{source}.tsv",SOURCE_HEADER),1):
            if line_no<=seen:
                continue
            rowid=con.execute(f"INSERT INTO {r}(entity_id,country) VALUES (?,?)",(eid,country)).lastrowid
            con.execute(f"INSERT INTO {f}(rowid,namegrams,addrgrams,combined,suffixgrams,translitgrams,rarewords,numericwords) VALUES (?,?,?,?,?,?,?,?)",
                        (rowid,*fields(name,address)))
            seen=line_no
            if line_no%5000==0:
                con.execute("INSERT INTO progress VALUES (?,?,0) ON CONFLICT(source) DO UPDATE SET seen=excluded.seen",(source,seen))
                con.commit()
                if line_no%250000==0:
                    print(f"S{source}: {line_no:,} indexed in {time.perf_counter()-start:.1f}s",flush=True)
        con.execute("INSERT INTO progress VALUES (?,?,1) ON CONFLICT(source) DO UPDATE SET seen=excluded.seen,done=1",(source,seen))
        con.commit()
        counts[str(source)]=seen
    con.close()
    result={"source_rows":counts,"seconds":time.perf_counter()-start,"disk_bytes":db.stat().st_size,
            "no_forced_targets":True,"fields":"retained E03 channels only","dataset_kind":dataset_kind}
    (out/"index.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    return result


def main()->None:
    p=argparse.ArgumentParser()
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--dataset-kind",choices=("train","test"),default="train")
    a=p.parse_args()
    print(json.dumps(build(a.data,a.out,a.dataset_kind),indent=2))


if __name__=="__main__":
    main()
