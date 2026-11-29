"""Cached, batched residual retrieval with explicit optional numeric narrowing."""
from __future__ import annotations

import sqlite3
from functools import lru_cache
from pathlib import Path
from rapidfuzz import fuzz
from .pair_features import cached_views,features
from .retrieval import _numeric_block
from .residual import CHANNELS


def connect(path: Path) -> sqlite3.Connection:
    wal=Path(str(path)+"-wal")
    if wal.exists() and wal.stat().st_size:
        raise ValueError("immutable reading requires a fully checkpointed index")
    con = sqlite3.connect(f"file:{path.resolve().as_posix()}?mode=ro", uri=True, cached_statements=256)
    con.execute("PRAGMA query_only=ON")
    con.execute("PRAGMA mmap_size=0")
    con.execute("PRAGMA cache_size=-65536")
    con.execute("PRAGMA temp_store=FILE")
    return con


class RankConnection:
    """Rejected rank-order experiment, retained only for bounded reproduction.

    FTS5 rank equals the default bm25 score. Reading beyond the kth tie,
    then sorting by score and ID, preserves the old deterministic order.
    Production delta workers use LexicalCache and the original ORDER BY.
    """
    def __init__(self, con: sqlite3.Connection):
        self.con = con
        self.expansions = 0
        self._cached = lru_cache(maxsize=4096)(self._rank)

    def _rank(self, source: int, expression: str, country: str, k: int):
        f, r = f"fts{source}", f"records{source}"
        sql = f"SELECT r.entity_id,{f}.rank FROM {f} JOIN {r} r ON r.rowid={f}.rowid WHERE {f} MATCH ? AND r.country=? ORDER BY {f}.rank LIMIT ?"
        limit = max(k + 1, 32)
        while True:
            rows = self.con.execute(sql, (expression, country, limit)).fetchall()
            rows.sort(key=lambda row: (row[1], row[0]))
            if len(rows) < limit or len(rows) <= k or rows[k-1][1] != rows[-1][1]:
                return tuple(rows[:k])
            limit *= 2
            self.expansions += 1

    def execute(self, sql, args=()):
        for source in (2, 3):
            if sql == f"SELECT r.entity_id,bm25(fts{source}) FROM fts{source} JOIN records{source} r ON r.rowid=fts{source}.rowid WHERE fts{source} MATCH ? AND r.country=? ORDER BY bm25(fts{source}),r.entity_id LIMIT ?":
                return Rows(self._cached(source, *args))
        return self.con.execute(sql, args)


class Rows:
    def __init__(self, rows): self.rows = rows
    def fetchall(self): return list(self.rows)


class LexicalCache:
    def __init__(self,con,words=8,spans=4,word_operator="OR"):
        self.con=con
        self.words,self.spans=words,spans
        self.word_operator=word_operator
        self.cached=lru_cache(maxsize=4096)(self._execute)
    def _execute(self,sql,args):return tuple(self.con.execute(sql,args).fetchall())
    def execute(self,sql,args=()):
        if args and isinstance(args[0],str) and args[0].startswith("numericwords: ("):
            expression,country,k=args
            numbers,words=expression.removeprefix("numericwords: (").split(") AND rarewords: (")
            numbers=numbers.split(" OR ")[:self.spans]
            words=words.removesuffix(")").split(" OR ")[:self.words]
            expression="numericwords: ("+" OR ".join(numbers)+") AND rarewords: ("+(f" {self.word_operator} ").join(words)+")"
            args=(expression,country,k)
        return Rows(self.cached(sql,tuple(args)))
    def close(self):self.con.close()


def numeric_candidates(blocks,lexical,query):
    name,address,country=query
    v=cached_views(name,address)
    av=dict(v);av["numbers"]=cached_views("",address)["numbers"]
    ids=list(dict.fromkeys(eid for source in (2,3) for eid,_ in _numeric_block(lexical,source,av,country,25)))
    if not ids:return []
    sql="SELECT entity_id,name,address,country FROM records WHERE entity_id IN ("+",".join("?" for _ in ids)+")"
    targets={r[0]:r for r in blocks.execute(sql,ids)}
    ranked={2:[],3:[]}
    for rank,eid in enumerate(ids,1):
        row=targets.get(eid)
        if row is None:continue
        tv=cached_views(row[1],row[2])
        n=max(fuzz.ratio(str(v["name"]),str(tv["name"])),fuzz.ratio(str(v["translit_name"]),str(tv["translit_name"])),fuzz.token_set_ratio(str(v["suffix_name"]),str(tv["suffix_name"])))
        a=max(fuzz.ratio(str(v["address"]),str(tv["address"])),fuzz.ratio(str(v["translit_address"]),str(tv["translit_address"])))
        quality=.55*n+.45*a+(8 if set(v["numbers"]) & set(tv["numbers"]) else 0)
        ranked[int(eid[1])].append((-quality,eid,rank,row))
    result=[]
    for source in (2,3):
        for _,eid,rank,row in sorted(ranked[source])[:12]:
            result.append({"entity_id":eid,"name":row[1],"address":row[2],"country":row[3],"source":source,
                           "channels":{"rare_numeric":{"rank":rank,"score":1.0/rank}}})
    return result


def fast_features(query,item):
    out=features(query,item)
    out.extend(float(channel in item["channels"]) for channel in CHANNELS)
    qv,tv=cached_views(query[0],query[1]),cached_views(item["name"],item["address"])
    out.extend((fuzz.ratio(str(qv["translit_name"]),str(tv["translit_name"]))/100,
                fuzz.ratio(str(qv["translit_address"]),str(tv["translit_address"]))/100))
    return out
