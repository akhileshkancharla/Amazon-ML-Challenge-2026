"""Fixed-sample equality and throughput check for accelerated residual SQL."""
from __future__ import annotations
import argparse
import csv
import json
import time
from concurrent.futures import ProcessPoolExecutor
import subprocess
import sys
from pathlib import Path
import numpy as np
from .fast_residual import RankConnection, connect
from .residual import channel_candidates
from .e03_experiment import peak_working_set
from .core import sha256

def shard(args):
    rows, blocks_dir, lexical_file, channels = args
    blocks = connect(blocks_dir / "blocks.sqlite")
    raw = connect(lexical_file)
    times = []
    counts = []
    channel_times = {c:0.0 for c in channels}
    for row in rows:
        query = row["name"],row["address"],row["country"]
        start=time.perf_counter()
        ids=set()
        for c in channels:
            t=time.perf_counter()
            try:
                ids.update(x["entity_id"] for x in channel_candidates(blocks,raw,query,c))
            except Exception as error:
                print(f"failed query {row['query_id']} channel {c}: {getattr(error,'sqlite_errorname',None)} {getattr(error,'sqlite_errorcode',None)}",flush=True)
                raise
            channel_times[c]+=time.perf_counter()-t
        times.append(time.perf_counter()-start)
        counts.append(len(ids))
    blocks.close();raw.close()
    return {"times":times,"counts":counts,"channels":channel_times,"peak":peak_working_set()}

def parallel(a):
    with a.sample.open(encoding="utf-8",newline="") as f:
        rows=list(csv.DictReader(f,delimiter="\t"))[:a.count]
    channels=tuple(a.channels.split(","))
    start=time.perf_counter()
    results=[]
    a.out.parent.mkdir(parents=True,exist_ok=True)
    processes=[]
    for i in range(a.workers):
        sample=a.out.parent/f"sample_{i}.tsv"
        result_file=a.out.parent/f"result_{i}.json"
        with sample.open("w",encoding="utf-8",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]),delimiter="\t")
            w.writeheader();w.writerows(rows[i::a.workers])
        log=(a.out.parent/f"worker_{i}.log").open("w",encoding="utf-8")
        proc=subprocess.Popen([sys.executable,"-m","src.ber.e03_fast_benchmark","--worker-shard",
                              "--sample",str(sample),"--blocks",str(a.blocks),"--lexical",str(a.lexical),
                              "--channels",a.channels,"--out",str(result_file)],
                              stdout=log,stderr=subprocess.STDOUT,
                              creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
        processes.append((proc,result_file))
    for proc,result_file in processes:
        if proc.wait()!=0: raise RuntimeError(f"benchmark worker failed: {proc.returncode}; see worker logs")
        results.append(json.loads(result_file.read_text(encoding="utf-8")))
        print(f"finished worker shard {len(results)}/{a.workers}",flush=True)
    times=[t for r in results for t in r["times"]]
    result={"queries":len(rows),"workers":a.workers,"channels":channels,
            "wall_seconds":time.perf_counter()-start,"mean_worker_seconds_per_query":float(np.mean(times)),
            "wall_seconds_per_query":(time.perf_counter()-start)/len(rows),
            "p90_worker_seconds":float(np.quantile(times,.9)),
            "channel_worker_seconds":{c:sum(r["channels"][c] for r in results) for c in channels},
            "peak_worker_working_set_bytes":max(r["peak"] for r in results),
            "candidate_count_mean":float(np.mean([n for r in results for n in r["counts"]])),
            "sample_sha256":sha256(a.sample)}
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps(result,indent=2))

def run(a):
    blocks = connect(a.blocks / "blocks.sqlite")
    lexical_raw = connect(a.lexical)
    lexical = RankConnection(lexical_raw)
    channels = ("transliteration", "address_ngrams", "rare_numeric")
    times, channel_times = [], {c: 0.0 for c in channels}
    n = 0
    with a.sample.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            if n >= a.count: break
            query = row["name"], row["address"], row["country"]
            started = time.perf_counter()
            found = {}
            for c in channels:
                t = time.perf_counter()
                found[c] = channel_candidates(blocks, lexical, query, c)
                channel_times[c] += time.perf_counter() - t
            times.append(time.perf_counter() - started)
            if n < a.compare:
                for c in channels:
                    expected = channel_candidates(blocks, lexical_raw, query, c)
                    if found[c] != expected:
                        raise ValueError(f"candidate content/order differs at {row['query_id']} {c}")
            n += 1
            if n % 25 == 0: print(f"accelerated {n}/{a.count}", flush=True)
    result = {"queries": n, "equality_queries": min(n,a.compare), "all_channels_exactly_equal": True,
              "seconds": sum(times), "mean_seconds": float(np.mean(times)),
              "p50_seconds": float(np.quantile(times,.5)), "p90_seconds": float(np.quantile(times,.9)),
              "channel_seconds": channel_times, "tie_expansions": lexical.expansions,
              "fts_cache": lexical._cached.cache_info()._asdict(), "peak_working_set_bytes": peak_working_set(),
              "sample_sha256": sha256(a.sample)}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(result,indent=2),encoding="utf-8")
    blocks.close(); lexical_raw.close()
    print(json.dumps(result,indent=2))

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--sample",type=Path,default=Path("artifacts/e03_weak_benchmark/weak_sample.tsv"))
    p.add_argument("--blocks",type=Path,default=Path("artifacts/e02_test_blocks"))
    p.add_argument("--lexical",type=Path,default=Path("artifacts/e03_test_slim/gallery.sqlite"))
    p.add_argument("--count",type=int,default=1000)
    p.add_argument("--compare",type=int,default=20)
    p.add_argument("--out",type=Path,default=Path("artifacts/e03_accelerated/benchmark.json"))
    p.add_argument("--workers",type=int,default=1)
    p.add_argument("--channels",default="transliteration,address_ngrams,rare_numeric")
    p.add_argument("--worker-shard",action="store_true")
    a=p.parse_args()
    if a.worker_shard:
        with a.sample.open(encoding="utf-8",newline="") as f: rows=list(csv.DictReader(f,delimiter="\t"))
        result=shard((rows,a.blocks,a.lexical,tuple(a.channels.split(","))))
        a.out.write_text(json.dumps(result),encoding="utf-8")
    elif a.workers>1: parallel(a)
    else: run(a)
if __name__=="__main__": main()
