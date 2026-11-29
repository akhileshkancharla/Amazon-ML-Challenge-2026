"""Resumable complete-test candidate generation and LightGBM inference."""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np

from .core import SOURCE_HEADER, read_tsv, sha256
from .fast_blocks import open_index, retrieve
from .pair_features import FEATURE_NAMES, features


def run(test_dir: Path, index: Path, model_dir: Path, out: Path, work: Path,
        part_queries: int = 5000, predict_batch_queries: int = 100,
        shards: int = 1, shard_id: int = 0, merge_only: bool = False,
        prepare_only: bool = False) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    conf = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    threshold = conf["selected_threshold"]
    identity = {"model_sha256": sha256(model_dir / "final_model.txt"),
                "model_config_sha256": sha256(model_dir / "config.json"),
                "index_metadata_sha256": sha256(index / "index.json"),
                "test_source1_sha256": sha256(test_dir / "test_source1.tsv"),
                "part_queries": part_queries, "predict_batch_queries": predict_batch_queries}
    identity_path = work / "run_identity.json"
    if identity_path.exists() and json.loads(identity_path.read_text(encoding="utf-8")) != identity:
        raise ValueError("inference work directory belongs to a different model, index, input, or part size")
    if not identity_path.exists():
        if shard_id != 0 or merge_only:
            raise ValueError("initialize run identity before worker shards")
        identity_path.write_text(json.dumps(identity, indent=2), encoding="utf-8")
    if prepare_only:
        return {"prepared": True, "run_identity": identity}
    model = lgb.Booster(model_file=str(model_dir / "final_model.txt"))
    if list(FEATURE_NAMES) != list(conf["feature_names"]) or model.num_feature() != len(FEATURE_NAMES):
        raise ValueError("saved model and current feature schema differ")
    con = open_index(index)
    start = time.perf_counter()
    total_queries = total_candidates = total_matches = 0
    iterator = read_tsv(test_dir / "test_source1.tsv", SOURCE_HEADER)
    part = 0
    while True:
        query_rows = []
        for _ in range(part_queries):
            try:
                query_rows.append(next(iterator))
            except StopIteration:
                break
        if not query_rows:
            break
        if merge_only or part % shards != shard_id:
            part += 1
            continue
        base = work / f"part_{part:05d}"
        files = {key: Path(str(base) + suffix) for key,suffix in (("matching", ".matching.tsv"), ("candidate", ".candidate.tsv"), ("scored", ".scored.tsv"))}
        existing = [path.exists() for path in files.values()]
        if any(existing) and not all(existing):
            raise ValueError(f"incomplete published inference part {part}; manual inspection required")
        if all(existing):
            part += 1
            continue
        temps = {key: Path(str(path) + ".tmp") for key,path in files.items()}
        with temps["matching"].open("w", encoding="utf-8", newline="") as mf, \
             temps["candidate"].open("w", encoding="utf-8", newline="") as cf, \
             temps["scored"].open("w", encoding="utf-8", newline="") as sf:
            matching = csv.writer(mf, delimiter="\t", lineterminator="\n")
            candidate = csv.writer(cf, delimiter="\t", lineterminator="\n")
            scored = csv.writer(sf, delimiter="\t", lineterminator="\n")
            for offset in range(0, len(query_rows), predict_batch_queries):
                batch = query_rows[offset:offset+predict_batch_queries]
                payload = []
                matrix = []
                for qid, name, address, country in batch:
                    items = retrieve(con, name, address, country, conf["per_key_limit"], conf["candidate_cap_per_source"])
                    payload.append((qid, items))
                    matrix.extend(features((name, address, country), item) for item in items)
                predictions = model.predict(np.asarray(matrix, dtype=np.float32), num_threads=1) if matrix else []
                cursor = 0
                for qid, items in payload:
                    values = predictions[cursor:cursor+len(items)]
                    cursor += len(items)
                    ids = [x["entity_id"] for x in items]
                    selected = [eid for eid,score in zip(ids,values) if score >= threshold]
                    candidate.writerow((qid, ",".join(ids)))
                    matching.writerow((qid, ",".join(selected)))
                    for eid, score in zip(ids, values):
                        scored.writerow((qid, eid, repr(float(score))))
                    total_candidates += len(ids); total_matches += len(selected)
        for key in files:
            temps[key].replace(files[key])
        total_queries += len(query_rows)
        part += 1
        if part % 10 == 0:
            print(f"completed {part*part_queries:,} test queries", flush=True)
    con.close()
    if shards > 1 and not merge_only:
        return {"shard_id": shard_id, "shards": shards, "parts_seen": part,
                "queries_processed": total_queries, "candidate_pairs_processed": total_candidates,
                "seconds": time.perf_counter()-start}
    outputs = {"matching": out / "matching_results.tsv", "candidate": out / "candidate_pairs.tsv",
               "scored": work / "scored_pairs.tsv"}
    headers = {"matching": "source1_entity_id\tmatched_entity_ids\n",
               "candidate": "source1_entity_id\tcandidate_entity_ids\n",
               "scored": "source1_entity_id\tcandidate_entity_id\tscore\n"}
    for key,path in outputs.items():
        temp = Path(str(path) + ".tmp")
        with temp.open("wb") as dest:
            dest.write(headers[key].encode())
            for j in range(part):
                source = work / f"part_{j:05d}.{key}.tsv"
                if not source.exists():
                    raise ValueError(f"missing completed inference part: {source}")
                with source.open("rb") as f:
                    for chunk in iter(lambda: f.read(4*1024*1024), b""):
                        dest.write(chunk)
        temp.replace(path)
    result = {"parts": part, "queries_processed_this_invocation": total_queries,
              "candidate_pairs_processed_this_invocation": total_candidates,
              "matches_processed_this_invocation": total_matches, "seconds_this_invocation": time.perf_counter()-start,
              "threshold": threshold, "run_identity": identity,
              "files": {key: {"path": str(path), "bytes": path.stat().st_size, "sha256": sha256(path)} for key,path in outputs.items()}}
    (work / "inference.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--test-dir", type=Path, required=True)
    p.add_argument("--index", type=Path, required=True)
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--part-queries", type=int, default=5000)
    a = p.parse_args()
    print(json.dumps(run(a.test_dir,a.index,a.model_dir,a.out,a.work,a.part_queries), indent=2))


if __name__ == "__main__":
    main()
