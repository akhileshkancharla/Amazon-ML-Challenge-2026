"""Streaming equality check for every exported candidate and scored pair."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from .core import SOURCE_HEADER, read_tsv, sha256


def validate(test_dir: Path, matching: Path, candidates: Path, scored: Path, threshold: float, out: Path) -> dict:
    qids = (qid for qid, _, _, _ in read_tsv(test_dir / "test_source1.tsv", SOURCE_HEADER))
    with matching.open(encoding="utf-8", newline="") as mf, candidates.open(encoding="utf-8", newline="") as cf, scored.open(encoding="utf-8", newline="") as sf:
        m = csv.reader(mf, delimiter="\t", strict=True)
        c = csv.reader(cf, delimiter="\t", strict=True)
        s = csv.reader(sf, delimiter="\t", strict=True)
        if next(m) != ["source1_entity_id", "matched_entity_ids"] or next(c) != ["source1_entity_id", "candidate_entity_ids"] or next(s) != ["source1_entity_id", "candidate_entity_id", "score"]:
            raise ValueError("noncanonical output header")
        rows = pairs = selected = 0
        for qid in qids:
            match = next(m, None); cand = next(c, None)
            if match is None or cand is None or len(match) != 2 or len(cand) != 2 or match[0] != qid or cand[0] != qid:
                raise ValueError(f"missing, extra, or out-of-order Source-1 output at {qid}")
            mids = match[1].split(",") if match[1] else []
            cids = cand[1].split(",") if cand[1] else []
            if cids != sorted(set(cids)) or mids != sorted(set(mids)) or not set(mids) <= set(cids):
                raise ValueError(f"duplicate, unsorted, or unlisted match at {qid}")
            if any(not eid.startswith(("S2-", "S3-")) for eid in cids):
                raise ValueError(f"invalid candidate prefix at {qid}")
            scored_matches = []
            for eid in cids:
                record = next(s, None)
                if record is None or len(record) != 3 or record[0] != qid or record[1] != eid:
                    raise ValueError(f"scored candidate mismatch at {qid}")
                value = float(record[2])
                if not 0 <= value <= 1:
                    raise ValueError(f"nonprobability score at {qid}")
                if value >= threshold:
                    scored_matches.append(eid)
            if mids != scored_matches:
                raise ValueError(f"matches differ from scored threshold decision at {qid}")
            rows += 1; pairs += len(cids); selected += len(mids)
        if next(m, None) is not None or next(c, None) is not None or next(s, None) is not None:
            raise ValueError("trailing output rows")
    result = {"passed": True, "queries": rows, "candidate_pairs": pairs, "matches": selected,
              "threshold": threshold, "sha256": {p.name: sha256(p) for p in (matching,candidates,scored)}}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--test-dir", type=Path, required=True)
    p.add_argument("--matching", type=Path, required=True)
    p.add_argument("--candidate", type=Path, required=True)
    p.add_argument("--scored", type=Path, required=True)
    p.add_argument("--threshold", type=float, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    print(json.dumps(validate(a.test_dir,a.matching,a.candidate,a.scored,a.threshold,a.out), indent=2))


if __name__ == "__main__":
    main()
