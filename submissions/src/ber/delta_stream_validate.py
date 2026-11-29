"""Streaming row, scored-pair, and policy consistency for an E02-derived delta output."""
from __future__ import annotations

import argparse
import csv
import json
from functools import lru_cache
from pathlib import Path

from .core import SOURCE_HEADER, read_tsv, sha256, views
from .fast_blocks import open_index
from .policy_diagnose import choose


def validate(test_dir:Path,matching:Path,candidates:Path,scored:Path,config:Path,
             test_index:Path,out:Path)->dict:
    cfg=json.loads(config.read_text(encoding="utf-8"))
    policy=cfg["policy"]
    cutoff=min(policy["threshold"],policy["source2_threshold"] if policy["source2_threshold"] is not None else policy["threshold"],
               policy["source3_threshold"] if policy["source3_threshold"] is not None else policy["threshold"])
    if sha256(candidates)!=cfg["inputs"]["e02_candidate_sha256"]:
        raise ValueError("candidate file differs from the preserved E02 manifest")
    con=open_index(test_index) if policy["reject_numeric"] else None
    @lru_cache(maxsize=20000)
    def target_numbers(eid:str)->set[str]:
        row=con.execute("SELECT name,address FROM records WHERE entity_id=?",(eid,)).fetchone()
        if row is None:
            raise ValueError(f"candidate target missing: {eid}")
        return set(views(row[0],row[1])["numbers"])
    rows=pairs=selected=0
    with matching.open(encoding="utf-8",newline="") as mf,candidates.open(encoding="utf-8",newline="") as cf,scored.open(encoding="utf-8",newline="") as sf:
        m=csv.reader(mf,delimiter="\t",strict=True)
        c=csv.reader(cf,delimiter="\t",strict=True)
        s=csv.reader(sf,delimiter="\t",strict=True)
        if next(m)!=["source1_entity_id","matched_entity_ids"] or next(c)!=["source1_entity_id","candidate_entity_ids"] or next(s)!=["source1_entity_id","candidate_entity_id","score"]:
            raise ValueError("noncanonical output header")
        for qid,name,address,country in read_tsv(test_dir/"test_source1.tsv",SOURCE_HEADER):
            mr=next(m,None); cr=next(c,None)
            if mr is None or cr is None or len(mr)!=2 or len(cr)!=2 or mr[0]!=qid or cr[0]!=qid:
                raise ValueError(f"missing or out-of-order output at {qid}")
            mids=mr[1].split(",") if mr[1] else []
            cids=cr[1].split(",") if cr[1] else []
            if mids!=sorted(set(mids)) or cids!=sorted(set(cids)) or not set(mids)<=set(cids):
                raise ValueError(f"invalid candidate or match set at {qid}")
            if any(not x.startswith(("S2-","S3-")) for x in cids):
                raise ValueError(f"candidate ID prefix invalid at {qid}")
            nums=set(views(name,address)["numbers"]) if policy["reject_numeric"] else set()
            local=[]
            for eid in cids:
                sr=next(s,None)
                if sr is None or len(sr)!=3 or sr[0]!=qid or sr[1]!=eid:
                    raise ValueError(f"scored pair differs from candidate manifest at {qid}")
                p=float(sr[2])
                if not 0<=p<=1:
                    raise ValueError(f"invalid score at {qid}")
                target_nums=target_numbers(eid) if policy["reject_numeric"] and nums and p>=cutoff else set()
                conflict=bool(nums and target_nums and not nums&target_nums)
                local.append((eid,p,int(eid[1]),conflict))
            unseen=policy.get("unseen_threshold") is not None and country not in policy.get("known_countries",["US","India"])
            threshold=max(policy["threshold"],policy["unseen_threshold"]) if unseen else policy["threshold"]
            source_thresholds=(policy["source2_threshold"],policy["source3_threshold"]) if policy["source2_threshold"] is not None else None
            if unseen and source_thresholds is not None:
                source_thresholds=(max(source_thresholds[0],policy["unseen_threshold"]),
                                   max(source_thresholds[1],policy["unseen_threshold"]))
            expected=sorted(choose(local,threshold,source_thresholds,policy["reject_numeric"],
                                   policy["cap"],policy["margin_requirement"],policy["ambiguous_extra"]))
            if mids!=expected:
                raise ValueError(f"matching output differs from saved policy at {qid}")
            rows+=1; pairs+=len(cids); selected+=len(mids)
        if next(m,None) is not None or next(c,None) is not None or next(s,None) is not None:
            raise ValueError("trailing output rows")
    if con is not None:
        con.close()
    result={"passed":True,"queries":rows,"candidate_pairs":pairs,"matches":selected,
            "matching_sha256":sha256(matching),"candidate_sha256":sha256(candidates),
            "scored_sha256":sha256(scored)}
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(result,indent=2),encoding="utf-8")
    return result


def main()->None:
    p=argparse.ArgumentParser()
    p.add_argument("--test-dir",type=Path,required=True)
    p.add_argument("--matching",type=Path,required=True)
    p.add_argument("--candidate",type=Path,required=True)
    p.add_argument("--scored",type=Path,required=True)
    p.add_argument("--config",type=Path,required=True)
    p.add_argument("--test-index",type=Path,default=Path("artifacts/e02_test_blocks"))
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    print(json.dumps(validate(a.test_dir,a.matching,a.candidate,a.scored,a.config,a.test_index,a.out),indent=2))


if __name__=="__main__":
    main()
