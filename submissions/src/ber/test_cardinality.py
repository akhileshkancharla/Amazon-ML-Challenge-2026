"""Read-only count diagnostic for the preserved E02 test matching file."""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter,defaultdict
from pathlib import Path

from .core import SOURCE_HEADER,read_tsv,sha256


def run(test_dir:Path,matching:Path,out:Path)->dict:
    by_country=defaultdict(lambda:{"queries":0,"matches":0,"source2":0,"source3":0,"cardinality":Counter()})
    total=0
    with matching.open(encoding="utf-8",newline="") as f:
        reader=csv.reader(f,delimiter="\t")
        if next(reader)!=["source1_entity_id","matched_entity_ids"]:
            raise ValueError("noncanonical E02 matching header")
        for qid,_,_,country in read_tsv(test_dir/"test_source1.tsv",SOURCE_HEADER):
            row=next(reader,None)
            if row is None or row[0]!=qid or len(row)!=2:
                raise ValueError(f"query order mismatch at {qid}")
            ids=row[1].split(",") if row[1] else []
            b=by_country[country]
            b["queries"]+=1;b["matches"]+=len(ids)
            b["source2"]+=sum(eid.startswith("S2-") for eid in ids)
            b["source3"]+=sum(eid.startswith("S3-") for eid in ids)
            b["cardinality"][str(len(ids)) if len(ids)<10 else "10+"]+=1
            total+=1
        if next(reader,None) is not None:
            raise ValueError("extra matching rows")
    result={"queries":total,"matching_sha256":sha256(matching),
            "by_country":{k:{**v,"matches_per_query":v["matches"]/v["queries"],
                              "source2_per_query":v["source2"]/v["queries"],
                              "source3_per_query":v["source3"]/v["queries"],
                              "cardinality":dict(v["cardinality"])}
                          for k,v in sorted(by_country.items())}}
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(result,indent=2),encoding="utf-8")
    return result


def main()->None:
    p=argparse.ArgumentParser()
    p.add_argument("--test-dir",type=Path,default=Path("../student_resource/dataset/test"))
    p.add_argument("--matching",type=Path,default=Path("output/matching_results.tsv"))
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    r=run(a.test_dir,a.matching,a.out)
    print(json.dumps({k:v["matches_per_query"] for k,v in r["by_country"].items()},indent=2))


if __name__=="__main__":
    main()
