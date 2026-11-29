"""Bounded one-hop cross-source bridge and cap headroom on the fixed full gallery."""
from __future__ import annotations
import argparse
import csv
import json
import time
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
import lightgbm as lgb
import numpy as np
from rapidfuzz import fuzz
from .core import f05,transliterate
from .e03_route_analysis import load_scores,utility
from .fast_residual import connect,LexicalCache,numeric_candidates,fast_features
from .fast_blocks import retrieve,block_keys
from .pair_features import cached_views
from .retrieval import select_queries,selected_truth

def metrics(rows):
    truth=sum(r["truth_count"] for r in rows);hit=sum(r["hit"] for r in rows)
    return {"queries":len(rows),"candidate_recall":hit/truth,"all_links_recovered_rate":sum(r["hit"]==r["truth_count"] for r in rows if r["truth_count"])/sum(bool(r["truth_count"]) for r in rows),
            "candidate_oracle_macro_f05":sum(r["oracle"] for r in rows)/len(rows),"candidate_pairs":sum(r["count"] for r in rows),
            "added_candidates_per_query":sum(r.get("added",0) for r in rows)/len(rows),
            "model_policy_macro_f05":sum(r.get("policy",0) for r in rows)/len(rows),
            "pair_precision":sum(r.get("tp",0) for r in rows)/max(1,sum(r.get("predicted",0) for r in rows)),
            "pair_recall":sum(r.get("tp",0) for r in rows)/truth}

def run(a):
    queries=select_queries(Path("../student_resource/dataset/train"),5000,17)
    saved=load_scores(Path("artifacts/full_gallery_both/e03_scored_pairs.tsv"))
    truth=selected_truth(Path("../student_resource/dataset/train/train_ground_truth.tsv"),set(saved))
    blocks=connect(Path("artifacts/e02_full_train_blocks/blocks.sqlite"))
    lex=LexicalCache(connect(Path("artifacts/e03_full_train_slim/gallery.sqlite")),2,1,"AND")
    model=lgb.Booster(model_file="trained/e03_validation_model.txt")
    @lru_cache(maxsize=30000)
    def target(eid):
        row=blocks.execute("SELECT id,name,address,country FROM records WHERE entity_id=?",(eid,)).fetchone()
        if row is None:raise ValueError("target absent from complete gallery")
        return row
    @lru_cache(maxsize=5000)
    def siblings(eid):
        _,name,address,country=target(eid)
        query=name,address,country
        found=retrieve(blocks,*query,per_key=120,cap_per_source=45)
        n,a=transliterate(name),transliterate(address)
        if n!=cached_views(name,address)["name"] or a!=cached_views(name,address)["address"]:
            found+=retrieve(blocks,n,a,country,per_key=120,cap_per_source=45)
        found+=numeric_candidates(blocks,lex,query)
        seen=set();result=[]
        for item in found:
            if item["source"]!=int(eid[1]) and item["entity_id"] not in seen:
                result.append(item);seen.add(item["entity_id"])
        return result
    @lru_cache(maxsize=12000)
    def reciprocal(eid):
        _,n,ad,c=target(eid)
        return {x["entity_id"] for x in retrieve(blocks,n,ad,c,per_key=120,cap_per_source=45)}
    def strong(seed,item,query):
        _,sn,sa,sc=target(seed)
        sv,tv,qv=cached_views(sn,sa),cached_views(item["name"],item["address"]),cached_views(query[0],query[1])
        if sc!=item["country"] or sc!=query[2]:return False
        def contradiction(x,y):
            x={n for n in x if 1<=len(n)<=4};y={n for n in y if 1<=len(n)<=4}
            return bool(x and y and not x&y)
        if contradiction(sv["numbers"],tv["numbers"]) or contradiction(qv["numbers"],tv["numbers"]):return False
        n=max(fuzz.ratio(sv["name"],tv["name"]),fuzz.ratio(sv["translit_name"],tv["translit_name"]),fuzz.token_set_ratio(sv["suffix_name"],tv["suffix_name"])) /100
        ad=max(fuzz.ratio(sv["address"],tv["address"]),fuzz.ratio(sv["translit_address"],tv["translit_address"])) /100
        qn=fuzz.ratio(qv["translit_name"],tv["translit_name"])/100;qa=fuzz.ratio(qv["translit_address"],tv["translit_address"])/100
        if not ((n>=.95 and ad>=.80) or (n>=.85 and ad>=.94)):return False
        if qn<.65 and qa<.85:return False
        return seed in reciprocal(item["entity_id"])
    results={"oracle_seed":[],"high_confidence_seed":[]};timings=defaultdict(float)
    seed_counts=defaultdict(int);seed_tp=defaultdict(int);start=time.perf_counter()
    for i,(qid,b) in enumerate(saved.items(),1):
        query=queries[qid];base_ids={r[0] for r in b["items"]}
        true=truth[qid]
        for mode in results:
            t=time.perf_counter()
            if mode=="oracle_seed":seeds=[r[0] for r in b["items"] if r[2]]
            else:
                seeds=[]
                for source in (2,3):seeds.extend(r[0] for r in sorted(b["items"],key=lambda r:-r[1]) if int(r[0][1])==source and r[1]>=.98)
                seeds=seeds[:6]
            seed_counts[mode]+=len(seeds);seed_tp[mode]+=sum(e in true for e in seeds)
            extra={}
            for seed in seeds:
                for item in siblings(seed):
                    eid=item["entity_id"]
                    if eid in base_ids or eid in extra:continue
                    if mode=="high_confidence_seed" and not strong(seed,item,query):continue
                    copied=dict(item);copied["channels"]={"bridge":{"rank":len(extra)+1,"score":1/(len(extra)+1)}}
                    extra[eid]=copied
            ids=base_ids|set(extra)
            matrix=[fast_features(query,item) for item in extra.values()]
            probs=model.predict(np.asarray(matrix,dtype=np.float32),num_threads=1).tolist() if matrix else []
            chosen={r[0] for r in b["items"] if r[1]>=.96}
            threshold=.98 if mode=="high_confidence_seed" else .96
            chosen.update(eid for eid,p in zip(extra,probs) if p>=threshold)
            results[mode].append({"query_id":qid,"truth_count":len(true),"hit":len(ids&true),"oracle":f05(ids&true,true),"count":len(ids),"added":len(extra),"policy":f05(chosen,true),"tp":len(chosen&true),"predicted":len(chosen)})
            timings[mode]+=time.perf_counter()-t
        if i%100==0:print(f"bridge {i}/893",flush=True)
    caps={};cap_rows={}
    for per_key,cap in ((120,45),(500,200)):
        t=time.perf_counter();rows=[]
        for qid,b in saved.items():
            ids={x["entity_id"] for x in retrieve(blocks,*queries[qid],per_key=per_key,cap_per_source=cap)}
            hit=ids&truth[qid]
            rows.append({"query_id":qid,"truth_count":len(truth[qid]),"hit":len(hit),"oracle":f05(hit,truth[qid]),"count":len(ids)})
        caps[f"per_key_{per_key}_cap_{cap}"]={**metrics(rows),"seconds":time.perf_counter()-t,"model_policy_evaluated":False}
        cap_rows[f"{per_key}_{cap}"]=rows
    t=time.perf_counter();rows=[];bridge_unbounded=[]
    for qid,b in saved.items():
        keys=[key for _,key in block_keys(*queries[qid])]
        direct=set()
        for eid in truth[qid]:
            rid=target(eid)[0]
            if any(blocks.execute("SELECT 1 FROM blocks WHERE key=? AND record_id=?",(key,rid)).fetchone() for key in keys):direct.add(eid)
        base_hit={r[0] for r in b["items"] if r[2]}
        bridged=set(base_hit)
        for missing in truth[qid]-base_hit:
            rid=target(missing)[0]
            for seed in base_hit:
                if seed[1]==missing[1]:continue
                _,sn,sa,sc=target(seed)
                seed_keys=[key for _,key in block_keys(sn,sa,sc)]
                if any(blocks.execute("SELECT 1 FROM blocks WHERE key=? AND record_id=?",(key,rid)).fetchone() for key in seed_keys):
                    bridged.add(missing);break
        rows.append({"query_id":qid,"truth_count":len(truth[qid]),"hit":len(direct),"oracle":f05(direct,truth[qid]),"count":0})
        bridge_unbounded.append({"query_id":qid,"truth_count":len(truth[qid]),"hit":len(bridged),"oracle":f05(bridged,truth[qid]),"count":0})
    caps["uncapped_block_truth_membership_upper_bound"]={**metrics(rows),"seconds":time.perf_counter()-t,"candidate_pairs":None,"candidate_count_materialized":False,"model_policy_evaluated":False}
    output={"queries":893,"complete_training_gallery":10320219,"baseline":"saved full-gallery E03 scores at 0.96",
            "seeded_query_perfect_bridge_ceiling":sum(bool(sum(r[2] for r in b["items"])) or b["truth_count"]==0 for b in saved.values())/893,
            "variants":{mode:{**metrics(rows),"seconds":timings[mode],"seeds":seed_counts[mode],"seed_precision":seed_tp[mode]/max(1,seed_counts[mode])} for mode,rows in results.items()},
            "oracle_seed_uncapped_block_bridge_upper_bound":{**metrics(bridge_unbounded),"candidate_pairs":None,"candidate_count_materialized":False,"model_policy_evaluated":False},
            "caps":caps,"seconds":time.perf_counter()-start,
            "constraints":"one hop S2↔S3 only; oracle truth seeds are diagnostic; deployable seeds >=0.98, max 6, strict seed/query character evidence, short-number contradiction rejection and reciprocal indexed retrieval; bridge accepts existing-model score >=0.98",
            "per_query":results}
    a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(output,indent=2),encoding="utf-8")
    blocks.close();lex.close()
    print(json.dumps({k:v for k,v in output.items() if k!="per_query"},indent=2))
def main():
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,default=Path("artifacts/e03_bridge_probe/metrics.json"));run(p.parse_args())
if __name__=="__main__":main()
