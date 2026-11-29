"""Label-aware training diagnostics on audit arrays, never external enrichment."""
import argparse,json
from pathlib import Path
import numpy as np
from audit import lookup,lookup_secondary,h

def key(a,field):
    x=np.empty(len(a),dtype=[('country','u2'),('v','u8')]); x['country']=a['country']; x['v']=a[field]; return x
def counts_for(q,g):
    keys,cnt=np.unique(g,return_counts=True); p=np.searchsorted(keys,q); good=p<len(keys); p=np.minimum(p,len(keys)-1); good&=keys[p]==q
    return np.where(good,cnt[p],0)
def metric(t,tp,p):
    out=np.zeros(len(t),float); empty=t==0; out[empty]=(p[empty]==0); nz=~empty
    out[nz]=1.25*tp[nz]/(p[nz]+.25*t[nz]); return out
def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--audit',type=Path,default=Path('artifacts/audit')); args=parser.parse_args(); d=args.audit
    q=np.load(d/'train_source1.npy',mmap_mode='r'); g2=np.load(d/'train_source2.npy',mmap_mode='r'); g3=np.load(d/'train_source3.npy',mmap_mode='r'); ng=len(g2)+len(g3)
    t=np.load(d/'truth.npy',mmap_mode='r'); e=np.load(d/'edges.npy',mmap_mode='r'); t=t[np.argsort(t[:,0])]; assert np.array_equal(q['id'],t[:,0])
    true=t[:,1].astype(int); rec={name:np.zeros(len(q),dtype='i8') for name in ['exact_name','exact_address','exact_name_or_address','exact_full']}
    for start in range(0,len(e),100000):
        block=e[start:start+100000]; l,_=lookup(q,block[:,0]); r,_=lookup_secondary(g2,g3,block[:,1]); idx=np.searchsorted(q['id'],block[:,0])
        name_ok=(l['name']==r['name'])&(l['country']==r['country'])&(l['name']!=h(''))
        addr_ok=(l['addr']==r['addr'])&(l['country']==r['country'])&(l['addr']!=h(''))
        for label,mask in [('exact_name',name_ok),('exact_address',addr_ok),('exact_name_or_address',name_ok|addr_ok),('exact_full',l['norm']==r['norm'])]:
            np.add.at(rec[label],idx[mask],1)
    out={}
    for label,recovered in rec.items():
        recovered_total=int(recovered.sum()); score=metric(true,recovered,recovered)
        result={'recovered_edges':recovered_total,'candidate_edge_recall':recovered_total/len(e),'candidate_oracle_f05':float(score.mean()),
                'all_links_recovered_nonsingleton':float(np.mean(recovered[true>0]==true[true>0]))}
        if label=='exact_full':
            counts=counts_for(q['norm'],g2['norm'])+counts_for(q['norm'],g3['norm']); baseline=metric(true,recovered,counts)
            result.update({'candidate_pairs':int(counts.sum()),'reduction_ratio':1-float(counts.sum())/(len(q)*ng),
                'predict_all_exact_macro_f05':float(baseline.mean()),'pair_precision':float(recovered_total/counts.sum()) if counts.sum() else None,
                'singleton_accuracy':float(np.mean(counts[true==0]==0)), 'false_positive_edges':int(counts.sum()-recovered_total)})
            result['by_country']={str(c):{'queries':int(np.sum(q['country']==c)), 'macro_f05':float(baseline[q['country']==c].mean())} for c in np.unique(q['country'])}
            np.save(d/'exact_baseline_entity_scores.npy',baseline)
            audit=json.loads((d/'audit.json').read_text())
            if audit['truth']['secondary_multiple_owners']==0 and sum(v['normalized_duplicates']['excess_rows'] for v in audit['files']['train_source1']['countries'].values())==0:
                rng=np.random.default_rng(71)
                def bootstrap_ci(values):
                    unique,freq=np.unique(values,return_counts=True)
                    draws=rng.multinomial(len(values),freq/len(values),size=2000)
                    means=(draws@unique)/len(values)
                    return list(map(float,np.quantile(means,[.025,.975])))
                result['iid_query_bootstrap_95ci']=bootstrap_ci(baseline)
                result['paired_delta_vs_empty_95ci']=bootstrap_ci(baseline-(true==0))
                result['ci_scope']='Conditional empirical query-bootstrap interval for fixed rule, not country-shift or learned-model uncertainty; one S1 per observed component.'
        out[label]=result
    out['empty_only_macro_f05']=float(np.mean(true==0))
    # Correlations and ID deciles are alarms only, not validated predictive leakage.
    out['id_cardinality_pearson']=float(np.corrcoef(q['id'].astype(float),true)[0,1])
    out['id_decile_cardinality']=[float(x.mean()) for x in np.array_split(true,10)]
    sx=sy=sxx=syy=sxy=0.
    for start in range(0,len(e),100000):
        block=e[start:start+100000]; x=(block[:,0]%10**12).astype(float)/1e9; y=(block[:,1]%10**12).astype(float)/1e9
        sx+=x.sum(); sy+=y.sum(); sxx+=x@x; syy+=y@y; sxy+=x@y
    out['pair_numeric_id_correlation']=float((sxy-sx*sy/len(e))/np.sqrt((sxx-sx*sx/len(e))*(syy-sy*sy/len(e))))
    out['notes']=['Full training diagnostics. No fitted model; not OOF claims.', 'Equality keyed by 64-bit cryptographic signatures: negligible but nonzero collision risk; confirm raw strings for manual ambiguous examples.', 'Country is required for name/address equality candidate diagnostics.']
    (d/'diagnostics.json').write_text(json.dumps(out,indent=2)); print(json.dumps(out,indent=2))
if __name__=='__main__': main()
