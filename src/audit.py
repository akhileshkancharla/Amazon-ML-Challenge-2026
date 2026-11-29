"""Full-data streaming audit. Only supplied local files; no network access.
Run: python src/audit.py --data student_resource/dataset --out artifacts/audit
"""
import argparse, csv, hashlib, json, re, time, unicodedata
from pathlib import Path
from collections import Counter, defaultdict
import numpy as np

RX = re.compile(r'[^\w\s]', re.UNICODE)
DIG = re.compile(r'\d+')
SUFFIX = re.compile(r'\b(?:inc|incorporated|corp|corporation|llc|ltd|limited|pvt|private|llp|sarl|sas|sa|eurl)\b')
DT = np.dtype([('id','u8'),('country','u2'),('raw','u8'),('norm','u8'),('name','u8'),('addr','u8'),('digit','u8')])
def norm(s):
    return ' '.join(RX.sub(' ',unicodedata.normalize('NFKC',s).casefold()).split())
def h(s):
    return int.from_bytes(hashlib.blake2b(s.encode(),digest_size=8).digest(),'little')
def ident(s):
    a,b=s.split('-',1); return int(a[1:])*10**12+int(b)
def hist_quant(c):
    n=sum(c.values()); result={}; acc=0; ordered=sorted(c.items()); j=0
    for q in [0,.25,.5,.75,.95,.99,1]:
        rank=max(1,int(np.ceil(q*n)))
        while j<len(ordered) and acc+ordered[j][1]<rank: acc+=ordered[j][1]; j+=1
        result[str(q)]=ordered[min(j,len(ordered)-1)][0] if ordered else None
    return result
def duplicates(a):
    _,cnt=np.unique(a,return_counts=True)
    return {'excess_rows':int(np.sum(cnt-1)), 'affected_rows':int(np.sum(cnt[cnt>1])), 'groups':int(np.sum(cnt>1))}
def unique_sorted(a):
    x=np.sort(np.array(a,copy=True)); return x[np.r_[True,x[1:]!=x[:-1]]]
def intersection_count(a,b):
    x=unique_sorted(a); y=unique_sorted(b); total=0
    for start in range(0,len(x),100000):
        block=x[start:start+100000]; p=np.searchsorted(y,block); good=p<len(y); p=np.minimum(p,len(y)-1)
        total+=int(np.sum(good&(y[p]==block)))
    return total
def profile(path,out,countries):
    name=path.stem; cache=out/(name+'.npy'); report=out/(name+'.json')
    if cache.exists() and report.exists(): return json.loads(report.read_text()),np.load(cache,mmap_mode='r')
    stats=defaultdict(Counter); lengths=defaultdict(Counter); suffix=defaultdict(Counter); tail=defaultdict(Counter)
    rows=[]; order=[]; sha=hashlib.sha256(); nrows=0
    raw_path=out/(name+'.raw'); raw_file=open(raw_path,'wb')
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(8*1024*1024),b''): sha.update(chunk)
    with open(path,encoding='utf-8',newline='') as f:
        reader=csv.DictReader(f,delimiter='\t')
        assert reader.fieldnames==['entity_id','business_name','business_address','country']
        for i,r in enumerate(reader):
            country=r['country']; countries.setdefault(country,len(countries)+1); c=countries[country]
            s=stats[country]; s['rows']+=1
            nm,ad=r['business_name'],r['business_address']; nn,na=norm(nm),norm(ad)
            for field,v in [('name',nm),('address',ad)]:
                s[field+'_blank']+=not v.strip(); s[field+'_sentinel']+=v.strip().casefold() in {'null','none','n/a','nan','unknown'}
                s[field+'_non_ascii']+=not v.isascii(); s[field+'_digits']+=bool(DIG.search(v))
                s[field+'_accent']+=any(unicodedata.combining(x) for x in unicodedata.normalize('NFD',v)) if not v.isascii() else 0
                s[field+'_devanagari']+=bool(re.search('[\u0900-\u097f]',v)); s[field+'_cyrillic']+=bool(re.search('[\u0400-\u04ff]',v))
                lengths[(country,field)][len(v)]+=1
            suffix[country].update(set(SUFFIX.findall(nn)))
            toks=nn.split(); tail[country].update(toks[-1:])
            num='|'.join(sorted(set(DIG.findall(na))))
            rows.append((ident(r['entity_id']),c,h(nm+'\t'+ad+'\t'+country),h(nn+'\t'+na+'\t'+country),h(nn),h(na),h(num)))
            if len(rows)>=100000:
                np.array(rows,dtype=DT).tofile(raw_file); nrows+=len(rows); rows=[]
            if (i+1)%1000000==0: print(name,i+1,flush=True)
    if rows: np.array(rows,dtype=DT).tofile(raw_file); nrows+=len(rows)
    raw_file.close(); del rows
    a=np.memmap(raw_path,dtype=DT,mode='r+',shape=(nrows,))
    # Order/ID diagnostics are descriptive; IDs are never production features.
    ids=a['id'].astype(float); pos=np.arange(len(a),dtype=float)
    info={'rows':len(a),'sha256':sha.hexdigest(),'id_duplicates':duplicates(a['id']),
          'id_order_correlation':float(np.corrcoef(ids,pos)[0,1]),'countries':{}}
    for country,s in stats.items():
        b=a[a['country']==countries[country]]
        info['countries'][country]={'counts':dict(s),'length_quantiles':{f:hist_quant(lengths[(country,f)]) for f in ['name','address']},
             'raw_duplicates':duplicates(b['raw']),'normalized_duplicates':duplicates(b['norm']),
             'normalized_name_duplicates':duplicates(b['name']),'suffix_record_counts':dict(suffix[country]),'top_name_final_tokens':tail[country].most_common(20)}
    a.sort(order='id'); np.save(cache,a); report.write_text(json.dumps(info,indent=2),encoding='utf-8')
    del a
    return info,np.load(cache,mmap_mode='r')
def lookup(a,ids):
    p=np.searchsorted(a['id'],ids); valid=p<len(a); p=np.minimum(p,len(a)-1); valid &= a['id'][p]==ids
    return a[p],valid
def lookup_secondary(s2,s3,ids):
    result=np.zeros(len(ids),dtype=DT); valid=np.zeros(len(ids),dtype=bool)
    for source,table in [(2,s2),(3,s3)]:
        mask=ids//10**12==source
        if np.any(mask): result[mask],valid[mask]=lookup(table,ids[mask])
    return result,valid
def main():
    p=argparse.ArgumentParser(); p.add_argument('--data',type=Path,required=True); p.add_argument('--out',type=Path,required=True); args=p.parse_args()
    out=args.out; out.mkdir(parents=True,exist_ok=True); countries={}; arrays={}; report={'files':{}}
    start=time.time()
    for split in ['train','test']:
        for src in [1,2,3]:
            name=f'{split}_source{src}'; info,a=profile(args.data/split/(name+'.tsv'),out,countries)
            info['source_prefix_violations']=int(np.sum(a['id']//10**12!=src))
            # Restore country codes on resume from a separate manifest.
            if (out/'countries.json').exists(): countries.update(json.loads((out/'countries.json').read_text()))
            arrays[name]=a; report['files'][name]=info
            (out/'countries.json').write_text(json.dumps(countries))
            print('profile complete',name,len(a),flush=True)
    s1=arrays['train_source1']; s2=arrays['train_source2']; s3=arrays['train_source3']
    gt=np.lib.format.open_memmap(out/'truth.npy',mode='w+',dtype='u8',shape=(len(s1),3)); dist=Counter(); bycountry=defaultdict(Counter); duplicate_lists=0
    edge_buffer=[]; edge_count=0; truth_count=0
    edge_file=open(out/'edges.raw','wb')
    with open(args.data/'train/train_ground_truth.tsv',encoding='utf-8',newline='') as f:
        for r in csv.DictReader(f,delimiter='\t'):
            q=ident(r['source1_entity_id']); ms=[ident(x) for x in r['matched_entity_ids'].split(',') if x]
            duplicate_lists+=len(ms)!=len(set(ms)); ms=sorted(set(ms)); gt[truth_count]=(q,len(ms),int(any(x//10**12==2 for x in ms) and any(x//10**12==3 for x in ms))); truth_count+=1
            edge_buffer.extend((q,x) for x in ms); dist[len(ms)]+=1
            if len(edge_buffer)>=100000:
                np.asarray(edge_buffer,dtype='u8').tofile(edge_file); edge_count+=len(edge_buffer); edge_buffer=[]
    if edge_buffer: np.asarray(edge_buffer,dtype='u8').tofile(edge_file); edge_count+=len(edge_buffer)
    edge_file.close(); del edge_buffer
    assert truth_count==len(s1), 'Ground truth row count differs from source1; inspect before proceeding'
    gt.flush(); edges=np.memmap(out/'edges.raw',dtype='u8',mode='r',shape=(edge_count,2))
    np.save(out/'edges.npy',edges)
    qpos=np.searchsorted(s1['id'],gt[:,0]); ok=qpos<len(s1); qpos=np.minimum(qpos,len(s1)-1); ok&=s1['id'][qpos]==gt[:,0]; a_country=s1['country'][qpos]; sums=Counter()
    for start_edge in range(0,len(edges),100000):
        block=edges[start_edge:start_edge+100000]; b,ok2=lookup_secondary(s2,s3,block[:,1]); left,ok3=lookup(s1,block[:,0])
        sums['unknown']+=int(np.sum(~ok2)); sums['country']+=int(np.sum(left['country']!=b['country']))
        for field in ['name','addr','digit']: sums[field]+=int(np.sum(left[field]==b[field]))
    for country,c in countries.items():
        part=gt[a_country==c]; bycountry[country]={'entities':len(part),'singletons':int(np.sum(part[:,1]==0)), 'both_sources':int(np.sum(part[:,2])), 'cardinality':dict(Counter(map(int,part[:,1])))}
    _,counts=np.unique(edges[:,1],return_counts=True)
    report['truth']={'entities':len(gt),'edges':len(edges),'cardinality':dict(dist),'singleton_rate':float(np.mean(gt[:,1]==0)),
        'both_source_rate':float(np.mean(gt[:,2])), 'secondary_multiple_owners':int(np.sum(counts>1)), 'duplicate_ids_within_truth_lists':duplicate_lists,
        'duplicate_truth_queries':duplicates(gt[:,0]), 'truth_queries_missing_source':int(np.sum(~ok)), 'source1_without_truth':len(s1)-intersection_count(s1['id'],gt[:,0]),
        'unknown_truth_targets':sums['unknown'], 'country_disagreements':sums['country'],
        'normalized_name_equal_rate':sums['name']/len(edges), 'normalized_address_equal_rate':sums['addr']/len(edges),
        'numeric_signature_equal_rate':sums['digit']/len(edges), 'by_country':dict(bycountry)}
    del a_country,qpos,left,b,counts
    report['cross_split']={}
    for src in [1,2,3]:
        a=arrays[f'train_source{src}']; b=arrays[f'test_source{src}']
        report['cross_split'][str(src)]={'shared_ids':intersection_count(a['id'],b['id']), 'shared_normalized_signatures':intersection_count(a['norm'],b['norm'])}
    with open(args.data/'train/train_ground_truth.tsv','rb') as f: report['truth_sha256']=hashlib.file_digest(f,'sha256').hexdigest()
    report['countries']=countries; report['seconds']=time.time()-start
    (out/'audit.json').write_text(json.dumps(report,indent=2),encoding='utf-8'); print(json.dumps(report['truth'],indent=2),flush=True)
if __name__=='__main__': main()
