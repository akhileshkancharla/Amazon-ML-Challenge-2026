"""Offline validation oracles for scored candidates; never use test labels.
Input JSON: {truth:{q:[ids]}, scores:{q:{id:probability}}, prediction:{q:[ids]}}.
Small/medium reference implementation; production uses incremental threshold sweeps.
"""
import argparse,json
from pathlib import Path
import numpy as np
from decision import f05,macro_f05,candidate_oracle,prefix_oracle

def analyze(payload):
    truth=payload['truth']; scores=payload['scores']; prediction=payload['prediction']
    if set(truth)!=set(scores) or set(truth)!=set(prediction): raise ValueError('Query mismatch')
    ranked={q:sorted(s,key=lambda j:(-s[j],j)) for q,s in scores.items()}
    candidates={q:list(s) for q,s in scores.items()}
    if any(not set(prediction[q])<=set(candidates[q]) for q in truth): raise ValueError('Prediction outside candidates')
    # Strict > cutoff; boundaries include -inf/all and max/all-empty.
    cutoffs=[float('-inf')]+sorted({p for s in scores.values() for p in s.values()})
    def threshold(t2,t3):
        return {q:[j for j,p in s.items() if p>(t2 if j.startswith('S2-') else t3)] for q,s in scores.items()}
    global_scores=[macro_f05(truth,threshold(t,t)) for t in cutoffs]
    grid=sorted(set(float(x) for x in np.quantile(cutoffs[1:],[i/20 for i in range(21)]))) if len(cutoffs)>1 else [1.]
    grid=[float('-inf')]+grid
    source_score=max(macro_f05(truth,threshold(t2,t3)) for t2 in grid for t3 in grid)
    max_k=max(map(len,ranked.values()),default=0)
    best_top=max(macro_f05(truth,{q:r[:k] for q,r in ranked.items()}) for k in range(max_k+1))
    c=candidate_oracle(truth,candidates); prefix=prefix_oracle(truth,ranked); deployed=macro_f05(truth,prediction)
    singletons=[q for q,t in truth.items() if not t]
    singleton_loss=sum(bool(prediction[q]) for q in singletons)/len(truth)
    return {'candidate_oracle':c,'global_threshold_oracle':max(global_scores),'source_threshold_21_quantile_grid_oracle':source_score,
            'best_shared_top_k':best_top,'per_query_prefix_oracle':prefix,'deployed':deployed,'blocking_loss':1-c,
            'ranking_prefix_loss':c-prefix,'candidate_to_deployed_gap':c-deployed,'singleton_loss_contribution':singleton_loss,
            'calibration_loss':None,'calibration_note':'Not identifiable as a unique additive loss; requires cross-fitted calibrated-score comparison.',
            'scope':'Optimistic label-aware diagnostics, not unbiased deployed-policy evaluation.'}
def main():
    p=argparse.ArgumentParser(); p.add_argument('--input',type=Path,required=True); p.add_argument('--out',type=Path,required=True); a=p.parse_args()
    a.out.write_text(json.dumps(analyze(json.loads(a.input.read_text())),indent=2))
if __name__=='__main__': main()
