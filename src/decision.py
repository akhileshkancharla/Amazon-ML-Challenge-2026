"""Exact competition metric and expected-F0.5 decisions from coherent joint inputs.
No claim that marginal pair probabilities alone identify the optimal decision.
"""
import numpy as np

def f05(truth, prediction):
    t,p=set(truth),set(prediction)
    if not t: return float(not p)
    return 1.25*len(t&p)/(len(p)+.25*len(t))

def macro_f05(truth, prediction):
    if set(truth)!=set(prediction): raise ValueError('Query sets must be identical')
    if not truth: raise ValueError('No queries')
    return float(np.mean([f05(t,prediction[q]) for q,t in truth.items()]))

def candidate_oracle(truth, candidates):
    return macro_f05(truth,{q:set(t)&set(candidates[q]) for q,t in truth.items()})

def prefix_oracle(truth, ranked):
    return float(np.mean([max(f05(t,ranked[q][:k]) for k in range(len(ranked[q])+1)) for q,t in truth.items()]))

def expected_f05(joint, p_zero, max_k=None):
    """joint[j,m] = P(candidate j true AND TOTAL true cardinality=m).
    m includes positives outside the candidate set. Not P(j true | m).
    Returns best indices, utility, and utility of optimal set of each size.
    Top-k is re-ranked for each k; a fixed marginal-probability ranking is not
    generally optimal under correlated labels/cardinality.
    """
    q=np.asarray(joint,dtype=float)
    if q.ndim!=2 or np.any(q<0) or not np.isfinite(q).all(): raise ValueError('Invalid joint')
    if not 0<=p_zero<=1 or np.any(q[:,0]>1e-12): raise ValueError('Invalid zero state')
    if np.any(q.sum(axis=1)>1-p_zero+1e-8): raise ValueError('Incoherent marginals')
    n=q.shape[0]; cap=n if max_k is None else min(n,max_k)
    m=np.arange(q.shape[1]); best=np.array([],dtype=int); utility=float(p_zero); scores=[utility]
    for k in range(1,cap+1):
        weights=1.25*(q/(k+.25*m)).sum(axis=1)
        # Stable index breaks ties; strict utility comparison prefers smaller sets.
        ids=np.argsort(-weights,kind='stable')[:k]; score=float(weights[ids].sum()); scores.append(score)
        if score>utility: best,utility=ids,score
    return best.tolist(),utility,scores

def independent_joint(probabilities):
    """Exact joint under conditional independence, assuming zero blocking misses.
    Reference O(n^3) implementation for small neighborhoods, not full-scale code.
    """
    p=np.asarray(probabilities,dtype=float)
    if np.any((p<0)|(p>1)): raise ValueError('Invalid probability')
    n=len(p); q=np.zeros((n,n+1))
    for j in range(n):
        distribution=np.array([1.])
        for i in range(n):
            if i!=j: distribution=np.convolve(distribution,[1-p[i],p[i]])
        q[j,1:]=p[j]*distribution
    return q,float(np.prod(1-p))

def oracle_breakdown(truth, candidates, ranked, deployed):
    c=candidate_oracle(truth,candidates); r=prefix_oracle(truth,ranked); d=macro_f05(truth,deployed)
    return {'candidate_oracle':c,'prefix_oracle':r,'deployed':d,'blocking_loss':1-c,
            'ranking_prefix_loss':c-r,'prefix_decision_gap':r-d,
            'note':'Decision gap need not be positive if deployed sets are not fixed-ranking prefixes. Calibration and decoding are not uniquely separable.'}
