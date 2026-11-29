import itertools, sys, unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from decision import f05,expected_f05,independent_joint,macro_f05

class TestDecision(unittest.TestCase):
    def test_metric(self):
        self.assertEqual(f05([],[]),1)
        self.assertEqual(f05([],[1]),0)
        self.assertEqual(f05([1],[]),0)
        self.assertAlmostEqual(f05([1,2],[1,2,3]),2.5/3.5)
        with self.assertRaises(ValueError): macro_f05({1:[]},{})
    def test_expected_against_all_subsets(self):
        # Exhaustive independent world probabilities, not a mirror of GFM code.
        for p in [[.2,.8,.6],[0.,1.,.5],[.05,.02],[.51,.49,.9,.3]]:
            n=len(p); masks=list(itertools.product([0,1],repeat=n)); utilities={}
            for out in masks:
                chosen=tuple(i for i,x in enumerate(out) if x); value=0
                for world in masks:
                    prob=1
                    for i,y in enumerate(world): prob*=p[i] if y else 1-p[i]
                    value+=prob*f05([i for i,y in enumerate(world) if y],chosen)
                utilities[chosen]=value
            joint,p0=independent_joint(p); ids,u,_=expected_f05(joint,p0)
            self.assertAlmostEqual(u,max(utilities.values()))
            self.assertAlmostEqual(u,utilities[tuple(sorted(ids))])
    def test_outside_candidate_truth(self):
        # Candidate always true; exactly three total matches, two unretrieved.
        ids,u,_=expected_f05([[0,0,0,1]],0)
        self.assertEqual(ids,[0]); self.assertAlmostEqual(u,1.25/1.75)
    def test_correlated_worlds(self):
        import numpy as np
        worlds=[([], .10),([0], .24),([1,2,3], .41),([0,1,4], .25)]
        q=np.zeros((4,4))
        for truth,prob in worlds:
            for j in truth:
                if j<4: q[j,len(truth)]+=prob
        ids,u,_=expected_f05(q,.10)
        brute=[]
        for mask in itertools.product([0,1],repeat=4):
            selected=[j for j,b in enumerate(mask) if b]
            brute.append(sum(prob*f05(truth,selected) for truth,prob in worlds))
        self.assertAlmostEqual(u,max(brute))
        self.assertAlmostEqual(u,sum(prob*f05(truth,ids) for truth,prob in worlds))
if __name__=='__main__': unittest.main()
