import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from oracle import analyze
class TestOracle(unittest.TestCase):
    def test_known_blocking_loss(self):
        p={'truth':{'a':['S2-1','S3-1'],'b':[]},'scores':{'a':{'S2-1':.9,'S2-2':.1},'b':{'S3-2':.2}},'prediction':{'a':['S2-1'],'b':[]}}
        a=analyze(p)
        self.assertAlmostEqual(a['candidate_oracle'],(1.25/1.5+1)/2)
        self.assertAlmostEqual(a['deployed'],a['candidate_oracle'])
        self.assertAlmostEqual(a['global_threshold_oracle'],a['candidate_oracle'])
        self.assertEqual(a['singleton_loss_contribution'],0)
        self.assertEqual(a['ranking_prefix_loss'],0)
if __name__=='__main__': unittest.main()
