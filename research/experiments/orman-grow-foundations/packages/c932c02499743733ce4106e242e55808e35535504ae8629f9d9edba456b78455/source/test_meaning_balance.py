import unittest,numpy as np
from meaning_balance_data import *
from meaning_balance_run import COMMON
from combine_workshop_run import source_scores
from scale_metrics import summarize,calibrate
class Balance(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.data=banks()
    def test_valid(self):self.assertTrue(validate(self.data))
    def test_deterministic(self):self.assertEqual(self.data,banks())
    def test_training(self):
        t,_,_=self.data
        self.assertEqual(sum(x['axes']==(2,) for x in t['active']),192)
        self.assertTrue(all(len(r['axes'])==1 for rr in t.values() for r in rr))
    def test_groups(self):
        for _,split in enumerate(self.data[1:]):
            for a in ARMS:self.assertTrue(set(COMMON)<=set(split[a]))
            self.assertNotIn('status',split['base']);self.assertIn('status',split['active'])
    def test_metrics(self):
        rr=self.data[2]['extra']['color'][:6];fs=[];zs=[]
        for r in rr:
            f=np.full(48,-1.);z=np.zeros((48,145));f[r['focus_positions']]=1
            for j,t in zip(r['focus_positions'],r['target']):z[j,t[0]]=1
            fs.append(source_scores(r,f));zs.append(z)
        self.assertEqual(summarize(rr,fs,zs)['correct'],len(rr));self.assertEqual(calibrate(rr,fs)[1],len(rr))
if __name__=='__main__':unittest.main()
