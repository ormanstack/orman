import unittest,numpy as np
from combine_workshop_data import *
from combine_workshop_run import source_scores,intersection
from scale_metrics import summarize
class Workshop(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.data=banks()
    def test_data(self):self.assertTrue(validate(self.data))
    def test_determinism(self):self.assertEqual(self.data,banks())
    def test_intersection(self):
        r=next(r for r in self.data[2]['triple'] if len(r['target'])==1);parts=components(r)
        fs=[];zs=[]
        for p in parts:
            f=np.full(48,-1.);z=np.zeros((48,145));f[p['focus_positions']]=1
            for j,t in zip(p['focus_positions'],p['target']):z[j,t[0]]=1
            fs.append(f);zs.append(z)
        f,z=intersection(r,parts,fs,zs);self.assertEqual(np.flatnonzero(f>0).tolist(),r['focus_positions']);self.assertEqual(summarize([r],[f],[z])['correct'],1)
        fs[0][:]=-1;f,z=intersection(r,parts,fs,zs);self.assertFalse(np.any(f>0))
    def test_source_mask(self):
        r=self.data[2]['triple'][0];f=source_scores(r,np.ones(48));self.assertEqual(np.flatnonzero(f>0).tolist(),list(range(1,1+len(tokens(r['turns'][0]['text'])))))
    def test_empty_targets(self):
        r=next(r for r in self.data[2]['triple'] if not r['target']);parts=components(r);ff=[];zz=[]
        for p in parts:
            f=np.full(48,-1.);f[p['focus_positions']]=1;ff.append(f);zz.append(np.zeros((48,145)))
        f,z=intersection(r,parts,ff,zz);self.assertEqual(summarize([r],[f],[z])['correct'],1)
if __name__=='__main__':unittest.main()
