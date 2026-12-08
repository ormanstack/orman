import unittest,numpy as np
from rooms_data import *
from rooms_run import COMMON
from scale_metrics import summarize
from combine_workshop_run import source_scores
class Rooms(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.data=banks()
    def test_data(self):self.assertTrue(validate(self.data))
    def test_matched(self):
        t,d,h=balance_banks();self.assertEqual(self.data,(t['active'],d['active'],h['active']))
    def test_budget(self):
        self.assertEqual(len(SEEDS)*len(ARMS)*STEPS*BATCH,216000)
        self.assertEqual(len(self.data[0]),576)
    def test_routes(self):
        for k,rows in self.data[2].items():
            r=routes(rows);self.assertTrue(np.allclose(r.sum(axis=1),1));self.assertTrue(np.all((r>0).sum(axis=1)==len(rows[0]['axes'])))
    def test_masks(self):
        mask=np.arange(48)[None,:]//16==np.arange(3)[:,None];self.assertTrue(np.all(mask.sum(0)==1));self.assertTrue(np.all(mask.sum(1)==16))
        s=np.ones((2,48,1,48));sr=s*mask[None,None,:,:];self.assertEqual(sr.shape,(2,48,3,48));self.assertTrue(np.all(sr.sum(-1)==16))
    def test_metrics(self):
        rows=self.data[2]['triple'][:6];ff=[];zz=[]
        for r in rows:
            f=np.full(48,-1.);z=np.zeros((48,145));f[r['focus_positions']]=1
            for j,t in zip(r['focus_positions'],r['target']):z[j,t[0]]=1
            ff.append(source_scores(r,f));zz.append(z)
        self.assertEqual(summarize(rows,ff,zz)['correct'],len(rows))
if __name__=='__main__':unittest.main()
