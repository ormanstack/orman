import unittest, numpy as np
from collections import Counter
from grow_night_data import *
from rooms_data import banks as old_banks
class GrowNight(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.d=banks()
    def test_bank(self):self.assertTrue(validate(self.d))
    def test_previous_bank_disjoint(self):
        p,d,h=self.d;t0,d0,h0=old_banks();key=lambda r:tuple(sorted(f[:3] for f in r['facts']))
        self.assertFalse({key(r) for r in p['single']+sum(d.values(),[])+sum(h.values(),[])}&{key(r) for r in t0+sum(d0.values(),[])+sum(h0.values(),[])})
    def test_budget(self):self.assertEqual(len(specs())*len(SEEDS)*STEPS*BATCH,5184000)
    def test_repeat(self):
        for n in (0,1,2,4):
            k,i=schedule('replay',n,42,0);self.assertEqual(k.count('2'),8-n);self.assertEqual(len(k),8)
    def test_pairs(self):
        k,_=schedule('mixed',0,42,0);self.assertEqual(Counter(k),{'single':4,'pair':4});self.assertFalse(any(len(r['axes'])==3 for rs in self.d[0].values() for r in rs))
    def test_adapt(self):
        p=probabilities({k:{'total':10,'correct':c} for k,c in zip(GROUPS,[10,2,5])});self.assertAlmostEqual(p.sum(),1);self.assertGreater(p[1],p[2]);self.assertGreater(p[2],p[0]);self.assertEqual(schedule('adaptive',0,42,0,p)[0].count('pair'),2)
    def test_matched(self):
        p=[.1,.8,.1];self.assertTrue(np.array_equal(schedule('uniform',0,42,2)[1],schedule('adaptive',0,42,2,p)[1]));self.assertEqual(schedule('uniform',0,42,2)[0].count('pair'),2)
    def test_arrays(self):
        b=batches(self.d[0]);self.assertTrue(all(len(x)==576 for v in b.values() for x in v));self.assertTrue(all(np.allclose(v[-1].sum(1),1) for v in b.values()))
if __name__=='__main__':unittest.main()
