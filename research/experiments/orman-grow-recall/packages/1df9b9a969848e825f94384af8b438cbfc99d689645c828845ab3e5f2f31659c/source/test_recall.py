import unittest,copy
import numpy as np
import recall_run as m
class Tests(unittest.TestCase):
    def test_banks(self):
        raw,b=m.banks();self.assertEqual(len(raw['audit']),24);self.assertEqual(len(raw['old']),96)
        for k,v in raw.items():self.assertEqual(sum(x[2] for x in v)*2,len(v),k)
    def test_synonym_split(self):
        raw,_=m.banks();self.assertTrue(all(m.FAMILIES[f][2][y][2] in s for _,s,y,f in raw['novel']))
        self.assertTrue(all(m.FAMILIES[f][2][y][2] not in s for k in ['old','relation','context'] for _,s,y,f in raw[k]))
    def test_fork(self):
        _,b=m.banks();base=m.initial(11);before=m.digest(base);child=copy.deepcopy(base);m.update(child,*m.sample(b['old'],m.rng(1),m.B));self.assertEqual(m.digest(base),before);self.assertNotEqual(m.digest(child),before)
    def test_reproducibility(self):
        self.assertEqual(m.digest(m.initial(11)),m.digest(m.initial(11)));self.assertNotEqual(m.digest(m.initial(11)),m.digest(m.initial(23)))
    def test_shared_stream(self):
        _,b=m.banks();x,y=m.sample(b['new0_train'],m.rng(11,10,0,1),m.B);a,c=m.sample(b['new0_train'],m.rng(11,10,0,1),m.B);np.testing.assert_array_equal(x,a);np.testing.assert_array_equal(y,c)
    def test_cross(self):
        raw,_=m.banks();self.assertEqual(len(raw['cross']),2*len(raw['old']));self.assertEqual(len(raw['cross_audit']),2*len(raw['audit']))
    def test_budget(self):
        self.assertEqual(m.TOTAL,420);self.assertEqual(len(m.SEEDS)*m.PRE*m.B+len(m.SEEDS)*len(m.METHODS)*m.PHASES*m.STEPS*m.B,311040)
if __name__=='__main__':unittest.main()
