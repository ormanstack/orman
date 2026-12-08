import unittest
import numpy as np
from trust_run import *
class TrustTests(unittest.TestCase):
    def test_fork_optimizer(self):
        p=initial(11);h=digest(p);c=fork(p);update(c,*train_batch(11,0,'good'));self.assertEqual(digest(p),h);self.assertNotEqual(digest(c),h);self.assertEqual(digest(fork(p)),h)
    def test_splits(self):
        for t in range(3):
            sets=[{x.tobytes() for x in bank(11,s,t,512)[0]} for s in (2,3,4,1000,101000)]
            self.assertTrue(all(not a&b for i,a in enumerate(sets) for b in sets[i+1:]))
    def test_matched_inputs(self):
        x,y=train_batch(11,0,'good');xr,yr=train_batch(11,0,'random');xd,yd=train_batch(11,0,'damage');np.testing.assert_array_equal(x,xr);np.testing.assert_array_equal(x,xd);np.testing.assert_array_equal(y[:32],yr[:32]);np.testing.assert_array_equal(y[:32],1-yd[:32]);np.testing.assert_array_equal(y[32:],yd[32:])
    def test_gate(self):
        old=np.ones(512,dtype=bool);target=np.zeros(512,dtype=bool);b=[old,old,target];self.assertFalse(gate(b,b)['accepted']);self.assertTrue(gate(b,[old,old,old])['accepted']);self.assertFalse(gate(b,[target,old,old])['accepted'])
    def test_reproducibility(self):
        a=initial(23);b=initial(23)
        for i in range(5):update(a,*train_batch(23,i,'good'));update(b,*train_batch(23,i,'good'))
        self.assertEqual(digest(a),digest(b))
if __name__=='__main__':unittest.main()
