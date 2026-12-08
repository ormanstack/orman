import unittest
from curiosity_run import *
class Tests(unittest.TestCase):
    def test_fork(self):
        a=initial(11);h=digest(a);b=copy.deepcopy(a);update(b,*batch(11,0,0,2));self.assertEqual(digest(a),h);self.assertNotEqual(digest(b),h)
    def test_splits(self):
        sets=[{x.tobytes() for x in bank(11,s,0,2,N)[0]} for s in (2,3,4,10,11)];self.assertTrue(all(not a&b for i,a in enumerate(sets) for b in sets[i+1:]))
    def test_budgets(self):
        for t in range(K):self.assertEqual(batch(11,0,0,t)[0].shape,(BATCH,8+K))
    def test_policies(self):
        v=np.zeros(K,dtype=int);d=np.arange(K)/K;e=np.zeros(K);self.assertEqual(choose('weak',11,0,d,e,v)[0],0);self.assertEqual(len({choose('equal',11,r,d,e,v)[0] for r in range(K)}),K)
        for a in ('progress','balanced'):
            v[:]=0
            for r in range(K):t,_=choose(a,11,r,d,e,v);v[t]+=1
            self.assertTrue((v==1).all())
    def test_gate(self):
        b=np.ones((K,N),bool);b[2]=False;a=b.copy();a[2]=True;self.assertTrue(gate(b,a,b,2)['accepted']);self.assertFalse(gate(b,b,b,2)['accepted']);a[0]=False;self.assertFalse(gate(b,a,b,2)['accepted'])
    def test_repro(self):
        a=initial(11);b=initial(11)
        for j in range(3):update(a,*batch(11,0,j,3));update(b,*batch(11,0,j,3))
        self.assertEqual(digest(a),digest(b))
if __name__=='__main__':unittest.main()
