import unittest,tempfile
from pathlib import Path
import numpy as np
import run as m
class Test(unittest.TestCase):
 def test_split(self):
  b,f,h=m.mapping(901);self.assertEqual(sorted(v for p in h.values() for v in p),list(range(8)))
  for c in range(4):
   x,y=m.bank(901,1,c,3);z,w=m.bank(901,2,c,3,True);self.assertEqual(len(set(x[0,:,:8].argmax(1))&set(z[0,:,:8].argmax(1))),0);self.assertEqual(np.bincount(y.ravel()).tolist(),[9]*4);self.assertEqual(np.bincount(w.ravel()).tolist(),[3]*4)
 def test_conflict(self):
  b,f,h=m.mapping(901);self.assertEqual(sum(f),2)
  for c in range(4):
   for held in (False,True):
    x,y=m.bank(901,1,c,2,held);np.testing.assert_array_equal(y//2,b[x[:,:,:8].argmax(-1)]^f[c]);np.testing.assert_array_equal(y%2,x[:,:,12:14].argmax(-1))
 def test_budgets(self):
  order=[3,0,2,1]
  for s in range(4):
   a=m.schedule(901,s,order,'seq',3);b=m.schedule(901,s,order,'extra',3);r=m.schedule(901,s,order,'replay',3);j=m.schedule(901,s,order,'joint',3)
   for (c,i),(d,k),(e,l),(g,h) in zip(a,b,r,j):
    self.assertEqual(len(c),len(e));self.assertEqual(len(c),len(g));np.testing.assert_array_equal(c,d[:32]);np.testing.assert_array_equal(i,k[:32]);self.assertEqual(len(d),32 if s==0 else 64);self.assertTrue(set(e).issubset(order[:s+1]))
 def test_gradients(self):
  x,y=m.flat(m.bank(901,1,0,2));x=x[:9];y=y[:9]
  for a in m.ARCH:
   p=m.init(901,a);loss,g=m.loss_grad(p,x,y,a)
   for w,d in zip(p,g):
    for ix in [tuple(0 for _ in w.shape),tuple(v-1 for v in w.shape)]:
     old=w[ix];w[ix]=old+1e-5;l1=m.loss_grad(p,x,y,a)[0];w[ix]=old-1e-5;l2=m.loss_grad(p,x,y,a)[0];w[ix]=old;self.assertAlmostEqual((l1-l2)/2e-5,d[ix],places=6)
 def test_parameter_match(self):
  a=sum(p.size for p in m.init(901,'mlp'));b=sum(p.size for p in m.init(901,'interaction'));self.assertLess(abs(a-b)/a,.10)
 def test_short(self):
  with tempfile.TemporaryDirectory() as d:
   r=m.run(Path(d)/'report.json',seeds=(901,),steps=2,groups=2);self.assertEqual(r['completed_runs'],16);self.assertEqual(r['actual_examples_completed'],4*(4*4*2*32+3*2*32));self.assertEqual(len(r['summary']),16);self.assertEqual(r['state'],'complete')
if __name__=='__main__':unittest.main()
