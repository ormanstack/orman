import unittest,numpy as np
import run as r
import ladder as l
class Test(unittest.TestCase):
 def test_nested(self):
  ws=[r.world(2101,'xor',n) for n in r.COUNTS]
  for a,b in zip(ws,ws[1:]):self.assertTrue(set(a['ex'])<=set(b['ex']));self.assertTrue(np.array_equal(a['held'],b['held']))
  self.assertTrue(np.array_equal(ws[2]['ex'],l.world(2101,'xor',8)['ex']))
 def test_labels(self):
  w=r.world(3101,'gate',16);self.assertEqual(set(np.where(w['y']!=w['clean'])[0]),set(w['ex']));self.assertFalse(set(w['held'])&set(w['ex']))
 def test_normal_gradient(self):
  w=r.world(2101,'xor',8);b=l.bank(w,w['train'][:4],2101,1,2);p=l.init(2101,64,'learned');a,g=l.lossgrad(p,b,'learned');aa,gg=r.gradient(p,b,'normal',1,10);self.assertAlmostEqual(a,aa,places=6)
  for x,y in zip(g,gg):np.testing.assert_allclose(x,y,atol=1e-6)
 def test_robust_gradient(self):
  w=r.world(2101,'xor',8);b=l.bank(w,w['train'][:4],2101,1,2);p=l.init(2101,64,'learned');_,g=r.gradient(p,b,'robust',1,10);idx=(0,0);a=p[2][idx];p[2][idx]=a+.001;f1=r.gradient(p,b,'robust',1,10)[0];p[2][idx]=a-.001;f2=r.gradient(p,b,'robust',1,10)[0];self.assertAlmostEqual(float(g[2][idx]),(f1-f2)/.002,delta=.0003)
 def test_memory(self):
  w=r.world(2101,'xor',8);b=l.bank(w,w['train'],2101,1,2);h=l.bank(w,w['held'],2101,2,2);p=l.init(2101,64,'learned');tab=r.residual(p,b);self.assertFalse(set(tab)&set(h['ids']));self.assertEqual(r.score(p,h),r.score(p,h,tab))
 def test_smoke(self):
  for method in r.METHODS:
   a=r.experiment(2101,'xor',8,method,8);self.assertEqual(a['examples'],256);self.assertEqual(a['held'],a['residual']['held'])
if __name__=='__main__':unittest.main()
