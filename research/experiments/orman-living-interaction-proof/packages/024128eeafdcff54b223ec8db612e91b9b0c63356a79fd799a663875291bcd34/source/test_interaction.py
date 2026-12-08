import unittest,tempfile,contextlib,io
from pathlib import Path
import numpy as np
import run as r
class Test(unittest.TestCase):
 def test_split(self):
  for seed in r.SEEDS:
   w=r.world(seed);self.assertEqual(len(w['held']),32);self.assertFalse(set(w['held'])&set(w['train']));self.assertTrue(set(w['exceptions'])<=set(w['train']));t=w['triples'][w['train']]
   for a,b,n in ((0,1,32),(0,2,32),(1,2,16)):self.assertEqual(len(np.unique(t[:,[a,b]],axis=0)),n)
 def test_counter(self):
  w=r.world(1101);x,y,idx=r.bank(w,w['held'],1101,1,2);z=r.counter(x);self.assertTrue(np.all((x!=z).sum(1)==1));self.assertTrue(np.all(x[:,::2]==z[:,::2]));self.assertTrue(np.array_equal(y//2,w['relation'][idx]));self.assertTrue(np.array_equal(np.sort(x[:,::2],1),np.tile(np.arange(14,19),(len(x),1))))
 def test_gradient(self):
  w=r.world(1101);x,y,_=r.bank(w,w['held'][:2],1101,1,1)
  for arch in r.ARCH:
   p=r.init(1101,arch);loss,g=r.loss_grad(p,x,y,arch)
   for k,a in enumerate(p):
    ix=np.unravel_index(np.argmax(abs(g[k])),a.shape);old=a[ix];a[ix]=old+1e-5;l1=r.loss_grad(p,x,y,arch)[0];a[ix]=old-1e-5;l2=r.loss_grad(p,x,y,arch)[0];a[ix]=old;self.assertAlmostEqual((l1-l2)/2e-5,g[k][ix],places=6)
 def test_budget(self):
  sizes=[100]*8;order=list(range(8));s={m:r.schedule(1101,2,order,m,3,sizes) for m in r.PROTOCOL};self.assertTrue(all(len(c)==32 for c,i in s['replay']));self.assertTrue(all(len(c)==64 for c,i in s['extra']));self.assertTrue(all(np.array_equal(a[1],b[1][:32]) for a,b in zip(s['seq'],s['extra'])));self.assertTrue(all(np.array_equal(a[1][:16],b[1][:16]) for a,b in zip(s['seq'],s['replay'])))
 def test_oracle_permutation(self):
  w=r.world(1101);x,y,_=r.bank(w,w['held'][:2],1101,1,1);z=x.reshape(-1,5,2)[:,::-1].reshape(-1,10);p=r.init(1101,'oracle');np.testing.assert_allclose(r.forward(p,x,'oracle')[0],r.forward(p,z,'oracle')[0],atol=1e-12)
 def test_tiny(self):
  with tempfile.TemporaryDirectory() as d,contextlib.redirect_stdout(io.StringIO()):
   v=r.run(Path(d)/'r.json',seeds=[1101],steps=1,repeats=1);self.assertEqual(v['completed_runs'],16);self.assertEqual(v['actual_examples_completed'],4*(3*8*32+15*32));self.assertEqual(v['state'],'complete')
if __name__=='__main__':unittest.main()
