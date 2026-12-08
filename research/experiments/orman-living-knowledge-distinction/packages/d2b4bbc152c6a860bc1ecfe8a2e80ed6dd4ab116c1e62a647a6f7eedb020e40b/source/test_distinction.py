import unittest, tempfile, contextlib, io
from pathlib import Path
import numpy as np
import run as r

class Tests(unittest.TestCase):
 def test_splits_and_coverage(self):
  for s in r.SEEDS:
   for rule in r.RULES:
    a=r.world(s,rule,'structured');b=r.world(s,rule,'random')
    self.assertEqual([len(a[k]) for k in ('train','verify','audit')],[80,16,32]);self.assertEqual(len(set(np.r_[a['train'],a['verify'],a['audit']])),128)
    for k in ('train','verify','audit'):
     ids=np.repeat(a[k],4)*4+np.tile(np.arange(4),len(a[k]));self.assertTrue(np.any(a['flip'][ids]));self.assertEqual(a['flip'][ids].sum(),b['flip'][ids].sum())
    self.assertTrue(np.array_equal(a['observed']^a['base'],a['flip']))
 def test_bank_labels_and_context(self):
  w=r.world(4101,'xor','structured');b=r.bank(w,'train',4101,2);self.assertTrue(np.array_equal(b['y'],w['observed'][b['ids']]))
  self.assertFalse('base' in b);self.assertFalse('flip' in b);self.assertEqual(set(b['ids']%4),{0,1,2,3})
 def test_invariance(self):
  w=r.world(4101,'xor','structured');b=r.bank(w,'audit',4101,4);p=r.init(4101);pred=r.forward(p,b,'invariant')[0]
  for triple in np.unique(b['ids']//4):
   z=pred[b['ids']//4==triple];self.assertTrue(np.allclose(z,z[0],atol=1e-6))
 def test_gate(self):
  p={'context':np.ones(20,int),'invariant':np.zeros(20,int)};self.assertEqual(r.decide(p,None)['choice'],'abstain');self.assertEqual(r.decide(p,np.ones(20,int))['choice'],'context');self.assertEqual(r.decide(p,np.zeros(20,int))['choice'],'invariant');self.assertEqual(r.decide(p,np.tile([0,1],10))['choice'],'abstain')
 def test_gradient(self):
  w=r.world(4101,'xor','structured');b=r.l.sub(r.bank(w,'train',4101),np.arange(32));p=[a.astype(np.float64) for a in r.init(4101)]
  for mode in r.MODELS:
   _,g=r.gradient(p,b,mode)
   for j,idx in [(0,(1,2)),(2,(3,0)),(4,(0,1)),(4,(3,2))]:
    orig=p[j][idx];eps=1e-5;p[j][idx]=orig+eps;lp=r.gradient(p,b,mode)[0];p[j][idx]=orig-eps;lm=r.gradient(p,b,mode)[0];p[j][idx]=orig;self.assertAlmostEqual(float(g[j][idx]),(lp-lm)/(2*eps),places=5)
 def test_pair_no_evidence(self):
  w=r.world(4101,'xor','structured');v=r.bank(w,'verify',4101,1);a=r.bank(w,'audit',4101,1);pv={'context':w['observed'][v['ids']],'invariant':w['base'][v['ids']]};pa={'context':w['observed'][a['ids']],'invariant':w['base'][a['ids']]};d=r.pair_decisions(w,v,a,pv,pa,4101);self.assertEqual(len(d),8);self.assertEqual([x['choice'] for x in d if x['source']=='missing'],['abstain','abstain']);self.assertEqual(len({x['choice'] for x in d if x['source']=='copied'}),1)
 def test_smoke(self):
  with tempfile.TemporaryDirectory() as t, contextlib.redirect_stdout(io.StringIO()):
   rep=r.run(str(Path(t)/'report.json'),seeds=(4101,4102),steps=32);self.assertEqual(rep['state'],'complete');self.assertEqual(len(rep['runs']),16);self.assertEqual(len(rep['paired_decisions']),8);self.assertEqual(rep['actual_examples_completed'],16*32*32)
if __name__=='__main__':unittest.main()
