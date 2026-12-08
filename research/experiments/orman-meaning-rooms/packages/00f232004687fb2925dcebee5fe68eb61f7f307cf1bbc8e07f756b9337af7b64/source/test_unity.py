import unittest
import numpy as np
from unity_data import ARMS,bank,training,triple_training,schedule,mapping_key
from transfer_data import natural_arrays
from probe_bank import tokens
class UnityTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.bank=bank();cases=cls.bank['train'];cls.pairs={a:training(cases,a) for a in ARMS};cls.triples={a:triple_training(cases,a) for a in ('MT','WT','VT')}
 def test_controls(self):
  from synthesis_data import training as old
  self.assertEqual(self.pairs['M'],old(self.bank['train'],'M'));self.assertEqual(self.pairs['V'],old(self.bank['train'],'V'))
  for a,b in [('M','MT'),('W','V'),('W','WT'),('V','VT')]:self.assertEqual(self.pairs[a],self.pairs[b])
  self.assertEqual(self.triples['WT'],self.triples['VT'])
 def test_triple_targets_and_budget(self):
  for a,rr in self.triples.items():
   n=len(rr)//2;self.assertEqual(n,960)
   x,ij,v,q,y,s=natural_arrays(rr);np.testing.assert_array_equal(y[:n],y[n:]);np.testing.assert_array_equal(s[:n],s[n:]);elig=v&(ij[:,:,1]<q.argmax(-1)[:,None]);np.testing.assert_array_equal(elig[:n],elig[n:]);self.assertFalse((y&~elig[:,None,:]).any())
   for i in range(0,len(rr),4):
    r=rr[i:i+4];self.assertEqual(r[0]['target']+r[1]['target']+r[2]['target'],r[3]['target']);self.assertEqual(sum(len(z['target']) for z in r),6);self.assertEqual(sum(len(z['target'])+1 for z in r),10)
    self.assertEqual(len(set(r[3]['active_indices'])),3)
   for ix in schedule(42,240,8):
    self.assertEqual(sum(len(rr[i]['target']) for i in ix),sum(len(self.pairs[a][i]['target']) for i in ix))
 def test_fresh_disjoint(self):
  seen={mapping_key(c['rows'][0]['turns'][0]['text']) for g,cs in self.bank.items() if not g.startswith('synthesis_unity_') for c in cs}
  for g in ('synthesis_unity_fresh','synthesis_unity_fresh_words'):
   cs=self.bank[g];self.assertEqual(len(cs),48)
   for c in cs:
    key=mapping_key(c['rows'][0]['turns'][0]['text']);self.assertNotIn(key,seen);seen.add(key);a,b,m,r=c['rows'];self.assertEqual(a['target']+b['target'],m['target']);self.assertEqual(m['target'][::-1],r['target']);u,v=c['triples'];self.assertEqual(len(u['target']),3);self.assertEqual(u['target'][::-1],v['target'])
   natural_arrays([r for c in cs for r in c['rows']+c['triples']])
 def test_mlx_if_available(self):
  try:import mlx.core as mx;import mlx.nn as nn
  except ImportError:self.skipTest('MLX unavailable')
  from atom_model import Atom
  from order_model import OrderProbe
  from unity_loss import objective,baseline
  rows=self.triples['VT'];ix=schedule(42,240,1)[0];rr=[rows[i] for i in ix];a=list(map(mx.array,(*natural_arrays(rr),np.zeros((8,4,48),bool))))
  m=OrderProbe(Atom('C'),'PL');base=baseline(m,*a);v,g=nn.value_and_grad(m,objective)(m,*a);mx.eval(base,v,g);self.assertTrue(np.isfinite(float(v)));self.assertGreaterEqual(float(v)+1e-5,float(base));self.assertTrue(all(np.isfinite(np.asarray(x)).all() for _,x in __import__('mlx.utils',fromlist=['tree_flatten']).tree_flatten(g)))
