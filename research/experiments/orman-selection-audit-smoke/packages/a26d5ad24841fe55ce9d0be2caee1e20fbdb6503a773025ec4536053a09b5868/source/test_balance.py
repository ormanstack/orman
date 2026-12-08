import unittest,numpy as np
from balance_data import ARMS,RATIO,is_triple,bank,training,triple_training,focus_arrays,mapping_key,schedule
from transfer_data import natural_arrays
class BalanceTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.b=bank();cls.p=training(cls.b['train'],'W');cls.t=triple_training(cls.b['train'],'H')
 def test_same_data(self):
  for a in ARMS:
   self.assertEqual(training(self.b['train'],a),self.p);self.assertEqual(triple_training(self.b['train'],a),self.t)
 def test_schedule(self):
  for arm in ARMS:
   self.assertEqual(sum(is_triple(arm,j) for j in range(1200)),1200*RATIO[arm]//4)
  for ix in schedule(42,240,120):
   for rows in (self.p,self.t):
    self.assertEqual(sum(len(rows[i]['target']) for i in ix),12)
    self.assertEqual(sum(len(rows[i]['target'])+1 for i in ix),20)
 def test_focus(self):
  for rows in (self.p,self.t):
   x,ij,v,q,y,s=natural_arrays(rows); f=focus_arrays(rows)
   self.assertFalse((f&~q[:,None,:]).any()); self.assertFalse((f.sum(1)>1).any()); self.assertTrue(np.array_equal(f.any(-1).sum(-1),s.sum(-1)-1))
   self.assertFalse((f&~s[:,:,None].astype(bool)).any())
 def test_held(self):
  seen={mapping_key(c['rows'][0]['turns'][0]['text']) for g,cs in self.b.items() if not g.startswith('synthesis_balance_') for c in cs}
  for g in ('synthesis_balance_fresh','synthesis_balance_fresh_words'):
   cs=self.b[g]; self.assertEqual(len(cs),48)
   for c in cs:
    key=mapping_key(c['rows'][0]['turns'][0]['text']); self.assertNotIn(key,seen);seen.add(key); a,b,m,r=c['rows']; self.assertEqual(a['target']+b['target'],m['target']);self.assertEqual(m['target'][::-1],r['target']);u,v=c['triples'];self.assertEqual(len(u['target']),3);self.assertEqual(u['target'][::-1],v['target'])
   natural_arrays([r for c in cs for r in c['rows']+c['triples']])
 def test_mlx_if_available(self):
  try:import mlx.core as mx;import mlx.nn as nn
  except ImportError:self.skipTest('MLX unavailable')
  from focus_loss import objective,baseline
  from order_model import OrderProbe
  from atom_model import Atom
  model=OrderProbe(Atom('C'),'PL')
  for rows in (self.p,self.t):
   ix=schedule(42,240,1)[0];rr=[rows[i] for i in ix];a=list(map(mx.array,(*natural_arrays(rr),focus_arrays(rr))));b=baseline(model,*a);v,g=nn.value_and_grad(model,objective)(model,*a);mx.eval(b,v,g);self.assertTrue(np.isfinite(float(v)));self.assertGreaterEqual(float(v)+1e-5,float(b))
