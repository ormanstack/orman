import unittest,numpy as np
from equivalence_data import bank,training,extra_schedule,ARMS
from transfer_data import natural_arrays
from probe_bank import tokens
class EquivalenceTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.b=bank();cls.rows={a:training(cls.b['train'],a) for a in ARMS}
 def test_matched(self):
  self.assertEqual(self.rows['M'],self.rows['E'])
  for rows in self.rows.values():
   self.assertEqual(len(rows),1920);x,ij,v,q,y,s=natural_arrays(rows);n=len(rows)//2
   np.testing.assert_array_equal(y[:n],y[n:]);np.testing.assert_array_equal(s[:n],s[n:]);start=q.argmax(-1);eligible=v&(ij[:,:,1]<start[:,None]);np.testing.assert_array_equal(eligible[:n],eligible[n:]);self.assertTrue((y&~eligible[:,None,:]).sum()==0)
 def test_schedule(self):
  a=extra_schedule(42,240,360);self.assertEqual(a.shape,(360,8));np.testing.assert_array_equal(a[:,4:]-a[:,:4],960);self.assertTrue((np.sort(a[:,:4]%4,axis=1)==np.arange(4)).all())
 def test_held(self):
  old={c['rows'][0]['turns'][0]['text'] for g,cs in self.b.items() if not g.startswith('equiv') for c in cs}
  for g in ('equiv_fresh','equiv_fresh_words'):
   cs=self.b[g];self.assertEqual(len(cs),48);self.assertFalse(old&{c['rows'][0]['turns'][0]['text'] for c in cs});natural_arrays([r for c in cs for r in c['rows']]);
   for c in cs:
    a,b,m,r=c['rows'];val=lambda x:[x['values'][t[0]] for t in x['target']];self.assertEqual(val(a)+val(b),val(m));self.assertEqual(val(m)[::-1],val(r))
 def test_mlx_if_available(self):
  try:import mlx.core as mx;import mlx.nn as nn
  except ImportError:self.skipTest('MLX unavailable')
  from atom_model import Atom
  from order_model import OrderProbe
  from equivalence_loss import objective,baseline
  rows=self.rows['E'];ix=extra_schedule(42,240,1)[0];batch=[rows[i] for i in ix];a=list(map(mx.array,(*natural_arrays(batch),np.zeros((8,4,48),bool))))
  m=OrderProbe(Atom('C'),'PL');v,g=nn.value_and_grad(m,objective)(m,*a);base=baseline(m,*a);mx.eval(v,g,base);self.assertTrue(np.isfinite(float(v)));self.assertGreaterEqual(float(v)+1e-5,float(base))
  a=list(map(mx.array,(*natural_arrays(batch[:4]+batch[:4]),np.zeros((8,4,48),bool))));v=objective(m,*a);base=baseline(m,*a);mx.eval(v,base);self.assertAlmostEqual(float(v),float(base),places=5)
