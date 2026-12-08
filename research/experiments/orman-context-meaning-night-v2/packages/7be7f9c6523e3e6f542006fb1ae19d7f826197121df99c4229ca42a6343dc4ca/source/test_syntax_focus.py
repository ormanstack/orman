import unittest,numpy as np
from syntax_focus_data import bank,training,focus_arrays,ARMS
from language_data import training as prior
from transfer_data import natural_arrays
class FocusTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.c=bank()['train'];cls.rows={a:training(cls.c,a) for a in ARMS}
 def test_control(self):
  self.assertEqual([{k:v for k,v in r.items() if k!='clauses'} for r in self.rows['B']],prior(self.c,'V'))
 def test_matched(self):
  self.assertEqual(self.rows['B'],self.rows['F']);self.assertEqual(self.rows['D'],self.rows['DF'])
  for rows in self.rows.values():
   x,ij,v,q,y,s=natural_arrays(rows);f=focus_arrays(rows)
   self.assertFalse((f&~q[:,None,:]).any())
   self.assertFalse((f.sum(axis=1)>1).any())
   np.testing.assert_array_equal(f.any(-1).sum(-1),s.sum(-1)-1)
   for i in range(0,len(rows),4):
    values=lambda r:[r['values'][t[0]] for t in r['target']]
    a,b,m,r=rows[i:i+4];self.assertEqual(values(a)+values(b),values(m));self.assertEqual(values(m)[::-1],values(r))
 def test_human_unlabeled(self):
  from bridge_data import load_bridge
  rows=[r for r in load_bridge() if r['id'].startswith('E') and not r['hold']]
  self.assertFalse(focus_arrays(rows).any())
 def test_mlx_if_available(self):
  try:import mlx.core as mx;import mlx.nn as nn
  except ImportError:self.skipTest('MLX unavailable')
  from atom_model import Atom
  from order_model import OrderProbe
  from focus_loss import objective,baseline
  rows=self.rows['D'][:4];m=OrderProbe(Atom('C'),'PL');a=list(map(mx.array,(*natural_arrays(rows),focus_arrays(rows))))
  v,g=nn.value_and_grad(m,objective)(m,*a);mx.eval(v,g);self.assertTrue(np.isfinite(float(v)))
  v0=baseline(m,*a);zero=mx.zeros_like(a[-1]);v1=objective(m,*a[:-1],zero);mx.eval(v0,v1);self.assertAlmostEqual(float(v0),float(v1),places=5)
