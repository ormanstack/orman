import unittest,numpy as np
from linguist_data import load_linguist,stale_arrays,measure_rows,canon
from turkish_data import ARMS,human_schedule,training,triple_training,bank
from living_data import human_schedule as old_schedule
from transfer_data import natural_data,natural_arrays
from bridge_data import load_bridge
from probe_bank import norm,S
from boundary_run import schedules,HUMAN,BATCH
from selection_diagnostics import inspect_prediction
class LinguistTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.rows=load_linguist();cls.tr=[r for r in cls.rows if r['id'].startswith('LE') and not r['hold']];cls.te=[r for r in cls.rows if r['id'].startswith('LS') and not r['hold']];cls.old,cls.oldte=natural_data();b=load_bridge();cls.bridge=[r for r in b if r['id'].startswith('E') and not r['hold']];cls.bridgete=[r for r in b if r['id'].startswith('S')]
 def test_counts(self):
  self.assertEqual((len(self.rows),len(self.tr),len(self.te)),(180,115,57));self.assertEqual(sum(r['needs_edit'] for r in self.te),25);self.assertEqual(sum(r['needs_edit'] for r in self.tr),57)
 def test_source_targets(self):
  x,ij,v,q,y,s=natural_arrays(self.rows);stale=stale_arrays(self.rows)
  self.assertFalse((y&~v[:,None,:]).any());self.assertFalse((stale&~v).any());self.assertFalse((stale[:,None,:]&y).any());self.assertTrue(np.all(s.sum(1)==np.array([len(r['target'])+1 for r in self.rows])))
  for i,r in enumerate(self.rows):
   for label,t in zip(r['source_labels'],r['target']):
    self.assertTrue(all(norm(r['values'][j])==canon(label) for j in t));self.assertTrue(all(not q[i,ij[i,j,0]:ij[i,j,1]+1].any() for j in t))
 def test_split(self):
  key=lambda r:tuple((t['role'],norm(t['text'])) for t in r['turns'][:-1]);train=self.tr+self.old+self.bridge;tests=self.te+self.oldte+self.bridgete
  self.assertFalse({key(r) for r in train}&{key(r) for r in self.te});self.assertFalse({key(r) for r in self.tr}&{key(r) for r in tests})
 def test_schedule(self):
  n=len(self.bridge)+len(self.old);rows=self.bridge+self.old+self.tr;counts=np.array([len(r['target']) for r in rows])
  for seed in (42,43,44):
   b=schedules(self.bridge,self.old,seed)['M'];h,a,c,d=[human_schedule(self.bridge,self.old,self.tr,b,seed,arm) for arm in ARMS]
   np.testing.assert_array_equal(h,old_schedule(self.bridge,self.old,b,seed,'H'));np.testing.assert_array_equal(c,d);self.assertTrue(np.all((a>=n).sum(1)==2));self.assertTrue(np.all((c>=n).sum(1)==4));self.assertTrue(np.all(c[a>=n]==a[a>=n]));self.assertTrue(np.all(a[a<n]==h[a<n]));self.assertTrue(np.all(c[c<n]==h[c<n]));
   for p in (a,c,d):np.testing.assert_array_equal(counts[p],counts[h]);self.assertTrue(p.max()<len(rows))
 def test_oracle(self):
  pp=[]
  for r in self.te:
   z=np.zeros((S,len(r['values'])));ids=[t[0] for t in r['target']]+[0];
   for j,k in enumerate(ids):z[j,k]=10
   pp.append(inspect_prediction(r,z))
  m=measure_rows(self.te,pp);self.assertEqual(m['source_correct'],57);self.assertEqual(m['copy_exact'],32);self.assertEqual(m['pair_correct'],7);self.assertEqual(m['edit_needed']['copy_exact'],0)
 def test_repeated_value(self):
  r=next(r for r in self.te if r['raw_id']=='S50');self.assertEqual(r['target'][0],r['target'][1]);r=next(r for r in self.tr if r['raw_id']=='E4.22');self.assertNotEqual(r['target'][0],r['target'][2])
 def test_mlx_if_available(self):
  try:import mlx.core as mx;import mlx.nn as nn
  except ImportError:self.skipTest('MLX unavailable')
  from stale_loss import baseline,objective
  from order_model import OrderProbe
  from atom_model import Atom
  rows=[r for r in self.tr if r['stale_indices']][:4];m=OrderProbe(Atom('C'),'PL');a=list(map(mx.array,(*natural_arrays(rows),stale_arrays(rows))));b=baseline(m,*a);v,g=nn.value_and_grad(m,objective)(m,*a);mx.eval(b,v,g);self.assertTrue(np.isfinite(float(v)));self.assertGreaterEqual(float(v)+1e-5,float(b));self.assertAlmostEqual(float(b),float(objective(m,*a[:-1],mx.zeros_like(a[-1]))),places=5)
