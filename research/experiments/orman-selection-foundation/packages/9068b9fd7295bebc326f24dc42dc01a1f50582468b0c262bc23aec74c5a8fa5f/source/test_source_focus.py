import unittest,numpy as np
from source_focus_data import source_mask,ARMS,human_schedule
from transfer_data import natural_arrays,natural_data
from linguist_data import load_linguist
from bridge_data import load_bridge
from form_probe import operation,apply,fit,measure
from boundary_run import schedules
class SourceFocusTests(unittest.TestCase):
 def test_mask(self):
  rows=natural_data()[0]+natural_data()[1]+[r for r in load_bridge()+load_linguist() if not r['hold']]
  x,ij,v,q,y,s=natural_arrays(rows);masked=source_mask(ij,v,q)
  self.assertTrue(masked[:,0].all());self.assertEqual({rows[i]["id"] for i,j,k in np.argwhere(y&~masked[:,None,:])},{"D8"});self.assertFalse((masked & np.take_along_axis(q,ij[:,:,0],axis=1)).any());self.assertLess(masked.sum(),v.sum())
 def test_schedule(self):
  tr,_=natural_data();bt=[r for r in load_bridge() if r['id'].startswith('E') and not r['hold']];lt=[r for r in load_linguist() if r['id'].startswith('LE') and not r['hold']];base=schedules(bt,tr,42)['M'];plans=[human_schedule(bt,tr,lt,base,42,a) for a in ARMS];self.assertTrue(all(np.array_equal(plans[0],p) for p in plans))
 def test_form(self):
  from linguist_data import canon
  rows=load_linguist();tr=[r for r in rows if r['id'].startswith('LE') and not r['hold']];te=[r for r in rows if r['id'].startswith('LS') and not r['hold']]
  for r in tr:
   for a,b in zip(r['source_labels'],r['desired']):self.assertEqual(apply(a,operation(a,b)),canon(b))
  with self.assertRaises(AssertionError):fit(te)
  preds=[dict(id=r['id'],selected=r['source_labels'],ended=True,source_correct=True) for r in te];m=measure(tr,te,preds);self.assertEqual(m['copy']['oracle_correct'],32);self.assertTrue(all(v['oracle_correct']==v['actual_correct'] for v in m.values()))
 def test_mlx_if_available(self):
  try:import mlx.core as mx;import mlx.nn as nn
  except ImportError:self.skipTest('MLX unavailable')
  from source_focus_loss import objective,baseline
  from order_model import OrderProbe
  from atom_model import Atom
  from linguist_data import stale_arrays
  rows=[r for r in load_linguist() if not r['hold']][:4];a=list(map(mx.array,(*natural_arrays(rows),stale_arrays(rows))));m=OrderProbe(Atom('C'),'PL');b=baseline(m,*a);v,g=nn.value_and_grad(m,objective)(m,*a);mx.eval(b,v,g);self.assertTrue(np.isfinite(float(v)));self.assertGreaterEqual(float(v)+1e-5,float(b))
