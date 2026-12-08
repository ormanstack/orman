import unittest,numpy as np
from composition_data import bank
from transfer_data import natural_arrays
class OrderTests(unittest.TestCase):
 def test_mlx_if_available(self):
  try:import mlx.core as mx;import mlx.nn as nn
  except ImportError:self.skipTest('MLX unavailable')
  from order_model import OrderProbe
  from atom_model import Atom
  from transfer_model import natural_loss
  from model import snapshot
  from selection_model import SelectionProbe
  rows=bank()['train'][0]['rows']; batch=list(map(mx.array,natural_arrays(rows))); common=None;position=None
  for arm in ('Q','P','L','PL','T'):
   mx.random.seed(42);m=OrderProbe(Atom('C'),arm);weights=dict(snapshot(m));base={k:v for k,v in weights.items() if not k.startswith('position.')}
   if common is None:common=base
   for k,v in base.items():np.testing.assert_array_equal(v,common[k])
   if arm in ('P','PL','T'):
    if position is None:position=weights['position.weight']
    np.testing.assert_array_equal(position,weights['position.weight'])
   z=m(*batch[:4]);mx.eval(z);self.assertEqual(z.shape,batch[4].shape);self.assertTrue(np.isfinite(np.asarray(z)).all());v,g=nn.value_and_grad(m,natural_loss)(m,*batch);mx.eval(v,g);self.assertTrue(np.isfinite(float(v)))
   if arm=='Q':
    ref=SelectionProbe(Atom('C'),'Q');ref.load_weights([(k,mx.array(v)) for k,v in base.items()]); zz=ref(*batch[:4]);mx.eval(zz);np.testing.assert_array_equal(np.asarray(z),np.asarray(zz))
