import unittest
import numpy as np
from goal_data import bank,arrays,training_arrays,decode_focus,predict_row
from probe_bank import tokens
class GoalTest(unittest.TestCase):
 @classmethod
 def setUpClass(cls):cls.b=bank()
 def test_new_worlds(self):
  from loop_data import bank as old
  a={c['key'] for cs in self.b.values() for c in cs};b={c['key'] for cs in old().values() for c in cs};self.assertEqual(len(a),736);self.assertFalse(a&b)
 def test_annotations(self):
  for name,cs in self.b.items():
   for c in cs:
    self.assertEqual(set(c['rows']),{1,2} if name=='train' else {1,2,3,5,10})
    for r in list(c['rows'].values())+c['singles']+list(c['reverse'].values()):
     self.assertEqual(len(r['focus_positions']),len(r['target']));self.assertEqual(r['focus_positions'],sorted(set(r['focus_positions'])))
     self.assertTrue(all(j>=len(r['words'])-len(tokens(r['turns'][-1]['text'])) for j in r['focus_positions']))
 def test_supervision_and_decode(self):
  r=self.b['train'][0]['rows'][2];h=dict(r);h.pop('focus_positions');x,ij,v,q,y,s,f,read,a=training_arrays([r,h]);self.assertEqual(int(f.sum()),2);self.assertEqual(a.tolist(),[1.,0.]);self.assertFalse((read&~v[:,None,:]).any());self.assertFalse((f&~q).any())
  z=np.full(read.shape[1:],-1.);z[read[0]]=2.;self.assertTrue(predict_row(r,decode_focus(f[0].astype(float)-.5,z,q[0]))['correct']);self.assertEqual(decode_focus(np.full_like(f[0],-1,dtype=float),z,q[0]),[0])
 def test_inference_label_independence(self):
  r=self.b['fresh'][0]['rows'][10];h=dict(r);h.pop('focus_positions');h.pop('target');self.assertTrue(all(np.array_equal(x,y) for x,y in zip(arrays([r],0),arrays([h],0))))
 def test_mlx(self):
  try:import mlx.core as mx;import mlx.nn as nn;import mlx.optimizers as opt
  except ImportError:self.skipTest('MLX unavailable')
  from atom_model import Atom
  from goal_model import GoalProbe,objective
  from model import signature
  rr=[self.b['train'][0]['rows'][1],self.b['train'][1]['rows'][2]];h=dict(rr[0]);h.pop('focus_positions');hashes=[]
  for mode in 'PFG':
   mx.random.seed(42);m=GoalProbe(Atom('C'),mode);hashes.append(signature(m)[1]);o=opt.AdamW(.001);grad=nn.value_and_grad(m,objective)
   for rows in (rr,[h,h]):
    a=[mx.array(v) for v in training_arrays(rows)];v,g=grad(m,*a);o.update(m,g);mx.eval(v,m.parameters(),o.state);self.assertTrue(np.isfinite(float(v)))
   r=self.b['fresh'][0]['rows'][10];aa=[mx.array(v) for v in arrays([r],0)[:4]];f,z=m.focused(*aa);mx.eval(f,z);self.assertEqual(f.shape,(1,48));self.assertEqual(z.shape,(1,48,145));self.assertTrue(np.isfinite(np.asarray(z)).all())
  self.assertEqual(len(set(hashes)),1)
