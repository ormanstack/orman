import unittest
import numpy as np
from loop_data import bank,arrays,predict_row
from probe_bank import tokens
class LoopTest(unittest.TestCase):
 @classmethod
 def setUpClass(cls):cls.b=bank()
 def test_disjoint(self):
  cases=[c for cc in self.b.values() for c in cc];self.assertEqual(len(cases),len({c['key'] for c in cases}));self.assertEqual(len(cases),736)
 def test_arity(self):
  self.assertTrue(all(set(c['rows'])=={1,2} for c in self.b['train']));self.assertTrue(all(set(c['rows'])=={1,2,3,5,10} for k,cc in self.b.items() if k!='train' for c in cc))
 def test_masks(self):
  rows=[r for c in self.b['train'] for r in c['rows'].values()];x,ij,v,q,y,s=arrays(rows);self.assertTrue(v[:,0].all());self.assertFalse((y&~v[:,None,:]).any());self.assertFalse((v&np.take_along_axis(q,ij[:,:,1],axis=1)).any());self.assertEqual(int(s.sum()),480*5)
 def test_reverse_and_oracle(self):
  for name,cc in self.b.items():
   if name=='train':continue
   for c in cc:
    for k,r in c['rows'].items():
     self.assertEqual([r['values'][t[0]] for t in r['target']],[s['values'][s['target'][0][0]] for s in c['singles'][:k]])
     if k>1:
      rev=c['reverse'][k];self.assertEqual([r['values'][t[0]] for t in r['target']][::-1],[rev['values'][t[0]] for t in rev['target']])
     self.assertTrue(predict_row(r,[t[0] for t in r['target']]+[0])['correct']);self.assertFalse(predict_row(r,[t[0] for t in r['target']])['correct'])
 def test_inference_independent_of_labels(self):
  r=self.b['fresh'][0]['rows'][10];s=dict(r);s.pop('target');a=arrays([r],0);b=arrays([s],0);self.assertTrue(all(np.array_equal(x,y) for x,y in zip(a,b)))
 def test_optimizer_reserved_names(self):
  import ast
  from pathlib import Path
  tree=ast.parse(Path(__file__).with_name('loop_model.py').read_text())
  reserved={'step','learning_rate'}
  names={n.attr for n in ast.walk(tree) if isinstance(n,ast.Attribute) and isinstance(n.ctx,ast.Store) and isinstance(n.value,ast.Name) and n.value.id=='self'}
  self.assertFalse(names & reserved, 'MLX optimizer state keys must not be model parameter roots')
 def test_mlx(self):
  try:import mlx.core as mx;import mlx.nn as nn;import mlx.optimizers as opt
  except ImportError:self.skipTest('MLX unavailable')
  from atom_model import Atom
  from loop_model import LoopProbe,loss
  from model import signature
  x=arrays([self.b['train'][0]['rows'][1],self.b['train'][0]['rows'][2]]);a=[mx.array(v) for v in x];hashes=[]
  for mode in 'PRC':
   mx.random.seed(42);m=LoopProbe(Atom('C'),mode);hashes.append(signature(m)[1]);v,g=nn.value_and_grad(m,loss)(m,*a);optimizer=opt.AdamW(.001);self.assertFalse(set(m.parameters()) & set(optimizer.state));optimizer.update(m,g);mx.eval(v,m.parameters(),optimizer.state);self.assertTrue(np.isfinite(float(v)));r=self.b['fresh'][0]['rows'][10];z=m(*[mx.array(t) for t in arrays([r],0)[:4]],steps=11);mx.eval(z);self.assertEqual(z.shape,(1,11,145));self.assertTrue(np.isfinite(np.asarray(z)).all())
  self.assertEqual(len(set(hashes)),1)
