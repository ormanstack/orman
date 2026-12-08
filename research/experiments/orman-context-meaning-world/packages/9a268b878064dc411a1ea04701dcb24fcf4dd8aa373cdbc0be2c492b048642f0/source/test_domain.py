import unittest,itertools
import numpy as np
from domain_data import bank
from goal_data import arrays,training_arrays,predict_row,decode_focus,bank as old_bank
from probe_bank import tokens

class DomainTest(unittest.TestCase):
 @classmethod
 def setUpClass(cls):cls.b=bank()
 def test_disjoint_and_four_relations(self):
  cases=[c for cs in self.b.values() for c in cs];self.assertEqual(len(cases),800);self.assertEqual(len({c['key'] for c in cases}),800)
  old={tuple(sorted((o,0,v) for o,v in c['key'])) for cs in old_bank().values() for c in cs}
  self.assertFalse(old&{c['key'] for c in cases});self.assertEqual({r for c in self.b['train'][::2] for _,r,_ in c['key']},{0,1,2,3})
  for r in range(4):self.assertEqual(sum(all(t[1]==r for t in c['key']) for c in self.b['train']),60)
 def test_arity_reverse_provenance(self):
  for split,cs in self.b.items():
   for c in cs:
    self.assertEqual(set(c['rows']),{1,2} if split=='train' else {1,2,3,5,10})
    for k,r in c['rows'].items():
     self.assertEqual(len(r['focus_positions']),k);self.assertEqual(sorted(set(r['focus_positions'])),r['focus_positions']);self.assertEqual(len({t[0] for t in r['target']}),k)
     self.assertTrue(predict_row(r,[t[0] for t in r['target']]+[0])['correct']);self.assertTrue(all(j>=len(r['words'])-len(tokens(r['turns'][-1]['text'])) for j in r['focus_positions']))
     if split!='train':
      self.assertEqual(r['target'],[s['target'][0] for s in c['singles'][:k]])
      if k>1:self.assertEqual(r['target'][::-1],c['reverse'][k]['target'])
 def test_repeated_requires_correct_source(self):
  r=self.b['repeated'][0]['rows'][10];ids=[t[0] for t in r['target']];vals=[r['values'][j] for j in ids];self.assertLess(len(set(vals)),len(vals));i,j=next((i,j) for i,j in itertools.combinations(range(10),2) if vals[i]==vals[j]);ids[j]=ids[i];self.assertFalse(predict_row(r,ids+[0])['correct'])
 def test_masks_and_inference(self):
  rr=[r for c in self.b['train'][:4] for r in c['rows'].values()];x,ij,v,q,y,s,f,read,a=training_arrays(rr);self.assertFalse((read&~v[:,None,:]).any());self.assertFalse((f&~q).any());self.assertTrue(np.array_equal(f.sum(1),s.sum(1)-1));self.assertTrue((a==1).all())
  r=self.b['both'][1]['rows'][10];h=dict(r);h.pop('focus_positions');h.pop('target');self.assertTrue(all(np.array_equal(x,y) for x,y in zip(arrays([r],0),arrays([h],0))))
 def test_mlx_weak_loss_matches_enumeration(self):
  try:import mlx.core as mx;import mlx.nn as nn;import mlx.optimizers as opt
  except ImportError:self.skipTest('MLX unavailable')
  from domain_model import weak_nll,objective,GoalProbe
  from atom_model import Atom
  rng=np.random.default_rng(7);f=rng.normal(size=(2,4)).astype('float32');z=rng.normal(size=(2,4,5)).astype('float32');q=np.array([[0,1,1,1],[0,1,1,1]],bool);y=np.zeros((2,3,5),bool);y[0,0,2]=1;y[0,1,0]=1;y[1,0,1:3]=1;y[1,1,3]=1;y[1,2,0]=1;slots=np.array([[1,1,0],[1,1,1]],np.float32)
  p=1/(1+np.exp(-f));a=np.exp(z)/np.exp(z).sum(-1,keepdims=True);expected=[]
  for i,n in enumerate((1,2)):
   total=0.
   for chosen in itertools.combinations(np.flatnonzero(q[i]),n):
    prob=np.prod([p[i,j] if j in chosen else 1-p[i,j] for j in np.flatnonzero(q[i])]);total+=prob*np.prod([a[i,j,y[i,k]].sum() for k,j in enumerate(chosen)])
   expected.append(-np.log(total)/n)
  got=weak_nll(*map(mx.array,(f,z,q,y,slots)));mx.eval(got);np.testing.assert_allclose(np.asarray(got),expected,rtol=1e-5,atol=1e-5)
  rr=[self.b['train'][0]['rows'][1],self.b['train'][1]['rows'][2]];human=[dict(r) for r in rr]
  for r in human:r.pop('focus_positions')
  from model import signature
  hashes=[]
  for arm,mode in [('P','P'),('F','F'),('H','F'),('J','G')]:
   mx.random.seed(42);m=GoalProbe(Atom('C'),mode);m.weak_human=arm in ('H','J');hashes.append(signature(m)[1]);o=opt.AdamW(.001);grad=nn.value_and_grad(m,objective)
   for rows in (rr,human):
    a=[mx.array(v) for v in training_arrays(rows)];v,g=grad(m,*a);o.update(m,g);mx.eval(v,m.parameters(),o.state);self.assertTrue(np.isfinite(float(v)))
  self.assertEqual(len(set(hashes)),1)
