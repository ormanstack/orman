import unittest, numpy as np
from alternatives_data import bank
from alternatives_plan import ARMS,TOTAL,EXAMPLES
from goal_data import arrays,training_arrays,predict_row
class AlternativesTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):cls.a=bank(2026120803);cls.b=bank(2026120803,'small')
 def test_budget(self):self.assertEqual((TOTAL,EXAMPLES),(12,527040))
 def test_matched_training(self):
  for a,b in zip(self.a['train'],self.b['train']):
   for x,y in zip(a['rows'].values(),b['rows'].values()):
    self.assertEqual(x['turns'][-1],y['turns'][-1]);self.assertEqual([[x['values'][i] for i in t] for t in x['target']],[[y['values'][i] for i in t] for t in y['target']]);self.assertIn(len(x['target']),(1,2));self.assertLessEqual(len(y['words']),len(x['words']))
 def test_held_banks(self):
  self.assertTrue(all(self.a[k]==self.b[k] for k in self.a if k!='train'))
  self.assertEqual(sum(len(c['rows']) for k,cs in self.a.items() if k!='train' for c in cs),4800)
  for b in (self.a,self.b):
   keys=[k for cs in b.values() for c in cs for k in c['key']];self.assertEqual(len(keys),len(set(keys)))
 def test_minimal_pair(self):
  for c in self.a['minimal_focus']:
   a,b,d=c['rows'].values();self.assertEqual(a['turns'][0],b['turns'][0]);self.assertEqual(a['turns'][0],d['turns'][0]);self.assertEqual(b['turns'][-1]['text'],'Lütfen '+a['turns'][-1]['text']);self.assertEqual(d['turns'][-1]['text'],'Yalnızca '+a['turns'][-1]['text']);self.assertEqual(a['target'],b['target']);self.assertEqual(a['target'],d['target']);self.assertEqual(a['focus_positions'],d['focus_positions'])
 def test_new_labels(self):
  for split in ('minimal_focus','compact_exclude','compact_exclude_new_words'):
   for c in self.a[split]:
    for k,r in c['rows'].items():
     self.assertTrue(predict_row(r,[t[0] for t in r['target']]+[0])['correct']);self.assertEqual(r['target'],[s['target'][0] for s in c['singles_by_arity'][k]])
     self.assertEqual(len(r['target']),1 if split=='minimal_focus' else k)
 def test_no_gold(self):
  for split in ('minimal_focus','compact_exclude'):
   for r in self.a[split][0]['rows'].values():
    self.assertTrue(all(np.array_equal(x,y) for x,y in zip(arrays([r],0),arrays([{k:v for k,v in r.items() if k not in ('target','focus_positions','active_indices')}],0))))
 def test_gate_identity(self):
  e=np.array([-10.,0,10]);i=np.array([10.,0,-10]);z=-np.logaddexp(np.logaddexp(-e,i),i-e);self.assertTrue(np.allclose(1/(1+np.exp(-z)),1/(1+np.exp(-e))/(1+np.exp(i))))
 def test_mlx(self):
  try:import mlx.core as mx
  except ImportError:self.skipTest('MLX unavailable')
  import mlx.nn as nn
  from model import snapshot,signature
  from word_model import WordAtom,scope_loss
  from word_data import pools,aux_batch
  from alternatives_model import AlternativesProbe
  rows=list(self.a['train'][0]['rows'].values())*4;ba=list(map(mx.array,training_arrays(rows)));p,_=pools(42,32,8);aux=mx.array(aux_batch(p,np.random.default_rng(1)))
  base=AlternativesProbe(WordAtom(False,True),'A');base.weak_human=True;weights=snapshot(base)
  for arm in ARMS:
   m=AlternativesProbe(WordAtom(False,True),arm);m.weak_human=True;m.load_weights([(k,mx.array(v)) for k,v in weights]);self.assertEqual(signature(m),signature(base));f,z,e,i=m.channels(*ba[:4]);mx.eval(f,z,e,i);self.assertEqual(f.shape,ba[3].shape);loss,g=nn.value_and_grad(m,scope_loss)(m,*ba,aux);mx.eval(loss,g);self.assertTrue(np.isfinite(float(loss)))
if __name__=='__main__':unittest.main()
