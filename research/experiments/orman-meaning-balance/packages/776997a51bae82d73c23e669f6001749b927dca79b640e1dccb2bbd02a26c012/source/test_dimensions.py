import unittest
import numpy as np
from dimensions_data import bank,scope_counts,scope_f1
from dimensions_plan import schedule,NAT,PRE,BATCH,SEEDS,STEPS,TOTAL
from goal_data import arrays,training_arrays,predict_row
class DimensionsTest(unittest.TestCase):
 @classmethod
 def setUpClass(cls):cls.b=bank(2026120802)
 def test_budget(self):
  self.assertEqual((STEPS,TOTAL),(5490,12));self.assertEqual((TOTAL*(NAT+NAT//2)+len(SEEDS)*3*PRE)*BATCH,423360)
 def test_pairs(self):
  rs=[r for c in self.b['train'] for r in c['rows'].values()];self.assertEqual(len(rs),960)
  for a,b in zip(rs[::2],rs[1::2]):
   self.assertEqual(a['turns'][0],b['turns'][0]);self.assertNotEqual(a['turns'][-1],b['turns'][-1]);self.assertEqual((len(a['target']),len(b['target'])),(1,2));self.assertFalse(set(a['focus_positions'])&set(b['focus_positions']))
  for h,ix in schedule(42,len(rs),277,2):
   if not h:self.assertTrue(np.all(ix[::2]%2==0) and np.all(ix[1::2]==ix[::2]+1))
  x,ij,v,q,y,slots,f,read,ann=training_arrays(rs);self.assertTrue(np.array_equal(f.sum(1),slots.sum(1)-1));self.assertFalse((f&q).any());self.assertFalse((read&~v[:,None,:]).any())
 def test_split(self):
  keys=[key for cs in self.b.values() for c in cs for key in c['key']];self.assertEqual(len(keys),len(set(keys)))
  self.assertEqual(sum(len(c['rows']) for k,cs in self.b.items() if k!='train' for c in cs),2688)
  for split,cs in self.b.items():
   for c in cs:
    for k,r in c['rows'].items():
     self.assertEqual(len(r['target']),k);self.assertTrue(predict_row(r,[t[0] for t in r['target']]+[0])['correct'])
     self.assertEqual(len(set(r['focus_positions'])),k)
     if split!='train':self.assertEqual(r['target'],[s['target'][0] for s in c['singles_by_arity'][k]])
     if split in ('contrast','explicit_contrast','multi_property'):self.assertEqual(len({r['turns'][0]['text'] for r in c['rows'].values()}),1)
 def test_inference_independent(self):
  for cs in self.b.values():
   for r in cs[0]['rows'].values():
    nogold={k:v for k,v in r.items() if k not in ('target','focus_positions','active_indices')};self.assertTrue(all(np.array_equal(x,y) for x,y in zip(arrays([r],0),arrays([nogold],0))))
 def test_scope_metric(self):
  self.assertEqual(scope_counts([1,2,5],[2,3,5]),(2,1,1));self.assertAlmostEqual(scope_f1(2,1,1),2/3);self.assertEqual(scope_f1(0,0,2),0)
 def test_multi_property(self):
  from probe_bank import tokens
  for c in self.b['multi_property']:
   w=tokens(c['rows'][1]['turns'][0]['text']);pairs=list(zip(w[::3],w[1::3]));self.assertEqual(len(set(pairs)),10);self.assertEqual(len(set(w[::3])),5)
