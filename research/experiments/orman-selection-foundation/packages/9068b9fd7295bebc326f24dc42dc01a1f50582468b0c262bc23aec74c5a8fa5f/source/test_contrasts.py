import unittest
from collections import Counter
import numpy as np
from contrasts_data import bank
from contrasts_plan import NAT,PRE,BATCH,SEEDS,STEPS,TOTAL,schedule
from goal_data import arrays,training_arrays,predict_row
class ContrastsTest(unittest.TestCase):
 @classmethod
 def setUpClass(cls):cls.b=bank(2026120803)
 def test_budget(self):
  self.assertEqual((STEPS,TOTAL),(5490,12));self.assertEqual((TOTAL*(NAT+NAT//2)+len(SEEDS)*3*PRE)*BATCH,423360)
 def test_disjoint_worlds(self):
  keys=[k for cs in self.b.values() for c in cs for k in c['key']];self.assertEqual(len(keys),len(set(keys)));self.assertEqual(sum(len(c['rows']) for k,cs in self.b.items() if k!='train' for c in cs),3968)
 def test_train_pair_budget(self):
  rs=[r for c in self.b['train'] for r in c['rows'].values()];self.assertEqual(len(rs),960)
  for a,b in zip(rs[::2],rs[1::2]):
   self.assertEqual(a['turns'][0],b['turns'][0]);self.assertNotEqual(a['turns'][-1],b['turns'][-1]);self.assertTrue(1<=len(a['target'])<=2 and 1<=len(b['target'])<=2)
  for h,ix in schedule(42,len(rs),277,2):
   if not h:self.assertTrue(np.all(ix[::2]%2==0) and np.all(ix[1::2]==ix[::2]+1))
  x,ij,v,q,y,slots,f,read,ann=training_arrays(rs);self.assertTrue(np.array_equal(f.sum(1),slots.sum(1)-1));self.assertFalse((f&q).any());self.assertFalse((read&~v[:,None,:]).any())
 def test_counterfactual(self):
  for c in self.b['selection_pair']:
   a,b=c['rows'].values();self.assertEqual(a['turns'][0],b['turns'][0]);self.assertFalse(set(a['focus_positions'])&set(b['focus_positions']));self.assertEqual(len(set(a['focus_positions']+b['focus_positions'])),3)
 def test_source_labels(self):
  for split,cs in self.b.items():
   for c in cs:
    for k,r in c['rows'].items():
     self.assertTrue(predict_row(r,[t[0] for t in r['target']]+[0])['correct'])
     self.assertEqual(len(set(r['focus_positions'])),len(r['target']))
     if split!='train':self.assertEqual(len(r['target']),k);self.assertEqual(r['target'],[s['target'][0] for s in c['singles_by_arity'][k]])
 def test_no_gold_inference(self):
  for cs in self.b.values():
   for r in cs[0]['rows'].values():
    nogold={k:v for k,v in r.items() if k not in ('target','focus_positions','active_indices')};self.assertTrue(all(np.array_equal(x,y) for x,y in zip(arrays([r],0),arrays([nogold],0))))
