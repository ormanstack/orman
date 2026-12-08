import unittest
import numpy as np
from scope_data import bank
from scope_plan import NAT,PRE,BATCH,SEEDS,STEPS,TOTAL,BLOCKS
from goal_data import arrays,training_arrays,predict_row
class ScopeTest(unittest.TestCase):
 def test_budget(self):
  self.assertEqual((STEPS,TOTAL),(5490,12))
  self.assertEqual((TOTAL*(NAT+NAT//2)+len(BLOCKS)*len(SEEDS)*3*PRE)*BATCH,423360)
 def test_banks(self):
  a=bank(2026120801,'base');b=bank(2026120801,'paired');held={key for split,cs in a.items() if split!='train' for c in cs for key in c['key']}
  self.assertTrue(all(a[k]==b[k] for k in a if k!='train'))
  for bk in (a,b):
   self.assertFalse(held&{key for c in bk['train'] for key in c['key']})
   rr=[r for c in bk['train'] for r in c['rows'].values()];self.assertEqual(len(rr),960)
   x,ij,v,q,y,slots,f,read,ann=training_arrays(rr);self.assertTrue(np.array_equal(f.sum(1),slots.sum(1)-1));self.assertFalse((f&q).any());self.assertFalse((read&~v[:,None,:]).any())
  for c,d in zip(a['train'],b['train']):
   self.assertEqual(c['rows'][1],d['rows'][1]);self.assertNotEqual(c['rows'][1]['turns'][0],c['rows'][2]['turns'][0]);self.assertEqual(d['rows'][1]['turns'][0],d['rows'][2]['turns'][0])
  for c in a['contrast']:
   self.assertEqual(len({r['turns'][0]['text'] for r in c['rows'].values()}),1)
   self.assertEqual(len({r['turns'][-1]['text'] for r in c['rows'].values()}),4)
   self.assertEqual(len({j for r in c['rows'].values() for t in r['target'] for j in t}),10)
  for split,cs in a.items():
   if split=='train':continue
   for c in cs:
    for k,r in c['rows'].items():
     self.assertEqual(len(r['target']),k);self.assertTrue(predict_row(r,[t[0] for t in r['target']]+[0])['correct']);self.assertEqual(r['target'],[s['target'][0] for s in c['singles_by_arity'][k]])
     nogold={key:v for key,v in r.items() if key not in ('target','focus_positions')};self.assertTrue(all(np.array_equal(x,y) for x,y in zip(arrays([r],0),arrays([nogold],0))))
