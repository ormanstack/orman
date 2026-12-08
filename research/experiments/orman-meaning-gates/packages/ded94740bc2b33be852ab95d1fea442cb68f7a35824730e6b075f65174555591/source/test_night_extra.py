import unittest
import numpy as np
from night_extra import bank
from goal_data import arrays,training_arrays,predict_row
from linguist_multi import load_multi
from transfer_data import natural_data
from bridge_data import load_bridge
from linguist_data import load_linguist,canon

class ExtraTest(unittest.TestCase):
 def test_banks(self):
  for bi,kind in ((8,'properties'),(9,'groups')):
   a=bank(2026120700+bi*1000003,'base',kind);b=bank(2026120700+bi*1000003,'extra',kind)
   self.assertTrue(all(a[k]==b[k] for k in a if k!='train'))
   self.assertEqual([c['key'] for c in a['train']],[c['key'] for c in b['train']]);self.assertTrue(any(x['rows'][2]['turns']!=y['rows'][2]['turns'] for x,y in zip(a['train'],b['train'])))
   for bk in (a,b):
    rr=[r for c in bk['train'] for r in c['rows'].values()];self.assertEqual(len(rr),960)
    x,ij,v,q,y,slots,focus,read,ann=training_arrays(rr);self.assertTrue(np.array_equal(focus.sum(1),slots.sum(1)-1));self.assertFalse((read&~v[:,None,:]).any())
    if kind=='groups' and bk is b:self.assertFalse((focus&q).any())
    else:self.assertFalse((focus&~q).any())
   for split,cs in a.items():
    if split=='train':continue
    for c in cs:
     for k,r in c['rows'].items():
      self.assertTrue(predict_row(r,[t[0] for t in r['target']]+[0])['correct']);self.assertEqual(r['target'],[s['target'][0] for s in c['singles_by_arity'][k]])
      if k in c['reverse']:self.assertEqual(c['reverse'][k]['target'],r['target'][::-1])
      self.assertEqual(len(r['focus_positions']),k)
      no_gold={x:y for x,y in r.items() if x not in ('target','focus_positions')};self.assertTrue(all(np.array_equal(x,y) for x,y in zip(arrays([r],0),arrays([no_gold],0))))
 def test_new_human(self):
  rs=load_multi();self.assertEqual(len(rs),57);tr=[r for r in rs if r['id'].startswith('NE') and not r['hold']];te=[r for r in rs if r['id'].startswith('NS') and not r['hold']];self.assertEqual((len(tr),len(te)),(25,20))
  old=natural_data()[0]+natural_data()[1]+load_bridge()+load_linguist();key=lambda r:tuple((t['role'],canon(t['text'])) for t in r['turns'][:-1]);self.assertFalse({key(r) for r in rs}&{key(r) for r in old});self.assertFalse({key(r) for r in tr}&{key(r) for r in te})
  x,ij,v,q,y,slots,f,read,ann=training_arrays(tr,steps=11);self.assertEqual(int(slots.sum()),sum(len(r['target'])+1 for r in tr));self.assertFalse(f.any());self.assertFalse(ann.any());self.assertTrue(all(predict_row(r,[t[0] for t in r['target']]+[0])['correct'] for r in tr+te))
