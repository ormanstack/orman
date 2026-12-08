import unittest
from boundaries_data import banks,ARMS,HOME,lamp_world,query
from goal_data import training_arrays,arrays
from world_metrics import detail
from probe_bank import tokens
import random
class Boundaries(unittest.TestCase):
 @classmethod
 def setUpClass(cls):cls.train,cls.dev,cls.test,cls.meta=banks()
 def test_matching(self):
  self.assertEqual({len(v) for v in self.train.values()},{960})
  for rs in zip(*self.train.values()):
   self.assertEqual(len({r['turns'][0]['text'] for r in rs}),1)
   self.assertEqual(len({len(r['target']) for r in rs}),1)
  for arm,rs in self.train.items():
   self.assertEqual(any(r['group']=='combine' for r in rs),ARMS[arm][0]);self.assertEqual(any(r['group'] in ('not','missing','unknown','explicit') for r in rs),ARMS[arm][1]);training_arrays(rs,steps=4)
 def test_splits(self):
  contexts=lambda groups:{r['turns'][0]['text'] for v in groups.values() for r in v}
  a,b,c=contexts(self.train),contexts(self.dev),contexts(self.test)
  self.assertFalse(a&b or a&c or b&c)
  self.assertTrue(all(all(x in r['turns'][0]['text'].split() for x in HOME) for r in self.test['home']))
  for v in self.test.values():arrays(v,steps=0)
 def test_witnesses(self):
  for i in range(200):
   w=lamp_world(random.Random(i));r=[query(str(i),w,k) for k in ('combine','only','exclude','not','missing','unknown','explicit')]
   t=[{x[0] for x in v['target']} for v in r]
   self.assertEqual(t[0],t[1]&t[2]);self.assertTrue(t[0]<t[1] and t[0]<t[2]);self.assertFalse(t[3]&t[4]);self.assertTrue(t[4]<=t[5] and t[6]<=t[5]);self.assertTrue(t[6]<=t[3]);self.assertFalse(t[1]&t[3]);self.assertTrue(detail(r[0],[x[0] for x in r[0]['target']])['correct'])
 def test_counterfactual(self):
  for a,b in zip(self.test['counterfactual'][::2],self.test['counterfactual'][1::2]):
   self.assertEqual(a['turns'][-1],b['turns'][-1]);self.assertNotEqual(a['target'],b['target'])
 def test_shape(self):
  for n in (2,4):
   for p in (1,2):
    for r in self.test[f'shape_{n}x{p}']:
     self.assertEqual(r['turns'][0]['text'].count('.'),n*p);self.assertEqual(len(r['target']),1)
if __name__=='__main__':unittest.main()
