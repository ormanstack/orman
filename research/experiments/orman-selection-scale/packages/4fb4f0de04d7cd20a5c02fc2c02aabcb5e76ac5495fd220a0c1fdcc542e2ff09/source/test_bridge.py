import unittest
from collections import Counter
import numpy as np
from bridge_data import load_bridge,norm,tokens
from transfer_data import natural_data,natural_arrays
from boundary_run import schedules,HUMAN,BATCH,TOTAL,PRE
class BridgeTests(unittest.TestCase):
 def setUp(self):
  self.rows=load_bridge();self.tr=[r for r in self.rows if r['id'].startswith('E') and not r['hold']];self.te=[r for r in self.rows if r['id'].startswith('S')]
 def test_counts(self):
  self.assertEqual((len(self.rows),len(self.tr),len(self.te)),(180,117,60));self.assertEqual(sum(len(r['target'])>1 for r in self.te),38)
 def test_no_leakage(self):
  key=lambda r:tuple((t['role'],norm(t['text'])) for t in r['turns'])
  self.assertFalse({key(r) for r in self.tr+natural_data()[0]}&{key(r) for r in self.te})
 def test_targets(self):
  x,ij,v,q,y,s=natural_arrays(self.rows)
  self.assertFalse((y&~v[:,None,:]).any())
  for i,r in enumerate(self.rows):
   for j,t in enumerate(r['target']):
    self.assertTrue(all(not q[i,ij[i,k,0]:ij[i,k,1]+1].any() for k in t));self.assertFalse(any(set(t)&set(u) for u in r['target'][j+1:]))
 def test_schedule(self):
  for seed in (42,43,44):
   p=schedules(self.tr,natural_data()[0],seed);self.assertEqual(p['M'].shape,(HUMAN,BATCH));self.assertEqual(Counter(p['M'].ravel()),Counter(p['G'].ravel()))
   for g,b in enumerate(np.split(p['G'],4),1):self.assertEqual({self.tr[i]['group'] for i in b.ravel()},{str(g)})
 def test_pairs(self):
  self.assertEqual([r['id'] for r in self.te[-14:]],[f'S{i}' for i in range(47,61)])
if __name__=='__main__':unittest.main()
