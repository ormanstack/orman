import unittest
import numpy as np
from link_bank import encode,turn_ids,TURNS
from probe_bank import load,encode as base_encode,tokens
from probe_run import JOBS,STEPS,BATCH,CHECKPOINTS,SEEDS,oracle_ids,count_summary
class TestLinks(unittest.TestCase):
 def test_same_data(self):
  r=[x for x in load() if not x['hold']];a=encode(r);b=base_encode(r)
  self.assertEqual(len(a),len(b)+1)
  for x,y in zip(a,b):self.assertTrue(np.array_equal(x,y))
 def test_turns(self):
  r=load();z=turn_ids(r)
  for row,ids in zip(r,z):
   p=0
   for i,t in enumerate(row['turns']):
    n=1+len(tokens(t['text']));self.assertTrue((ids[p:p+n]==i).all());p+=n
   self.assertTrue((ids[p:]==-1).all());self.assertLess(ids.max(),TURNS)
 def test_no_label_leak(self):
  r=load()[:3];a=turn_ids(r)
  for x in r:x['target']=[];x['active_indices']=[];x['stale_indices']=[]
  self.assertTrue(np.array_equal(a,turn_ids(r)))
 def test_plan(self):
  self.assertEqual([a for a,_,_ in JOBS],list('ABCD')*5);self.assertEqual(STEPS*BATCH*len(JOBS),384000);self.assertEqual(CHECKPOINTS,(240,1200,2400));self.assertEqual(len(SEEDS),5)
 def test_oracle_count(self):
  scores=np.array([[9,1,5,99],[9,5,1,99],[9,1,2,99],[9,1,2,99]])
  self.assertEqual(oracle_ids(scores,2,3),[2,1,0,0])
  self.assertEqual(oracle_ids(scores,1,3),[2,0,0,0])
 def test_count_summary(self):
  rows=[dict(selected=['x'],required=2,ended=True),dict(selected=['x','y'],required=2,ended=True),dict(selected=['x'],required=1,ended=False)]
  r=count_summary(rows);self.assertEqual((r['correct'],r['too_few'],r['missing_stop']),(1,1,1))
if __name__=='__main__':unittest.main()
