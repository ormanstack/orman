import unittest,copy,json,os
import numpy as np
import hypothesis_run as h
import engine as e
class Tests(unittest.TestCase):
 def test_budget(self):
  for t in range(e.K):
   for a in range(3):
    x,y=h.lesson(11,1,0,t,a,0);self.assertEqual(len(y),64);self.assertEqual(x.shape,(64,15))
 def test_split(self):
  for a in (2,3,4,10,11):
   for b in (2,3,4,10,11):
    if a!=b:self.assertFalse(np.array_equal(e.bank(11,a,0,0,64)[0],e.bank(11,b,0,0,64)[0]))
 def test_fork(self):
  p=e.initial(11);d=e.digest(p);c=copy.deepcopy(p);e.update(c,*h.lesson(11,1,0,2,1,0));self.assertEqual(e.digest(p),d);self.assertNotEqual(e.digest(c),d)
 def test_prediction(self):
  v=np.zeros(e.K);a=np.zeros((e.K,3));p=h.record_prediction(2,1,v,0,v,v,a,a,a);self.assertEqual(p['expected_gain'],.02);self.assertEqual(p['prior_observations'],0)
 def test_policy(self):
  v=np.zeros(e.K);a=np.zeros((e.K,3));t,m,_=h.choose('hypothesis',11,0,v,v,v,a,a,a);self.assertIn(t,range(e.K));self.assertIn(m,range(3))
 def test_report_if_available(self):
  path=os.environ.get('HYP_REPORT');
  if not path:self.skipTest('Set HYP_REPORT for completed run audit')
  with open(path) as f:r=json.load(f)
  self.assertEqual(r['state'],'complete');self.assertEqual(len(r['runs']),20);self.assertEqual(r['actual_examples_completed'],1088000)
  for run in r['runs']:
   prev=run['initial_hash'];self.assertEqual(len(run['history']),40)
   for x in run['history']:
    self.assertEqual(x['parent_hash'],prev);self.assertEqual(x['committed_hash'],x['candidate_hash'] if x['decision']['accepted'] else prev);self.assertFalse(x['task']==5 and x['decision']['accepted']);prev=x['committed_hash']
   self.assertEqual(run['final_hash'],prev)
if __name__=='__main__':unittest.main()
