import contextlib,io,unittest
import numpy as np
import run as r
class ExperienceTests(unittest.TestCase):
 def test_splits(self):
  for d in r.DOMAINS:
   x,t,p,q,y,a=r.setup(d,9201);self.assertFalse(set(p.ravel())&set(q.ravel()));self.assertEqual(len(p),len(set(map(tuple,p))))
 def test_test_labels_not_used_in_queries(self):
  x,t,p,q,y,a=r.setup('digits',9201);changed=y.copy();changed[a['test_indices']]=np.arange(len(a['test_indices']))%3
  with contextlib.redirect_stdout(io.StringIO()):
   for arm in r.ARMS:
    first=r.run_arm(arm,9201,x,t,p,q,y);second=r.run_arm(arm,9201,x,t,p,q,changed);self.assertEqual(first['queries'],second['queries']);self.assertEqual(first['weights'],second['weights'])
 def test_equal_budget_and_controls(self):
  x,t,p,q,y,a=r.setup('wine',9202)
  with contextlib.redirect_stdout(io.StringIO()):
   runs={arm:r.run_arm(arm,9202,x,t,p,q,y) for arm in r.ARMS}
  for v in runs.values():
   self.assertEqual(len(v['queries']),128);self.assertEqual(len({x['pair_index'] for x in v['queries']}),128);self.assertEqual(v['queries'][:16],runs['random']['queries'][:16]);self.assertEqual(set(v['metrics']),{'16','32','64','128'})
  for arm in ('distance','shuffled'):self.assertEqual(runs[arm]['queries'],runs['random']['queries'])
 def test_balanced_accuracy(self):
  self.assertEqual(r.score(np.zeros(4),np.array([0,0,0,1]))['balanced_accuracy'],.5)
if __name__=='__main__':unittest.main()
