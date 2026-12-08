import unittest,contextlib,io
import numpy as np
import run as r
class TestRelation(unittest.TestCase):
 def test_disjoint(self):
  for seed in r.SEEDS:
   x,t,p,q,y,c,a=r.setup(seed)
   self.assertFalse(set(p.ravel())&set(q.ravel())); self.assertFalse(set(y[p.ravel()])&set(a['novel_classes']));self.assertEqual(set(y[q[c:].ravel()]),set(a['novel_classes']))
 def test_labels_isolated(self):
  x,t,p,q,y,c,a=r.setup(r.SEEDS[0]);other=y.copy();other[q.ravel()]=(other[q.ravel()]+np.arange(q.size).reshape(q.shape).ravel())%10
  with contextlib.redirect_stdout(io.StringIO()):
   for arm in r.ARMS:
    u=r.arm_run(arm,r.SEEDS[0],x,t,p,q,y,c);v=r.arm_run(arm,r.SEEDS[0],x,t,p,q,other,c)
    self.assertEqual(u['queries'],v['queries']);self.assertEqual(u['weights'],v['weights'])
 def test_budget(self):
  x,t,p,q,y,c,a=r.setup(r.SEEDS[0]);
  with contextlib.redirect_stdout(io.StringIO()): runs={arm:r.arm_run(arm,r.SEEDS[0],x,t,p,q,y,c) for arm in r.ARMS}
  for arm,u in runs.items():
   self.assertEqual(len(u['queries']),128); self.assertEqual(len({v['pair_index'] for v in u['queries']}),128);self.assertEqual(u['queries'][:16],runs['random']['queries'][:16]);self.assertEqual(set(u['by_split']),{'known','unseen_classes'})
  for arm in ('distance','shuffled'):self.assertEqual(runs[arm]['queries'],runs['random']['queries'])
 def test_metrics(self):
  x,t,p,q,y,c,a=r.setup(r.SEEDS[0]);
  with contextlib.redirect_stdout(io.StringIO()): u=r.arm_run('random',r.SEEDS[0],x,t,p,q,y,c)
  for k,m in u['metrics'].items():self.assertEqual(m['exact'],sum(v[k]['exact'] for v in u['by_split'].values()))
if __name__=='__main__':unittest.main()
