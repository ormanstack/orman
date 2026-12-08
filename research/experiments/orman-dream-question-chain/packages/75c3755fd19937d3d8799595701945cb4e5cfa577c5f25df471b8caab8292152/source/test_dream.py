import unittest, random
import run as r
class Checks(unittest.TestCase):
 def test_target(self):self.assertAlmostEqual(r.target([.125]*8),.5)
 def test_nuisance(self):self.assertAlmostEqual(r.gain([.125]*8,r.question('y',r.Y,'y'),r.htarget),0)
 def test_direct(self):self.assertGreater(r.gain([.125]*8,r.question('x',r.X,'x'),r.htarget),.8)
 def test_missing(self):self.assertEqual(r.posterior([.125]*8,r.question('x',r.X,'x'),None),[.125]*8)
 def test_copy(self):
  q,o=r.design('copies');a=r.answers(q,o,0,1,1,'copies');self.assertEqual(a['copy_a'],a['copy_b']);self.assertEqual(a['copy_b'],a['copy_c'])
  for m in r.METHODS:
   v=r.policy(q,a,m,1,1,'copies');roots=[t['root'] for t in v['trace']];self.assertEqual(len(roots),len(set(roots)))
 def test_unverified(self):
  for m in r.METHODS:
   v=r.episode(1,1,'unidentifiable')[m];self.assertIsNone(v['pred']);self.assertTrue(all(t['question']!='unknown' for t in v['trace']))
 def test_budget(self):
  for s in r.SCENARIOS:
   for c in range(10):
    for v in r.episode(1,c,s).values():self.assertLessEqual(v['cost'],r.BUDGET);self.assertLessEqual(v['questions'],r.MAX_QUESTIONS)
 def test_indirect(self):
  q=r.question('y',r.Y,'y');p=r.posterior([.125]*8,q,1);self.assertGreater(r.gain(p,r.question('xy',r.XY,'xy'),r.htarget),.7)
 def test_no_truth_input(self):
  q,o=r.design('direct');a=r.answers(q,o,0,1,1,'direct');v=r.policy(q,a,'target_entropy',1,1,'direct');self.assertEqual(v,r.policy(q,a,'target_entropy',1,1,'direct'))
 def test_accounting(self):
  for v in r.summarize([r.episode(1,1,'direct')]).values():self.assertEqual(v['correct']+v['wrong']+v['abstain'],v['total'])
if __name__=='__main__':unittest.main()

class PlanChecks(unittest.TestCase):
 def test_plan_indirect(self):
  q,_=r.design('indirect');plan=r.fixed_plan(r.spec_key(q));self.assertIn('bridge',[k[0] for k in plan]);self.assertTrue(any(k[1]==r.Y for k in plan))
 def test_stop(self):
  q,_=r.design('unidentifiable');self.assertEqual(r.fixed_plan(r.spec_key(q)),());self.assertIsNone(r.adapt((.125,)*8,r.spec_key(q),r.BUDGET,r.MAX_QUESTIONS)[1])
