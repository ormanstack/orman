import unittest
from run import *
class Tests(unittest.TestCase):
 def test_and_or(self):
  g={'x':[('a','b')],'y':[('a',),('b',)]};self.assertEqual(evaluate(g,{'b'}),{'b','y'})
 def test_withdraw(self):
  r=episode(1,1,'withdrawal')[0]['metrics'];self.assertGreater(r['direct_only']['invalid_active'],0);self.assertEqual(r['support_aware']['invalid_active'],0)
 def test_alternative(self):
  r=episode(1,1,'alternative')[0]['metrics'];self.assertGreater(r['cascade_latch']['valid_inactive'],0);self.assertEqual(r['support_aware']['valid_inactive'],0)
 def test_restore(self):
  r=episode(1,1,'restoration')[-1]['metrics'];self.assertEqual(r['support_aware']['exact'],1);self.assertGreater(r['cascade_latch']['valid_inactive'],0)
 def test_unknown(self):
  a,b=episode(1,1,'unknown_cause');self.assertGreater(a['metrics']['support_aware']['valid_inactive'],0);self.assertEqual(b['metrics']['support_aware']['exact'],1)
 def test_version(self):
  r=episode(1,1,'version_change')[0]['metrics'];self.assertEqual(r['support_aware']['exact'],1)
 def test_shared_error(self):
  a,b=episode(1,1,'shared_error');self.assertGreater(a['metrics']['support_aware']['invalid_active'],0);self.assertEqual(b['metrics']['support_aware']['exact'],1)
 def test_no_hidden_truth_input(self):
  g,initial,_=world(1,1,'false_alarm');known=initial-{'a'};p=evaluate(g,known);self.assertEqual(p,truth_oracle(g,known));self.assertNotEqual(p,truth_oracle(g,initial));self.assertNotIn('new_version',p)
if __name__=='__main__':unittest.main()
