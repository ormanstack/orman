import unittest,tempfile, pathlib
import run as r
class Test(unittest.TestCase):
 def test_duplicate(self):
  ev=r.evidence(1,'unverified',0,0);self.assertEqual(r.decide(ev,'raw_votes')['decision'],1);self.assertIsNone(r.decide(ev,'verified_roots')['decision'])
 def test_verified_disguise(self):
  ev=r.evidence(1,'disguised_copy',0,0);self.assertEqual(r.decide(ev,'declared_roots')['eligible'],33);self.assertEqual(r.decide(ev,'verified_roots')['eligible'],4)
 def test_missing(self):
  for m in r.METHODS:self.assertIsNone(r.decide([],m)['decision'])
 def test_conflict(self):
  ev=r.evidence(1,'conflict',0,0)
  for m in r.METHODS:self.assertIsNone(r.decide(ev,m)['decision'])
 def test_observational_equivalence(self):
  for scenario in ('unverified','shared_error','missing'):
   self.assertEqual(r.evidence(5,scenario,0,0),r.evidence(5,scenario,0,1))
 def test_shared_error(self):
  ev=r.evidence(1,'shared_error',0,0);self.assertEqual(r.decide(ev,'verified_roots')['decision'],1)
 def test_smoke(self):
  with tempfile.TemporaryDirectory() as t:
   d=r.run(pathlib.Path(t)/'report.json',seeds=(5101,),steps=2);self.assertEqual(d['failed_runs'],0);self.assertEqual(d['total_cases'],32);self.assertEqual(len(d['runs']),8)
   for s in d['summary'].values():
    for m in s.values():self.assertEqual(m['n'],m['accept']+m['reject']+m['abstain'])
if __name__=='__main__':unittest.main()
