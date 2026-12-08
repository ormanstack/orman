import unittest,collections
import numpy as np
from bank import build,validate,ROOTS
from run import encode,score,baseline
class BankTest(unittest.TestCase):
 def test_integrity(self):self.assertEqual(validate(build())['train']['rows'],360)
 def test_held_roots(self):
  for roots in ROOTS.values():self.assertEqual(sum(map(len,roots)),len(set(sum(roots,[]))))
 def test_local_identical(self):
  for rows in build().values():
   x,w,p,t,y=encode(rows);g={}
   for i,r in enumerate(rows):
    a=t[i].astype(bool);sig=(tuple(x[i,a]),tuple(p[i,a]));self.assertEqual(g.setdefault(r['group'],sig),sig)
    self.assertEqual(int(((w[i]==w[i,a][0])&(x[i]!=0)).sum()),int(a.sum()))
 def test_score(self):
  b=build();r=b['dev'];self.assertEqual(score(r,[x['label'] for x in r])['macro_pair_accuracy'],1);self.assertEqual(score(r,[0]*len(r))['macro_pair_accuracy'],0)
 def test_baseline(self):
  b=build();self.assertEqual(baseline(b['train'],b['dev'])['target_majority']['macro_pair_accuracy'],0)
if __name__=='__main__':unittest.main()
