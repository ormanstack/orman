import unittest,collections
import numpy as np
from bank import build,validate,NAMES,OBJECTS,T
from run import encode,score,baseline
class Test(unittest.TestCase):
 def test_integrity(self):self.assertEqual(validate(build())['train']['rows'],720)
 def test_split(self):
  for banks in (NAMES,OBJECTS):self.assertEqual(sum(map(len,banks)),len(set(sum(banks,[]))))
 def test_spans(self):
  for rows in build().values():
   x,w,p,t,c,y=encode(rows)
   for i,r in enumerate(rows):
    self.assertEqual(int(t[i].sum()),len(r['target']));self.assertEqual(c[i].sum(axis=1).tolist(),list(map(len,r['candidates'])));self.assertFalse(np.any(c[i,0]&c[i,1]));self.assertFalse(np.any(c[i].sum(axis=0)&t[i]))
 def test_score(self):
  r=build()['dev'];self.assertEqual(score(r,[x['label'] for x in r])['macro_pair_accuracy'],1);self.assertEqual(score(r,[0]*len(r))['macro_pair_accuracy'],0)
 def test_labels(self):
  for rows in build().values():self.assertEqual(collections.Counter(r['label'] for r in rows)[0],len(rows)//2)
 def test_baseline(self):
  b=build();s=baseline(b['train'],b['dev']);self.assertTrue(0<=s['nearest']['macro_pair_accuracy']<=1)
if __name__=='__main__':unittest.main()
