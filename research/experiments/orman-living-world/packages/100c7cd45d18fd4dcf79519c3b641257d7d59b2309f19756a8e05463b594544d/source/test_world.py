import unittest,contextlib,io,tempfile
from pathlib import Path
import numpy as np
import world as w
import run as m
class Checks(unittest.TestCase):
 def test_split(self):
  for seed in m.SEEDS:
   p=w.train_pairs(seed)
   for b in m.BUDGETS:
    f=[x[:b] for x in p];a=[x for family in f for pair in family for x in pair];d=w.development(f);n=w.audit();v=w.audit(True)
    self.assertEqual(len(a),6*b);self.assertEqual(len({x['id'] for x in a}),len(a))
    ss=[{(x['context'],x['question']) for x in r} for r in (a,d,n,v)]
    for i in range(len(ss)):
     for j in range(i):self.assertFalse(ss[i]&ss[j])
    for data in (a,d,n,v):self.assertEqual(sum(x['label'] for x in data)*2,len(data))
 def test_pairs(self):
  for f in range(3):
   for i in range(6):
    for t in (7,8,9):
     a=w.rows(f,i,t,True);b=w.rows(f,i,t,True,True)
     self.assertNotEqual(a[0]['context'],b[0]['context']);self.assertEqual(a[0]['question'],b[1]['question']);self.assertEqual(a[1]['question'],b[0]['question'])
 def test_cycle(self):
  c=m.Cycle(list(range(10)),m.rng(11));self.assertEqual(sorted(c.take(10)),list(range(10)));self.assertEqual(sorted(c.take(10)),list(range(10)))
 def test_fork(self):
  a=m.initial(11);b=[x.copy() for x in a];h=m.digest(a);x,y,_=m.pack(w.audit()[:6]);m.update(b,x,y);self.assertEqual(m.digest(a),h);self.assertNotEqual(m.digest(b),h)
 def test_run(self):
  with tempfile.TemporaryDirectory() as d,contextlib.redirect_stdout(io.StringIO()):r=m.run(Path(d)/'x.json',seeds=(11,),budgets=(5,))
  self.assertEqual(r['completed_runs'],4);self.assertEqual(r['actual_examples_completed'],4*m.STEPS*m.BATCH)
  for x in r['runs']:
   self.assertEqual(x['budget']['actual_examples'],1800);self.assertEqual(x['budget']['unique_available'],30);self.assertEqual(x['audit']['novel']['Tümü']['total'],108);self.assertEqual(x['audit']['counterfactual_both']['total'],108)
   if x['method_id']!='curious':self.assertEqual(set(x['budget']['per_family'].values()),{600});self.assertEqual(x['budget']['unique_seen'],30)
if __name__=='__main__':unittest.main()
