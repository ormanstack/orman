import unittest,tempfile,contextlib,io
from pathlib import Path
import numpy as np
import run as m
import world as w
class Checks(unittest.TestCase):
 def test_split(self):
  p=w.train_pairs(11);sets=[{(r['context'],r['question']) for r in data} for data in ([r for f in p for pair in f for r in pair],w.development(p),w.regression_audit(),w.regression_audit(True),w.fresh_audit())]
  for i,s in enumerate(sets):
   for t in sets[:i]:self.assertFalse(s&t)
 def test_fresh(self):
  a,b=w.fresh_audit(),w.fresh_audit(True);self.assertEqual(len(a),108);self.assertEqual(len(b),108)
  for i in range(0,len(a),2):
   self.assertNotEqual(a[i]['context'],b[i]['context']);self.assertEqual(a[i]['question'],b[i+1]['question']);self.assertEqual(a[i+1]['question'],b[i]['question']);self.assertEqual([a[i]['label'],a[i+1]['label']],[1,0])
 def test_feature(self):
  c,q='Pörek bir mırak.','Pörek bir mırak mı?';a=[m.feat(k,c,q) for k in m.ARMS]
  for x in a:self.assertEqual(x.shape,(m.D,));self.assertTrue(np.isfinite(x).all());self.assertAlmostEqual(float(np.linalg.norm(x)),4,places=5)
  for i,x in enumerate(a):
   for y in a[:i]:self.assertFalse(np.array_equal(x,y))
 def test_run(self):
  with tempfile.TemporaryDirectory() as d,contextlib.redirect_stdout(io.StringIO()):r=m.run(Path(d)/'r.json',seeds=(11,),budgets=(5,),steps=12)
  self.assertEqual(r['completed_runs'],4);self.assertEqual(r['actual_examples_completed'],4*12*6)
  self.assertEqual(len({x['schedule_hash'] for x in r['runs']}),1);self.assertEqual(len({x['initial_hash'] for x in r['runs']}),1)
  for x in r['runs']:self.assertEqual(x['audit']['fresh']['Tümü']['total'],108);self.assertEqual(x['audit']['counterfactual_all_four']['total'],54)
if __name__=='__main__':unittest.main()
