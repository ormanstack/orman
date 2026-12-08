import unittest,tempfile,contextlib,io
from pathlib import Path
import numpy as np
import world as w
import run as r
class Checks(unittest.TestCase):
 def test_budget(self):
  for b in r.BUDGETS:
   a=w.rows('train','train',b,11);self.assertEqual(len(a),3*b);self.assertEqual(len(set(x['context'] for x in a)),len(a));self.assertEqual([sum(x['label']==i for x in a) for i in range(3)],[b]*3)
 def test_pairs(self):
  a=w.rows('train','train',8);s=r.schedule(11,8,len(a),5)
  for b in s:
   for g in b.reshape(-1,6):
    rr=[a[i] for i in g];self.assertEqual(len({x['group'] for x in rr}),1);self.assertEqual([x['label'] for x in rr],[0,0,1,1,2,2]);self.assertEqual(len({x['style'] for x in rr}),2)
 def test_split(self):
  train=w.rows('train','train');a=w.rows('audit','far');dev=w.rows('dev','train');near=w.rows('train','near');self.assertFalse({x['scene'] for x in train}&{x['scene'] for x in a+dev});self.assertFalse({x['context'] for x in train}&{x['context'] for x in a+dev+near})
 def test_updates(self):
  x,y,_=r.pack(w.rows('train','train',8));p=r.initial(11,16);before=r.digest(p);out=[]
  for arm in r.ARMS:
   q=[a.copy() for a in p];self.assertTrue(np.isfinite(r.update(q,x,y,arm)));out.append(r.digest(q));self.assertNotEqual(out[-1],before)
  self.assertEqual(r.digest(p),before);self.assertEqual(len(set(out)),3)
 def test_smoke(self):
  with tempfile.TemporaryDirectory() as d,contextlib.redirect_stdout(io.StringIO()):
   p=r.run(str(Path(d)/'report.json'),seeds=(11,),budgets=(8,),widths=(16,),steps=3);self.assertEqual(p['state'],'complete');self.assertEqual(p['completed_runs'],3);self.assertEqual(p['actual_examples_completed'],216);self.assertEqual(len({a['initial_hash'] for a in p['runs']}),1);self.assertEqual(len({a['schedule_hash'] for a in p['runs']}),1);self.assertTrue(all('far' in a['audit'] for a in p['runs']))
if __name__=='__main__':unittest.main()
