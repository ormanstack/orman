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
  for b in r.BUDGETS:
   a=w.rows('train','train',b);s=r.schedule(11,b,len(a),20)
   for batch in s:
    groups=[]
    for g in batch.reshape(-1,6):
     rr=[a[i] for i in g];self.assertEqual(len({x['group'] for x in rr}),1);self.assertEqual([x['label'] for x in rr],[0,0,1,1,2,2]);groups.append(rr[0]['group'])
    self.assertEqual(len(set(groups)),4)
 def test_split(self):
  train=w.rows('train','train');a=w.rows('audit','far')+w.rows('audit','minimal');dev=w.rows('dev','train');near=w.rows('train','near');self.assertFalse({x['scene'] for x in train}&{x['scene'] for x in a+dev});self.assertFalse({x['context'] for x in train}&{x['context'] for x in a+dev+near});self.assertEqual(len(a),len({x['context'] for x in a}))
 def test_features(self):
  s='Ekmek bitti. Peşinden markete gittim.';self.assertEqual(r.feature(s,True).shape,r.feature(s,False).shape);self.assertFalse(np.array_equal(r.feature(s,True),r.feature(s,False)))
 def test_gradient(self):
  z=r.rng(11).normal(0,.2,(24,3)).astype('f');h=1e-3
  for arm in ('matched','shuffled'):
   loss,g=r.pair_penalty(z,arm);self.assertTrue(np.isfinite(loss));self.assertTrue(np.allclose(g.sum(1),0,atol=1e-7))
   for i,j in ((0,0),(6,1),(23,2)):
    a=z.copy();b=z.copy();a[i,j]+=h;b[i,j]-=h;num=(r.pair_penalty(a,arm)[0]-r.pair_penalty(b,arm)[0])/(2*h);self.assertAlmostEqual(float(g[i,j]),num,places=4)
 def test_smoke(self):
  with tempfile.TemporaryDirectory() as d,contextlib.redirect_stdout(io.StringIO()):
   p=r.run(str(Path(d)/'report.json'),seeds=(11,),budgets=(8,),widths=(16,),steps=3);self.assertEqual(p['state'],'complete');self.assertEqual(p['completed_runs'],4);self.assertEqual(p['actual_examples_completed'],288);self.assertEqual(len({a['initial_hash'] for a in p['runs']}),1);self.assertEqual(len({a['schedule_hash'] for a in p['runs']}),1);self.assertTrue(all('minimal' in a['audit'] for a in p['runs']))
if __name__=='__main__':unittest.main()
