import tempfile,unittest
from pathlib import Path
import numpy as np
import run as r
import asym_world as w
import proof_model as m
class Tests(unittest.TestCase):
 def test_split(self):
  groups=[set(i for i,_ in s) for s in (w.TRAIN,w.FRESH[:32],w.FRESH[32:])]
  self.assertTrue(all(not a&b for i,a in enumerate(groups) for b in groups[i+1:]))
  texts=[set(t[0] for _,t in s) for s in (w.TRAIN,w.FRESH[:32],w.FRESH[32:])];self.assertTrue(all(not a&b for i,a in enumerate(texts) for b in texts[i+1:]))
 def test_direction(self):
  for f in w.NOVEL:
   b=w.bridge(f,501);a=w.rows(w.FRESH[:32],{f:w.NOVEL[f]},'audit');self.assertEqual(len(b),16);self.assertEqual(set(t['antecedent_pos'] for t in b),{1});self.assertEqual(len(a),256)
   for marker in w.NOVEL[f]:self.assertEqual({t['antecedent_pos'] for t in a if t['marker']==marker},{1,2})
   self.assertEqual(np.bincount(m.yof(a)).tolist(),[64]*4)
 def test_dictionary(self):
  b=w.bridge(2,501);a=w.rows(w.FRESH[:32],{2:w.NOVEL[2]},'audit');e=m.Encoder(b,'ordered');s=r.baselines(b,a,e);self.assertEqual(s['marker']['joint'],.5);self.assertEqual(s['marker']['pos2_joint'],0);self.assertEqual(s['marker_end_rule']['joint'],1)
 def test_frozen(self):
  p=m.initial(8,1,True);q=r.expand(p,12);x=np.ones((4,12),np.float32)/4;y=np.arange(4);r.update(q,x,y,8);self.assertTrue(np.array_equal(q[0][:8],p[0]));self.assertTrue(all(np.array_equal(a,b) for a,b in zip(q[1:],p[1:])));self.assertGreater(np.linalg.norm(q[0][8:]),0)
 def test_null(self):
  b=w.bridge(2,501);y=m.yof(b);z=m.permute(b,y,501,2);self.assertFalse(np.array_equal(y,z));self.assertEqual(np.bincount(y).tolist(),np.bincount(z).tolist())
 def test_smoke(self):
  with tempfile.TemporaryDirectory() as td:
   d=r.run(Path(td)/'r.json',seeds=[501],steps=2,base_steps=2,families=[2]);self.assertEqual(d['state'],'complete');self.assertEqual(d['completed_runs'],7);self.assertEqual(d['actual_examples_completed'],2*2*32+5*2*16);self.assertTrue(all(v['parent_unchanged'] for v in d['runs']));self.assertTrue(all(v['locked_unchanged'] for v in d['runs'] if v['method_id']!='full'))
if __name__=='__main__':unittest.main()
