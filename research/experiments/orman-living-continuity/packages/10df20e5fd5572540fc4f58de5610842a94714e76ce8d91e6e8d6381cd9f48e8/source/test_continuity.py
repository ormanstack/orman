import unittest,tempfile,contextlib,io
from pathlib import Path
import numpy as np
import run as r
class Tests(unittest.TestCase):
 def test_disjoint(self):
  p=r.cw.panels(6);tr=set(r.w.SPLITS['train']);g={x['scene'] for x in p['gate']['new']};a={x['scene'] for x in p['continuity_audit']['new']};self.assertEqual(len(g),16);self.assertEqual(len(a),16);self.assertFalse(g&a or g&tr or a&tr);self.assertEqual(len({x['text'] for x in p['continuity_audit']['new']}),128)
 def test_balance(self):
  from collections import Counter
  for p in r.cw.panels(8).values():
   self.assertEqual(len(set(Counter((x['relation'],x['antecedent_pos'],x['tense']) for x in p['new']).values())),1)
 def test_freeze(self):
  p=r.m.initial(5,1,True);q=r.th.expand(p,7);x=np.ones((4,7),'f');r.update(q,x,np.arange(4),5);self.assertTrue(np.array_equal(q[0][:5],p[0]));self.assertTrue(all(np.array_equal(a,b) for a,b in zip(q[1:],p[1:])));self.assertTrue(np.any(q[0][5:]!=0))
 def test_gate(self):
  rows=r.cw.panels(6)['gate'];gr=(rows['new'],rows['old']);y=tuple(r.m.yof(x) for x in gr);bad=(1+y[0])%4;parent=(bad,y[1]);self.assertTrue(r.gate(parent,y,[parent],gr)['accepted']);self.assertFalse(r.gate(parent,(y[0],(y[1]+1)%4),[parent],gr)['accepted']);self.assertFalse(r.gate(parent,y,[y],gr)['accepted'])
 def test_schedule(self):
  a,b=r.schedule(301,6,1,3,8,100);self.assertEqual(a.shape,(3,16));self.assertEqual(b.shape,(3,8));self.assertTrue(np.array_equal(a,r.schedule(301,6,1,3,8,100)[0]))
 def test_smoke(self):
  with tempfile.TemporaryDirectory() as d,contextlib.redirect_stdout(io.StringIO()):
   z=r.run(Path(d)/'r.json',seeds=(301,),steps=2,base_steps=2,nulls=1,families=(6,),ks=(1,));self.assertEqual(z['completed_runs'],9);self.assertEqual(z['actual_examples_completed'],320);self.assertEqual(z['state'],'complete');self.assertEqual(len(z['runs']),8);self.assertTrue(all(x['parent_unchanged'] for x in z['runs']));self.assertEqual({x['new_presentations'] for x in z['runs']},{16,32})
if __name__=='__main__':unittest.main()
