import unittest,tempfile,contextlib,io
from pathlib import Path
import numpy as np
import run as r
class TestTransfer(unittest.TestCase):
 def test_split(self):
  w=r.w;self.assertFalse(set(w.SPLITS['train'])&set(w.SPLITS['fresh']));self.assertEqual(len(w.SPLITS['fresh']),16)
  for f in r.tw.FAMILIES:
   b=r.tw.bridge(f,301,10);a=r.tw.fresh(f);self.assertEqual(len(b),80);self.assertEqual(len(a),128);self.assertFalse({x['id'] for x in b}&{x['id'] for x in a});self.assertEqual(np.bincount(r.m.yof(a)).tolist(),[32]*4)
 def test_nested(self):
  for f in r.tw.FAMILIES:
   prev=set()
   for k in r.tw.KS:
    b={x['id'] for x in r.tw.bridge(f,301,k)};self.assertTrue(prev<=b);self.assertEqual(len(b),8*k);prev=b
 def test_no_marker_overlap_exact(self):
  base=r.w.rows('train',range(5));keys={x['marker'] for x in base}
  for f in r.tw.FAMILIES:self.assertFalse(keys&{x['marker'] for x in r.tw.fresh(f)})
 def test_clone_and_vocab(self):
  base=r.w.rows('train',range(5));e=r.m.Encoder(base,'ordered');e2=r.extend(e,r.tw.bridge(6,301,1));self.assertTrue(all(e2.vocab[k]==v for k,v in e.vocab.items()));p=r.m.initial(len(e.vocab),301,True);q=r.expand(p,len(e2.vocab));self.assertTrue(np.array_equal(q[0][:len(e.vocab)],p[0]));self.assertTrue((q[0][len(e.vocab):]==0).all());q[0][0,0]+=1;self.assertNotEqual(q[0][0,0],p[0][0,0])
 def test_null(self):
  b=r.tw.bridge(6,301,3);y=r.m.yof(b);z=r.m.permute(b,y,301,1);self.assertFalse(np.array_equal(y,z));
  for ix in r.m.groups(b,'scene').values():self.assertEqual(sorted(y[ix]),sorted(z[ix]))
 def test_smoke(self):
  with tempfile.TemporaryDirectory() as d,contextlib.redirect_stdout(io.StringIO()):
   rep=r.run(Path(d)/'r.json',seeds=(301,),steps=2,base_steps=2,nulls=1,arms=[('linear','Doğrusal',False),*r.ARMS],families=(6,),ks=(0,1));self.assertEqual(rep['completed_runs'],8);self.assertEqual(rep['actual_examples_completed'],320);self.assertEqual(rep['state'],'complete');self.assertEqual(len(rep['zero']),2)
if __name__=='__main__':unittest.main()
