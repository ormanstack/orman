import unittest,tempfile,contextlib,io
from pathlib import Path
import numpy as np
import run as r
class TestChain(unittest.TestCase):
 def test_balanced_and_conflict(self):
  x,y=r.bank(1,1,0,8);a,b=r.bank(1,1,3,8)
  np.testing.assert_array_equal(y^2,b)
  self.assertTrue(np.all(np.sort(y,axis=1)==np.arange(4)));self.assertFalse(np.array_equal(x,a));self.assertFalse(np.array_equal(r.bank(1,1,0,8)[0],r.bank(1,2,0,8)[0]))
 def test_snapshot(self):
  with tempfile.TemporaryDirectory() as td:
   path=Path(td)/'active.npz';p=r.initial(11);k=r.features_for([0]);h=r.write_snapshot(path,p,k,[0]);q,kk,l=r.read_snapshot(path);self.assertEqual(r.state_hash(p,k,[0]),r.state_hash(q,kk,l));self.assertEqual(h,r.digest(path));q[0][0,0]+=1;self.assertEqual(h,r.digest(path));candidate=path.with_name('candidate.npz');ch=r.write_snapshot(candidate,q,kk,l);r.os.replace(candidate,path);self.assertEqual(ch,r.digest(path));self.assertNotEqual(h,ch);self.assertEqual(r.read_snapshot(path)[0][0][0,0],q[0][0,0])
 def test_gate(self):
  a=np.ones((64,4),bool);b=np.zeros_like(a);partial=a.copy();partial[:,1::2]=False
  self.assertTrue(r.gate(b,a,[b],{0:a},{0:a})['accepted']);self.assertFalse(r.gate(b,partial,[b],{0:a},{0:a})['accepted']);self.assertFalse(r.gate(b,a,[a],{0:a},{0:a})['accepted']);self.assertFalse(r.gate(b,a,[b],{0:a},{0:b})['accepted'])
 def test_freeze_and_exposure(self):
  p=r.initial(2);k=r.features_for([0]);nk=r.features_for([0,1]);q,n,s=r.train_candidate(p,k,nk,[0],2,1,1,'freeze','clean',3,lambda *a:None);self.assertTrue(np.array_equal(p[0][k],q[0][k]));self.assertFalse(np.array_equal(p[0][[2,3]],q[0][[2,3]]));self.assertEqual(n,96);_,nr,sr=r.train_candidate(p,k,nk,[0],2,1,1,'replay','clean',3,lambda *a:None);self.assertEqual(nr,192);self.assertEqual(s,sr)
 def test_label_corruption(self):
  _,y=r.bank(2,1,1,64);z=r.corrupt(y,'flipped',np.random.default_rng(1));np.testing.assert_array_equal(z,y^2);z=r.corrupt(y,'noise30',np.random.default_rng(1));self.assertEqual(int((z!=y).sum()),round(.3*y.size));np.testing.assert_array_equal(y,r.bank(2,1,1,64)[1])
 def test_short_chain(self):
  with tempfile.TemporaryDirectory() as td,contextlib.redirect_stdout(io.StringIO()):
   a=r.run(Path(td)/'report.json',seeds=(3,),steps=3,base_steps=5,groups=16,methods=('full','freeze'),stages=2,null_count=2);self.assertEqual(a['completed_runs'],29);self.assertEqual(a['state'],'complete');self.assertEqual(len(a['chains']),2)
   for c in a['chains']:
    self.assertTrue(all(s['transaction_verified'] for s in c['stages']));self.assertEqual(c['stages'][0]['after_hash'],c['stages'][1]['before_hash']);self.assertIn('final_audit',c)
   self.assertTrue(all(x['roundtrip_verified'] for x in a['runs']));self.assertFalse(list(Path(td).glob('chain-snapshots-*')))
if __name__=='__main__':unittest.main()
