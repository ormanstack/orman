import unittest,numpy as np
from transfer_data import natural_data,natural_arrays,atom_data,atom_arrays
from boundary_run import NAT,PRE,BATCH,TOTAL,STEPS,ARMS,REPLAY_EVERY
from probe_bank import tokens
class TransferTests(unittest.TestCase):
 def test_question_boundary(self):
  tr,te=natural_data();rows=tr+te;x,ij,v,q,y,s=natural_arrays(rows)
  for i,r in enumerate(rows):
   self.assertEqual(int(q[i].sum()),len(tokens(r['turns'][-1]['text'])))
   self.assertTrue(q[i,len(r['words'])-1]);self.assertFalse(q[i,len(r['words']):].any())
   self.assertFalse((y[i]&~v[i]).any())
 def test_atomic_shapes(self):
  for k,rows in atom_data().items():
   x,q,m,y,a=atom_arrays(rows);self.assertEqual(x.shape,(len(rows),24,16));self.assertFalse((y&~m).any());self.assertFalse((q&m).any())
 def test_atomic_retention_partitions(self):
  from atom_bank import bank,identity
  b=bank();train={identity(r) for rows in atom_data().values() for r in rows}
  for k in (2,4,5):
   for rows in b[k][1].values():
    if rows:
     x,q,m,y,_=atom_arrays(rows);self.assertEqual(x.shape,(len(rows),24,16));self.assertTrue(y.any(axis=1).all());self.assertFalse(train & {identity(r) for r in rows})
 def test_budget(self):
  self.assertEqual((TOTAL,STEPS), (12,6840));self.assertEqual((3*3*PRE+TOTAL*(NAT+NAT//REPLAY_EVERY))*BATCH,552960)
 def test_aux_targets(self):
  tr,_=natural_data();x,ij,v,q,y,s=natural_arrays(tr)
  pos=np.arange(x.shape[1])[None,None,None,:]
  covers=(pos>=ij[:,None,:,0,None])&(pos<=ij[:,None,:,1,None])
  positive=np.any(covers&(y&(np.arange(y.shape[-1])[None,None,:]!=0))[:,:,:,None],axis=2)
  self.assertEqual(int(positive.any(-1).sum()),91)
  self.assertFalse((positive&q[:,None,:]).any())
  self.assertFalse((positive&~np.any(x!=0,axis=-1)[:,None,:]).any())
if __name__=='__main__':unittest.main()
