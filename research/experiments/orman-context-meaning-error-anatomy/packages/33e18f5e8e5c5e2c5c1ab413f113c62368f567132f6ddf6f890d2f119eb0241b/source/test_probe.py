import unittest
from collections import Counter
from probe_bank import load,encode,candidates,evaluate,HOLD,S
import numpy as np

class TestBank(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.records=load();cls.by={r['id']:r for r in cls.records};cls.train=[r for r in cls.records if r['id'].startswith('E') and not r['hold']];cls.test=[r for r in cls.records if r['id'].startswith('D') and not r['hold']]
 def test_counts(self):
  self.assertEqual(len(self.records),120);self.assertEqual(len(self.train),79);self.assertEqual(len(self.test),32)
  self.assertEqual(Counter(r['group'] for r in self.test),{'Z':16,'K':8,'S':8})
  self.assertEqual(len(HOLD),9)
 def test_nominal_split(self):
  cells={(r['relation'],r['domain']) for r in self.train};self.assertEqual(len(cells),16)
  for r in self.test:
   if r['group']=='Z':self.assertNotIn((r['relation'],r['domain']),cells)
  train_dialogues={tuple((t['role'],t['text']) for t in r['turns']) for r in self.train}
  self.assertFalse(train_dialogues & {tuple((t['role'],t['text']) for t in r['turns']) for r in self.test})
 def test_candidates_and_labels(self):
  for r in self.train+self.test:
   w,sp,v=candidates(r['turns']);self.assertEqual(v,r['values']);self.assertEqual(sp,r['spans']);self.assertEqual(w,r['words'])
   self.assertFalse(set(r['active_indices'])&set(r['stale_indices']))
   self.assertTrue(all(t and set(t)<=set(r['active_indices']) for t in r['target']))
   self.assertTrue(all(0<i<len(v) for i in r['active_indices']+r['stale_indices']))
 def test_perfect_and_empty(self):
  for r in self.train+self.test:
   p=[t[0] for t in r['target']]+[0]*(S-len(r['target']));self.assertTrue(evaluate(r,p)['correct']);self.assertFalse(evaluate(r,[0]*S)['correct'])
 def test_ghost_and_partial(self):
  r=self.by['D13'];p=[r['stale_indices'][0],0,0,0];z=evaluate(r,p);self.assertTrue(z['ghost']);self.assertFalse(z['correct']);self.assertEqual(z['missing'],2)
  r=self.by['D16'];p=[r['target'][0][0],0,0,0];z=evaluate(r,p);self.assertFalse(z['correct']);self.assertEqual(z['missing'],1)
 def test_arithmetic_operands(self):
  r=self.by['D14'];self.assertEqual(r['target_aliases'],[('400',),('100',)]);self.assertTrue(r['operand'])
  self.assertEqual(self.by['D25']['target_aliases'],[('100',)])
  self.assertEqual(self.by['D26']['target_aliases'],[('70',)])
 def test_encode(self):
  for r in self.train+self.test:
   x,ij,valid,y,state,slots=encode([r]);self.assertEqual(int(slots.sum()),len(r['target'])+1)
   self.assertTrue((y[0].sum(axis=-1)[slots[0]>0]>0).all());self.assertFalse((y[0]&~valid[0]).any());self.assertEqual(int((state==2).sum()),len(r['stale_indices']))
 def test_same_training_schedule(self):
  a=np.random.default_rng(42).integers(len(self.train),size=(240,8));b=np.random.default_rng(42).integers(len(self.train),size=(240,8));self.assertTrue(np.array_equal(a,b));self.assertTrue((a<len(self.train)).all());self.assertEqual(len(set(a.flatten())),len(self.train))
if __name__=='__main__':unittest.main()
