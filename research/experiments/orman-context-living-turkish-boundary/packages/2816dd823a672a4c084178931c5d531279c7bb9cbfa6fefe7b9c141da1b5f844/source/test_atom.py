import unittest
from collections import Counter
from atom_bank import bank,validate,encode,identity,norm,lex,tokenize
class TestBank(unittest.TestCase):
 @classmethod
 def setUpClass(cls):cls.b=bank();cls.tr=[r for tr,_ in cls.b.values() for r in tr];cls.te=[r for _,groups in cls.b.values() for rows in groups.values() for r in rows]
 def test_counts(self):self.assertEqual(len(self.tr),1828);self.assertEqual(len({identity(r) for r in self.te}),1354);validate(self.b)
 def test_no_exact_leak(self):self.assertFalse({identity(r) for r in self.tr}&{identity(r) for r in self.te})
 def test_no_context_leak_within_stage(self):
  for tr,groups in self.b.values():self.assertFalse({tuple(r['clauses']) for r in tr}&{tuple(r['clauses']) for rs in groups.values() for r in rs})
 def test_new_words(self):
  words={norm(w) for r in self.tr for w in tokenize(' '.join(r['clauses']+[r['question']]))}
  for d in ('renk','sayı','yer','simgesel'):
   for w in sum(lex(d,True),[]):self.assertNotIn(norm(w),words)
 def test_transfer(self):
  for s in range(1,5):self.assertIn('sayı',{r['domain'] for r in self.b[s][0]})
  self.assertNotIn('sayı',{r['domain'] for r in self.b[5][0]});self.assertEqual({r['domain'] for r in self.b[5][1]['domain_transfer']},{'sayı'})
 def test_target_mask(self):
  (x,q,m,y),words=encode(self.tr+self.te);self.assertTrue((y.sum(1)>0).all());self.assertFalse((m&q).any());self.assertFalse((y&~m).any())
 def test_consistent_answers(self):
  d={}
  for r in self.tr+self.te:
   k=identity(r);self.assertEqual(d.setdefault(k,r['answer']),r['answer'])
 def test_pairs(self):
  for s in (2,3,4,5):
   pairs={}
   for r in self.b[s][1]['new_combinations']:pairs.setdefault(r['pair'],[]).append(r)
   self.assertTrue(any(len({x['answer'] for x in p})>1 for p in pairs.values()))
if __name__=='__main__':unittest.main()
