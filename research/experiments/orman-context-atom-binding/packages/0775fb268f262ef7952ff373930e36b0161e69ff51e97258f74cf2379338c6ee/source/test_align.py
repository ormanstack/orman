import unittest
from atom_bank import bank,validate
from align_data import encode_aligned,exact_diagnostic
from run import PHASES,SEEDS,ARMS,TOTAL,STEPS,BATCH
class TestAlignment(unittest.TestCase):
 @classmethod
 def setUpClass(cls):cls.b=bank()
 def test_anchors(self):
  for s,(tr,groups) in self.b.items():
   rows=tr+sum(groups.values(),[]);arrays,_=encode_aligned(rows)
   if s==2:self.assertTrue((arrays[4].sum(1)==1).all())
   else:self.assertTrue((arrays[4]==arrays[2]).all())
   self.assertFalse((arrays[4]&~arrays[2]).any())
 def test_diagnostic(self):
  for r in self.b[2][0]+sum(self.b[2][1].values(),[]):self.assertTrue(exact_diagnostic(r))
 def test_budget(self):self.assertEqual(TOTAL,27);self.assertEqual(TOTAL*STEPS*BATCH,207360);self.assertEqual(PHASES,(2,4,5))
if __name__=='__main__':unittest.main()
