import unittest
from selection_audit_data import banks,ARMS,STEPS,NAT,PRE
from goal_data import training_arrays
from dimensions_plan import schedule
class Audit(unittest.TestCase):
 def test_smoke(self):
  tr,dev,held,meta,probe=banks();self.assertEqual(STEPS,2340);self.assertEqual(len(probe),64)
  self.assertEqual(tr['A'],tr['B']);self.assertEqual(tr['C'],tr['D']);self.assertEqual(len(tr['A']),960);self.assertEqual(len(tr['C']),960)
  self.assertEqual(sum(a is not b for a,b in zip(tr['A'],tr['C'])),480)
  for rows in tr.values():training_arrays(rows,steps=4)
  self.assertEqual(len(schedule(42,960,277,2,nat=NAT)),600)
