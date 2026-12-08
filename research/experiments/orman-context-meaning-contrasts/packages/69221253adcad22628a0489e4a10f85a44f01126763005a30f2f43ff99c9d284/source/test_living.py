import unittest,numpy as np
from living_data import *
from transfer_data import natural_data,natural_arrays
from bridge_data import load_bridge
from boundary_run import schedules,HUMAN,BATCH
from syntax_focus_data import focus_arrays
class LivingTest(unittest.TestCase):
 def test_matched(self):
  old,te=natural_data(); data=load_bridge(); bridge=[r for r in data if r['id'].startswith('E') and not r['hold']]; rows=bridge+old
  arrays=(*natural_arrays(rows),focus_arrays(rows))
  self.assertEqual(len(rows),196); self.assertFalse(any(r['hold'] for r in rows)); self.assertTrue(all(r['id'].startswith('E') for r in rows))
  for seed in (42,43,44):
   base=schedules(bridge,old,seed)['M']; h=human_schedule(bridge,old,base,seed,'H'); ht=human_schedule(bridge,old,base,seed,'HT')
   self.assertTrue(np.array_equal(h,ht));self.assertTrue(np.array_equal(base,human_schedule(bridge,old,base,seed,'T')));self.assertTrue(np.array_equal(base,human_schedule(bridge,old,base,seed,'HF')))
   self.assertEqual(h.shape,(HUMAN,BATCH)); self.assertTrue(np.all((h>=len(bridge)).sum(1)<=4)); self.assertGreater((h>=len(bridge)).sum(),0)
   count=np.array([len(r['target']) for r in rows]);self.assertTrue(np.array_equal(count[base],count[h])); self.assertTrue(np.array_equal(arrays[5][base].sum(-1),arrays[5][h].sum(-1)))
   print('seed',seed,'old exposures',int((h>=len(bridge)).sum()))
 def test_synthetic_factor(self):
  cs=bank()['train'];self.assertEqual(training(cs,'HF'),training(cs,'H'));self.assertEqual(training(cs,'T'),training(cs,'HT'));self.assertEqual(triple_training(cs,'HF'),triple_training(cs,'H'));self.assertEqual(triple_training(cs,'T'),triple_training(cs,'HT'))
