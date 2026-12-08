import unittest
import numpy as np
import run as r
import world as w
import probe
import tempfile
from pathlib import Path
class Test(unittest.TestCase):
 def test_probe(self):
  a=probe.rows();self.assertEqual(len(a),72)
  for i in range(0,len(a),3):
   g=a[i:i+3];self.assertEqual({x['label'] for x in g},{0,1,2});self.assertEqual(len({x['response'] for x in g}),1)
 def test_old_encoder(self):
  a=w.rows('train','train',16,11)
  for mode in ('plain','ordered'):
   e=r.Encoder(a,1024,mode);np.testing.assert_array_equal(e.vector(a[0]['context']),r.old.feature(a[0]['context'],mode=='ordered'))
 def test_exact_oov(self):
  a=w.rows('train','train',16,11);e=r.Encoder(a,0,'plain');self.assertNotIn('w:qzxqzx',e.vocab);self.assertEqual(e.vector('qzxqzx').shape,(e.dim,))
 def test_reference(self):
  import json
  self.assertEqual(len(json.loads(Path(r.__file__).with_name('reference.json').read_text())),18)
 def test_short(self):
  with tempfile.TemporaryDirectory() as d:
   p=r.run(Path(d)/'test.json',seeds=(11,),budgets=(16,),steps=2,arms=[r.ARMS[0],r.ARMS[2],r.ARMS[7]])
   self.assertEqual(p['completed_runs'],3);self.assertEqual(p['actual_examples_completed'],144);self.assertIsNone(p['r0_valid']);self.assertIn('margin_active',p['runs'][1]['curve'][0]['pre_update'])
if __name__=='__main__':unittest.main()
