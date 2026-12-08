import unittest,json
from pathlib import Path
import numpy as np
from diversity import banks,exposure
from fixtures import validate
from data import Codec,order
from run import ARMS,CHECKPOINTS,macro
from audit import score
class Tests(unittest.TestCase):
 def test_bank(self):
  b,e,m=banks();self.assertEqual(validate(b),json.loads(Path('bank-lock.json').read_text()));self.assertEqual(len(e),1872);self.assertEqual(m.shape,(3,720))
 def test_encoding(self):
  b,e,m=banks();c=Codec(b['train']);self.assertEqual(c.size,40);self.assertEqual(c.encode(e)[1]['unknown'],0);self.assertEqual(c.encode(b['dev'])[1]['unknown'],0)
 def test_matched(self):
  b,e,m=banks();s=order(720,1200,16,42);a=exposure(s,m,False);d=exposure(s,m,True);self.assertTrue(np.array_equal(a,s));self.assertEqual(len(np.unique(d)),1872)
  for i,j in zip(s.flat,d.flat):
   self.assertEqual(b['train'][i]['label'],e[j]['label']);self.assertEqual(b['train'][i]['active'],e[j]['active']);self.assertEqual(b['train'][i]['family'],e[j]['family']);self.assertEqual(b['train'][i]['order'],e[j]['order'])
 def test_determinism(self):
  b,e,m=banks();s=order(720,100,16,43);self.assertTrue(np.array_equal(exposure(s,m,True),exposure(s,m,True)))
 def test_config(self):
  c=json.loads(Path('config.json').read_text());l=json.loads(Path('lab.json').read_text());self.assertEqual(c['steps'],CHECKPOINTS[-1]);self.assertEqual(l['total'],len(ARMS)*len(c['seeds']));self.assertEqual(len(ARMS),4)
 def test_metrics(self):
  b,e,m=banks();self.assertEqual(macro(score(b['dev'],[r['label'] for r in b['dev']])),1.)
if __name__=='__main__':unittest.main()
