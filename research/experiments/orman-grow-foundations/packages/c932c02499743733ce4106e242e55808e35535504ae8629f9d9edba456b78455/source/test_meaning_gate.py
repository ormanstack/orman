import unittest,numpy as np
from meaning_gate_data import banks,validate,extra
from scale_metrics import summarize
from probe_bank import K
class GateTest(unittest.TestCase):
 def test_bank(self):self.assertTrue(validate())
 def test_paired(self):
  _,d,h=banks();a=d['normal'][0];b=d['unpunctuated'][0];c=d['cross_sentence'][0]
  self.assertEqual(a['words'],b['words']);self.assertEqual(a['target'],c['target']);self.assertEqual(a['oracle'],c['oracle']);self.assertTrue(np.any(np.asarray(a['marks'])!=np.asarray(c['marks'])))
 def test_raw_mark_independence(self):
  _,d,_=banks();r=d['unpunctuated'][0];m,o=extra([r]);self.assertEqual(m.sum(),0);self.assertGreater(o.sum(),0)
 def test_scoring(self):
  _,d,_=banks();rows=d['cross_sentence'];ff=[];zz=[]
  for r in rows:
   f=np.full(48,-2.);z=np.full((48,K),-2.)
   for j,t in zip(r['focus_positions'],r['target']):f[j]=2.;z[j,t[0]]=2.
   ff.append(f);zz.append(z)
  self.assertEqual(summarize(rows,ff,zz)['correct'],len(rows))
if __name__=='__main__':unittest.main()
