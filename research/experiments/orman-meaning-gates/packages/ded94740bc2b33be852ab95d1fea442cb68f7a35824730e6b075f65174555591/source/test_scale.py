import unittest,numpy as np
from scale_data import banks,validate
from scale_metrics import summarize,calibrate
from probe_bank import K
class Scale(unittest.TestCase):
 def test_data(self):self.assertTrue(validate())
 def test_oracle(self):
  tr,ze,dev,held=banks();rows=[dev['0'][0],dev['1'][0],held['known_ten_9'][0]];ff=[];zz=[]
  for r in rows:
   f=np.full(48,-2.);z=np.full((48,K),-2.)
   for j,t in zip(r['focus_positions'],r['target']):f[j]=2.;z[j,t[0]]=2.
   ff.append(f);zz.append(z)
  self.assertEqual(summarize(rows,ff,zz)['correct'],3);self.assertEqual(calibrate(rows,ff),(0.,3))
  ff[2][rows[2]['anchors'][0]]=3. if rows[2]['anchors'][0] not in rows[2]['focus_positions'] else -3.
  self.assertEqual(summarize(rows,ff,zz)['correct'],2)
 def test_threshold(self):
  r=banks()[2]['1'][0];f=np.full(48,0.5);f[r['focus_positions'][0]]=2.;t,n=calibrate([r],[f]);self.assertEqual(n,1);self.assertGreaterEqual(t,.5)
if __name__=='__main__':unittest.main()
