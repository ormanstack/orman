import unittest, tempfile, pathlib, copy, contextlib, io
import integration_run as m
import numpy as np
class Tests(unittest.TestCase):
 def test_data(self):
  a=m.bank(11,2,0,0,512);b=m.bank(11,3,0,0,512);self.assertFalse(np.array_equal(a[0],b[0]));self.assertEqual(a[0].shape,(512,36))
 def test_fork(self):
  s=m.initial(11);h=m.e.digest(s);c=copy.deepcopy(s);m.update(c,*m.lesson(11,0,0,[(0,64),(1,64)]));self.assertEqual(m.e.digest(s),h);self.assertNotEqual(m.e.digest(c),h)
 def test_source(self):
  s=m.initial(11);p=m.panel(11,3,0,m.WAVES[0]);g=m.gate(s,s,p,{0:s,1:s},10);self.assertFalse(g['accepted']);self.assertFalse(g['source_verified'])
 def test_alloc(self):
  s=m.initial(11);p=m.panel(11,2,0,m.WAVES[0]);d=m.acc(m.result(s,p))
  for a in m.ARMS:
   for t in p:self.assertEqual(sum(n for _,n in m.allocation(a,t,{0:s,1:s},d,p)),128)
 def test_end_to_end(self):
  with tempfile.TemporaryDirectory() as d,contextlib.redirect_stdout(io.StringIO()):
   r=m.run(pathlib.Path(d)/'out.json',seeds=(11,),rounds=6,steps=16,pre=20)
  self.assertEqual(r['completed_runs'],4);self.assertEqual(r['actual_examples_completed'],(4*6*16+20)*128)
  for x in r['runs']:
   self.assertEqual(len(x['audit']['wave_accuracy']),3)
   self.assertEqual(x['history'][0]['parent_hash'],x['initial_hash'])
   for h in x['history']:
    self.assertEqual(h['committed_hash'],h['candidate_hash'] if h['decision']['accepted'] else h['parent_hash']);self.assertIn(h['task'],m.WAVES[h['wave']-1])
   for a,b in zip(x['history'],x['history'][1:]):self.assertEqual(a['committed_hash'],b['parent_hash'])
if __name__=='__main__':unittest.main()
