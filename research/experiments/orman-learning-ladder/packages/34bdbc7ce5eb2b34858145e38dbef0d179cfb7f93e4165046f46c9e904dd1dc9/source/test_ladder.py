import unittest,tempfile,contextlib,io
from pathlib import Path
import numpy as np
import run as m
class Tests(unittest.TestCase):
 def test_split(self):
  for seed in m.SEEDS:
   w=m.world(seed,'xor',8);self.assertEqual(len(w['held']),32);self.assertFalse(set(w['held'])&set(w['train']));self.assertTrue(set(w['ex'])<=set(w['train']));self.assertEqual(sum(w['y']!=w['clean']),8)
   for a,b,n in ((0,1,32),(0,2,32),(1,2,16)):self.assertEqual(len(np.unique(w['t'][w['train']][:,[a,b]],axis=0)),n)
 def test_roles(self):
  w=m.world(2101,'gate');b=m.bank(w,w['train'],2101,2,2);self.assertTrue(np.array_equal(b['gold'].argmax(-1),w['t'][b['ids']]));self.assertTrue(np.all(np.take_along_axis(b['x'],b['pos']-1,1)==np.array([8,9,10])))
 def test_grad(self):
  w=m.world(2101,'xor');b=m.bank(w,w['train'][:8],2101,2,2)
  for arch in m.ARCHS:
   p=[a.astype(float) for a in m.init(2101,32,arch)];loss,g=m.lossgrad(p,b,arch)
   for j in (0,2,len(p)-1):
    ix=np.unravel_index(np.argmax(abs(g[j])),g[j].shape);orig=p[j][ix];eps=1e-5;p[j][ix]=orig+eps;u=m.lossgrad(p,b,arch)[0];p[j][ix]=orig-eps;v=m.lossgrad(p,b,arch)[0];p[j][ix]=orig;self.assertAlmostEqual((u-v)/(2*eps),g[j][ix],delta=1e-5)
 def test_freeze(self):
  w=m.world(2101,'xor');b=m.bank(w,np.flatnonzero(w['t'][:,0]>=6),2101,2,1);p=m.init(2101,32,'oracle');old=[a.copy() for a in p];m.update(p,b,'oracle','adam',m.optstate(p),1,freeze=[6,7]);self.assertTrue(np.array_equal(p[0][:6],old[0][:6]));self.assertTrue(np.array_equal(p[0][8:],old[0][8:]));self.assertTrue(all(np.array_equal(a,b) for a,b in zip(p[1:],old[1:])))
 def test_gate(self):
  r=m.gate_run(8001,.05);self.assertEqual(len(r['candidates']),45);self.assertEqual(r['models'],46);self.assertEqual(r['examples'],8*32*46);self.assertEqual(sum(x['kind'].startswith('null') for x in r['candidates']),39)
  for c in r['candidates']:self.assertEqual(c['accepted'],all(c['checks'].values()))
 def test_design(self):
  c=m.design();self.assertEqual(len(c),64);self.assertEqual(len({m.label(v) for v in c}),64);self.assertEqual([v['block'] for v in c],sorted(v['block'] for v in c));self.assertEqual(sum(4 if v['block'].startswith('05') else 12 for v in c)+200,936)
 def test_short_end_to_end(self):
  with tempfile.TemporaryDirectory() as d,contextlib.redirect_stdout(io.StringIO()):
   r=m.run(Path(d)/'test.json',seeds=(2101,),scale=.001,gate_worlds=1);self.assertEqual(r['completed_runs'],65);self.assertEqual(r['failed_runs'],0,[(a['config'],a.get('error')) for a in r['runs'] if 'error' in a]);self.assertEqual(r['state'],'complete')
if __name__=='__main__':unittest.main()
