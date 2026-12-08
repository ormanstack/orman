import contextlib,io,tempfile,unittest
from pathlib import Path
import numpy as np
import run as r
import legacy_trust as old
class Tests(unittest.TestCase):
    def test_equal_input_and_null_labels(self):
        x,y=r.training(7,3,'clean')
        for a in list(r.ARMS)+['null']:
            z,v=r.training(7,3,a,null_id=1);self.assertTrue(np.array_equal(x,z));self.assertEqual(len(v),64)
        _,v=r.training(7,3,'null',null_id=1);self.assertEqual(y[32:].sum(),v[32:].sum());self.assertTrue(np.array_equal(y[:32],v[:32]));self.assertFalse(np.array_equal(y,v))
    def test_corruption(self):
        _,y=r.training(7,3,'clean');_,f=r.training(7,3,'flipped');_,n=r.training(7,3,'noise30');_,d=r.training(7,3,'damage')
        self.assertTrue(np.array_equal(f[32:],1-y[32:]));self.assertEqual(np.count_nonzero(n!=y),10);self.assertTrue(np.array_equal(d[:32],1-y[:32]));self.assertTrue(np.array_equal(d[32:],y[32:]))
    def test_accept_good_reject_chance_and_damage(self):
        n=4096;one=np.ones(n,dtype=bool);zero=~one;half=np.arange(n)%2==0
        p=[one,one,zero];refs=[[one,one,half]]*8
        self.assertTrue(r.gate(p,[one,one,one],refs)['accepted'])
        self.assertTrue(old.gate(p,[one,one,half])['accepted']);self.assertFalse(r.gate(p,[one,one,half],refs)['accepted'])
        self.assertFalse(r.gate(p,[zero,one,one],refs)['accepted'])
    def test_reject_null_tie(self):
        n=4096;one=np.ones(n,dtype=bool);zero=~one;child=[one,one,one]
        self.assertFalse(r.gate([one,one,zero],child,[child]*8)['accepted'])
    def test_disjoint_and_exact_bound(self):
        for t in range(3):
            x,_=old.bank(7,3,t,64);z,_=old.bank(7,4,t,64);self.assertFalse(np.array_equal(x,z));self.assertEqual(len(set(map(tuple,x))&set(map(tuple,z))),0)
        self.assertAlmostEqual(r.upper_rate(0,60),1-.05**(1/60),places=12)
    def test_short_run(self):
        with tempfile.TemporaryDirectory() as d,contextlib.redirect_stdout(io.StringIO()):
            v=r.run(str(Path(d)/'r.json'),seeds=(701,),steps=2,pre=2,n=64,nulls=2)
        self.assertEqual(v['completed_runs'],8);self.assertEqual(v['actual_examples_completed'],(2+8*2)*64)
        self.assertTrue(all(x['parent_unchanged'] for x in v['runs']));self.assertTrue(all('audit' in x for x in v['runs']))
        self.assertTrue(all('decision' not in x for x in v['runs'] if x['method_id']=='null'))
        for x in v['runs']:
            if x['method_id']!='null':self.assertEqual(x['committed_hash'],x['final_hash'] if x['decision']['accepted'] else x['initial_hash'])
if __name__=='__main__':unittest.main()
