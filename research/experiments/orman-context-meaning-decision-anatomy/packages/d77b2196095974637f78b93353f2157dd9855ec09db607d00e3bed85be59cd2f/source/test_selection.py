import unittest
import numpy as np
from bridge_data import load_bridge
from probe_bank import S
from selection_diagnostics import inspect_prediction,diagnostics
from boundary_run import schedules,HUMAN,BATCH
from living_data import ARMS
from transfer_data import natural_data,natural_arrays

class SelectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows=load_bridge();cls.multi=next(r for r in cls.rows if r['id'].startswith('S') and len(r['target'])==2)
    def logits(self,ids):
        r=self.multi;z=np.zeros((S,len(r['spans'])+5));z[:,len(r['spans']):]=1000 # invalid padded candidates ignored
        for i,j in enumerate(ids):z[i,j]=10
        return z
    def test_perfect(self):
        r=self.multi;a,b=[x[0] for x in r['target']];q=inspect_prediction(r,self.logits([a,b,0,0]));self.assertTrue(q['correct']);self.assertTrue(q['oracle_count_correct']);self.assertTrue(q['count_correct']);self.assertEqual(q['gold_top5_slots'],2)
    def test_early_stop(self):
        r=self.multi;a,b=[x[0] for x in r['target']];z=self.logits([a,0,0,0]);z[1,b]=9;q=inspect_prediction(r,z);self.assertFalse(q['correct']);self.assertFalse(q['count_correct']);self.assertTrue(q['oracle_count_correct']);self.assertEqual(q['selected_indices'],[a])
    def test_duplicate(self):
        a=self.multi['target'][0][0];q=inspect_prediction(self.multi,self.logits([a,a,0,0]));self.assertTrue(q['duplicate_span']);self.assertTrue(q['count_correct']);self.assertFalse(q['oracle_count_correct']);self.assertEqual(diagnostics([q])['duplicate_span'],1)
    def test_question_span(self):
        from probe_bank import tokens
        r=self.multi;start=len(r['words'])-len(tokens(r['turns'][-1]['text']));i=next(i for i,(a,b) in enumerate(r['spans']) if a>=start);q=inspect_prediction(r,self.logits([i,0,0,0]));self.assertTrue(q['question_span'])
    def test_arms(self):
        self.assertEqual(list(ARMS),['HF','T','H','HT']);tr=[r for r in self.rows if r['id'].startswith('E') and not r['hold']];plan=schedules(tr,natural_data()[0],42)['M'];self.assertEqual(plan.shape,(HUMAN,BATCH));self.assertEqual(len(set(plan.ravel())),117)
    def test_mlx_if_available(self):
        try:import mlx.core as mx;import mlx.nn as nn
        except ImportError:self.skipTest('MLX unavailable; requires Apple Silicon environment')
        from atom_model import Atom
        from selection_model import SelectionProbe
        from transfer_model import natural_loss,TransferProbe
        from model import snapshot
        rows=[self.multi,self.rows[0]];batch=list(map(mx.array,natural_arrays(rows)))
        for arm in ('M','Q','R','A'):
            mx.random.seed(42);m=SelectionProbe(Atom('C'),arm);z=m(*batch[:4]);mx.eval(z);self.assertEqual(z.shape,batch[4].shape);self.assertTrue(np.isfinite(np.asarray(z)).all());value,grad=nn.value_and_grad(m,natural_loss)(m,*batch);mx.eval(value,grad);self.assertTrue(np.isfinite(float(value)))
            if arm=='M':
                control=TransferProbe(Atom('C'));control.load_weights([(k,mx.array(v)) for k,v in snapshot(m)]);a=control(*batch[:4]);mx.eval(a);np.testing.assert_array_equal(np.asarray(z),np.asarray(a))
if __name__=='__main__':unittest.main()
