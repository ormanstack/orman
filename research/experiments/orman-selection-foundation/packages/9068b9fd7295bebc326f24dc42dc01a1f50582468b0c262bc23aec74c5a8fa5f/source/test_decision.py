import unittest
from decision_plan import ARMS,TOTAL,EXAMPLES,BLOCKS
class DecisionTests(unittest.TestCase):
    def test_plan(self):
        self.assertEqual(list(ARMS),['E','N','T','NT']);self.assertEqual(set(ARMS.values()),{(False,True)});self.assertEqual((TOTAL,EXAMPLES),(12,527040))
    def test_mlx(self):
        try:import mlx.core as mx
        except ImportError:self.skipTest('MLX unavailable')
        import mlx.nn as nn
        import numpy as np
        from model import snapshot,signature
        from word_model import WordAtom,scope_loss
        from word_data import pools,aux_batch
        from decision_model import DecisionProbe
        from contrasts_data import bank
        from goal_data import training_arrays
        rows=list(bank(2026120803,train_n=4,test_n=2)['train'][0]['rows'].values())*4
        ba=list(map(mx.array,training_arrays(rows)));p,_=pools(42,32,8);aux=mx.array(aux_batch(p,np.random.default_rng(1)))
        base=DecisionProbe(WordAtom(False,True),'E');base.weak_human=True;weights=snapshot(base)
        for arm in ARMS:
            m=DecisionProbe(WordAtom(False,True),arm);m.weak_human=True;m.load_weights([(k,mx.array(v)) for k,v in weights]);self.assertEqual(signature(m),signature(base))
            f,z=m.focused(*ba[:4]);mx.eval(f,z);self.assertEqual(f.shape,ba[3].shape)
            loss,g=nn.value_and_grad(m,scope_loss)(m,*ba,aux);mx.eval(loss,g);self.assertTrue(np.isfinite(float(loss)))
if __name__=='__main__':unittest.main()
