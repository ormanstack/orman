import unittest
import numpy as np
from word_plan import ARMS,STEPS,EXAMPLES,TOTAL,SEEDS,BATCH
from word_data import pools,aux_batch,right_positions
class WordTests(unittest.TestCase):
    def test_factorial_budget(self):
        self.assertEqual(set(ARMS.values()),{(False,False),(True,False),(False,True),(True,True)})
        self.assertEqual((TOTAL,EXAMPLES),(12,527040))
    def test_pools_disjoint(self):
        a,b=pools(42);self.assertEqual(a.shape,(4096,32));self.assertEqual(b.shape,(128,32));self.assertFalse(set(map(tuple,a))&set(map(tuple,b)))
        a2,b2=pools(42);np.testing.assert_array_equal(a,a2);np.testing.assert_array_equal(b,b2)
    def test_aux_schedule(self):
        p,_=pools(42,32,8);a=aux_batch(p,np.random.default_rng(1));b=aux_batch(p,np.random.default_rng(1));self.assertEqual(a.shape,(8,4,32));np.testing.assert_array_equal(a,b)
    def test_right_positions(self):
        x=np.array([[2,3,4,0,0],[2,3,4,5,6],[0,0,0,0,0]])
        np.testing.assert_array_equal(right_positions(x),[[2,1,0,0,0],[4,3,2,1,0],[0,0,0,0,0]])
    def test_right_suffix_alignment(self):
        a,b=pools(42,4,4);self.assertTrue(np.all(right_positions(a)[np.arange(4),(a!=0).sum(-1)-1]==0))
    def test_mlx_shapes(self):
        try:import mlx.core as mx
        except ImportError:self.skipTest('MLX unavailable')
        from word_model import WordAtom,atom_loss,scope_loss
        from contrasts_model import ContrastsProbe
        from goal_data import training_arrays
        from contrasts_data import bank
        from model import signature,snapshot
        import mlx.nn as nn
        p,_=pools(42,32,8);aux=mx.array(aux_batch(p,np.random.default_rng(1)))
        rows=list(bank(2026120803,train_n=4,test_n=2)['train'][0]['rows'].values())*4
        ba=list(map(mx.array,training_arrays(rows)))
        base=WordAtom(False,False);weights=snapshot(base)
        for right,ae in ARMS.values():
            a=WordAtom(right,ae);a.load_weights([(k,mx.array(v)) for k,v in weights]);self.assertEqual(signature(a),signature(base))
            m=ContrastsProbe(a,'L');m.weak_human=True
            loss,g=nn.value_and_grad(m,scope_loss)(m,*ba,aux);mx.eval(loss,g);self.assertTrue(np.isfinite(float(loss)))
            z=a.core.reconstruct(aux);mx.eval(z);self.assertEqual(z.shape[:3],aux.shape)
if __name__=='__main__':unittest.main()
