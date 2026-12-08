import unittest,json
from pathlib import Path
import numpy as np
from fixtures import build,validate,combos
from metrics import score,shortcut
from data import Codec,order
from run import encode
class LegoTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.b=build()
    def test_lock(self):self.assertEqual(validate(self.b),json.loads(Path('bank-lock.json').read_text()))
    def test_combos(self):self.assertEqual([len(combos(k)) for k in ('train','dev','test')],[8,4,4])
    def test_codec(self):
        c=Codec(self.b['train'],80)
        for rows in self.b.values():
            (x,l,y),m=encode(c,rows);self.assertEqual(m['unknown'],0);self.assertEqual(y.shape,(len(rows),4));self.assertEqual(x.shape[1],80)
    def test_perfect(self):
        r=self.b['dev'];self.assertEqual(score(r,[v['roles'] for v in r])['macro_pair_accuracy'],1)
    def test_oracles(self):
        for first in (True,False):self.assertEqual(shortcut(self.b['dev'],first)['macro_pair_accuracy'],.5)
    def test_bag(self):
        r=self.b['dev'];p=[r[i-i%2]['roles'] for i in range(len(r))];self.assertEqual(score(r,p)['macro_pair_accuracy'],0)
    def test_order(self):self.assertTrue(np.array_equal(order(3840,20,32,42),order(3840,20,32,42)))
if __name__=='__main__':unittest.main()
