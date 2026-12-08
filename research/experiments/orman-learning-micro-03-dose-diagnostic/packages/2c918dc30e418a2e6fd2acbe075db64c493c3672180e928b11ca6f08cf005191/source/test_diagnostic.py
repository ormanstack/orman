import unittest,json
from pathlib import Path
import numpy as np
from fixtures import build,validate
from audit import score
from data import Codec,order,order_hash
from run import ARMS,CHECKPOINTS,macro
class Tests(unittest.TestCase):
    def test_frozen(self):
        b=build(); self.assertEqual(validate(b),json.loads(Path(__file__).with_name('bank-lock.json').read_text()))
        self.assertEqual([len(b[k]) for k in ('train','dev','test')],[720,1152,1152])
    def test_order(self):
        for s in (42,43,44,45):self.assertTrue(np.array_equal(order(720,2400,16,s)[:600],order(720,600,16,s)))
    def test_groups(self):
        b=build();g=score(b['train'],[r['label'] for r in b['train']]);self.assertEqual(g['all']['pair_correct'],360);self.assertEqual(g['axis:anchor']['pair_correct'],72);self.assertEqual(g['axis:train']['pair_correct'],288)
        g=score(b['dev'],[r['label'] for r in b['dev']]);self.assertEqual(macro(g),1.)
    def test_encoding(self):
        b=build(); c=Codec(b['train']);self.assertEqual(c.size,40)
        for k in ('train','dev'):self.assertEqual(c.encode(b[k])[1]['unknown'],0)
    def test_config(self):
        p=Path(__file__).parent;c=json.loads((p/'config.json').read_text());m=json.loads((p/'lab.json').read_text());self.assertEqual(m['total'],len(ARMS)*len(c['seeds']));self.assertEqual(m['steps'],CHECKPOINTS[-1]);self.assertIn(600,CHECKPOINTS)
if __name__=='__main__':unittest.main()
