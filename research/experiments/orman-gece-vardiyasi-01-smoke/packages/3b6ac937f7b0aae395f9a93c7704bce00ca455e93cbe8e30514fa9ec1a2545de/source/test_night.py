import unittest,json,itertools,collections
from pathlib import Path
import numpy as np
from bank import build,validate,TRAIN_PERMS,NEW_PERMS,AXES
from codec import Codec,schedule
from metrics import score,suffix_baseline
from run import ARMS,name
class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.b=build();cls.c=Codec(cls.b['train'])
    def test_lock(self):self.assertEqual(validate(self.b),json.loads(Path('bank-lock.json').read_text()))
    def test_roles(self):
        for k in range(3):self.assertEqual({r['roles'][k] for r in self.b['train']},set(range(3)))
    def test_encodings(self):
        for k in ('character','bpe','boundary','canonical'):
            for rows in self.b.values():
                (x,l,y),meta=self.c.encode(rows,k);self.assertEqual(meta['unknown'],0);self.assertLessEqual(meta['max_tokens'],self.c.context);self.assertTrue(np.all((x==self.c.tokens[' ']).sum(axis=1)==3))
    def test_bpe_roundtrip(self):
        for r in self.b['test'][::127]:self.assertEqual(''.join(self.c.tokenize(r,'bpe')),r['text'])
    def test_dose(self):
        a=schedule(self.b['train'],99,32,42,False);z=schedule(self.b['train'],99,32,42,True);self.assertTrue(np.array_equal(np.sort(a.ravel()),np.sort(z.ravel())));self.assertTrue(np.array_equal(a[66:],z[66:]));self.assertFalse(np.array_equal(a,z))
    def test_perfect(self):
        r=self.b['dev'];self.assertEqual(score(r,[v['roles'] for v in r])['macro_pair_accuracy'],1)
    def test_constant(self):
        r=self.b['dev'];self.assertEqual(score(r,[[0,1,2]]*len(r))['macro_pair_accuracy'],0)
    def test_arms(self):self.assertEqual(len({name(*a) for a in ARMS}),16)
    def test_suffix(self):self.assertGreater(suffix_baseline(self.b['train'],self.b['dev'])['macro_pair_accuracy'],.9)
if __name__=='__main__':unittest.main()
