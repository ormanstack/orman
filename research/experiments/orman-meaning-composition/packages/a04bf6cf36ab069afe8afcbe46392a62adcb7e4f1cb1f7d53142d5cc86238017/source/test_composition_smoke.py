import unittest
from collections import Counter
from composition_smoke_data import *
from composition_smoke_run import result
class CompositionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.tr,cls.dev,cls.held=banks()
    def test_integrity(self):self.assertTrue(validate((self.tr,self.dev,self.held)))
    def test_exact_pair_holdout(self):
        key=lambda r:(tuple(sorted(r['axes'])),tuple(r['wanted'][i] for i in sorted(r['axes'])))
        keys={key(r) for r in self.tr['contrast'] if len(r['axes'])==2}
        self.assertEqual(len(keys),34)
        for split in (self.dev,self.held):
            self.assertTrue(all(key(r) in keys for r in split['pair_seen']))
            self.assertTrue(all(key(r) not in keys for g in ('pair_new','pair_axis','natural','new_names') for r in split[g]))
    def test_all_single_axes(self):self.assertEqual(Counter(r['axes'][0] for r in self.tr['contrast'] if len(r['axes'])==1),{i:72 for i in range(5)})
    def test_reordered_and_natural(self):
        for r in self.held['pair_new']:
            for a,s in ((r['axes'],'natural'),(tuple(reversed(r['axes'])),'explicit')):
                x=row(r['facts'],r['wanted'],a,s,r['id']);self.assertEqual(x['context'],r['context']);self.assertEqual(x['gold'],r['gold'])
    def test_no_ambiguous_location_order(self):
        for r in self.tr['contrast']+sum(self.held.values(),[]):
            if r['style']=='compact' and 0 in r['axes']:self.assertEqual(r['axes'][0],0)
    def test_encode_and_decoder(self):
        rs=self.held['five'][:8];x,q,g,an,c,a,sc,sa,active=encode(rs)
        self.assertEqual(x.shape,(8,W,C));self.assertTrue(np.all(active.sum(1)==5));self.assertTrue(np.all((g<=an)))
        self.assertEqual(result(rs,2*g-1)['correct'],8);self.assertEqual(result(rs,-np.ones_like(g))['correct'],sum(not r['gold'] for r in rs))
    def test_single_match_and_empty_balance(self):
        for x,y in zip(self.tr['random'],self.tr['contrast']):
            if len(x['axes'])==1:self.assertEqual(x['context'],y['context'])
        for g,rs in self.held.items():self.assertEqual(sum(not r['gold'] for r in rs),24 if g=='five' else 16)
if __name__=='__main__':unittest.main()
