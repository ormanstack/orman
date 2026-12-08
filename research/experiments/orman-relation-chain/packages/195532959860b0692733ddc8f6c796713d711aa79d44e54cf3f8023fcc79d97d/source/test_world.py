import unittest
from collections import Counter
from world_data import banks,ARMS
from world_metrics import detail,summarize
from goal_data import training_arrays,arrays
from bank import W

class WorldTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.train,cls.test,cls.info=banks()
    def test_budget_and_eligibility(self):
        self.assertEqual(self.info['train_worlds'],960)
        for arm,rs in self.train.items():
            self.assertEqual(len(rs),960);self.assertEqual(set(len(r['target']) for r in rs),{1,2});training_arrays(rs)
        for rs in self.test.values():
            arrays(rs,steps=0);self.assertLessEqual(max(len(r['words']) for r in rs),W)
    def test_matched_values(self):
        for rr in zip(*self.train.values()):
            self.assertEqual(len({tuple(r['values'][t[0]] for t in r['target']) for r in rr}),1)
            self.assertEqual(len({tuple(r['focus_positions']) for r in rr}),1)
            self.assertEqual(len({len(r['words']) for r in rr}),1)
        for arm,rs in self.train.items():
            for i in range(0,len(rs),2):self.assertEqual(rs[i]['turns'][0],rs[i+1]['turns'][0])
    def test_provenance(self):
        for r in self.test['equal_natural'][2::3]:
            a,b=(t[0] for t in r['target']);self.assertNotEqual(a,b);self.assertEqual(r['values'][a],r['values'][b]);p=detail(r,[a,a]);self.assertTrue(p['value_exact']);self.assertFalse(p['source_set_exact']);self.assertFalse(p['correct'])
        for r in self.test['null_natural']:
            self.assertEqual(r['target'],[]);self.assertTrue(detail(r,[])['correct']);self.assertFalse(detail(r,[1])['correct'])
    def test_counterfactual(self):
        rs=self.test['counterfactual_natural']
        for a,b in zip(rs[::2],rs[1::2]):
            self.assertEqual(a['turns'][-1],b['turns'][-1]);self.assertNotEqual(a['values'][a['target'][0][0]],b['values'][b['target'][0][0]])
    def test_arity(self):
        for n in (3,5):
            for r in self.test[f'arity{n}_natural']:self.assertEqual(len(r['target']),n)
if __name__=='__main__':unittest.main()
