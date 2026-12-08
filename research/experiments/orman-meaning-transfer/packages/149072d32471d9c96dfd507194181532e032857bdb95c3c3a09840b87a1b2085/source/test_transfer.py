import unittest, itertools, numpy as np
import run
import bridge_base as b
class Transfer(unittest.TestCase):
 def test_four_folds(self):
  for fold in run.FOLDS:
   d=run.dataset(fold)
   self.assertEqual({tuple(r['y']) for r in d['composition']},{fold})
   self.assertEqual({tuple(r['y']) for r in d['train']},set(run.FOLDS)-{fold})
   self.assertEqual(len({sum(r['y']==list(c) for r in d['held_pair']) for c in run.FOLDS}),1)
   self.assertFalse({tuple(r['pair']) for r in d['train']}&{tuple(r['pair']) for r in d['held_pair']})
 def test_panel(self):
  p,a=run.panel();self.assertEqual(len(a),48);self.assertEqual({k:len(v) for k,v in p.items()},{'panel_primary':26,'panel_special':5,'panel_debt':4})
  self.assertFalse(any(r['id'] in ('S30','S44') for rows in p.values() for r in rows))
  text=' '.join(r['text'] for r in a)
  for name in list(run.NAMES)+list(run.NOVEL):self.assertNotIn(' '+name+' ', ' '+text+' ')
  for rows in p.values():
   x,y=b.features(rows);self.assertEqual(run.panel_score(y,y,rows)['exact'],len(rows));self.assertEqual(run.rule(rows).shape,y.shape)
 def test_features_no_label(self):
  a={'text':"Deniz Bora'ya verdi.",'y':[0,0]}; c={**a,'y':[1,1]};np.testing.assert_array_equal(b.features([a])[0],b.features([c])[0])
 def test_budgets_and_reset(self):
  d=run.dataset((1,1));d.update(run.panel()[0]);banks={k:b.features(v) for k,v in d.items()}
  for arm in run.ARMS:
   r=run.train(arm,42,16,banks,d)
   self.assertEqual(r['updates']['turkish'],16 if arm=='text_budget_matched' else 8)
   self.assertEqual(r['updates']['concept'],0 if arm in ('scratch','text_budget_matched') else 8)
   if arm.endswith('_reset'):self.assertTrue(all(r['head_reset'].values()))
   else:self.assertIsNone(r['head_reset'])
if __name__=='__main__':unittest.main()
