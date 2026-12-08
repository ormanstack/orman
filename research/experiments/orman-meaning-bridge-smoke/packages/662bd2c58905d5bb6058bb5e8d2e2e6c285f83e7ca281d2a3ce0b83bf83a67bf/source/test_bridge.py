import tempfile, unittest
from pathlib import Path
import numpy as np
import run
class Bridge(unittest.TestCase):
 def test_disjoint(self):
  d=run.dataset();seen=set()
  for rows in d.values():
   texts={r['text'] for r in rows};self.assertEqual(len(texts),len(rows));self.assertFalse(seen&texts);seen|=texts
  self.assertFalse({tuple(r['pair']) for r in d['train']}&{tuple(r['pair']) for r in d['held_pair']})
  self.assertFalse(any(r['y']==[1,1] for r in d['train']))
  for k in ('held_pair','new_names','new_verb','combined'):
   counts=[sum(r['y']==list(c) for r in d[k]) for c in run.CONDS];self.assertEqual(len(set(counts)),1)
 def test_roles(self):
  d=run.dataset()
  for k,rows in d.items():
   if k=='concept':continue
   for r in rows:
    w=r['text'].rstrip('.').split();pos,neg=r['y'];self.assertNotIn("'",w[pos]);self.assertIn("'",w[1-pos]);self.assertEqual(neg,int(w[-1] in [v[1] for v in run.VERBS+run.NOVEL_VERBS]))
 def test_features_not_labels(self):
  a={'text':"Ece Deniz'e verdi.",'y':[0,0]};b={**a,'y':[1,1]};x,_=run.features([a,b]);np.testing.assert_array_equal(x[0],x[1])
 def test_counterfactual(self):
  rows=run.dataset()['held_pair'];_,y=run.features(rows);s=run.score(y,y,rows);self.assertEqual(s['contrast']['complete_sets'],len(rows)//4);self.assertEqual(s['contrast']['all_four_correct'],len(rows)//4)
  p=np.zeros_like(y);self.assertEqual(run.score(y,p,rows)['contrast']['all_four_correct'],0)
 def test_budget(self):
  d=run.dataset();banks={k:run.features(v) for k,v in d.items()}
  for a in run.ARMS:
   v=run.train(a,1,4,banks,d);self.assertEqual(v['updates']['turkish'],4 if a=='text_budget_matched' else 2);self.assertEqual(v['updates']['concept'],2 if a in ('concept_first','shuffled_first','mixed') else 0)
if __name__=='__main__':unittest.main()
