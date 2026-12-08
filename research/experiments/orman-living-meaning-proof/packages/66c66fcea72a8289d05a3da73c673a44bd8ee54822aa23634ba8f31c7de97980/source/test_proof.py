import unittest,tempfile
from pathlib import Path
import numpy as np
import world as w,run as r
class Tests(unittest.TestCase):
 def test_split(self):
  self.assertEqual(len(w.SCENES),56);self.assertFalse(set(w.SPLITS['train'])&set(w.SPLITS['audit']));self.assertEqual(len(w.panels()['audit_new']),384)
  t=w.rows('train',range(5));self.assertFalse(set(x['marker'] for x in t)&set(x['marker'] for x in w.panels()['audit_new']))
 def test_balance(self):
  from collections import Counter
  for rows in [w.rows('train',range(5)),*w.panels().values()]:self.assertEqual(len(set(Counter((x['label'],x['tense']) for x in rows).values())),1);self.assertEqual(len({x['text'] for x in rows}),len(rows))
 def test_null(self):
  rows=w.rows('train',range(5));y=r.yof(rows);z=r.permute(rows,y,301,1);self.assertFalse(np.array_equal(y,z))
  for ix in r.groups(rows,'scene').values():self.assertEqual(sorted(y[ix]),sorted(z[ix]))
 def test_encoder(self):
  rows=w.rows('train',[0]);e=r.Encoder(rows,'plain');self.assertEqual(e.pack(rows).shape,(len(rows),len(e.vocab)));self.assertTrue(np.isfinite(e.pack(rows)).all())
 def test_metric(self):
  rows=w.panels()['audit_new'];y=r.yof(rows);self.assertEqual(r.score(y,rows)['scene_all'],1);self.assertEqual(r.score(y^1,rows)['relation'],1);self.assertEqual(r.score(y^1,rows)['direction'],0)
 def test_short(self):
  with tempfile.TemporaryDirectory() as t:
   out=r.run(Path(t)/'r.json',seeds=(301,),steps=2,nulls=1,arms=r.ARMS[:1]);self.assertEqual(out['completed_runs'],2);self.assertEqual(out['actual_examples_completed'],128);self.assertEqual(out['state'],'complete')
if __name__=='__main__':unittest.main()
