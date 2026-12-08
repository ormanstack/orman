import unittest,tempfile,contextlib,io
from pathlib import Path
from collections import Counter
import numpy as np
import world as w
import run as m
class Checks(unittest.TestCase):
 def test_forms(self):
  for f,r,expected in [(0,'ev',('eve','evde','evden')),(0,'park',('parka','parkta','parktan')),(0,'bahçe',('bahçeye','bahçede','bahçeden')),(1,'şeker',('şekerli','şekersiz')),(1,'tuz',('tuzlu','tuzsuz')),(2,'aç',('açtı','açmadı','açtırdı')),(2,'yaz',('yazdı','yazmadı','yazdırdı'))]:self.assertEqual(w.forms(f,r),expected)
 def test_splits(self):
  panels=[w.rows('train',w.TRAIN,96,11),w.rows('dev',w.DEV),w.rows('train',w.AUDIT),w.rows('novel',w.AUDIT),w.rows('wug',w.AUDIT)]
  for i,p in enumerate(panels):
   x={(r['context'],r['target']) for r in p};self.assertEqual(len(x),len(p))
   for q in panels[:i]:self.assertFalse(x&{(r['context'],r['target']) for r in q})
  for f in range(3):
   pools=[set(w.ROOTS[k][f]) for k in w.ROOTS]
   for i,p in enumerate(pools):
    for q in pools[:i]:self.assertFalse(p&q)
 def test_budget(self):
  prev=set()
  for b in m.BUDGETS:
   rows=w.rows('train',w.TRAIN,b,11);ids={r['id'] for r in rows};self.assertEqual(len(rows),8*b);self.assertTrue(prev<=ids);prev=ids;self.assertEqual(set(Counter(r['label'] for r in rows).values()),{b});self.assertEqual(len({r['root'] for r in rows if r['family']==0}),8)
 def test_features(self):
  fs=[m.feature(k,'Deniz eve yürüdü.','eve') for k in m.ARMS];self.assertTrue(all(f.shape==(m.D,) and np.isfinite(f).all() for f in fs));self.assertFalse(np.array_equal(fs[0],fs[1]));self.assertFalse(np.array_equal(fs[1],fs[2]))
 def test_run(self):
  with tempfile.TemporaryDirectory() as d,contextlib.redirect_stdout(io.StringIO()) as log:r=m.run(Path(d)/'r.json',seeds=(11,),budgets=(8,),widths=(64,),steps=8)
  self.assertEqual(r['completed_runs'],3);self.assertEqual(r['actual_examples_completed'],3*8*24);self.assertEqual(len({x['schedule_hash'] for x in r['runs']}),1);self.assertEqual(len({x['initial_hash'] for x in r['runs']}),1);self.assertIn('LAB_LIVE',log.getvalue())
  for x in r['runs']:
   for k in ('wug','new_real_root','known_new_sentence'):
    self.assertEqual(x['audit'][k]['Tümü']['total'],192);self.assertEqual(x['audit'][k]['Bütün ek biçimleri doğru']['total'],72)
if __name__=='__main__':unittest.main()
