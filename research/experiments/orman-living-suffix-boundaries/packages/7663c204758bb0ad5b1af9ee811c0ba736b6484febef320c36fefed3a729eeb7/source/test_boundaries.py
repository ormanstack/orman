import unittest,tempfile,contextlib,io
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
import world as w
import run as m
class Checks(unittest.TestCase):
 def test_forms(self):
  for a,b in [('ekmek','ekmekten'),('süt','sütten'),('bal','baldan'),('zömel','zömelden')]:self.assertEqual(w.abl(a),b)
 def test_splits(self):
  panels=[w.rows('train',w.TRAIN),w.rows('dev',w.DEV),w.rows('train',w.AUDIT),w.rows('novel',w.AUDIT),w.rows('wug',w.AUDIT),w.rows('wug',w.FAR),w.rows('novel',w.FAR)]
  for i,p in enumerate(panels):
   x={r['context'] for r in p};self.assertEqual(len(x),len(p))
   for q in panels[:i]:self.assertFalse(x&{r['context'] for r in q})
  for i,p in enumerate(w.ROOTS.values()):
   for q in list(w.ROOTS.values())[:i]:self.assertFalse(set(p)&set(q))
 def test_budget(self):
  prev=set()
  for b in m.BUDGETS:
   rows=w.rows('train',w.TRAIN,b,11);ids={r['id'] for r in rows};self.assertEqual(len(rows),4*b);self.assertTrue(prev<=ids);prev=ids
   g=defaultdict(list)
   for r in rows:g[r['group']].append(r)
   for p in g.values():self.assertEqual(len({r['target'] for r in p}),1);self.assertEqual({r['label'] for r in p},set(range(4)))
 def test_features(self):
  r=w.rows('train',w.TRAIN,1);x,y,_=m.pack('target',r);self.assertTrue(np.all(x==x[0]));self.assertEqual(len(set(y)),4)
  for a in ('flat','position'):
   x,y,_=m.pack(a,r);altered=[dict(v,target='Sahte') for v in r];self.assertTrue(np.array_equal(x,m.pack(a,altered)[0]));self.assertFalse(np.all(x==x[0]))
 def test_run(self):
  with tempfile.TemporaryDirectory() as d,contextlib.redirect_stdout(io.StringIO()) as log:r=m.run(Path(d)/'r.json',seeds=(11,),budgets=(8,),widths=(64,),steps=8)
  self.assertEqual(r['completed_runs'],4);self.assertEqual(r['actual_examples_completed'],4*8*24);self.assertEqual(len({x['schedule_hash'] for x in r['runs']}),1);self.assertEqual(len({x['initial_hash'] for x in r['runs']}),1);self.assertIn('LAB_LIVE',log.getvalue())
  for x in r['runs']:
   self.assertEqual(x['audit']['wug']['Tümü']['total'],96);self.assertEqual(x['audit']['far_wug']['Tümü']['total'],64)
   for k in ('wug','far_wug','new_real_root','known_new_sentence','far_real'):
    cm=np.array(x['audit'][k+'_confusion']);self.assertEqual(cm.sum(),x['audit'][k]['Tümü']['total']);self.assertEqual(cm.trace(),x['audit'][k]['Tümü']['exact'])
   if x['method_id']=='target':self.assertEqual(x['audit']['wug']['Tümü']['exact'],24)
if __name__=='__main__':unittest.main()
