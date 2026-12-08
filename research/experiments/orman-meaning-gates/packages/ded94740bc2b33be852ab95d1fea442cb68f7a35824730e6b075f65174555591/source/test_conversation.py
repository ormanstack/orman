import unittest,numpy as np
from conversation_data import *
from transfer_data import natural_arrays
class ConversationTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.b=bank();cls.ps={a:training(cls.b['train'],a) for a in ARMS};cls.ts={a:triple_training(cls.b['train'],a) for a in ARMS}
 def values(self,r):return [r['values'][t[0]] for t in r['target']]
 def test_control(self):
  self.assertEqual(self.ps['HF'],previous_training(self.b['train'],'HF'));self.assertEqual(self.ts['HF'],previous_triple(self.b['train'],'HF'))
 def test_factors(self):
  n=4*len(self.b['train']);self.assertEqual(self.ps['R'],self.ps['HF']);self.assertEqual(self.ps['RT'],self.ps['T'])
  for i in range(2*n):
   a=self.ts['HF'][i];r=self.ts['R'][i];t=self.ts['T'][i];rt=self.ts['RT'][i]
   self.assertEqual(self.values(t),self.values(a));self.assertEqual(self.values(rt),self.values(r));self.assertEqual(r['turns'][-1],rt['turns'][-1]);self.assertEqual(a['turns'][-1],t['turns'][-1])
   if i>=n and i%4==3:self.assertEqual(self.values(r),self.values(a)[::-1]);self.assertEqual(r['clauses'],a['clauses'][::-1])
   else:self.assertEqual(r,a)
   if i<n:self.assertEqual(t,a);self.assertEqual(rt,a)
   else:self.assertEqual(len(t['turns']),len(a['turns'])+2);self.assertEqual(' '.join([t['turns'][0]['text'],t['turns'][2]['text']]),a['turns'][0]['text'])
 def test_masks(self):
  for rows in list(self.ps.values())+list(self.ts.values()):
   x,ij,v,q,y,s=natural_arrays(rows);f=focus_arrays(rows);self.assertFalse((f&~q[:,None,:]).any());self.assertTrue(np.array_equal(f.any(-1).sum(-1),s.sum(-1)-1));self.assertFalse((f.sum(1)>1).any())
 def test_exposures(self):
  for a in ARMS:
   self.assertEqual(sum(is_triple(a,j) for j in range(1200)),600)
   for ix in schedule(42,len(self.b['train']),120):
    for rows in (self.ps[a],self.ts[a]):self.assertEqual(sum(len(rows[i]['target']) for i in ix),12)
 def test_held(self):
  seen={mapping_key(c['rows'][0]['turns'][0]['text']) for k,cs in self.b.items() if not k.startswith('synthesis_conversation') for c in cs}
  for suffix in ('known','words'):
   flat=self.b['synthesis_conversation_flat_'+suffix];split=self.b['synthesis_conversation_split_'+suffix];self.assertEqual(len(flat),48)
   for a,b in zip(flat,split):
    key=mapping_key(a['rows'][0]['turns'][0]['text']);self.assertNotIn(key,seen);seen.add(key)
    for r,s in zip(a['rows']+a['triples'],b['rows']+b['triples']):
     self.assertEqual(self.values(r),self.values(s));self.assertEqual(r['turns'][-1],s['turns'][-1]);self.assertEqual(' '.join([s['turns'][0]['text'],s['turns'][2]['text']]),r['turns'][0]['text'])
    self.assertEqual(self.values(a['triples'][0]),self.values(a['triples'][1])[::-1])
   natural_arrays([r for c in flat+split for r in c['rows']+c['triples']])
 def test_mlx_if_available(self):
  try:import mlx.core as mx;import mlx.nn as nn
  except ImportError:self.skipTest('MLX unavailable')
  from focus_loss import objective
  from order_model import OrderProbe
  from atom_model import Atom
  m=OrderProbe(Atom('C'),'PL');ix=schedule(42,len(self.b['train']),1)[0];rows=[self.ts['RT'][i] for i in ix];a=list(map(mx.array,(*natural_arrays(rows),focus_arrays(rows))));v,g=nn.value_and_grad(m,objective)(m,*a);mx.eval(v,g);self.assertTrue(np.isfinite(float(v)))
