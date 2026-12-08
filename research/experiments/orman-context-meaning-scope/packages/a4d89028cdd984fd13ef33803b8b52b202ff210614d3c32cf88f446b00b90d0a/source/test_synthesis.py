import unittest,numpy as np
from synthesis_data import ARMS,bank,training,schedule,mapping_key
from transfer_data import natural_arrays
from probe_bank import tokens
class SynthesisTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.bank=bank();cls.rows={a:training(cls.bank['train'],a) for a in ARMS}
 def test_matching(self):
  for a in ('E','C','X'):self.assertEqual(self.rows['M'],self.rows[a])
  self.assertNotEqual(self.rows['X'],self.rows['V'])
  for rows in self.rows.values():
   self.assertEqual(len(rows),1920);x,ij,v,q,y,s=natural_arrays(rows);n=len(rows)//2
   np.testing.assert_array_equal(y[:n],y[n:]);np.testing.assert_array_equal(s[:n],s[n:]);eligible=v&(ij[:,:,1]<q.argmax(-1)[:,None]);np.testing.assert_array_equal(eligible[:n],eligible[n:]);self.assertFalse((y&~eligible[:,None,:]).any())
 def test_grouped_schedule(self):
  ix=schedule(42,240,1200);self.assertEqual(ix.shape,(1200,8));np.testing.assert_array_equal(ix[:,4:]-ix[:,:4],960);np.testing.assert_array_equal(ix[:,:4]%4,np.tile(np.arange(4),(1200,1)));self.assertTrue((ix[:,:4]//4==ix[:,:1]//4).all())
  for a,rows in self.rows.items():
   for i in range(240):
    for off in (0,960):
     r=rows[off+4*i:off+4*i+4];self.assertEqual(r[0]['target']+r[1]['target'],r[2]['target']);self.assertEqual(r[2]['target'][::-1],r[3]['target']);
     self.assertTrue(all(x['words'][:len(x['words'])-len(tokens(x['turns'][-1]['text']))]==r[0]['words'][:len(r[0]['words'])-len(tokens(r[0]['turns'][-1]['text']))] for x in r))
 def test_fresh(self):
  seen={mapping_key(c['rows'][0]['turns'][0]['text']) for g,cs in self.bank.items() if not g.startswith('synthesis_') for c in cs}
  for g in ('synthesis_fresh','synthesis_fresh_words'):
   cs=self.bank[g];self.assertEqual(len(cs),48)
   for c in cs:
    key=mapping_key(c['rows'][0]['turns'][0]['text']);self.assertNotIn(key,seen);seen.add(key);a,b,m,r=c['rows'];self.assertEqual(a['target']+b['target'],m['target']);self.assertEqual(m['target'][::-1],r['target']);u,v=c['triples'];self.assertEqual(len(u['target']),3);self.assertEqual(u['target'][::-1],v['target'])
   natural_arrays([r for c in cs for r in c['rows']+c['triples']])
 def test_budget(self):
  from boundary_run import STEPS,NAT,HUMAN,EXTRA,PRE,BATCH,SEEDS,TOTAL,REPLAY_EVERY
  self.assertEqual(HUMAN+EXTRA,NAT);self.assertEqual(STEPS,3*PRE+NAT+NAT//REPLAY_EVERY);self.assertEqual(TOTAL,12);self.assertEqual((len(SEEDS)*3*PRE+TOTAL*(NAT+NAT//REPLAY_EVERY))*BATCH,552960)
 def test_mlx_if_available(self):
  try:import mlx.core as mx;import mlx.nn as nn
  except ImportError:self.skipTest('MLX unavailable')
  from atom_model import Atom
  from order_model import OrderProbe
  from synthesis_loss import objective,baseline
  from equivalence_loss import objective as old_objective
  from functools import partial
  rows=self.rows['M'];ix=schedule(42,240,1)[0];batch=[rows[i] for i in ix];a=list(map(mx.array,(*natural_arrays(batch),np.zeros((8,4,48),bool))))
  m=OrderProbe(Atom('C'),'PL');base=baseline(m,*a);old=old_objective(m,*a);e=objective(m,*a,paraphrase=True);c=objective(m,*a,composition=True);v,g=nn.value_and_grad(m,partial(objective,paraphrase=True,composition=True))(m,*a);mx.eval(base,old,e,c,v,g)
  self.assertAlmostEqual(float(old),float(e),places=5);self.assertAlmostEqual(float(v),float(e+c-base),places=5);self.assertGreaterEqual(float(c)+1e-5,float(base));self.assertTrue(np.isfinite(float(v)))
