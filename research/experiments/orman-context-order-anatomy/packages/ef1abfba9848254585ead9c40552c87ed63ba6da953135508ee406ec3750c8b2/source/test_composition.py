import unittest
import numpy as np
from composition_data import bank,measure,KNOWN,NOVEL,GROUPS
from probe_bank import norm,tokens,S
from transfer_data import natural_arrays
from selection_diagnostics import inspect_prediction
from run import extra_schedule,extra_indices,schedules,HUMAN,EXTRA,BATCH,NAT
from bridge_data import load_bridge
from transfer_data import natural_data
class CompositionTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):cls.b=bank()
 def test_counts(self):self.assertEqual({k:len(v) for k,v in self.b.items()},{'train':240,**{g:32 for g in GROUPS}})
 def test_context_disjoint(self):
  contexts=[c['rows'][0]['turns'][0]['text'] for cs in self.b.values() for c in cs];self.assertEqual(len(contexts),len(set(contexts)))
  keys=[tuple(sorted(norm(f.strip('. ')) for f in t.split('. '))) for t in contexts];self.assertEqual(len(keys),len(set(keys)))
 def test_pair_targets(self):
  for cs in self.b.values():
   for c in cs:
    a,b,m,r=c['rows'];self.assertEqual([a['values'][a['target'][0][0]],b['values'][b['target'][0][0]]],[m['values'][t[0]] for t in m['target']]);self.assertEqual([m['values'][t[0]] for t in m['target']][::-1],[r['values'][t[0]] for t in r['target']]);self.assertEqual(len(set(t[0] for t in m['target'])),2)
    for z in c['rows']:
     start=len(z['words'])-len(tokens(z['turns'][-1]['text']));self.assertTrue(all(z['spans'][t[0]][1]<start for t in z['target']))
 def test_split(self):
  self.assertEqual({c['family'] for c in self.b['train']},{'same_entity','same_property'});self.assertEqual({c['family'] for c in self.b['new_composition']},{'cross_property'})
  a={norm(w) for c in self.b['train'] for w in c['rows'][2]['words']};self.assertFalse(a&{norm(w) for w in sum(NOVEL,[])})
  self.assertFalse(a&{'ücret','ayrıca','hangi','için'})
 def test_arrays(self):
  rows=[r for cs in self.b.values() for c in cs for r in c['rows']];x,ij,v,q,y,s=natural_arrays(rows);self.assertFalse((y&~v[:,None,:]).any());self.assertTrue((s.sum(1)==np.array([len(r['target'])+1 for r in rows])).all())
 def test_schedule(self):
  for seed in (42,43,44):
   ex=extra_schedule(seed,240,117);m,t=[extra_indices(arm,*ex) for arm in ('Q','T')];self.assertTrue(np.array_equal(np.sort(m.ravel()),np.sort(t.ravel())));self.assertEqual(int((m%4<2).sum()),EXTRA*BATCH//2)
   for row in t:
    ids,counts=np.unique(row//4,return_counts=True);self.assertTrue(all(c%4==0 for c in counts))
    for cid in ids:
     self.assertEqual(set(row[row//4==cid]%4),set(range(4)))
   self.assertTrue(all(np.array_equal(m,extra_indices(arm,*ex)) for arm in ('P','L','PL')))
   normal=[step-1-step//3 for step in range(1,NAT+1) if step%3];self.assertEqual(normal,list(range(HUMAN)))
 def test_measure(self):
  case=self.b['new_composition'][0];rows=case['rows'];pred=[]
  for r in rows:
   ids=[t[0] for t in r['target']]+[0]*(S-len(r['target']));z=np.zeros((S,len(r['spans'])));z[np.arange(S),ids]=10;pred.append(inspect_prediction(r,z))
  m=measure([case],pred);self.assertEqual((m['single_correct'],m['multi_correct'],m['unordered_correct'],m['composed_when_singles_correct'],m['both_orders_correct']),(2,2,2,2,1))
  r=rows[-1];ids=[t[0] for t in r['target'][::-1]]+[0,0];z=np.zeros((S,len(r['spans'])));z[np.arange(S),ids]=10;pred[-1]=inspect_prediction(r,z);m=measure([case],pred);self.assertEqual((m['multi_correct'],m['unordered_correct'],m['both_orders_correct']),(1,2,0))
 def test_human_unchanged_and_no_overlap(self):
  human=load_bridge()+sum((list(x) for x in natural_data()),[]);key=lambda r:tuple((t['role'],norm(t['text'])) for t in r['turns']);self.assertFalse({key(r) for r in human}&{key(r) for cs in self.b.values() for c in cs for r in c['rows']})
if __name__=='__main__':unittest.main()
