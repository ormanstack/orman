import json, tempfile, unittest
from pathlib import Path
import numpy as np
from night_plan import BLOCKS,SEEDS,NAT,PRE,BATCH,STEPS,TOTAL,schedule,replay_count
from night_data import bank
from goal_data import training_arrays,arrays,predict_row
from night_run import merge,save,read

class NightTest(unittest.TestCase):
 def test_budget(self):
  self.assertEqual(TOTAL,66);self.assertEqual(STEPS,17640)
  self.assertEqual((TOTAL*(NAT+NAT//2)+len(BLOCKS)*len(SEEDS)*3*PRE)*BATCH,8933760)
  for ratio in (2,4):
   a=schedule(42,960,277,ratio);self.assertEqual(len(a),NAT);self.assertEqual(sum(h for h,_ in a),NAT*ratio//6)
  for mode in ('interleaved','burst'):self.assertEqual(sum(replay_count(i,mode) for i in range(1,NAT+1)),NAT//2)
  a=schedule(42,960,277,2,nat=60);b=schedule(42,960,277,4,nat=60)
  for human in (False,True):
   x=[i for h,i in a if h==human];y=[i for h,i in b if h==human];self.assertTrue(all(np.array_equal(i,j) for i,j in zip(x,y)))
 def test_full_banks(self):
  all_test=set();all_train=set()
  for bi,(bid,title,arms) in enumerate(BLOCKS):
   if bid in ('09-properties','10-groups'):continue
   vs={cfg[3] for cfg in arms.values()};banks={v:bank(2026120700+bi*1000003,v) for v in vs};base=banks['base'];held={c['key'] for k,cs in base.items() if k!='train' for c in cs}
   self.assertFalse(held&all_test);all_test|=held
   for v,b in banks.items():
    self.assertTrue(all(b[k]==base[k] for k in b if k!='train'));train={c['key'] for c in b['train']};self.assertFalse(held&train);all_train|=train
    rr=[r for c in b['train'] for r in c['rows'].values()];self.assertEqual(len(rr),960);x,ij,valid,q,y,slots,f,reads,a=training_arrays(rr);self.assertTrue(np.array_equal(f.sum(1),slots.sum(1)-1));self.assertFalse((reads&~valid[:,None,:]).any());self.assertFalse((f&~q).any())
   for k,cs in base.items():
    if k=='train':continue
    for c in cs:
     for n,r in c['rows'].items():
      self.assertTrue(predict_row(r,[t[0] for t in r['target']]+[0])['correct']);self.assertEqual(r['target'],[s['target'][0] for s in c['singles'][:n]])
      if n>1:self.assertEqual(c['reverse'][n]['target'],r['target'][::-1])
    self.assertEqual(len(cs),64)
  self.assertFalse(all_test&all_train)
 def test_variations(self):
  base=bank(123,'base',32,16)
  for v in ('syntax','turns','repeat'):
   other=bank(123,v,32,16);self.assertTrue(any(a['rows'][2]['turns']!=b['rows'][2]['turns'] for a,b in zip(base['train'],other['train'])))
  rr=base['long'][0]['rows'][14];a=dict(rr);a.pop('target');a.pop('focus_positions');self.assertTrue(all(np.array_equal(x,y) for x,y in zip(arrays([rr],0),arrays([a],0))))
 def test_checkpoint_and_failed_block(self):
  i,t,arms=BLOCKS[0];r=dict(blocks=[dict(id=i,title=t,arms=arms,planned_runs=6)],runs=[])
  first=dict(status='complete',block=i,variant='P',seed=42,budget={'actual_examples':10});child=dict(state='running',runs=[first])
  merge(r,i,child);merge(r,i,child);self.assertEqual(len(r['runs']),1);self.assertEqual(r['completed_runs'],1)
  merge(r,i,child,exit_code=1,error='mock');self.assertEqual(len(r['runs']),6);self.assertEqual(r['failed_runs'],5);self.assertEqual(r['blocks'][0]['state'],'technical_failures')
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/'x.json';save(p,r);self.assertEqual(read(p)['completed_runs'],1);self.assertFalse(p.with_suffix('.json.tmp').exists())
