import unittest,json
from pathlib import Path
import numpy as np
from diagnosis_metrics import diagnose,summarize
from diagnosis_plan import TOTAL,STEPS,NAT,PRE,BATCH,SEEDS,BLOCKS
from goal_data import arrays
from dimensions_data import bank
from probe_bank import candidates
class DiagnosisTests(unittest.TestCase):
 def test_budget(self):
  self.assertEqual((TOTAL,STEPS),(9,5490));self.assertEqual((TOTAL*(NAT+NAT//2)+len(BLOCKS)*len(SEEDS)*3*PRE)*BATCH,360720)
 def test_reference(self):
  ref=json.loads(Path(__file__).with_name('diagnosis_reference.json').read_text());self.assertEqual(sum(map(len,ref.values())),9)
  for block,_,arms in BLOCKS:self.assertEqual(set(ref[block]),{f'{a}:{s}' for a in arms for s in SEEDS})
 def test_rank_threshold_and_read(self):
  turns=[dict(role='user',text='Çanta mavi. Kalem kırmızı.'),dict(role='user',text='Renkleri söyle.')];w,sp,v=candidates(turns);gold=1;t=sp.index((2,2));wrong=sp.index((4,4));r=dict(id='x',words=w,spans=sp,values=v,turns=turns,target=[[t]],focus_positions=[gold],stale_indices=[])
  x,ij,sv,q,*_=arrays([r],0);n=x.shape[1];eligible=np.any(x[0]!=0,axis=-1);f=np.full(n,-2.);f[gold]=-.1;z=np.full((n,len(sv[0])),-1e9);z[:,sv[0]]=0;z[:,0]=-1e9;z[:,wrong]=2;z[gold,t]=1;nn=np.ones(n)
  d=diagnose(r,f,z,eligible,sv[0],nn,nn,nn);self.assertTrue(d['top1_gold']);self.assertFalse(d['top1_read_correct']);self.assertEqual(d['selected_focus'],[]);self.assertEqual(d['oracle'][0]['gold_rank'],2);self.assertEqual(d['oracle'][0]['category'],'other_source_span');self.assertTrue(d['thresholds']['-0.5']['scope_exact']);self.assertFalse(d['thresholds']['-0.5']['correct']);s=summarize([d]);self.assertEqual(s['single_bad_count_top1_gold'],1);json.dumps(s,allow_nan=False)
  z[gold,t]=3;f[gold]=2;d=diagnose(r,f,z,eligible,sv[0],nn,nn,nn);self.assertTrue(d['answer']['correct']);self.assertEqual(d['oracle'][0]['category'],'correct')
 def test_bank_anchors(self):
  for split in ('fresh','new_words','explicit_new_words'):
   rs=[c['rows'][1] for c in bank(2026120802,test_n=2)[split]];x,ij,v,q,*_=arrays(rs,0)
   for i,r in enumerate(rs):self.assertTrue(np.any(x[i,r['focus_positions'][0]]));self.assertTrue(v[i,r['target'][0][0]])
