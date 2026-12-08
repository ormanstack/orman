import unittest,numpy as np
from relation_chain_data import banks,validate,row,MODES,PHASES,SEEDS,STEPS,BATCH
from scale_metrics import summarize
from probe_bank import K
from goal_data import arrays,training_arrays

class ChainTest(unittest.TestCase):
 @classmethod
 def setUpClass(cls):cls.tr,cls.dev,cls.held=banks()
 def test_banks(self):self.assertTrue(validate((self.tr,self.dev,self.held)))
 def test_exact_targets(self):
  f=[('Abajur','mutfakta','kırmızı'),('Lambader','salonda','mavi'),('Avize','salonda','kırmızı'),('Fener','mutfakta','mavi')]
  for style in ('normal','unpunctuated','joined','cross_sentence'):
   for q in range(3):
    for kind,wanted,expected in [('color','kırmızı',['Abajur','Avize']),('location','salonda',['Lambader','Avize']),('combine',('mutfakta','kırmızı'),['Abajur']),('color','beyaz',[])]:
     r=row(f,kind,wanted,'check',style,q);self.assertEqual([r['values'][t[0]] for t in r['target']],expected)
 def test_encoding(self):
  for rr in self.tr.values():
   a=training_arrays(rr[:32]);self.assertTrue(np.all(a[6].sum(axis=1)==[len(r['target']) for r in rr[:32]]));self.assertTrue(np.all(a[7].sum(axis=(1,2))==a[6].sum(axis=1)))
 def test_decoder_no_count(self):
  rows=self.held['nine'][:4]+self.held['zero'][:4]+self.held['combine'][:4];ff=[];zz=[]
  for r in rows:
   f=np.full(48,-2.);z=np.full((48,K),-2.)
   for j,t in zip(r['focus_positions'],r['target']):f[j]=2.;z[j,t[0]]=2.
   ff.append(f);zz.append(z)
  self.assertEqual(summarize(rows,ff,zz)['correct'],len(rows));ff[0][0]=3.;self.assertEqual(summarize(rows,ff,zz)['correct'],len(rows)-1)
 def test_new_lexicon(self):
  from scale_data import NAMES,COLORS
  for r in self.held['novel']:
   self.assertFalse(set(n for n,l,c in r['facts'])&set(NAMES));self.assertFalse(set(c for n,l,c in r['facts'])&set(COLORS))
 def test_budget(self):self.assertEqual(len(MODES)*len(PHASES)*len(SEEDS)*STEPS*BATCH,864000)
 def test_zero_and_positive_per_style(self):
  for style in ('normal','unpunctuated','joined','cross_sentence'):
   rr=[r for r in self.tr['varied'] if r['style']==style];self.assertTrue(any(not r['target'] for r in rr));self.assertTrue(any(len(r['target'])==2 for r in rr))
if __name__=='__main__':unittest.main()
