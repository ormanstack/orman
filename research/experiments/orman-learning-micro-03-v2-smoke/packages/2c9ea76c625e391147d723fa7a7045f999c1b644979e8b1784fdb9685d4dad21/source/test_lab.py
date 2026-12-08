import unittest,json,collections,re
from pathlib import Path
import numpy as np
from fixtures import build,validate,words,FORMS,digest
from audit import score,rule
from data import Codec,order,order_hash,summary
from run import macro,ARMS
class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.b=build()
    def test_frozen(self):self.assertEqual(validate(self.b),json.loads(Path(__file__).with_name('bank-lock.json').read_text()))
    def test_counts(self):self.assertEqual([len(self.b[k]) for k in ['train','dev','test']],[720,1152,1152])
    def test_oracle_dev(self):
        d=self.b['dev'];self.assertEqual(score(d,[rule(r['text'],'template_rule') for r in d])['all']['pair_correct'],576)
        for method in ('first_quote','last_quote'):self.assertEqual(score(d,[rule(r['text'],method) for r in d])['all']['pair_correct'],288)
    def test_encoding(self):
        c=Codec(self.b['train']);self.assertEqual(c.size,40)
        for s in ('train','dev','test'):
            (x,l,y),m=c.encode(self.b[s]);self.assertEqual(m['unknown'],0);self.assertTrue(np.all(x[np.arange(len(x)),l-1]==2));self.assertTrue(np.all(x[:,0]==1));self.assertTrue(np.all((np.arange(c.context)[None,:]>=l[:,None])==(x==0)))
    def test_schedule(self):
        a=order(720,600,16,42);self.assertEqual(a.shape,(600,16));self.assertEqual(len(set(a.flatten()[:720])),720);self.assertEqual(order_hash(a),order_hash(order(720,600,16,42)));self.assertNotEqual(order_hash(a),order_hash(order(720,600,16,43)))
    def test_metric(self):
        d=self.b['dev'];g=score(d,[r['label'] for r in d]);self.assertEqual(macro(g),1.);self.assertEqual(macro(score(d,[0]*len(d))),0.);self.assertEqual([g['axis:'+a]['pair_total'] for a in ('cell','wrapper','joint')],[144,288,144])
    def test_stability(self):
        h=[{'step':i*10,'macro_pair_accuracy':p} for i,p in enumerate([.1,.95,.8,.9,.95,.99])];self.assertEqual(summary(h)['stable_step'],30);self.assertIsNone(summary(h[:3])['stable_step'])
    def test_forms(self):
        for f,forms in FORMS.items():self.assertEqual(len({x for p in forms for x in p}),12)
        d=self.b['dev'];self.assertTrue(all('Şöyle:' not in r['text'] for r in d));self.assertEqual(len(ARMS),5)
if __name__=='__main__':unittest.main()
