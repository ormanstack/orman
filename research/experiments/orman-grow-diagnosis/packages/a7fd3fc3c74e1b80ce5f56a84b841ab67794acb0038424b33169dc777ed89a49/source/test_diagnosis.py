import unittest
from diagnosis_run import *
class Tests(unittest.TestCase):
    def test_source(self):
        for t in range(K):
            _,y,s=bank(11,3,t,0,4096)
            rate=np.mean(y!=s)
            self.assertEqual(rate,1 if t==6 else 0) if t!=7 else self.assertTrue(.25<rate<.35)
    def test_splits(self):
        sets=[{x.tobytes() for x in bank(11,s,0,0,N)[0]} for s in (2,3,4,10)]
        self.assertTrue(all(not a&b for i,a in enumerate(sets) for b in sets[i+1:]))
    def test_fork(self):
        a=initial(11);h=digest(a);b=copy.deepcopy(a);x,_,y=bank(11,10,0,0,BATCH);update(b,x,y);self.assertEqual(digest(a),h);self.assertNotEqual(digest(b),h)
    def test_classifier(self):
        yes={'confidence':.4,'gain_lower_approx':.2,'accuracy_lower_approx':.8};no={'confidence':.1,'gain_lower_approx':-.05,'accuracy_lower_approx':.45}
        self.assertEqual(classify('verified',yes,yes,0,128),'learn');self.assertEqual(classify('verified',yes,yes,128,128),'source');self.assertEqual(classify('verified',no,no,0,128),'defer');self.assertEqual(classify('combined',yes,yes,128,128),'learn')
    def test_repro(self):
        a=initial(11);b=initial(11);x,_,y=bank(11,10,1,0,BATCH);update(a,x,y);update(b,x,y);self.assertEqual(digest(a),digest(b))
    def test_summary(self):
        records=[{'reference':t,'decisions':{m:t for m in METHODS}} for t in NAMES];s=summarize([{'tasks':records}]);self.assertTrue(all(x['correct']==3 for x in s.values()))
if __name__=='__main__':unittest.main()
