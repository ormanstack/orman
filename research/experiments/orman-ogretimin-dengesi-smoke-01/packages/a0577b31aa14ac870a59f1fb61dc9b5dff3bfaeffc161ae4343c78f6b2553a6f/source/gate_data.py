import numpy as np
import data as d, edit_data as w, dual_data as dd
ARMS=('control','mixture','direct','direct_gate')
OLD=w.POOLS.copy(); EX=set(w.EX)|set(sum(OLD.values(),[]))
EX_WORK=EX.copy()
w.POOLS={k:dd.roots(chars,seed,48,EX_WORK) for k,chars,seed in [('near','bcdglmnr',99401),('expanded','fhtv',99402),('held_onset','zşçy',99403)]}
exam=w.exam
def encoded(seed,i,mode):
 rows,anchors=w.train(seed,i,'balanced');q,y=d.encode(rows); j=np.array(anchors); a=np.eye(q.shape[1],dtype=np.float32)
 return q,y,a[j],a[j-1]
def audit():
 rows=exam(); assert len({r['q'] for r in rows})==len(rows); assert not set(sum(w.POOLS.values(),[]))&EX
 for seed in d.SEEDS:
  for i in range(1,401):
   q,y,a,b=encoded(seed,i,'control'); j=a.argmax(-1);k=b.argmax(-1);assert (j==k+1).all();assert (q[np.arange(8,10),j]!=y[8:10,5]).all();assert (q[np.arange(8,10),k]==y[8:10,4]).all()
 return {'test_roots':w.POOLS,'count':len(rows),'exam_sha256':dd.digest(rows),'scope':'New development roots disjoint from explicit prior pools. Identical batches and characters across all arms; alignment and gate labels training only.'}
