import random
import numpy as np
import data as d, reverse_data as r, case_data as c, dual_data as dd, address_data as ad
ARMS=('unbalanced','balanced','unbalanced_edit','balanced_edit')
EX=set(r.EX)|set(sum(r.POOLS.values(),[]))
POOLS={k:dd.roots(chars,seed,48,EX) for k,chars,seed in [('near','bcdglmnr',99301),('expanded','fhtv',99302),('held_onset','zşçy',99303)]}
def exam():
 old=r.POOLS;r.POOLS=POOLS
 try:return r.exam()
 finally:r.POOLS=old

def train(seed,i,mode):
 rng=random.Random(seed+100003*i+99304);base=c.train(seed,i,'suffix_mix');rows=base[:4]+base[8:];pool=ad.NEW+ad.w.BASE
 anchors=[]
 for j in range(2):
  root=rng.choice(pool);surface=d.form(root,'belirtme',soft=True);q=r.TEMPLATES[rng.randrange(2)].format(r=surface);assert surface[-2]!=root[-1] and len(root)==5
  anchors.append(q.index(surface)+len(root)-1);rows.append((q,root))
 for j in range(2):
  s,o=rng.sample(pool,2);t=rng.randrange(2);order=rng.randrange(2);role=(j if 'balanced'==mode or 'balanced_edit'==mode else 1);q,y,_=c.role_view(s,o,role,t,order,'soft');rows.append((q,y))
 return rows,anchors

def encoded(seed,i,mode):
 rows,anchors=train(seed,i,mode);q,y=d.encode(rows);a=np.eye(q.shape[1],dtype=np.float32)[anchors];return q,y,a

def audit():
 rows=exam();assert len({v['q'] for v in rows})==len(rows);assert not set(sum(POOLS.values(),[]))&set(ad.NEW+ad.w.BASE);d.encode([(v['q'],v['a']) for v in rows]);
 for seed in d.SEEDS:
  for i in range(1,401):
   batches=[train(seed,i,m) for m in ARMS];assert all(b[0][:10]==batches[0][0][:10] and b[1]==batches[0][1] for b in batches);assert batches[0]==batches[2] and batches[1]==batches[3]
   for rows_,anchors in batches:
    for (q,y),a in zip(rows_[8:10],anchors):assert q[a]==d.soften(y)[-1] and q[a-1]==y[-2]
 return {'test_roots':POOLS,'count':len(rows),'exam_sha256':dd.digest(rows),'scope':'Fresh development roots disjoint from explicit prior pools; equal example counts; role distribution differs. Auxiliary alignment only in training.'}
