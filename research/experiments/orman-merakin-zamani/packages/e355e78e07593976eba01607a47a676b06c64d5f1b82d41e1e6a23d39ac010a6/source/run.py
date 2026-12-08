import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import argparse,itertools,time,json
import numpy as np
from run_helpers import emit,save
SEEDS=list(range(65001,65033)); SCENARIOS=['clean','noisy','persistent-error','unmodeled']; ARMS=['random','unique','breadth','information','warm8','adaptive']; CHECKS=[4,8,16,32]; STEPS=len(ARMS); TOTAL=len(SEEDS)*len(SCENARIOS)
POW=np.array([1,3,9]); STATES=(np.arange(27)[:,None]//POW)%3; OPS=np.array([[0,0,0],[2,2,2],[1,2,0],[2,1,0]])
P=np.array(list(itertools.permutations(range(3)))); O=np.array(list(itertools.permutations(range(4),3))); D=np.tile(np.repeat(P,len(O),axis=0),(2,1)); V=np.tile(O,(len(P)*2,1)); R=np.repeat(np.arange(2),len(P)*len(O)); NH=len(R)
RATES=np.array([.01,.12,.25,.4]); NR=len(RATES); H=NH*NR; NOISE=np.tile(RATES,NH); U=np.full(H,1/H); PAIRS=list(itertools.product(range(3),repeat=2))
WORDS=[['zef','miv','pük'],['ral','töş','gev']]
LIMITS=['Three 3-level devices, two artificial vocabulary groups, role assignment and device/operation permutations unknown; group membership, 4-operation bank and sequential composition are supplied. No natural Turkish parsing.','Same 32 paid observations per policy, at most 3 repeats per query; 6 training pairs and 3 held-out pairs, final states disjoint for training pairs. All policies get same potential outcomes for each query and repetition. Candidate scoring never uses final labels.','Unknown uniform-replacement source noise inferred over four fixed grid rates. Persistent-error and unmodeled are intentional likelihood misspecification stress tests, not calibrated uncertainty guarantees. Warm8 fixed in advance; adaptive switches after each training pair has two different initial states. No test tuning.','Information uses mutual information for full hypothesis including noise rate, not future task utility. Breadth balances training pair counts among unseen queries. Same observation budget, not compute matched. Confidence >=.9 is diagnostic, not guaranteed safety.']
def predict(pair,s):
 a,b=pair;dev=D[np.arange(NH),np.where(R==0,a,b)];op=V[np.arange(NH),np.where(R==0,b,a)];old=STATES[np.asarray(s),dev];return np.asarray(s)+(OPS[op,old]-old)*POW[dev]
def actual(pair,s,r,d,o):
 a,b=pair;dev=d[a if r==0 else b];op=o[b if r==0 else a];old=STATES[s,dev];return int(s+(op[old]-old)*POW[dev])
def make(seed,scenario):
 rng=np.random.default_rng(seed);r=int(rng.integers(2));d=rng.permutation(3);o=OPS[rng.choice(4,3,replace=False)].copy()
 if scenario=='unmodeled':o[0]=[0,2,1]
 hold=rng.permutation(3);train=[p for p in PAIRS if p[1]!=hold[p[0]]];held=[p for p in PAIRS if p not in train];pool=[];test=[]
 for p in train:
  ss=rng.permutation(27);pool.extend((p,int(s)) for s in ss[:6]);test.extend((p,int(s)) for s in ss[6:15])
 for p in held:test.extend((p,int(s)) for s in rng.choice(27,18,replace=False))
 truth=np.array([actual(p,s,r,d,o) for p,s in test]);pt=np.array([predict(p,s) for p,s in test]);pp=np.array([predict(p,s) for p,s in pool]);py=np.array([actual(p,s,r,d,o) for p,s in pool]);n=.01 if scenario=='clean' else .25 if scenario=='noisy' else .12
 base=py.copy()
 if scenario=='persistent-error':
  bad=rng.random(len(pool))<.25;base[bad]=(base[bad]+rng.integers(1,27,bad.sum()))%27
 obs=np.where(rng.random((len(pool),3))<n,rng.integers(27,size=(len(pool),3)),base[:,None]);seq=[]
 for _ in range(48):
  a,b=rng.choice(len(PAIRS),2,replace=False);seq.append((PAIRS[a],PAIRS[b],int(rng.integers(27))))
 ct=np.array([actual(b,actual(a,s,r,d,o),r,d,o) for a,b,s in seq]);rev=np.array([actual(a,actual(b,s,r,d,o),r,d,o) for a,b,s in seq]);pc=np.array([predict(b,predict(a,s)) for a,b,s in seq]);pairid=np.array([train.index(p) for p,s in pool]);order=np.argsort(rng.permutation(len(pool)))
 return locals()
def ent(p):return -np.sum(p*np.log2(np.maximum(p,1e-300)),axis=-1)
def dist(pred,w):return np.bincount(pred,weights=w.reshape(NH,NR).sum(1),minlength=27)
def metrics(pred,w,y):
 p=np.array([dist(a,w) for a in pred]);v=p.argmax(1);c=p.max(1);ok=v==y;sel=c>=.9
 return dict(correct=int(ok.sum()),total=len(y),predictions=v.tolist(),confidence=c.tolist(),selected_correct=int((ok&sel).sum()),selected_total=int(sel.sum()))
def choose(arm,w,c,x,rng,n):
 available=np.flatnonzero(c<3);unseen=available[c[available]==0];paircounts=np.bincount(x['pairid'],weights=c,minlength=6);distinct=np.bincount(x['pairid'],weights=(c>0),minlength=6)
 if arm=='random':return int(rng.choice(available))
 if arm=='unique':return int(min(available,key=lambda q:(c[q],x['order'][q])))
 if arm=='breadth' or (arm=='warm8' and n<8) or (arm=='adaptive' and distinct.min()<2):
  cand=unseen if len(unseen) else available;return int(min(cand,key=lambda q:(paircounts[x['pairid'][q]],c[q],x['order'][q])))
 # Independent uniform replacement model: conditional entropy term identical for all candidates.
 a=(w*(1-NOISE)).reshape(NH,NR).sum(1);b=float(w@NOISE)/27
 scores=[ent(np.bincount(x['pp'][q],weights=a,minlength=27)+b) for q in available]
 return int(available[np.argmax(scores)])
def update(w,p,y):
 v=np.repeat(p,NR);w=w*(NOISE/27+(1-NOISE)*(v==y));return w/w.sum()
def world(seed,scenario,index=1,live=False):
 x=make(seed,scenario);r=dict(seed=seed,scenario=scenario,status='complete',pool=x['pool'],test=x['test'],truth=x['truth'].tolist(),observations=x['obs'].tolist(),sequences=x['seq'],composition_truth=x['ct'].tolist(),order_sensitive=(x['ct']!=x['rev']).tolist(),policies={})
 for step,arm in enumerate(ARMS,1):
  rng=np.random.default_rng(seed+1);w=U.copy();c=np.zeros(len(x['pool']),int);qs=[];ys=[];rows=[]
  for n in range(32):
   q=choose(arm,w,c,x,rng,n);y=int(x['obs'][q,c[q]]);c[q]+=1;qs.append(q);ys.append(y);w=update(w,x['pp'][q],y)
   if n+1 in CHECKS:
    m=metrics(x['pt'],w,x['truth']);comp=metrics(x['pc'],w,x['ct']);mask=np.array(r['order_sensitive']);sens=metrics(x['pc'][mask],w,x['ct'][mask]);rows.append(dict(budget=n+1,atomic=m,composition=comp,sensitive=sens,unique=len(set(qs)),pairs=int(np.count_nonzero(np.bincount(x['pairid'],weights=c,minlength=6)))))
  r['policies'][arm]=dict(queries=qs,responses=ys,rows=rows)
  if live:emit('LAB_PROGRESS',dict(step=step,steps=STEPS))
 m=r['policies']['adaptive']['rows'][-1];a=m['atomic'];b=m['composition'];r['tests']=dict(final=dict(groups=dict(all=dict(exact=a['correct'],total=a['total']))))
 if live:emit('LAB_LIVE',dict(run=index,step=STEPS,phase='final',metrics={'atomic':dict(correct=a['correct'],total=a['total']),'compose':dict(correct=b['correct'],total=b['total']),'coverage':dict(correct=a['selected_total'],total=a['total']),'diversity':dict(correct=m['unique'],total=32)}))
 return r
def validate(r):
 assert not {(tuple(p),s) for p,s in r['pool']}&{(tuple(p),s) for p,s in r['test']}
 for v in r['policies'].values():
  c={};assert len(v['queries'])==len(v['responses'])==32
  for q,y in zip(v['queries'],v['responses']):assert 0<=q<len(r['pool']) and c.get(q,0)<3 and y==r['observations'][q][c.get(q,0)];c[q]=c.get(q,0)+1
  for n,row in zip(CHECKS,v['rows']):
   assert row['budget']==n and row['unique']==len(set(v['queries'][:n]))
   for k,y in [('atomic',r['truth']),('composition',r['composition_truth']),('sensitive',np.array(r['composition_truth'])[r['order_sensitive']])]:
    m=row[k];p=np.array(m['predictions']);conf=np.array(m['confidence']);ok=p==y;sel=conf>=.9;assert len(p)==len(y)==m['total'] and m['correct']==sum(ok) and m['selected_total']==sum(sel) and m['selected_correct']==sum(ok&sel) and np.all((conf>=0)&(conf<=1+1e-12))
 json.dumps(r,allow_nan=False)
def run(path):
 t=time.monotonic();r=dict(version='merakin-zamani-1',experiment='Merakın Zamanı',state='running',config=dict(seeds=SEEDS,scenarios=SCENARIOS,arms=ARMS,checkpoints=CHECKS,limitations=LIMITS),runs=[])
 try:
  for i,(seed,s) in enumerate(itertools.product(SEEDS,SCENARIOS),1):
   emit('LAB_RUN',dict(index=i,total=TOTAL,arm=s,seed=seed));v=world(seed,s,i,True);validate(v);r['runs'].append(v)
   if i==1 or i%8==0:save(path,r)
  r['state']='complete'
 except KeyboardInterrupt:r['state']='stopped';raise
 except Exception as e:r['state']='error';r['error']=repr(e);raise
 finally:r['elapsed_seconds']=time.monotonic()-t;save(path,r)
def self_test():
 for s in SCENARIOS:validate(world(123,s))
 print('4 worlds, 24 policies, 96 checkpoints validated')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('mode',nargs='?',default='fresh');p.add_argument('--steps',type=int,default=STEPS);p.add_argument('--output');p.add_argument('--self-test',action='store_true');a=p.parse_args()
 if a.self_test:self_test()
 elif a.output and a.steps==STEPS:run(a.output)
 else:raise SystemExit('Expected --output and --steps 6')
