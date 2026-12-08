import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import argparse,itertools,json,time,hashlib,re
import numpy as np
from run_helpers import emit,save
from phrases import PHRASES,NOVEL,THIRD
STATES=np.array(list(itertools.product([0,1],repeat=4))); SEEDS=list(range(54001,54033)); DIRECTIONS=['novel-to-third','third-to-novel']; CHECKS=[0,2,4,8,16]; DIM=2048
ARMS=[('free','ordinary'),('free','contrast'),('paired','ordinary'),('paired','contrast')]; SPLITS=['known','target','unseen','mixed','no-punctuation']; STEPS=len(ARMS); TOTAL=len(SEEDS)*len(DIRECTIONS)
LIMITS=['Authored four-field sentence fragments, explicit state labels, given punctuation-based boundaries, controlled counterfactual construction. No independent linguistic validation. Same phrase banks as preceding study, not independent corpus. Bank direction paired within each of 32 seeds.','64 source sentences spanning all semantic states. Target feedback 0–16 pairs (0–32 sentence labels), target test states excluded from feedback, not from known-bank source. Target and unseen lexical banks exchanged across directions. Unseen bank never used for training within a direction. Mixed test uses two clauses from each target/unseen bank. Punctuation stress derived from target test, not independent.','Matched target state pairs and number of labels across all four methods. Free pairs share first sentence with matched pairs but second sentence is independently worded and ordered. Contrast adds derived difference equations with fixed weight 0.5; compute differs, labels do not. Contrast constraints do not use test data. No learned segmentation or open-ended language discovery.','Primary endpoint: paired vs free contrast at 8 pairs, on unseen bank; secondary within paired data contrast vs ordinary, target/mixed/punctuation/known and changed-field pair accuracy. No tuning or selection on results. Use seed-cluster paired intervals; 64 worlds are 32 seed clusters; report conditional on shared authored banks.']
def vector(s):
 s=' '+s.replace('İ','i').replace('I','ı').lower()+' ';v=np.zeros(DIM)
 tokens=[s[i:i+n] for n in (2,3,4,5) for i in range(len(s)-n+1)]+['w:'+x for x in re.findall(r'\w+',s)]
 for t in tokens:
  h=int.from_bytes(hashlib.blake2b(t.encode(),digest_size=8).digest(),'little');v[h%DIM]+=1 if h>>63 else -1
 return v/max(np.linalg.norm(v),1e-12)
def feat(s):
 v=sum((vector(p.strip()) for p in s.split('.') if p.strip()),np.zeros(DIM));return v/max(np.linalg.norm(v),1e-12)
def matrix(texts):return np.array([feat(t) for t in texts])
def clauses(idx,banks,rng):return [banks[i][i][int(v)][rng.integers(len(banks[i][i][int(v)]))] for i,v in enumerate(STATES[idx])]
def text(parts,order):return ' '.join(parts[i] for i in order)
def render(idx,bank,rng):return text(clauses(idx,[bank]*4,rng),rng.permutation(4))
def edges(ids,field):return [(int(i),int(j)) for i in ids for j in ids if STATES[i,field]==0 and STATES[j,field]==1 and np.count_nonzero(STATES[i]!=STATES[j])==1]
def schedule(ids,rng):
 es=[edges(ids,f) for f in range(4)];assert all(es);out=[]
 for _ in range(4):
  for f in rng.permutation(4):
   i,j=es[f][rng.integers(len(es[f]))];out.append((i,j,int(f)))
 return out
def make_pair(i,j,f,banks,rng):
 a=clauses(i,banks,rng);b=a.copy();v=int(STATES[j,f]);opts=banks[f][f][v];b[f]=opts[rng.integers(len(opts))];order=rng.permutation(4);return text(a,order),text(b,order)
def metrics(pred,truth,fields):
 ok=pred==truth; k=np.arange(len(fields));f=np.asarray(fields);pair_ok=ok.reshape(-1,2,4)
 return dict(correct=int(ok.all(1).sum()),total=len(truth),bit_correct=int(ok.sum()),bit_total=int(ok.size),field_correct=ok.sum(0).tolist(),pair_correct=int(pair_ok.all((1,2)).sum()),pair_total=len(fields),changed_correct=int(pair_ok[k,:,f].all(1).sum()),changed_total=len(fields),predictions=pred.tolist())
def world(seed,direction,index,live=True):
 rng=np.random.default_rng(seed);target,unseen=(NOVEL,THIRD) if direction==DIRECTIONS[0] else (THIRD,NOVEL)
 mask=rng.integers(0,2,size=3); train=np.flatnonzero((STATES[:,:3]^mask).sum(1)<=1); test=np.flatnonzero((STATES[:,:3]^mask).sum(1)>1)
 src_ids=np.repeat(np.arange(16),4);source=[render(i,PHRASES,rng) for i in src_ids];train_pairs=schedule(train,rng);test_pairs=schedule(test,rng)
 feedback={'paired':[],'free':[]};ids=[]
 for i,j,f in train_pairs:
  a,b=make_pair(i,j,f,[target]*4,rng);feedback['paired'] += [a,b];feedback['free'] += [a,render(j,target,rng)];ids += [i,j]
 tests={s:[] for s in SPLITS};test_ids=[];source_set=set(source)
 for i,j,f in test_pairs:
  for split,bank in [('known',PHRASES),('target',target),('unseen',unseen),('mixed',None)]:
   if bank is None:
    choose=set(rng.choice(4,2,replace=False).tolist());banks=[target if k in choose else unseen for k in range(4)]
   else:banks=[bank]*4
   a,b=make_pair(i,j,f,banks,rng)
   if split=='known':
    while a in source_set or b in source_set:a,b=make_pair(i,j,f,banks,rng)
   tests[split]+=[a,b]
   if split=='target':tests['no-punctuation'] += [a.replace('.',''),b.replace('.','')]
  test_ids += [i,j]
 assert not set(ids)&set(test_ids)
 assert not set(source+feedback['paired']+feedback['free'])&set(sum(tests.values(),[]))
 truth=STATES[test_ids]; fields=[f for _,_,f in test_pairs];y0=2*STATES[src_ids]-1;yf=2*STATES[ids]-1
 X0=matrix(source);F={k:matrix(v) for k,v in feedback.items()};T=matrix(sum(tests.values(),[]));r=dict(seed=seed,direction=direction,status='complete',source=source,source_states=src_ids.tolist(),feedback=feedback,feedback_states=ids,train_pairs=train_pairs,test=tests,test_states=test_ids,test_pairs=test_pairs,truth=truth.tolist(),policies={})
 for step,(pairing,method) in enumerate(ARMS,1):
  rows=[]
  for n in CHECKS:
   A=F[pairing][:2*n];B=yf[:2*n];X=np.concatenate([X0,A]);Y=np.concatenate([y0,B])
   if method=='contrast' and n:
    X=np.concatenate([X,(A[1::2]-A[::2])*np.sqrt(.5)]);Y=np.concatenate([Y,(B[1::2]-B[::2])*np.sqrt(.5)])
   pred=(T@X.T@np.linalg.solve(X@X.T+.15*np.eye(len(X)),Y)>=0).astype(int).reshape(len(SPLITS),len(truth),4)
   rows.append(dict(pairs=n,labels=2*n,splits={s:metrics(pred[k],truth,fields) for k,s in enumerate(SPLITS)}))
  r['policies'][pairing+'-'+method]=rows
  if live:emit('LAB_PROGRESS',dict(step=step,steps=STEPS))
 m=r['policies']['paired-contrast'][-1]['splits'];r['tests']=dict(final=dict(groups=dict(all=dict(exact=m['target']['correct'],total=m['target']['total']))))
 if live:emit('LAB_LIVE',dict(run=index,step=STEPS,phase='final',metrics={s:dict(correct=m[s]['correct'],total=m[s]['total']) for s in ['target','unseen','mixed','known']}))
 return r
def validate(r):
 assert len(r['policies'])==4 and not set(r['feedback_states'])&set(r['test_states']);y=np.array(r['truth']);fields=[f for _,_,f in r['test_pairs']]
 for rows in r['policies'].values():
  assert [v['pairs'] for v in rows]==CHECKS
  for row in rows:
   for m in row['splits'].values():assert m==metrics(np.array(m['predictions']),y,fields)
 for rows in r['policies'].values():assert rows[0]==r['policies']['free-ordinary'][0]
 json.dumps(r,allow_nan=False)
def run(path):
 t=time.monotonic();r=dict(version='anlamin-capalari-1',experiment='Anlamın Çapaları',state='running',config=dict(seeds=SEEDS,directions=DIRECTIONS,arms=ARMS,checkpoints=CHECKS,states=STATES.tolist(),banks=dict(known=PHRASES,novel=NOVEL,third=THIRD),limitations=LIMITS),runs=[])
 try:
  for i,(seed,direction) in enumerate(itertools.product(SEEDS,DIRECTIONS),1):
   emit('LAB_RUN',dict(index=i,total=TOTAL,arm='Karşıt örnekler',seed=seed));w=world(seed,direction,i);validate(w);r['runs'].append(w);save(path,r)
  r['state']='complete'
 except KeyboardInterrupt:r['state']='stopped';raise
 except Exception as e:r['state']='error';r['error']=repr(e);raise
 finally:r['elapsed_seconds']=time.monotonic()-t;save(path,r)
def self_test():
 for seed in [101,102]:
  for direction in DIRECTIONS:validate(world(seed,direction,1,False))
 print('Smoke: 4 worlds, 16 policies, 400 split metrics, paired labels, disjoint target states, counterfactual scoring and serialization passed')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('mode',nargs='?',default='fresh');p.add_argument('--steps',type=int,default=STEPS);p.add_argument('--output');p.add_argument('--self-test',action='store_true');a=p.parse_args()
 if a.self_test:self_test()
 elif a.output and a.steps==STEPS:run(a.output)
 else:raise SystemExit('Expected --output and --steps 4')
