import argparse,itertools,time,json
import numpy as np
from run_helpers import emit,save
SEEDS=list(range(39001,39033)); RATES=[.05,.20]; REL=['shared','unrelated']; POL=['fresh','random_transfer','entropy_transfer','pair_transfer','shuffled_transfer','soft_transfer']; STEPS=len(POL); TOTAL=len(SEEDS)*len(RATES)*len(REL)
D=8; X=np.array(list(itertools.product([0,1],repeat=D)),dtype=np.int8); TRAIN=np.flatnonzero(X.sum(1)%2==0); TEST=np.flatnonzero(X.sum(1)%2==1); PAIRS=list(itertools.combinations(range(D),2)); K=len(PAIRS); SOURCE=[1,2,4,8]; TARGET=[6,7,9,11,13,14]; CHECKS=[1,2,4,8,16,32]; TASKS=3; B=8

def matrix(tables):
 return np.array([[(table>>(2*X[:,i]+X[:,j]))&1 for table in tables] for i,j in PAIRS],dtype=np.int8)
A=matrix(SOURCE); Z=matrix(TARGET)
def norm(a):
 s=a.sum(); assert s>0; return a/s
def entropy(p):
 p=np.clip(p,1e-12,1-1e-12);return -p*np.log2(p)-(1-p)*np.log2(1-p)
def query(post,rate,available,mode,rng):
 if mode=='random':return int(rng.choice(available))
 pred=A[:,:,available]; likelihood=rate+(1-2*rate)*pred; p=np.einsum('ij,ijq->q',post,likelihood)
 if mode=='entropy':score=entropy(p)
 else:
  # Mutual information between answer and shared pair, marginalizing task-specific truth table.
  mass=post.sum(1); cond=np.einsum('ij,ijq->iq',post,likelihood)/np.maximum(mass[:,None],1e-300)
  score=entropy(p)-mass@entropy(cond)
 return int(available[rng.choice(np.flatnonzero(np.isclose(score,score.max(),atol=1e-12,rtol=0)))])
def sources(seed,rate,pair,tables,mode):
 prior=np.full(K,1/K); records=[]
 for task,tab in enumerate(tables):
  rng=np.random.default_rng(np.random.SeedSequence([seed,task,810])); noise=np.random.default_rng(np.random.SeedSequence([seed,task,811])).random(len(X))<rate
  post=np.repeat(prior[:,None]/len(SOURCE),len(SOURCE),axis=1); available=TRAIN.copy(); obs=[]
  for _ in range(B):
   x=query(post,rate,available,mode,rng); y=int(A[pair,tab,x])^int(noise[x]); obs.append([x,y]);post=norm(post*np.where(A[:,:,x]==y,1-rate,rate));available=available[available!=x]
  prior=post.sum(1); records.append(dict(observations=obs,pair_posterior=prior.tolist()))
 return prior,records

def target(prior,rate,pair,tab,inputs,labels):
 post=np.repeat(prior[:,None]/len(TARGET),len(TARGET),axis=1); truth=Z[pair,tab,TEST]; out=[]
 for n,(x,y) in enumerate(zip(inputs,labels),1):
  post=norm(post*np.where(Z[:,:,x]==y,1-rate,rate))
  if n in CHECKS:
   probs=np.einsum('ij,ijq->q',post,Z[:,:,TEST]); pred=(probs>=.5).astype(int); best=np.unravel_index(post.argmax(),post.shape); out.append(dict(n=n,correct=int((pred==truth).sum()),total=len(TEST),predictions=pred.tolist(),pair_mass=float(post.sum(1)[pair]),pair_correct=int(best[0]==pair),rule_correct=int(tuple(best)==(pair,tab)),brier=float(np.mean((probs-truth)**2))))
 return out

def one(seed,rate,rel,index,live=True):
 rng=np.random.default_rng(np.random.SeedSequence([seed,812])); pair=int(rng.integers(K)); other=int(rng.choice([i for i in range(K) if not set(PAIRS[i])&set(PAIRS[pair]) ])); tabs=rng.choice(len(SOURCE),TASKS,replace=False).tolist(); target_tab=int(rng.integers(len(TARGET))); target_pair=pair if rel=='shared' else other
 rng2=np.random.default_rng(np.random.SeedSequence([seed,813])); inputs=rng2.choice(TRAIN,max(CHECKS),replace=False); labels=Z[target_pair,target_tab,inputs]^(rng2.random(len(inputs))<rate); uni=np.full(K,1/K)
 learned={}; evidence={}
 for mode in ['random','entropy','pair']:learned[mode],evidence[mode]=sources(seed,rate,pair,tabs,mode)
 # Fresh and transferred policies get exactly the same target stream. No source samples passed to target().
 shift=int(rng.integers(1,K)); priors=[uni,learned['random'],learned['entropy'],learned['pair'],np.roll(learned['pair'],shift),.5*learned['pair']+.5*uni]
 result=dict(seed=seed,rate=rate,relatedness=rel,status='complete',source_pair=pair,source_tables=tabs,target_pair=target_pair,target_table=target_tab,source_evidence=evidence,shuffle_shift=shift,target_inputs=inputs.tolist(),target_labels=labels.astype(int).tolist(),truth=Z[target_pair,target_tab,TEST].tolist(),policies={})
 for step,(pol,prior) in enumerate(zip(POL,priors),1):
  ms=target(prior,rate,target_pair,target_tab,inputs,labels);result['policies'][pol]=dict(prior=prior.tolist(),checkpoints=ms); m=ms[3]
  if live:
   emit('LAB_PROGRESS',dict(step=step,steps=STEPS));emit('LAB_ELI5',dict(text=f'{pol}: Sekiz yeni örnekten sonra eski bilginin katkısı ölçülüyor.'));emit('LAB_LIVE',dict(run=index,step=step,phase=pol,metrics={'early':dict(correct=m['correct'],total=m['total']),'late':dict(correct=ms[-1]['correct'],total=ms[-1]['total']),'pair':dict(correct=m['pair_correct'],total=1),'rule':dict(correct=m['rule_correct'],total=1)}))
 m=result['policies']['pair_transfer']['checkpoints'][3];result['tests']=dict(final=dict(groups=dict(all=dict(correct=m['correct'],total=m['total']))));return result

def run(output):
 start=time.monotonic();o=dict(version='gelecege-yatirim-1',experiment='Geleceğe Yatırım — Merakın Mirası',state='running',config=dict(seeds=SEEDS,rates=RATES,relatedness=REL,policies=POL,pairs=PAIRS,source_tables=SOURCE,target_tables=TARGET,source_tasks=TASKS,source_budget_per_task=B,checkpoints=CHECKS,primary='paired accuracy after 8 target labels; pair_transfer vs random_transfer and fresh, reported separately for shared and unrelated worlds',limitations=['Known two-feature rule grammar, known independent label noise, explicit task boundaries.','Shared worlds use the same hidden pair; unrelated worlds use a disjoint pair. Transfer assumes shared structure and does not infer relatedness.','Pair-information acquisition marginalizes per-task truth table; entropy comparator maximizes answer entropy at same label budget. Candidate computations and memory are not matched.','Stage 2 uses only pair prior, not source observations; full evidence is retained in evaluator report for audit. Fresh does not incur stage-1 acquisition cost.','Even-parity acquisition and odd-parity evaluation; fixed synthetic grammar; no natural language or independent corpus. Test results never choose queries. No final threshold or policy selection from test.']),runs=[])
 try:
  for seed in SEEDS:
   for rate in RATES:
    for rel in REL:
     i=len(o['runs'])+1;emit('LAB_RUN',dict(index=i,total=TOTAL,arm=f'{rel} / %{rate*100:.0f}',seed=seed));o['runs'].append(one(seed,rate,rel,i));save(output,o)
  o['state']='complete'
 except KeyboardInterrupt:o['state']='stopped';raise
 except Exception as e:o['state']='error';o['error']=repr(e);raise
 finally:o['elapsed_seconds']=time.monotonic()-start;save(output,o)

def self_test():
 assert not set(TRAIN)&set(TEST);assert len(set(SOURCE)&set(TARGET))==0
 for r in RATES:
  a=one(123,r,'shared',1,False);b=one(123,r,'unrelated',1,False)
  assert a['source_evidence']==b['source_evidence'];assert a['target_inputs']==b['target_inputs'];assert not set(PAIRS[b['source_pair']])&set(PAIRS[b['target_pair']]);assert a['source_pair']==a['target_pair']
  for z in [a,b]:
   for rec in z['source_evidence'].values():
    assert len(rec)==TASKS
    for t in rec:assert len({x for x,y in t['observations']})==B;assert all(x in TRAIN for x,y in t['observations'])
   for pol in z['policies'].values():
    assert abs(sum(pol['prior'])-1)<1e-9
    for m in pol['checkpoints']:assert sum(x==y for x,y in zip(m['predictions'],z['truth']))==m['correct']
   json.dumps(z,allow_nan=False)
 print('Self-test passed: shared/unrelated, both noise levels, all policies, paired source streams, holdout and count checks.')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('mode',nargs='?',default='fresh');p.add_argument('--steps',type=int,default=STEPS);p.add_argument('--output');p.add_argument('--self-test',action='store_true');a=p.parse_args()
 if a.self_test:self_test()
 elif a.output and a.steps==STEPS:run(a.output)
 else:raise SystemExit('Expected --output and --steps 6')
