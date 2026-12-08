import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import argparse,itertools,json,time
import numpy as np
import source_model as sm
from run_helpers import emit,save
SEEDS=list(range(41001,41033)); REL=['shared','unrelated']; REGIMES=['mixed','hard']; ARMS=list(itertools.product(['fresh','forced','mixture'],['random','active'],['fixed','infer'])); STEPS=len(ARMS); TOTAL=len(SEEDS)*len(REL)*len(REGIMES); CHECKS=[4,8,16,32]; B=32
RGRID=np.array(list(itertools.product([.05,.2,.35,.4],repeat=2))); U=np.full(sm.K,1/sm.K); RULES=sm.Z.reshape(-1,len(sm.X)); CAND=RULES[:,sm.TRAIN]; T=RULES[:,sm.TEST]; N=len(RULES); NT=len(sm.TARGET)
def entropy(x):return sm.entropy(x)
def norm(x):return sm.norm(x)
def world(seed,rel,regime):
 rng=np.random.default_rng(np.random.SeedSequence([seed,501])); pair=int(rng.integers(sm.K)); other=int(rng.choice([i for i in range(sm.K) if not set(sm.PAIRS[i])&set(sm.PAIRS[pair])])); tabs=rng.choice(len(sm.SOURCE),sm.TASKS,replace=False).tolist(); tab=int(rng.integers(NT)); target=pair if rel=='shared' else other
 old,evidence=sm.sources(seed,.05,pair,tabs,'pair'); prev=np.array(evidence[-2]['pair_posterior']); cond=np.ones((sm.K,len(sm.SOURCE)))/len(sm.SOURCE)
 for x,y in evidence[-1]['observations']:cond*=np.where(sm.A[:,:,x]==y,.95,.05)
 cond/=cond.sum(1,keepdims=True)
 old_truth=sm.A[pair,tabs[-1],sm.TEST]; old_pred=(np.einsum('ij,ijq->q',old[:,None]*cond,sm.A[:,:,sm.TEST])>=.5).astype(int)
 rates=np.array([.05,.35] if regime=='mixed' else [.2,.4]);rng.shuffle(rates); hidden=target*NT+tab; noise=np.random.default_rng(np.random.SeedSequence([seed,502])).random((2,len(sm.TRAIN)))<rates[:,None]; answers=CAND[hidden][None,:]^noise
 return dict(seed=seed,relatedness=rel,regime=regime,source_pair=pair,target_pair=target,target_table=tab,source_tables=tabs,source_prior=old,source_evidence=evidence,source_cond=cond,old_truth=old_truth,old_pred=old_pred,rates=rates,answers=answers.astype(int),truth=T[hidden])
def decide(post,rates,available,mode,rng):
 if mode=='random':
  s,q=np.argwhere(available)[rng.integers(available.sum())];return int(s),int(q)
 mass=post.sum(1); scores=[]
 for s in range(2):
  # Expected information about the target rule, marginalizing source reliability.
  err=post@rates[:,s]; conditional=err/np.maximum(mass,1e-300); a=conditional[:,None]+(1-2*conditional[:,None])*CAND
  p=np.einsum('i,iq->q',mass,a); score=entropy(p)-np.einsum('i,iq->q',mass,entropy(a));score[~available[s]]=-np.inf;scores.append(score)
 scores=np.array(scores); best=np.argwhere(np.isclose(scores,scores.max(),rtol=0,atol=1e-12));s,q=best[rng.integers(len(best))];return int(s),int(q)
def arm(w,transfer,query,verify):
 old=w['source_prior']; prior={'fresh':U,'forced':old,'mixture':.5*U+.5*old}[transfer]; rates=RGRID if verify=='infer' else np.array([[.2,.2]])
 post=np.repeat(prior/NT,NT)[:,None]*np.ones((1,len(rates)))/len(rates); available=np.ones((2,len(sm.TRAIN)),bool); rng=np.random.default_rng(np.random.SeedSequence([w['seed'],503])); out=[]; obs=[]
 for n in range(1,B+1):
  s,q=decide(post,rates,available,query,rng);available[s,q]=False;y=int(w['answers'][s,q]);obs.append([s,int(sm.TRAIN[q]),y]);post=norm(post*np.where(CAND[:,q,None]==y,1-rates[None,:,s],rates[None,:,s]))
  if n in CHECKS:
   mass=post.sum(1); pp=mass.reshape(sm.K,NT).sum(1); probs=mass@T; pred=(probs>=.5).astype(int); truth=w['truth']; ok=pred==truth; conf=np.maximum(probs,1-probs); sel={}
   for threshold in [.7,.9]:
    mask=conf>=threshold;sel[str(threshold)]=dict(answered=int(mask.sum()),correct=int((mask&ok).sum()))
   overwritten=(np.einsum('ij,ijq->q',pp[:,None]*w['source_cond'],sm.A[:,:,sm.TEST])>=.5).astype(int)
   out.append(dict(n=n,correct=int(ok.sum()),total=len(T[0]),predictions=pred.tolist(),confidence=conf.tolist(),selective=sel,brier=float(np.mean((probs-truth)**2)),pair_correct=int(pp.argmax()==w['target_pair']),rule_correct=int(mass.argmax()==w['target_pair']*NT+w['target_table']),estimated_rates=(post.sum(0)@rates).tolist(),mixture_old_mass=float(pp@(.5*old/np.maximum(prior,1e-300))) if transfer=='mixture' else None,old_separate_correct=int((w['old_pred']==w['old_truth']).sum()),old_overwrite_correct=int((overwritten==w['old_truth']).sum()),old_overwrite_predictions=overwritten.tolist(),old_total=len(w['old_truth'])))
 return dict(observations=obs,checkpoints=out)
def one(seed,rel,regime,index,live=True):
 w=world(seed,rel,regime); old=w['source_prior'].copy(); result={k:(v.tolist() if isinstance(v,np.ndarray) else v) for k,v in w.items() if k not in ('answers','source_cond')};result['policies']={};result['status']='complete'
 for step,(t,q,v) in enumerate(ARMS,1):
  name=f'{t}-{q}-{v}'; a=arm(w,t,q,v);result['policies'][name]=a;m=a['checkpoints'][-1];early=a['checkpoints'][1];sel=m['selective']['0.9'];
  if live:
   emit('LAB_PROGRESS',dict(step=step,steps=STEPS));emit('LAB_ELI5',dict(text=f'{name}: Yeni bilgi, kaynak güveni ve eski bilgiyi koruma ölçülüyor.'));emit('LAB_LIVE',dict(run=index,step=step,phase=name,metrics={'early':dict(correct=early['correct'],total=early['total']),'final':dict(correct=m['correct'],total=m['total']),'safe':dict(correct=sel['answered'],total=m['total']),'memory':dict(correct=m['old_separate_correct'],total=m['old_total'])}))
 assert np.array_equal(old,w['source_prior']);m=result['policies']['mixture-active-infer']['checkpoints'][-1];result['tests']=dict(final=dict(groups=dict(all=dict(correct=m['correct'],total=m['total']))));return result
LIMITS=['Known two-feature Boolean grammar; exact task boundaries; source tasks same pair, target either same or disjoint. No natural language, no open rule discovery.','Two conditionally independent sources with stable per-input errors; no repeat source-input queries, no copying. Inference knows discrete rate grid but not source rates. Fixed comparator assumes .20 for both.','Active acquisition knows candidate grammar and selects from a fixed pool; random has same 32 labels, not compute. Source history acquired with pair-information policy for all arms, including fresh as matched experimental setup; fresh ignores it.','Mixture uses fixed 50/50 prior, posterior mixture mass is not calibrated probability of real-world task relatedness. Thresholds .7/.9 descriptive, not calibrated guarantees.','Old separate storage is frozen by construction; overwrite control reweights old conditional table distribution by new pair posterior, not a neural continual-learning baseline. Old data stored in evaluator; target predictor gets only old pair prior.','Even parity train, odd parity evaluation; same synthetic family, new seeds. No final tuning.']
def run(path):
 start=time.monotonic();r=dict(version='epistemik-butunlesme-1',experiment='Bütünleşme — Bilginin Yolculuğu',state='running',config=dict(seeds=SEEDS,relatedness=REL,regimes=REGIMES,arms=ARMS,checkpoints=CHECKS,budget=B,primary='paired 8-label accuracy: mixture vs forced on unrelated worlds, mixture vs fresh on shared; active vs random and infer vs fixed factorial contrasts, separately by world type',limitations=LIMITS),runs=[])
 try:
  for rel in REL:
   for regime in REGIMES:
    for seed in SEEDS:
     i=len(r['runs'])+1;emit('LAB_RUN',dict(index=i,total=TOTAL,arm=f'{rel} / {regime}',seed=seed));r['runs'].append(one(seed,rel,regime,i));save(path,r)
  r['state']='complete'
 except KeyboardInterrupt:r['state']='stopped';raise
 except Exception as e:r['state']='error';r['error']=repr(e);raise
 finally:r['elapsed_seconds']=time.monotonic()-start;save(path,r)
def self_test():
 assert not set(sm.TRAIN)&set(sm.TEST)
 for rel in REL:
  for regime in REGIMES:
   z=one(101,rel,regime,1,False);assert len(z['policies'])==STEPS;assert (z['source_pair']==z['target_pair'])==(rel=='shared');assert len(z['truth'])==128
   for a in z['policies'].values():
    assert len(set((s,x) for s,x,y in a['observations']))==B;assert all(x in sm.TRAIN for s,x,y in a['observations']);assert len(a['checkpoints'])==len(CHECKS)
    for m in a['checkpoints']:
     assert m['correct']==sum(x==y for x,y in zip(m['predictions'],z['truth']));assert m['old_overwrite_correct']==sum(x==y for x,y in zip(m['old_overwrite_predictions'],z['old_truth']));assert all(0<=a['correct']<=a['answered']<=m['total'] for a in m['selective'].values())
   json.dumps(z,allow_nan=False)
 print('Smoke passed: 4 worlds, 48 arms, heldout, paired budgets, no duplicate queries, prediction counts.')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('mode',nargs='?',default='fresh');p.add_argument('--steps',type=int,default=STEPS);p.add_argument('--output');p.add_argument('--self-test',action='store_true');a=p.parse_args()
 if a.self_test:self_test()
 elif a.output and a.steps==STEPS:run(a.output)
 else:raise SystemExit('Expected --output and --steps 12')
