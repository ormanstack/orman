"""Finite synthetic active-learning diagnostic. Oracle labels are separate from query policy."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'): os.environ[k]='1'
import argparse, itertools, json, time
import numpy as np
from run_helpers import emit,save
SEEDS=list(range(35001,35021)); FAMILIES=['literal','xor','and']; RATES=[.05,.20]; POLICIES=['random','entropy','novelty','rule_eig','joint_eig','evi']; BUDGETS=[8,16,32,64]; TOTAL=len(SEEDS)*len(FAMILIES)*len(RATES); STEPS=len(POLICIES)
# 6 binary features; all candidate hypotheses shared by every policy. Modes: 0 rule, 1 noise, 2 stable exception.
X=np.array(list(itertools.product([0,1],repeat=6)),dtype=np.int8)
RULES=[]; FAM=[]
for i in range(6):
 for b in (0,1): RULES.append((X[:,i]^b));FAM.append('literal')
for i,j in itertools.combinations(range(6),2):
 for b in (0,1):RULES.append(X[:,i]^X[:,j]^b);FAM.append('xor')
 for b,c in itertools.product([0,1],repeat=2):RULES.append((X[:,i]^b)&(X[:,j]^c));FAM.append('and')
R=np.array(RULES,dtype=float); H=len(R); M=np.array(sorted(set(itertools.permutations([0,0,1,2]))),dtype=int); L=len(M)
# Each query is a feature vector, observable channel, surface variant; variants share rule, not exception bit.
def keys(xs):return np.array(list(itertools.product(xs,range(4),range(2))),dtype=int)
def entropy(p):
 p=np.clip(p,1e-12,1-1e-12);return -p*np.log2(p)-(1-p)*np.log2(1-p)

def world(seed,family,rate,budget=64):
 rng=np.random.default_rng(seed+1000*FAMILIES.index(family)+10000*RATES.index(rate)); xs=rng.permutation(64); train,proxy,test=xs[:32],xs[32:48],xs[48:]; cand=keys(train); ref=keys(proxy)[::2]; final=keys(test); hi=int(rng.choice(np.flatnonzero(np.array(FAM)==family))); mi=int(rng.integers(L)); modes=M[mi]; y=R[hi,cand[:,0]].astype(int); ex=rng.integers(0,2,len(cand)); y=np.where(modes[cand[:,1]]==2,ex,y); draws=np.broadcast_to(y[:,None],(len(cand),budget+1)).copy(); mask=modes[cand[:,1]]==1; draws[mask]=rng.integers(0,2,(int(mask.sum()),budget+1)); draws^=(rng.random(draws.shape)<rate); panels=np.array([rng.choice(len(cand),48,replace=False) for _ in range(budget)]); uniforms=rng.random(budget); return cand,ref,final,hi,mi,draws,panels,uniforms

def matrix(k,rate=0.):
 # [hypothesis, channel assignment, key]. New exception/noise keys have prior 1/2.
 v=R[:,k[:,0]][:,None,:]; mode=M[:,k[:,1]][None,:,:];return np.broadcast_to(np.where(mode==0,rate+(1-2*rate)*v,.5),(H,L,len(k))).copy()

def predict(cand,idx,rate,n0,n1):
 # likelihood of next answer conditional on each joint hypothesis and past answers to this key.
 k=cand[idx]; prob=matrix(k,rate); logits=(n1[idx]-n0[idx])*np.log((1-rate)/rate); p=1/(1+np.exp(-np.clip(logits,-700,700))); pe=rate+(1-2*rate)*p;return np.where(M[:,k[:,1]][None,:,:]==2,pe[None,None,:],prob)

def choose(policy,idx,cand,w,P,refmat,n0,n1,u):
 p=(w[:,:,None]*P).sum((0,1));
 if policy=='random':return int(min(len(idx)-1,u*len(idx)))
 if policy=='entropy':score=entropy(p)
 elif policy=='novelty':
  old=cand[n0+n1>0]; k=cand[idx]; score=np.ones(len(idx)) if not len(old) else ((X[k[:,0],None,:]!=X[old[:,0]][None,:,:]).sum(2)+(k[:,1,None]!=old[None,:,1])+(k[:,2,None]!=old[None,:,2])).min(1)
 elif policy=='joint_eig':score=entropy(p)-(w[:,:,None]*entropy(P)).sum((0,1))
 elif policy=='rule_eig':
  wh=w.sum(1); ph=np.divide((w[:,:,None]*P).sum(1),wh[:,None],out=np.full((H,len(idx)),.5),where=wh[:,None]>0);score=entropy(p)-(wh[:,None]*entropy(ph)).sum(0)
 elif policy=='evi':
  flat=w.ravel(); pf=P.reshape(H*L,-1); q=flat@refmat; cross=(pf.T*flat)@refmat; q1=np.divide(cross,p[:,None],out=np.full_like(cross,.5),where=p[:,None]>1e-12);q0=np.divide(q[None,:]-cross,1-p[:,None],out=np.full_like(cross,.5),where=(1-p[:,None])>1e-12);score=entropy(q).mean()- (p*entropy(q1).mean(1)+(1-p)*entropy(q0).mean(1))
 else:raise ValueError(policy)
 best=np.flatnonzero(np.isclose(score,score.max(),rtol=0,atol=1e-12));return int(best[min(len(best)-1,int(u*len(best)))])

def episode(seed,family,rate,policy,budget=64,fixture=None):
 cand,ref,final,hi,mi,draws,panels,uniforms=world(seed,family,rate,budget) if fixture is None else fixture; w=np.full((H,L),1/(H*L));n0=np.zeros(len(cand),int);n1=n0.copy(); refmat=matrix(ref).reshape(H*L,-1);finalmat=matrix(final);mode=M[mi]; rulemask=mode[final[:,1]]==0; truth=R[hi,final[:,0]].astype(int); history=[]; results=[]
 for t in range(budget):
  idx=panels[t];P=predict(cand,idx,rate,n0,n1);j=choose(policy,idx,cand,w,P,refmat,n0,n1,uniforms[t]);q=int(idx[j]);n=int(n0[q]+n1[q]);a=int(draws[q,n]);lik=P[:,:,j] if a else 1-P[:,:,j];w*=lik;w/=w.sum();n1[q]+=a;n0[q]+=1-a;history.append([q,a]);
  if t+1 in BUDGETS or t+1==budget:
   pred=(w[:,:,None]*finalmat).sum((0,1));label=pred>=.5;wh=w.sum(1);wm=w.sum(0); modepred=np.stack([wm[M[:,c]==k].sum() for c in range(4) for k in range(3)]).reshape(4,3).argmax(1);count=n0+n1; cm=mode[cand[:,1]]; total=int(rulemask.sum()); correct=int((label[rulemask]==truth[rulemask]).sum());results.append(dict(budget=t+1,correct=correct,total=total,rule_identified=int(wh.argmax()==hi),true_rule_mass=float(wh[hi]),mode_correct=int((modepred==mode).sum()),mode_total=4,noise_queries=int(count[cm==1].sum()),exception_queries=int(count[cm==2].sum()),rule_queries=int(count[cm==0].sum()),repeat_queries=int(count.sum()-np.count_nonzero(count)),rule_brier=float(np.mean((pred[rulemask]-truth[rulemask])**2)),predictions=label[rulemask].astype(int).tolist(),truth=truth[rulemask].tolist()))
 return {'checkpoints':results,'queries':history}

def one(seed,family,rate,index,live=True,budget=64):
 fixture=world(seed,family,rate,budget);o={'seed':seed,'family':family,'rate':rate,'status':'complete','policies':{}}
 for step,pol in enumerate(POLICIES,1):
  z=episode(seed,family,rate,pol,budget,fixture);o['policies'][pol]=z;m=z['checkpoints'][-1]
  if live:
   emit('LAB_PROGRESS',{'step':step,'steps':STEPS});emit('LAB_ELI5',{'text':f'{pol}: yararlı soruları rastgele gürültüden ayırıyoruz.'});emit('LAB_LIVE',{'run':index,'step':step,'phase':pol,'metrics':{'accuracy':{'correct':m['correct'],'total':m['total']},'rule':{'correct':m['rule_queries'],'total':budget},'noise':{'correct':m['noise_queries'],'total':budget},'modes':{'correct':m['mode_correct'],'total':4}}})
 m=o['policies']['evi']['checkpoints'][-1];o['tests']={'final':{'groups':{'all':{'correct':m['correct'],'total':m['total']}}}};return o

def run(output):
 start=time.monotonic();o={'version':'merakin-tuzaklari-1','experiment':'Merakın Tuzakları — Öğrenmeye Değer mi?','state':'running','config':{'seeds':SEEDS,'families':FAMILIES,'rates':RATES,'policies':POLICIES,'budgets':BUDGETS,'hypotheses':H,'mode_assignments':L,'panel':48,'features':6,'limitations':['Finite provided rule and source-mode families; no invented hypotheses or natural language.','Witness flip rate and one noise/one exception/two rule channels known to all methods, actual assignment hidden.','Candidate panels pre-generated, not self-generated questions. Query histories have equal query count, not equal compute.','Proxy reference inputs unlabeled, final feature vectors disjoint from queries and proxy. Only rule-channel accuracy scored; exception queries may help infer channel type, not automatically waste.','No final-based model selection; exploratory comparison. Final seeds fresh, not an independent real-world corpus.','Noise is independent every response; stable exceptions fixed per surface key. No correlated witness errors.']},'runs':[]}
 try:
  for seed in SEEDS:
   for fam in FAMILIES:
    for rate in RATES:
     i=len(o['runs'])+1;emit('LAB_RUN',{'index':i,'total':TOTAL,'arm':f'{fam} / %{rate*100:.0f}','seed':seed});o['runs'].append(one(seed,fam,rate,i));save(output,o)
  o['state']='complete'
 except KeyboardInterrupt:o['state']='stopped';raise
 except Exception as e:o['state']='error';o['error']=repr(e);raise
 finally:o['elapsed_seconds']=time.monotonic()-start;save(output,o)

def self_test():
 f=world(1,'xor',.2,8); cand,ref,final,hi,mi,draws,panels,u=f;assert not set(cand[:,0])&set(final[:,0]) and not set(ref[:,0])&set(final[:,0]);assert len(np.unique(R,axis=0))==H
 w=np.full((H,L),1/(H*L));n=np.zeros(len(cand),int);P=predict(cand,panels[0],.2,n,n);p=(w[:,:,None]*P).sum((0,1));assert np.allclose(p,.5,atol=.2);assert np.all((P>0)&(P<1));z=one(1,'xor',.2,1,False,8)
 for v in z['policies'].values():
  m=v['checkpoints'][-1];assert m['correct']==sum(a==b for a,b in zip(m['predictions'],m['truth']));assert m['noise_queries']+m['exception_queries']+m['rule_queries']==8;assert len(v['queries'])==8
 json.dumps(z,allow_nan=False);print('Self-test passed: disjoint splits, unique hypotheses, likelihoods, 6-policy reduced fixture and accounting.')
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('mode',nargs='?',default='fresh');a.add_argument('--steps',type=int,default=STEPS);a.add_argument('--output');a.add_argument('--self-test',action='store_true');x=a.parse_args()
 if x.self_test:self_test()
 elif x.output and x.steps==STEPS:run(x.output)
 else:raise SystemExit(f'Expected --steps {STEPS} and --output')
