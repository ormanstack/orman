"""Partial action observations -> learned concept masks -> learned macros -> repair.
A ternary mask is evidence, not a supplied semantic feature. -1 means unobserved."""
import numpy as np, itertools
from native import run

def tri(a,b,op):
 if op=='and':return np.where((a==0)|(b==0),0,np.where((a==1)&(b==1),1,-1))
 if op=='or':return np.where((a==1)|(b==1),1,np.where((a==0)&(b==0),0,-1))
 return np.where((a<0)|(b<0),-1,a^b)
def evaluate(expr,bank):
 if isinstance(expr,str):return bank[expr]
 if expr[0]=='not':
  a=evaluate(expr[1],bank);return np.where(a<0,-1,1-a)
 return tri(evaluate(expr[1],bank),evaluate(expr[2],bank),expr[0])
def refs(e):return {e} if isinstance(e,str) else set().union(*(refs(x) for x in e[1:]))
def size(e):return 1 if isinstance(e,str) else 1+sum(size(x) for x in e[1:])
def score(p,y,ix):
 z=p[ix];t=y[ix];return float(np.mean(np.where(z<0,.5,z==t)))
def stats(p,y,ix):
 z=p[ix];t=y[ix];valid=z>=0;return dict(acc=score(p,y,ix),coverage=float(valid.mean()),wrong_assertion=float(np.mean(valid&(z!=t))),selective_error=float(np.mean(z[valid]!=t[valid])) if valid.any() else None)
def candidates(keys,deep=False):
 keys=list(keys);base=keys+[('not',k) for k in keys];pair=[(op,a,b) for op in ('and','or','xor') for a,b in itertools.combinations(keys,2)];out=base+pair
 if deep:out += [(op,p,k) for op in ('and','or','xor') for p in pair for k in keys if k not in refs(p)]
 return out
def fit(bank,y,ix,mode='all',rng=None,budget=128,prior=None):
 keys=sorted(bank);simple=candidates(keys);deep=candidates(keys,True)[len(simple):];base=min(simple,key=lambda e:(1-score(evaluate(e,bank),y,ix)+.008*size(e),repr(e)))
 if mode=='prior':return simple[0],1
 if mode=='fixed':pool=simple
 else:
  pred=evaluate(base,bank);bad=ix[(pred[ix]!=y[ix])];importance={k:abs(score(bank[k],y,bad)-.5) if len(bad) else 0 for k in keys}
  if mode=='random':order=rng.permutation(len(deep));deep=[deep[i] for i in order[:budget]]
  else:deep=sorted(deep,key=lambda e:(-sum(importance[k] for k in refs(e)),size(e),repr(e)))[:budget]
  pool=simple+deep
 return min(pool,key=lambda e:(1-score(evaluate(e,bank),y,ix)+.008*size(e),repr(e))),len(pool)

def chain(seed,policy='random',condition=0,detail=False,partial_only=False):
 rng=np.random.default_rng(seed);n=64;f=rng.integers(0,2,(n,5));f[:8,:3]=np.array(list(itertools.product((0,1),repeat=3)))
 # Native action response signatures: hidden properties affect success and side effects.
 # IDs and outcome dimensions supplied, semantic labels not supplied. Each observed channel is a concrete action experiment.
 base=np.column_stack([f[:,0],f[:,1],f[:,2],f[:,3],f[:,4], f[:,0]&f[:,2], f[:,1]|f[:,3],f[:,2]^f[:,4]])
 perm=rng.permutation(base.shape[1]);truth=base[:,perm];keys=[f'e{j}' for j in range(8)];j0,j1,j2=[int(np.where(perm==j)[0][0]) for j in (0,1,2)]; j3=int(np.where(perm==3)[0][0]);j4=int(np.where(perm==4)[0][0])
 # Each observed value is a noisy-free simulator observation in the clean arm; unknowns explicit.
 fraction=(.18,.30,.48)[(condition//2)%3];obs=np.where(rng.random(truth.shape)<fraction,truth,-1);raw=obs.copy();unknown=np.argwhere(obs<0); order=rng.permutation(len(unknown));audit=np.zeros_like(obs,dtype=bool);hold=unknown[order[:min(64,len(unknown)//3)]];audit[hold[:,0],hold[:,1]]=True;qbudget=(48,96)[(condition//6)%2]
 # Query policy from previous stage controls ordering of uncertain cells using hypothesis predictions for candidate concept profiles.
 # Construct profiles from observed cells only; hypotheses for a column are constants/other observed response features.
 # No hidden truth used except simulated oracle responses after selection.
 for k in range(min(qbudget,len(unknown))):
  avail=np.argwhere((obs<0)&~audit)
  if not len(avail):break
  if policy=='random':i,j=avail[int(rng.integers(len(avail)))]
  else:
   known=obs>=0; row=known.sum(1);col=known.sum(0); p=(np.maximum(obs,0).sum(0)+1)/(col+2);entropy=4*p*(1-p); name=policy
   if isinstance(policy,(list,tuple)) and policy[0]=='blend':name='ensemble'
   elif isinstance(policy,(list,tuple)):
    signal,threshold,lo,hi=policy;v=float(entropy.mean()) if signal=='entropy' else float((obs<0).mean());name=hi if v>=threshold else lo
   # This is a native partial-observation adapter, not the same scoring definitions as the finite-bank policy.
   # Keep as separate diagnostic; no claim of identical policy transfer here.
   if name=='random':i,j=avail[int(rng.integers(len(avail)))]
   else:
    vals=entropy[avail[:,1]]*(1+row[avail[:,0]]) if name in ('predictive','ensemble') else entropy[avail[:,1]] if name in ('eig','boundary') else (8-row[avail[:,0]])
    i,j=avail[int(np.argmax(vals))]
  obs[i,j]=truth[i,j] if rng.random()>=((0,.05,.10)[(condition//4)%3]) else 1-truth[i,j]
 # Distributional imputation: abstain unless at least 3 similar observed objects agree strongly.
 def infer(a):
  result=a.copy()
  for i,j in np.argwhere(a<0):
   shared=(a[i]>=0)&(a>=0);shared[:,j]=False;nn=shared.sum(1);dis=((a!=a[i])&shared).sum(1);sel=(nn>=2)&(dis==0)&(a[:,j]>=0);sel[i]=False
   if sel.sum()>=3:
    p=a[sel,j].mean()
    if p>=.9 or p<=.1:result[i,j]=int(p>=.9)
  return result
 learned=infer(obs);unknown0=raw<0;still=obs<0
 # explicit partial evidence bank, C1 masks are observations/learned predictions not latent features.
 bank={k:learned[:,j].copy() for j,k in enumerate(keys)}; zero=np.maximum(obs,0)
 # Fixed single-partition baseline: group objects by most populated positive channel; infer each outcome by group mean.
 grp=np.argmax(np.maximum(obs,0),axis=1);hard=np.zeros_like(obs)
 for g in set(grp):
  for j in range(8):
   z=obs[(grp==g)&(obs[:,j]>=0),j];hard[grp==g,j]=int(z.mean()>=.5) if len(z) else 0
 def flatstats(x):
  return stats(x.ravel(),truth.ravel(),np.flatnonzero(audit.ravel()))
 # Same goal, different precondition and side-effect: observed channels a,b share goal on successful attempts, distinct damage.
 # Distinction tested from partial observation rows, not assumed synonymous because goal matches.
 actions=np.column_stack([f[:,0],f[:,0],f[:,1],f[:,0]|f[:,1]]) # goalA, goalB, precondition difference, damageB
 actobs=np.where(rng.random(actions.shape)<.6,actions,-1); actknown=(actobs[:,2]>=0)&(actobs[:,3]>=0); distinguish=bool(np.any(actknown&(actobs[:,3]==1)))
 p=dict(partial=flatstats(learned),zero=flatstats(zero),hard=flatstats(hard),observed=int((obs>=0).sum()),query_n=int((obs>=0).sum()-(raw>=0).sum()),side_effect_distinguished=distinguish,goal_only_distinguished=False)
 if partial_only:return p
 # Actual learned C1 masks are reused; true C2 and C3 are held by simulator only.
 target2=truth[:,j0]&truth[:,j1];target3=target2^truth[:,j2];order=rng.permutation(n);train2=order[:16];train3=order[16:32];test=order[32:];
 if condition%2:train2=train2[::-1];train3=train3[::-1]
 e2,n2=fit(bank,target2,train2,'trigger',rng);m2=evaluate(e2,bank);aug={**bank,'C2':m2};e3,n3=fit(aug,target3,train3,'trigger',rng);m3=evaluate(e3,aug)
 flat,nflat=fit(bank,target3,train3,'trigger',rng);randbank={**bank,'C2':rng.permutation(m2)};rand,nrand=fit(randbank,target3,train3,'trigger',rng);prior,_=fit(bank,target3,train3,'prior',rng)
 # Separate random candidate generation vs residual-guided, matched cap.
 er,nr=fit(bank,target2,train2,'random',rng);ef,nf=fit(bank,target2,train2,'fixed',rng)
 curve={}
 for budget in (4,8,16):
  et,_=fit(aug,target3,train3[:budget],'trigger',rng);eb,_=fit(bank,target3,train3[:budget],'trigger',rng);curve[str(budget)]={'library':score(evaluate(et,aug),target3,test),'flat':score(evaluate(eb,bank),target3,test)}
 lib=dict(scores={'library':score(m3,target3,test),'flat':score(evaluate(flat,bank),target3,test),'shuffled':score(evaluate(rand,randbank),target3,test),'prior':score(evaluate(prior,bank),target3,test)},c2_scores={'trigger':score(m2,target2,test),'random':score(evaluate(er,bank),target2,test),'fixed':score(evaluate(ef,bank),target2,test)},programs={'C2':e2,'C3':e3},dependencies={'C2':sorted(refs(e2)),'C3':sorted(refs(e3))},candidate_counts=[n2,n3,nflat,nrand,nr,nf],curves=curve,c2_used='C2' in refs(e3),program_sizes=[size(e2),size(e3),size(flat)])
 # Repair real dependency graph. Change a primitive actually used by the learned program, on a coherent subset.
 used=sorted(refs(e2));k=used[0];j=keys.index(k); changed=(f[:,4]==1)&(f[:,3]==1); newtruth=truth.copy();newtruth[changed,j]=1-newtruth[changed,j]
 # Ground truth simulator rule updated only if that response channel was part of true target rule.
 y2=newtruth[:,j0]&newtruth[:,j1];y3=y2^newtruth[:,j2];reveal=order[:24];newobs=obs.copy();newobs[reveal,j]=newtruth[reveal,j];newlearned=infer(newobs);newbank={k2:newlearned[:,l] for l,k2 in enumerate(keys)}
 # Candidate repair uses episodic old evidence plus new observations. New validation examples from train pool only.
 updated=evaluate(e2,newbank);newaug={**newbank,'C2':updated};recomputed=evaluate(e3,newaug);local=evaluate(e3,{**newbank,'C2':m2});frozen=m3
 reset,_=fit(newbank,y3,reveal,'trigger',rng);resetpred=evaluate(reset,newbank)
 # Shadow evaluation on independent new examples, frozen or recomputed chosen before test.
 val=order[24:32];choices={'frozen':frozen,'recomputed':recomputed,'reset':resetpred};chosen=max(choices,key=lambda name:score(choices[name],y3,val));final=choices[chosen]
 repair=dict(scores={name:score(z,y3,test) for name,z in {**choices,'shadow':final,'local':local}.items()},preserved={name:score(z,y3,test[~changed[test]]) if (~changed[test]).any() else None for name,z in choices.items()},changed_feature=k,affected=['C2']+(['C3'] if 'C2' in refs(e3) or k in refs(e3) else []),selected=chosen,repair_observations=len(reveal),shadow_n=len(val),actual_changed=int(changed.sum()),truth_changed=int(np.sum(target3!=y3)))
 out=dict(seed=seed,condition=condition,partial=p,library=lib,repair=repair,policy_adapter='partial observations; heuristic mapping of score names, not exact policy transfer')
 if detail:out.update(raw=raw.tolist(),audit=audit.tolist(),queried=obs.tolist(),partial_mask=learned.tolist(),truth=truth.tolist(),train2=train2.tolist(),train3=train3.tolist(),test=test.tolist(),target2=target2.tolist(),target3=target3.tolist(),c2=m2.tolist(),c3=m3.tolist(),updated_c2=updated.tolist(),updated_c3=recomputed.tolist())
 return out
