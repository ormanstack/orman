"""Independent evidence reliability experiment, explicit audited cost and source drift."""
import numpy as np
import itertools as it
X=np.array(list(it.product((0,1),repeat=8)),np.int8)
# Includes main effects, XOR and conjunction, negation. True rule in bank here.
base=[X[:,i] for i in range(8)]+[X[:,i]^X[:,j] for i,j in it.combinations(range(8),2)]+[X[:,i]&X[:,j] for i,j in it.combinations(range(8),2)]
H=np.array(base+[1-v for v in base]); NH=len(H)
ARMS=['blind','single','diverse','reliability','correlation','oracle']
CHECK=[4,8,16,32,48]
def e(p):p=np.clip(p,1e-12,1-1e-12);return -(p*np.log(p)+(1-p)*np.log(1-p))
def make(seed,scenario):
 rng=np.random.default_rng(seed);idx=rng.permutation(len(X));cal=idx[:16];pool=idx[16:128];test=idx[128:];h=int(rng.integers(NH));y=H[h];rates=np.array([.12,.22,.18]);groups=False
 if scenario=='copy':rates=np.array([.26,.26,.10]);groups=True
 if scenario=='misleading':rates=np.array([.68,.68,.12]);groups=True
 if scenario=='drift':rates=np.array([.10,.10,.18]);groups=True
 def noisy(indices,rr):
  errors=rng.random((len(indices),3))<rr
  if groups:errors[:,1]=errors[:,0]
  return y[indices,None]^errors
 c=noisy(cal,rates);post_rates=np.array([.68,.68,.10]) if scenario=='drift' else rates;obs=noisy(pool,post_rates);return dict(cal=cal,pool=pool,test=test,cal_truth=y[cal],cal_obs=c,truth=y[test],obs=obs,post_rates=post_rates,groups=groups)
def posterior(x,arm,seed):
 rng=np.random.default_rng(seed);w=np.full(NH,1/NH);counts=np.zeros((len(x['pool']),3),bool);rows=[];history=[];err=x['cal_obs']!=x['cal_truth'][:,None];rates=(err.sum(0)+1)/(len(err)+2);corr=float(np.mean(err[:,0]==err[:,1]) - (rates[0]*rates[1]+(1-rates[0])*(1-rates[1])));copied=corr>.12
 if arm=='oracle':rates=x['post_rates'].copy();copied=x['groups']
 if arm in ('blind','single','diverse'):rates=np.full(3,.2);copied=False
 ph=H[:,x['pool']];pt=H[:,x['test']];
 for n in range(48):
  p=w@ph;available=~counts
  if arm=='single':available[:,1:]=False
  if arm=='diverse' or arm in ('correlation','oracle') and copied:
   if arm=='diverse': available &= ~counts.any(1)[:,None]
   else:
    # Exclude repeated same-source-family evidence for the same item.
    taken=counts[:,:2].any(1);available[taken,:2]=False
  if arm in ('blind','single','diverse'):
   util=np.broadcast_to(e(p)[:,None],available.shape).copy()
  else:
   pred=rates[None,:]+p[:,None]*(1-2*rates[None,:]);util=e(pred)-e(rates)[None,:]
  if arm=='diverse':util-=.00001*counts.sum(0)[None,:]
  util+=rng.random(util.shape)*1e-9;util[~available]=-np.inf;assert np.isfinite(util).any();q,s=np.unravel_index(util.argmax(),util.shape);y=int(x['obs'][q,s]);counts[q,s]=True;w*=np.where(ph[:,q]==y,1-rates[s],rates[s]);w/=w.sum();history.append([int(q),int(s),y])
  if n+1 in CHECK:
   p=w@pt;v=(p>=.5).astype(int);c=np.maximum(p,1-p);ok=v==x['truth'];sel=c>=.9;rows.append(dict(budget=n+1,correct=int(ok.sum()),total=len(ok),predictions=v.tolist(),confidence=c.tolist(),selected_total=int(sel.sum()),selected_correct=int((ok&sel).sum()),brier=float(np.mean((p-x['truth'])**2)),probabilities=p.tolist(),unique=int(counts.any(1).sum()),source_counts=counts.sum(0).tolist()))
 return dict(history=history,rows=rows,rates=rates.tolist(),copy_detected=bool(copied),calibration_calls=48,trusted_calibration_labels=16)
def world(seed,scenario,progress=lambda x:None):
 x=make(seed,scenario);r=dict(data={k:v.tolist() if isinstance(v,np.ndarray) else v for k,v in x.items()},arms={})
 for i,a in enumerate(ARMS,1):r['arms'][a]=posterior(x,a,seed+3);progress(i)
 return r
def validate(r):
 x=r['data'];assert not set(x['cal'])&set(x['pool']) and not set(x['test'])&(set(x['cal'])|set(x['pool']))
 for a,v in r['arms'].items():
  seen=set();assert len(v['history'])==48
  for q,s,y in v['history']:assert (q,s) not in seen and y==x['obs'][q][s];seen.add((q,s))
  for row in v['rows']:
   p=np.array(row['predictions']);y=np.array(x['truth']);c=np.array(row['confidence']);sel=c>=.9;assert row['correct']==int(sum(p==y)) and row['selected_correct']==int(sum((p==y)&sel)) and row['selected_total']==int(sum(sel))
   assert np.isclose(row['brier'],np.mean((np.array(row['probabilities'])-y)**2))
