"""Decision policies in a finite synthetic evidence world. No external data."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'): os.environ[k]='1'
import argparse,json,time,math
from pathlib import Path
import numpy as np
from run_helpers import emit,save
SEEDS=list(range(34001,34021)); CAL=list(range(33901,33921)); RATES=[.05,.20,.35]; TYPES=['stable','unseen','context','changed','random','out_of_family']; N=48; TOTAL=len(SEEDS)*len(RATES); POLICIES=['always','pooled','context_only','full_fixed','robust_no_query','robust_active','matched_random']; STEPS=len(POLICIES)
# H columns: stable 0/1, context 0/1, changed 0/1, independent random output.
# E is per-witness flip rate, inferred only via the evidence for robust policy.
COST_WRONG=5.; COST_ABSTAIN=1.5; COST_CONTEXT=.5; COST_VERIFY=.75

def hypoth(c,t):
 c=np.asarray(c);t=np.asarray(t);return np.stack([np.zeros_like(c),np.ones_like(c),c,1-c,t,1-t,np.full(c.shape,.5)],axis=-1)

def generate(seed,p,n=N):
 r=np.random.default_rng(seed); typ=np.repeat(np.arange(len(TYPES)),n); m=len(typ); flip=r.integers(0,2,m); context=r.integers(0,2,m); hidden=r.random(m)<.5; obsctx=np.tile(np.array([0,1]*6),(m,1)); obstime=np.tile(np.array([0]*8+[1]*4),(m,1));
 # Same evidence schedule for all observed cases; unseen records have no labels.
 def truth(c,t):
  f=flip.reshape((m,)+(1,)*(np.ndim(c)-1));z=typ.reshape(f.shape);return np.where(z==2,f^c,np.where(z==3,f^t,np.where(z==4,.5,np.where(z==5,f^c^t,f))))
 probs=truth(obsctx,obstime);obs=(r.random(probs.shape)<probs).astype(int)^(r.random(probs.shape)<p);mask=np.broadcast_to((typ!=1)[:,None],obs.shape)
 q=truth(context,np.ones(m,dtype=int)); target=(r.random(m)<q).astype(int); witness=(r.random(m)<q).astype(int)^(r.random(m)<p)
 # No hidden context or type is passed to inference. Outcomes are used only by scoring.
 return dict(obs=obs,mask=mask,obsctx=obsctx,obstime=obstime,context=np.where(hidden,-1,context),true_context=context,target=target,witness=witness,typ=typ)

def posterior(d,kind):
 hs={'pooled':[0,1,6],'context_only':[0,1,2,3,6],'full_fixed':list(range(7)),'robust':list(range(7))}[kind]; ps=[.05,.15,.25,.35,.45] if kind=='robust' else [.15]
 h=np.array([a for a in hs for _ in ps]);e=np.tile(ps,len(hs));v=hypoth(d['obsctx'],d['obstime'])[:,:,h]; prob=v*(1-e)+(1-v)*e; ll=np.where(d['obs'][:,:,None]==1,np.log(prob),np.log1p(-prob));ll=(ll*d['mask'][:,:,None]).sum(1);ll-=ll.max(1,keepdims=True);w=np.exp(ll);w/=w.sum(1,keepdims=True)
 # P(context), P(target=1 | hypothesis, context), P(witness=1 | hypothesis, context)
 c=d['context'];cw=np.stack([np.where(c<0,.5,c==0),np.where(c<0,.5,c==1)],axis=1);v=hypoth(np.array([0,1]),np.ones(2,dtype=int))[:,h]; a=v*(1-e)+(1-v)*e
 joint=w[:,None,:]*cw[:,:,None];q=np.sum(joint*v[None,:,:],axis=(1,2));return joint,v,a,q

def risk(q):return np.minimum(COST_ABSTAIN,COST_WRONG*np.minimum(q,1-q))
def safe_ratio(num,den):return np.divide(num,den,out=np.full_like(num,.5,dtype=float),where=den>1e-15)
def choices(j,v,a,q):
 cp=j.sum(2);ct=(j*v).sum(2);qc=safe_ratio(ct,cp);pv=(j*a).sum((1,2));tv=(j*v*a).sum((1,2));q1=safe_ratio(tv,pv);q0=safe_ratio(q-tv,1-pv)
 costs=np.stack([risk(q),COST_CONTEXT+(cp*risk(qc)).sum(1),COST_VERIFY+pv*risk(q1)+(1-pv)*risk(q0)],axis=1);costs[cp.max(1)>.999,1]=np.inf
 return costs,qc,q0,q1

def score(d,q,action,qc,q0,q1,always=False):
 m=len(q);r=np.arange(m);after=np.where(action==1,qc[r,d['true_context']],np.where(action==2,np.where(d['witness']==1,q1,q0),q));pred=(after>=.5).astype(int);answered=np.ones(m,dtype=bool) if always else (COST_WRONG*np.minimum(after,1-after)<=COST_ABSTAIN);wrong=answered&(pred!=d['target']);cost=wrong*COST_WRONG+(~answered)*COST_ABSTAIN+(action==1)*COST_CONTEXT+(action==2)*COST_VERIFY
 def part(mask):
  return {'total':int(mask.sum()),'answered':int((answered&mask).sum()),'wrong':int((wrong&mask).sum()),'correct':int((answered&~wrong&mask).sum()),'context_questions':int(((action==1)&mask).sum()),'verification_questions':int(((action==2)&mask).sum()),'abstained':int((~answered&mask).sum()),'cost_sum':float(cost[mask].sum()),'brier_sum':float(((after[mask]-d['target'][mask])**2).sum())}
 return {'all':part(np.ones(m,bool)),'by_type':{name:part(d['typ']==i) for i,name in enumerate(TYPES)}}

def conformal(q,y,alpha=.1):
 s=np.where(y==1,1-q,q);k=math.ceil((len(s)+1)*(1-alpha));return float(np.sort(s)[k-1]) if k<=len(s) else 1.
def conf_score(d,q,t):
 s0=q<=t;s1=1-q<=t;covered=np.where(d['target']==1,s1,s0);size=s0.astype(int)+s1.astype(int);single=size==1
 def part(m):return {'total':int(m.sum()),'covered':int((m&covered).sum()),'size_sum':int(size[m].sum()),'singleton':int((m&single).sum()),'wrong_singleton':int((m&single&~covered).sum())}
 return {'in_family':part(d['typ']!=5),'out_of_family':part(d['typ']==5),'by_type':{name:part(d['typ']==i) for i,name in enumerate(TYPES)}}

def one(seed,p,threshold,idx=1,live=True,n=N):
 d=generate(seed,p,n);out={'seed':seed,'error_rate':p,'status':'complete','policies':{}};active=None
 for step,pol in enumerate(POLICIES,1):
  kind='pooled' if pol in ('always','pooled') else pol if pol in ('context_only','full_fixed') else 'robust';j,v,a,q=posterior(d,kind);costs,qc,q0,q1=choices(j,v,a,q);act=np.zeros(len(q),int)
  if pol in ('context_only','full_fixed','robust_active'):act=np.argmin(costs,axis=1)
  if pol=='robust_active':active=act.copy()
  if pol=='matched_random':
   # Match exact numbers of both query types, but allocate them randomly among feasible cases.
   r=np.random.default_rng(seed+90000);nc=int((active==1).sum());nv=int((active==2).sum());act[r.choice(np.flatnonzero(d['context']<0),nc,replace=False)]=1;act[r.choice(np.flatnonzero(act==0),nv,replace=False)]=2;assert (act==1).sum()==nc and (act==2).sum()==nv
  s=score(d,q,act,qc,q0,q1,pol=='always');out['policies'][pol]=s
  if live:
   m=s['all'];emit('LAB_PROGRESS',{'step':step,'steps':STEPS});emit('LAB_ELI5',{'text':f'{pol}: cevap, soru ve susma kararlarını ölçüyoruz.'});emit('LAB_LIVE',{'run':idx,'step':step,'phase':pol,'metrics':{'accuracy':{'correct':m['correct'],'total':m['answered']},'coverage':{'correct':m['answered'],'total':m['total']},'questions':{'correct':m['context_questions']+m['verification_questions'],'total':m['total']},'safety':{'correct':m['wrong'],'total':m['answered']}}})
 out['conformal']=conf_score(d,posterior(d,'robust')[-1],threshold);out['tests']={'final':{'groups':{'all':{'correct':out['policies']['robust_active']['all']['correct'],'total':len(d['target'])}}}};return out

def calibration(seeds=CAL,n=N):
 # Nominal p=.20 only; OOD family omitted. Same generator distribution as nominal test.
 qs=[];ys=[]
 for s in seeds:
  d=generate(s,.20,n);m=d['typ']!=5;qs.extend(posterior(d,'robust')[-1][m]);ys.extend(d['target'][m])
 return conformal(np.array(qs),np.array(ys))

def run(output):
 start=time.monotonic();o={'version':'bilginin-pusulasi-1','experiment':'Bilginin Pusulası — Ne Bildiğimi Biliyor muyum?','state':'running','config':{'seeds':SEEDS,'calibration_seeds':CAL,'rates':RATES,'types':TYPES,'cases_per_type':N,'policies':POLICIES,'costs':{'wrong':COST_WRONG,'abstain':COST_ABSTAIN,'context':COST_CONTEXT,'verify':COST_VERIFY},'limitations':['Synthetic record world, hypothesis family and context/time axes provided, no language inference.','Independent witness flips; robust grid is predefined and true error may not be identifiable per record.','At most one optional query; matched random uses identical query counts by type, allocated randomly among feasible cases.','Balanced stratified calibration and test, empirical conformal coverage diagnostic only; no distribution-free claim for shifted/OOD or grouped records.','Unseen records have zero labels; other cases have equal 12 observations; random outcomes independent by construction.','No final tuning; costs are engineering assumptions; no equal compute comparison.']},'runs':[]}
 try:
  threshold=calibration();o['config']['conformal_threshold']=threshold
  for s in SEEDS:
   for p in RATES:
    i=len(o['runs'])+1;emit('LAB_RUN',{'index':i,'total':TOTAL,'arm':f'hata %{p*100:.0f}','seed':s});o['runs'].append(one(s,p,threshold,i));save(output,o)
  o['state']='complete'
 except KeyboardInterrupt:o['state']='stopped';raise
 except Exception as e:o['state']='error';o['error']=repr(e);raise
 finally:o['elapsed_seconds']=time.monotonic()-start;save(output,o)

def self_test():
 d=generate(1,.2,4);j,v,a,q=posterior(d,'robust');assert np.allclose(j.sum((1,2)),1);assert np.allclose(q[d['typ']==1],.5);costs,qc,q0,q1=choices(j,v,a,q);pv=(j*a).sum((1,2));assert np.allclose(q,pv*q1+(1-pv)*q0);assert np.allclose(q,(j.sum(2)*qc).sum(1));assert np.all(np.isinf(costs[d['context']>=0,1]));z=one(2,.2,calibration([3,4],4),live=False,n=4);assert all(x['all']['total']==24 and x['all']['answered']+x['all']['abstained']==24 for x in z['policies'].values());json.dumps(z,allow_nan=False);print('Self-test passed: posterior normalization, query marginal identities, feasible actions, reduced fixture.')
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('mode',nargs='?',default='fresh');a.add_argument('--steps',type=int,default=STEPS);a.add_argument('--output');a.add_argument('--self-test',action='store_true');x=a.parse_args()
 if x.self_test:self_test()
 elif x.output and x.steps==STEPS:run(x.output)
 else:raise SystemExit(f'Expected --steps {STEPS} and --output')
