"""Controlled source drift, identical observation and trusted-audit budgets."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import argparse,json,itertools,math,time
import numpy as np
from run_helpers import emit,save
X=np.array(list(itertools.product((0,1),repeat=8)),dtype=np.int8)
base=[X[:,i] for i in range(8)]+[X[:,i]^X[:,j] for i,j in itertools.combinations(range(8),2)]+[X[:,i]&X[:,j] for i,j in itertools.combinations(range(8),2)]
H=np.array(base+[1-a for a in base]); NH=len(H)
SCENARIOS=['stable','copy','misleading','drift','staggered','copy-switch']; SEEDS=range(81000,81064)
ARMS=['static','cumulative','recent','change','change-active','oracle']; CHECK=[6,12,24,36,48]; TOTAL=len(SCENARIOS)*len(SEEDS); STEPS=len(ARMS)
# Bernoulli beta(1,1) integrated likelihood for a *specific* sequence (no binomial coefficient).
L=np.array([[math.lgamma(i+1)+math.lgamma(j+1)-math.lgamma(i+j+2) for j in range(65)] for i in range(65)])
def create(seed,scenario):
 r=np.random.default_rng(seed);ids=r.permutation(256); cal,pool,test=ids[:16],ids[16:64],ids[64:]; h=int(r.integers(NH)); y=H[h]; t=np.arange(-16,48);rates=np.broadcast_to([.12,.22,.18],(64,3)).copy();copy=np.zeros(64,bool); cut=int(r.integers(12,31)); cut2=int(r.integers(30,41));
 if scenario=='copy':rates[:]=[.26,.26,.12];copy[:]=True
 if scenario=='misleading':rates[:]=[.68,.68,.12];copy[:]=True
 if scenario=='drift':rates[:]=[.10,.10,.18];copy[:]=True;rates[t>=cut]=[.72,.72,.10]
 if scenario=='staggered':rates[t>=cut,0]=.78;rates[t>=cut2,2]=.62
 if scenario=='copy-switch':rates[:]=[.25,.25,.12];copy[t>=cut]=True;rates[t>=cut]=[.68,.68,.10]
 err=r.random(rates.shape)<rates;err[copy,1]=err[copy,0];obs=y[np.r_[cal,pool],None]^err
 return dict(cal=cal,pool=pool,test=test,cal_truth=y[cal],pool_truth=y[pool],truth=y[test],cal_obs=obs[:16],obs=obs[16:],rates=rates,copy=copy,cut=cut,cut2=cut2)
def weights(log):
 q=np.exp(log-np.max(log));return q/q.sum()
def trust(t,e,n,method):
 # t/e only contain audited labels plus initial trusted calibration. No switch label is visible.
 target=np.arange(n); k=len(t)
 if method=='static':return np.tile((e[:16].sum(0)+1)/18,(n,1))
 if method=='cumulative':return np.tile((e.sum(0)+1)/(k+2),(n,1))
 if method=='recent':
  # Retrospective local time weighting; no future evidence after current checkpoint.
  a=np.exp(-np.abs(target[:,None]-t[None,:])/8.);return (1+a@e)/(2+a.sum(1,keepdims=True))
 # Each source has a prior of 1/2 no change and 1/2 one unknown break. Beta-Bernoulli posterior.
 cuts=np.arange(0,n); before=t[None,:]<cuts[:,None]; m=before.sum(1)[:,None];s=before.astype(int)@e; tot=e.sum(0);aft=tot-s;ma=k-m
 log=L[s,m-s]+L[aft,ma-aft]+math.log(.5/max(n,1)); constant=L[tot,k-tot]+math.log(.5)
 logs=np.concatenate([constant[None,:],log],axis=0);w=np.exp(logs-logs.max(0));w/=w.sum(0)
 rate0=(tot+1)/(k+2);pre=(s+1)/(m+2);post=(aft+1)/(ma+2)
 return w[0]*rate0+np.where(target[:,None,None]<cuts[None,:,None],pre[None,:,:],post[None,:,:]).__mul__(w[None,1:,:]).sum(1)
def calc(x,n,audits,method):
 idx=np.array(audits,dtype=int);t=np.r_[np.arange(-16,0),idx];e=np.concatenate([x['cal_obs']!=x['cal_truth'][:,None],x['obs'][idx]!=x['pool_truth'][idx,None]],axis=0).astype(int)
 if method=='oracle':rates=x['rates'][16:16+n];copies=x['copy'][16:16+n]
 else:
  rates=trust(t,e,n,'change' if method=='change-active' else method); rates=np.clip(rates,.02,.98)
  # Agreement above independence prediction is a heuristic, not proof of copying.
  a=x['cal_obs'][:,0]==x['cal_obs'][:,1];b=x['obs'][:n,0]==x['obs'][:n,1]; calrate=(e[:16].sum(0)+1)/18;ex=calrate[0]*calrate[1]+(1-calrate[0])*(1-calrate[1]);static=(a.mean()-ex)>.12
  if method in ('static','cumulative'):copies=np.full(n,static)
  else:
   obs=np.r_[a,b];dt=np.arange(-16,n);local=np.exp(-np.abs(np.arange(n)[:,None]-dt[None,:])/6.);agree=(local@obs)/local.sum(1);expected=rates[:,0]*rates[:,1]+(1-rates[:,0])*(1-rates[:,1]);copies=(agree-expected)>.12
 # Same stream for everyone; audited item used once as trusted truth, never double-counted.
 ph=H[:,x['pool'][:n]];obs=x['obs'][:n];ll=np.log(np.where(ph[:,:,None]==obs[None,:,:],1-rates[None,:,:],rates[None,:,:]));ll[:,copies,1]=0
 scores=ll.sum(2)
 if len(idx):scores[:,idx]=np.where(ph[:,idx]==x['pool_truth'][idx],0.,-1e6)
 p=weights(scores.sum(1));return p,rates,copies

def evaluate(x,method,seed):
 rng=np.random.default_rng(seed);audits=[];rows=[];p=np.full(NH,1/NH)
 for n in range(6,49,6):
  p,r,c=calc(x,n,audits,method)
  # Every method spends exactly one trusted audit per six input triples. Same candidate window.
  candidates=np.arange(n-6,n)
  if method=='change-active':
   pred=p@H[:,x['pool'][candidates]]; disagreement=(x['obs'][candidates].min(1)!=x['obs'][candidates].max(1)); # uncertainty + new evidence contradicting inferred label
   surprise=np.mean(np.abs(x['obs'][candidates]-pred[:,None]),axis=1)
   score=pred*(1-pred)+.2*disagreement+.15*surprise; chosen=int(candidates[np.argmax(score+rng.random(6)*1e-8)])
  else:chosen=int(rng.choice(candidates))
  audits.append(chosen);p,r,c=calc(x,n,audits,method)
  if n in CHECK:
   prob=p@H[:,x['test']];y=x['truth'];pred=(prob>=.5).astype(int);conf=np.maximum(prob,1-prob);mask=conf>=.9;ok=pred==y
   rows.append(dict(budget=n,source_calls=n*3,audit_calls=len(audits),correct=int(ok.sum()),total=len(y),selected_total=int(mask.sum()),selected_correct=int((mask&ok).sum()),brier=float(np.mean((prob-y)**2)),rate_mae=float(np.mean(np.abs(r-x['rates'][16:16+n]))),copy_correct=int((c==x['copy'][16:16+n]).sum()),copy_total=n,predictions=pred.tolist(),probabilities=prob.tolist(),estimated_rates=r[-1].tolist()))
 return dict(audits=audits,rows=rows)
def validate(x,a):
 assert not(set(x['test'])&set(np.r_[x['cal'],x['pool']])) and not(set(x['cal'])&set(x['pool']))
 assert len(a['audits'])==8 and all(6*i<=q<6*(i+1) for i,q in enumerate(a['audits']))
 for row in a['rows']:
  p=np.asarray(row['probabilities']);y=x['truth'];v=np.asarray(row['predictions']);m=np.maximum(p,1-p)>=.9;assert np.array_equal(v,p>=.5) and row['correct']==int((v==y).sum()) and row['selected_total']==int(m.sum()) and row['selected_correct']==int((m&(v==y)).sum()) and np.isclose(row['brier'],np.mean((p-y)**2))
  assert row['source_calls']==3*row['budget'] and row['audit_calls']==row['budget']//6

def one(seed,scenario,index=1,live=False):
 x=create(seed,scenario);result=dict(seed=seed,scenario=scenario,arm=scenario,status='complete',data={k:v.tolist() if isinstance(v,np.ndarray) else v for k,v in x.items()},arms={})
 if live:emit('LAB_RUN',dict(index=index,total=TOTAL,arm=scenario,seed=seed))
 for j,a in enumerate(ARMS,1):
  z=evaluate(x,a,seed+901);validate(x,z);result['arms'][a]=z
  if live:emit('LAB_PROGRESS',dict(step=j,steps=STEPS))
 row=result['arms']['change-active']['rows'][-1];b=result['arms']['static']['rows'][-1];result['tests']=dict(near=dict(groups=dict(all=dict(exact=row['correct'],total=row['total']))))
 if live:emit('LAB_LIVE',dict(run=index,step=STEPS,phase='final',metrics={k:dict(correct=c,total=t) for k,c,t in [('new',row['correct'],row['total']),('static',b['correct'],b['total']),('copy',row['copy_correct'],row['copy_total']),('falseaccept',row['selected_total']-row['selected_correct'],row['selected_total'])] if t}))
 return result

def run(path,plan=None,live=True):
 t=time.monotonic();r=dict(version='kaynagin-degisen-guveni-1',experiment='Kaynağın Değişen Güveni',display_name='Kaynağın Değişen Güveni',state='running',config=dict(seeds=list(SEEDS),scenarios=SCENARIOS,arms=ARMS,deadline_seconds=None,limitations=['Sentetik ikili kural bankası; doğru kural bankada. Her yöntem aynı 16 temiz kalibrasyon etiketi ve 48 kaynak üçlüsü, her altı turda bir temiz denetim etiketi alır. 48 kalibrasyon kaynak çağrısı + 16 temiz etiket + 144 yeni kaynak çağrısı + 8 temiz audit etiketi. Audit her yöntemde aynı sayıda, farklı seçim olabilir.','Oracle gerçek zamanlı kaynak hata oranı ve kopya durumunu bilir. Öğreniciler gerçek değişim zamanlarını, oranları ve kopya durumunu görmez; olası bağımlı çiftin 0/1 olduğu tasarıma verilmiştir. Tek değişim varsayımı, bağımlılık sezgisi ve plug-in oranlar yaklaşık; güven garantisi yok.','Kararların final etiketleri yalnız değerlendiricide. Tam eşit zaman/bellek bütçesi yok. Doğal Türkçe, güvenilir insan öğretmen ya da açık dünya kanıtı değil.']),runs=[])
 try:
  for i,(seed,s) in enumerate(plan if plan is not None else itertools.product(SEEDS,SCENARIOS),1):
   r['runs'].append(one(seed,s,i,live));
   if i%32==0:save(path,r)
  r['state']='complete'
 except BaseException as exc:r['state']='error';r['error']=repr(exc);raise
 finally:r['elapsed_seconds']=time.monotonic()-t;save(path,r)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('mode',nargs='?',default='fresh');p.add_argument('--steps',type=int,default=STEPS);p.add_argument('--output');p.add_argument('--self-test',action='store_true');a=p.parse_args()
 if a.self_test:
  import tempfile
  with tempfile.TemporaryDirectory() as tmp:run(os.path.join(tmp,'report.json'),[(123+i,s) for i,s in enumerate(SCENARIOS)],False);r=json.load(open(os.path.join(tmp,'report.json')));assert r['state']=='complete' and len(r['runs'])==6;print('6 worlds, 36 arms, 180 checkpoints; passed')
 elif a.output and a.steps==STEPS:run(a.output)
 else:raise SystemExit('Expected --steps 6 --output path')
