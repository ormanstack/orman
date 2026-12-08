"""Real observations, pair feedback only, no Collect/Brain. NumPy only."""
import os
for k in ('OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='1'
import argparse, hashlib, json, tempfile, time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
DOMAINS=('digits','wine'); SEEDS=(9201,9202,9203); ARMS=('random','uncertainty','diversity','distance','shuffled'); STEPS=128; CHECKS=(16,32,64,128)
LIMIT='Gerçek ölçümler, ancak aynı/farklı sınıf ilişkisi araştırmacı tarafından seçildi; özellik farkı ve soru biçimi hazır. Etiketler yalnız sorgulanan çiftlere oracle geri bildirimi verir; test etiketleri değerlendirme içindir. Sınıf keşfi, doğal dil anlama, nedensellik veya otonom soru üretimi kanıtı değildir. Seed tekrarları aynı iki veri kümesinde; yazar/üretim partisi kimliği yok; yalnız örnek/aynı özellik ayrımı. Sınıf dengesi ağırlığı sorgulanan örneklerden; aktif örnekleme dağılımı değiştirir, olasılıklar kalibre kabul edilmez. Test sonuçları sorgu seçimine geri verilmez.'
def emit(k,**v):print(k+' '+json.dumps(v,ensure_ascii=False,allow_nan=False),flush=True)
def save(path,obj):
 p=Path(path);p.parent.mkdir(parents=True,exist_ok=True);fd,tmp=tempfile.mkstemp(dir=p.parent)
 try:
  with os.fdopen(fd,'w',encoding='utf8') as f:json.dump(obj,f,ensure_ascii=False,allow_nan=False,indent=2)
  os.replace(tmp,p)
 finally:Path(tmp).unlink(missing_ok=True)
def sha(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def make_pairs(ids,rng,cap=6000):
 a,b=np.triu_indices(len(ids),1);ix=rng.choice(len(a),min(cap,len(a)),replace=False);return np.stack((ids[a[ix]],ids[b[ix]]),1)
def setup(domain,seed):
 p=ROOT/(domain+'.json');d=json.loads(p.read_text());x=np.array(d['x'],dtype=np.float64);y=np.array(d['y'],dtype=np.int64)
 _,group=np.unique(x,axis=0,return_inverse=True);rng=np.random.default_rng(seed);g=rng.permutation(group.max()+1);test=np.flatnonzero(np.isin(group,g[:len(g)//3]));pool=np.flatnonzero(~np.isin(group,g[:len(g)//3]));assert not set(group[test])&set(group[pool]);
 scale=x[pool].std(0);scale[scale<1e-8]=1;xx=(x-x[pool].mean(0))/scale
 a=make_pairs(pool,rng);b=make_pairs(test,rng);assert not set(a.ravel())&set(b.ravel());
 feat=lambda pairs:np.minimum(np.abs(xx[pairs[:,0]]-xx[pairs[:,1]]),8.)/np.sqrt(x.shape[1])
 return feat(a),feat(b),a,b,y,dict(source=d['source'],source_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),pool_count=len(pool),test_count=len(test),pool_pairs=len(a),test_pairs=len(b),pool_indices=pool.tolist(),test_indices=test.tolist(),pool_pair_sha256=sha(a),test_pair_sha256=sha(b),feature_dimension=x.shape[1])
def prob(x,w):return 1/(1+np.exp(-np.clip(x@w[:-1]+w[-1],-35,35)))
def fit(x,y):
 w=np.zeros(x.shape[1]+1);weights=np.where(y==1,0.5/max(1,int(y.sum())),0.5/max(1,int((1-y).sum())));weights/=weights.sum()
 if len(np.unique(y))<2:w[-1]=np.log((y.sum()+1)/(len(y)-y.sum()+1));return w
 for _ in range(120):
  e=(prob(x,w)-y)*weights;w[:-1]-=1.0*(x.T@e+0.025*w[:-1]);w[-1]-=e.sum()
 return w
def score(p,y):
 a=p>=.5;pos=y==1;neg=~pos;tp=int((a&pos).sum());tn=int((~a&neg).sum());n1=int(pos.sum());n0=int(neg.sum());assert n1 and n0
 return dict(exact=tp+tn,total=len(y),balanced_accuracy=(tp/n1+tn/n0)/2,accuracy=(tp+tn)/len(y),tp=tp,tn=tn,positive=n1,negative=n0,brier=float(((p-y)**2).mean()))
def run_arm(arm,seed,px,tx,pp,tp,y):
 rng=np.random.default_rng(seed+101);order=rng.permutation(len(px));chosen=list(map(int,order[:16]));mask=np.zeros(len(px),bool);mask[chosen]=True;shuf=np.random.default_rng(seed+202);near=np.full(len(px),np.inf);queried=[];models={};
 def feedback(ids):return (y[pp[ids,0]]==y[pp[ids,1]]).astype(np.int64)
 queried.extend(feedback(chosen).tolist());base=arm=='distance';X=px.mean(1,keepdims=True) if base else px;T=tx.mean(1,keepdims=True) if base else tx
 def update_near(ids):
  for i in ids:np.minimum(near,((px-px[i])**2).sum(1),out=near)
 if arm=='diversity':update_near(chosen)
 while True:
  labels=np.array(queried);learn=shuf.permutation(labels) if arm=='shuffled' else labels;w=fit(X[chosen],learn)
  if len(chosen) in CHECKS:models[len(chosen)]=w.copy();emit('LAB_PROGRESS',step=len(chosen),steps=STEPS,loss=None,diagnostic=True)
  if len(chosen)==STEPS:break
  if arm in ('random','distance','shuffled'):ids=order[len(chosen):len(chosen)+8].tolist()
  elif arm=='uncertainty':
   u=np.abs(prob(X,w)-.5);u[mask]=np.inf;ids=np.argsort(u,kind='stable')[:8].tolist()
  else:
   ids=[]
   for _ in range(8):
    q=near.copy();q[mask]=-np.inf;i=int(q.argmax());ids.append(i);mask[i]=True;update_near([i])
  mask[ids]=True;chosen.extend(ids);queried.extend(feedback(ids).tolist())
 assert len(set(chosen))==STEPS
 test_y=(y[tp[:,0]]==y[tp[:,1]]).astype(np.int64);metrics={str(k):score(prob(T,w),test_y) for k,w in models.items()}
 return dict(metrics=metrics,queries=[{'pair_index':i,'rows':pp[i].tolist(),'same':v} for i,v in zip(chosen,queried)],positive_queries=sum(queried),weights={str(k):w.tolist() for k,w in models.items()},tests={'novel':{'groups':{'all':{'exact':metrics[str(STEPS)]['exact'],'total':len(test_y)}}}})
def run(output,seeds=SEEDS,domains=DOMAINS):
 start=time.monotonic();total=len(seeds)*len(domains)*len(ARMS);r=dict(state='running',display_name='Merakın İlk Adımı',version='experience-discovery-1',config=dict(seeds=seeds,domains=domains,arms=ARMS,query_budget=STEPS,checkpoints=CHECKS,limitations=LIMIT),datasets={},runs=[],failed_runs=0,collect_reads=0,collect_writes=0,brain_writes=0,completed_runs=0,actual_queries_completed=0)
 save(output,r);emit('LAB_ELI5',text='Gerçek gözlemlerden hangi örneklerin birbirine benzediğini az sayıda soruyla öğrenmeye çalışıyoruz.')
 for domain in domains:
  for seed in seeds:
   px,tx,pp,tp,y,audit=setup(domain,seed);r['datasets'][f'{domain}-{seed}']=audit
   for arm in ARMS:
    t=time.monotonic();i=len(r['runs'])+1;emit('LAB_RUN',index=i,total=total,method=arm,seed=seed,domain=domain,guided=False,label=f'{domain} · {arm}')
    try:row=dict(status='complete',**run_arm(arm,seed,px,tx,pp,tp,y));r['actual_queries_completed']+=len(row['queries'])
    except Exception as e:row=dict(status='failed',error=f'{type(e).__name__}: {e}');r['failed_runs']+=1
    row.update(domain=domain,seed=seed,arm=arm,method=arm,seconds=time.monotonic()-t);r['runs'].append(row);r['completed_runs']=i;save(output,r);emit('LAB_SAVED')
 r['summary']={d:{a:{str(k):{'mean_balanced_accuracy':float(np.mean([v['metrics'][str(k)]['balanced_accuracy'] for v in r['runs'] if v['domain']==d and v['arm']==a and v['status']=='complete'])),'n':sum(v['domain']==d and v['arm']==a and v['status']=='complete' for v in r['runs'])} for k in CHECKS} for a in ARMS if any(v['domain']==d and v['arm']==a and v['status']=='complete' for v in r['runs'])} for d in domains}
 r.update(state='complete',seconds=time.monotonic()-start);save(output,r);emit('LAB_SAVED');return r
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('model',choices=['fresh']);p.add_argument('--steps',type=int,default=STEPS);p.add_argument('--output',required=True);a=p.parse_args();assert a.steps==STEPS;run(a.output)
