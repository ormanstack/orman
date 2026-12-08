"""Open dictionary: fixed initial anchors, unknown rejection and budgeted new labels."""
import experience as e
import numpy as np
import argparse, hashlib, json, time
from pathlib import Path
ROOT=Path(__file__).resolve().parent
DOMAINS=('digits','wine'); SEEDS=(9501,9502,9503,9504,9505)
ARMS=('random','novelty','margin','mixed'); CHECKS=(0,4,8,16,32); STEPS=32; ANCHORS=4
LIMIT='Oracle başlangıç sınıflarını ve dengeli çapaları seçer; saklı sınıf adları öğreniciye verilmez. Oracle yalnız seçilen örneğin etiketini döndürür. Kategori keşfi burada yeni etiket isteme ve kullanmadır, etiketsiz kategori icat etme değil. Özellikler hazır, metin veya doğal anlam öğrenme ölçülmez. Aynı iki veri kaynağı, yazar/parti kimliği yok. Eşik ilk çapaların kendi sınıflarındaki en yakın komşu uzaklığının %90 yüzdeliği, sabit ve kalibre olasılık değil. Sınıf sayısı öğreniciye verilmez. Test yalnız değerlendirme; sonuçlar sorgu seçimine dönmez. Seed tekrarları betimseldir.'
def dist(a,b):return np.maximum((a*a).sum(1)[:,None]+(b*b).sum(1)[None,:]-2*a@b.T,0)
def setup(domain,seed):
 p=ROOT/(domain+'.json'); d=json.loads(p.read_text()); x=np.array(d['x'],float); y=np.array(d['y'],int); rng=np.random.default_rng(seed)
 _,g=np.unique(x,axis=0,return_inverse=True); classes=np.unique(y); pool=[];test=[]
 for c in classes:
  cg=rng.permutation(np.unique(g[y==c])); cut=max(1,len(cg)//3);test.extend(np.flatnonzero(np.isin(g,cg[:cut])));pool.extend(np.flatnonzero(np.isin(g,cg[cut:])))
 pool=np.array(sorted(pool));test=np.array(sorted(test));assert len(pool)+len(test)==len(x) and not set(g[pool])&set(g[test]);assert len(np.unique(np.r_[pool,test]))==len(x)
 scale=x[pool].std(0);scale[scale<1e-8]=1;xx=(x-x[pool].mean(0))/scale; xp=xx[pool];xt=xx[test];yp=y[pool];yt=y[test]
 hidden=np.sort(rng.choice(classes,2 if domain=='digits' else 1,replace=False));known=np.setdiff1d(classes,hidden); ids=np.concatenate([rng.choice(np.flatnonzero(yp==c),ANCHORS,replace=False) for c in known]); labels=yp[ids].copy()
 pp=dist(xp,xp);tt=dist(xt,xp); aa=pp[np.ix_(ids,ids)].copy();aa[labels[:,None]!=labels[None,:]]=np.inf;np.fill_diagonal(aa,np.inf);threshold=max(1e-12,float(np.quantile(aa.min(1),.9)))
 audit=dict(source=d['source'],source_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),pool_indices=pool.tolist(),test_indices=test.tolist(),initial_anchor_indices=pool[ids].tolist(),initial_anchor_labels=labels.tolist(),initial_known=known.tolist(),withheld_classes=hidden.tolist(),threshold_squared_distance=threshold)
 return pp,tt,yp,yt,pool,ids,labels,known,hidden,threshold,audit

def predictions(d,ids,labels,threshold):
 x=d[:,ids]; best=x.argmin(1); near=x[np.arange(len(x)),best]; closed=labels[best]; opened=np.where(near>threshold,-1,closed);return closed,opened,near

def macro(pred,y,classes):
 return float(np.mean([np.mean(pred[y==c]==c) for c in classes])) if len(classes) else None

def evaluate(tt,yt,ids,labels,initial_known,initial_hidden,threshold):
 closed,opened,_=predictions(tt,ids,labels,threshold);seen=np.unique(labels); unseen=~np.isin(yt,seen);known=~unseen;target=np.where(unseen,-1,yt); classes=np.unique(yt); discovered=np.intersect1d(seen,initial_hidden)
 return dict(discovered_count=len(discovered),discovered_classes=discovered.tolist(),known_classes=seen.tolist(),closed_macro=macro(closed,yt,classes),open_macro=macro(opened,yt,classes),open_target_macro=macro(opened,target,np.unique(target)),initial_known_macro=macro(opened,yt,initial_known),initial_hidden_macro=macro(opened,yt,initial_hidden),unknown_recall=float(np.mean(opened[unseen]==-1)) if unseen.any() else None,known_false_rejection=float(np.mean(opened[known]==-1)) if known.any() else None,unknown_count=int(unseen.sum()),known_count=int(known.sum()),exact=int((opened==target).sum()),total=len(yt),open_predictions=opened.tolist(),closed_predictions=closed.tolist())

def arm_run(arm,seed,pp,tt,oracle,yt,pool,initial_ids,initial_labels,known,hidden,threshold):
 ids=initial_ids.copy();labels=initial_labels.copy(); used=np.zeros(len(pool),bool);used[ids]=True; rng=np.random.default_rng(seed+100); order=rng.permutation(len(pool));queries=[];metrics={}
 for step in range(STEPS+1):
  if step in CHECKS:
   metrics[str(step)]=evaluate(tt,yt,ids,labels,known,hidden,threshold)
   e.emit('LAB_PROGRESS',step=step,steps=STEPS,loss=None,diagnostic=True)
  if step==STEPS:break
  policy=('novelty' if step%2==0 else 'margin') if arm=='mixed' else arm
  if policy=='random':idx=int(order[~used[order]][0])
  else:
   d=pp[:,ids];near=d.min(1)
   if policy=='novelty':utility=near.copy()
   else:
    byclass=np.stack([d[:,labels==c].min(1) for c in np.unique(labels)],1); s=np.sort(byclass,axis=1);utility=-(s[:,1]-s[:,0])/np.maximum(s[:,1],1e-12) if s.shape[1]>1 else near.copy()
   utility[used]=-np.inf;idx=int(utility.argmax())
  assert not used[idx]; used[idx]=True;label=int(oracle[idx]);new=label not in labels;ids=np.append(ids,idx);labels=np.append(labels,label);queries.append(dict(step=step+1,index=int(pool[idx]),label=label,new_class=bool(new),policy=policy))
 assert len(queries)==STEPS and len(np.unique(ids))==len(ids)
 final=metrics[str(STEPS)];return dict(metrics=metrics,queries=queries,tests={'novel':{'groups':{'open_target':{'exact':final['exact'],'total':final['total']}}}})

def run(output):
 start=time.monotonic();total=len(DOMAINS)*len(SEEDS)*len(ARMS);r=dict(state='running',display_name='Bilinmeyenin Kapısı',version='open-dictionary-smoke-1',config=dict(domains=DOMAINS,seeds=SEEDS,arms=ARMS,checkpoints=CHECKS,initial_anchors_per_known_class=ANCHORS,query_budget=STEPS,limitations=LIMIT),datasets={},runs=[],failed_runs=0,completed_runs=0,collect_reads=0,collect_writes=0,brain_writes=0)
 e.save(output,r);e.emit('LAB_ELI5',text='Orman bazı kategorileri hiç bilmiyor. Bilmediğini fark edip doğru örnekleri sorarak sözlüğünü genişletebilir mi?')
 for domain in DOMAINS:
  for seed in SEEDS:
   *args,audit=setup(domain,seed);r['datasets'][f'{domain}-{seed}']=audit
   for arm in ARMS:
    i=len(r['runs'])+1;t=time.monotonic();e.emit('LAB_RUN',index=i,total=total,method=arm,seed=seed,domain=domain,guided=False,label=f'{domain} · {arm}')
    try:row=dict(status='complete',**arm_run(arm,seed,*args))
    except Exception as ex:row=dict(status='failed',error=f'{type(ex).__name__}: {ex}');r['failed_runs']+=1
    row.update(domain=domain,seed=seed,arm=arm,method=arm,seconds=time.monotonic()-t);r['runs'].append(row);r['completed_runs']=i;e.save(output,r);e.emit('LAB_SAVED')
 keys=('discovered_count','closed_macro','open_macro','open_target_macro','initial_known_macro','initial_hidden_macro','unknown_recall','known_false_rejection')
 r['summary']={d:{a:{str(k):{m:dict(mean=float(np.mean(v)) if v else None,n=len(v),seed_values=v) for m in keys if (v:=[q['metrics'][str(k)][m] for q in r['runs'] if q['status']=='complete' and q['domain']==d and q['arm']==a and q['metrics'][str(k)][m] is not None]) or True} for k in CHECKS} for a in ARMS} for d in DOMAINS}
 r.update(state='complete' if not r['failed_runs'] else 'partial',seconds=time.monotonic()-start);e.save(output,r);e.emit('LAB_SAVED');return r
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('model',choices=['fresh']);p.add_argument('--steps',type=int,default=STEPS);p.add_argument('--output',required=True);a=p.parse_args();assert a.steps==STEPS;run(a.output)
