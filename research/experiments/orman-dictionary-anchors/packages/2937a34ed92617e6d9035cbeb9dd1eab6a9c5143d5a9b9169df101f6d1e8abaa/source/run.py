"""Few labeled anchors + unlabeled observations; strictly inductive test, NumPy only."""
import experience as e
import numpy as np
import argparse, hashlib, json, time
from pathlib import Path
ROOT=Path(__file__).resolve().parent
DOMAINS=('digits','wine'); SEEDS=(9401,9402,9403); BUDGETS=(1,2,4,8)
ARMS=('nearest','centroid','propagation','shuffled_propagation'); STEPS=8
LIMIT='Gerçek ölçüm veri kümeleri; kategori isimleri, kategori sayısı ve örnek seçimi oracle ile verilir. Sınıf başına eşit etiket bütçesi, hesaplama bütçeleri farklı. Graf yalnız havuz verisiyle kurulur; sınav graf dışında. Aynı veri kaynakları önceki deneylerde kullanıldı, bağımsız yeni alanlar değil. Yazar/parti kimliği yok. Üç seed betimsel; semantik sözlük, yeni kategori keşfi, doğal dil veya nedensellik ölçülmez. Karıştırılmış kontrol tüm anchor sınıflarını döngüsel yanlış etiketler.'
def distances(a,b):return np.maximum((a*a).sum(1)[:,None]+(b*b).sum(1)[None,:]-2*a@b.T,0)
def neighbors(d,k):
 ix=np.argsort(d,axis=1,kind='stable')[:,:k]; v=np.take_along_axis(d,ix,1);return ix,v
def setup(domain,seed):
 p=ROOT/(domain+'.json'); d=json.loads(p.read_text()); x=np.array(d['x'],float); y=np.array(d['y'],int); rng=np.random.default_rng(seed)
 _,g=np.unique(x,axis=0,return_inverse=True); classes=np.unique(y); pool=[]; test=[]
 # Group duplicate observations; class stratification is oracle-only.
 assert all(len(np.unique(y[g==j]))==1 for j in np.unique(g))
 for c in classes:
  cg=rng.permutation(np.unique(g[y==c])); cut=max(1,len(cg)//3);test.extend(np.flatnonzero(np.isin(g,cg[:cut])));pool.extend(np.flatnonzero(np.isin(g,cg[cut:])))
 pool=np.array(sorted(pool));test=np.array(sorted(test)); assert not set(g[pool])&set(g[test]); assert len(pool)+len(test)==len(x)
 scale=x[pool].std(0);scale[scale<1e-8]=1; xx=(x-x[pool].mean(0))/scale; xp=xx[pool];xt=xx[test]; yp=np.searchsorted(classes,y[pool]);yt=np.searchsorted(classes,y[test]);
 # Nested anchor budgets, random order within each class; no test observations used.
 anchors=np.stack([rng.permutation(np.flatnonzero(yp==c))[:max(BUDGETS)] for c in range(len(classes))]);assert anchors.shape==(len(classes),max(BUDGETS))
 dpp=distances(xp,xp);np.fill_diagonal(dpp,np.inf); gi,gd=neighbors(dpp,10); sigma=max(float(np.median(gd)),1e-8); gw=np.exp(-(gd-gd[:,:1])/sigma);gw/=gw.sum(1,keepdims=True)
 dt=distances(xt,xp);ti,td=neighbors(dt,10);tw=np.exp(-(td-td[:,:1])/sigma);tw/=tw.sum(1,keepdims=True)
 audit=dict(source=d['source'],source_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),pool_indices=pool.tolist(),test_indices=test.tolist(),classes=classes.tolist(),anchor_order=pool[anchors].tolist(),pool_count=len(pool),test_count=len(test),graph_k=10,graph_sigma=sigma,graph_indices_sha256=e.sha(gi),test_neighbor_sha256=e.sha(ti))
 return xp,xt,yt,anchors,gi,gw,ti,tw,dt,audit

def predict(arm,budget,xp,xt,anchors,gi,gw,ti,tw,dt):
 c=len(anchors); ids=anchors[:,:budget].ravel(); labels=np.repeat(np.arange(c),budget)
 if arm=='nearest':
  pred=labels[np.argmin(dt[:,ids],axis=1)]
 elif arm=='centroid':
  pred=distances(xt,xp[anchors[:,:budget]].mean(1)).argmin(1)
 else:
  if arm=='shuffled_propagation':labels=(labels+1)%c
  z=np.zeros((len(xp),c));z[ids,labels]=1; f=z.copy()
  for _ in range(60):
   f=(f[gi]*gw[:,:,None]).sum(1); f[ids]=z[ids]
  pred=(f[ti]*tw[:,:,None]).sum(1).argmax(1)
 return pred

def score(pred,y,c):
 cm=np.zeros((c,c),int);np.add.at(cm,(y,pred),1); counts=cm.sum(1);assert (counts>0).all();return dict(exact=int(np.trace(cm)),total=int(len(y)),accuracy=float(np.mean(pred==y)),balanced_accuracy=float(np.mean(cm.diagonal()/counts)),confusion=cm.tolist())

def run(output):
 start=time.monotonic();total=len(DOMAINS)*len(SEEDS)*len(BUDGETS)*len(ARMS)
 r=dict(state='running',display_name='Bilginin Çekirdeği',version='dictionary-anchors-smoke-1',config=dict(domains=DOMAINS,seeds=SEEDS,budgets=BUDGETS,arms=ARMS,limitations=LIMIT),datasets={},runs=[],failed_runs=0,completed_runs=0,collect_reads=0,collect_writes=0,brain_writes=0)
 e.save(output,r);e.emit('LAB_ELI5',text='Birkaç güvenilir örnek veriyoruz. Orman bunlardan hareketle etiketsiz gözlemleri kullanarak daha iyi öğrenebiliyor mu?')
 for domain in DOMAINS:
  for seed in SEEDS:
   xp,xt,yt,anchors,gi,gw,ti,tw,dt,audit=setup(domain,seed);r['datasets'][f'{domain}-{seed}']=audit
   for budget in BUDGETS:
    for arm in ARMS:
     t=time.monotonic();i=len(r['runs'])+1;e.emit('LAB_RUN',index=i,total=total,method=arm,seed=seed,domain=domain,guided=False,label=f'{domain} · {budget} · {arm}')
     try:
      pred=predict(arm,budget,xp,xt,anchors,gi,gw,ti,tw,dt);m=score(pred,yt,len(anchors));row=dict(status='complete',metrics=m,predictions=pred.tolist(),tests={'novel':{'groups':{'heldout':{'exact':m['exact'],'total':m['total']}}}})
     except Exception as ex:
      row=dict(status='failed',error=f'{type(ex).__name__}: {ex}');r['failed_runs']+=1
     row.update(domain=domain,seed=seed,arm=arm,method=arm,budget=budget,labels_given=budget*len(anchors),seconds=time.monotonic()-t);r['runs'].append(row);r['completed_runs']=i;e.save(output,r);e.emit('LAB_SAVED')
 r['summary']={d:{a:{str(b):dict(mean_balanced_accuracy=float(np.mean(v)),n=len(v),seed_values=v) for b in BUDGETS if (v:=[q['metrics']['balanced_accuracy'] for q in r['runs'] if q['status']=='complete' and q['domain']==d and q['arm']==a and q['budget']==b])} for a in ARMS} for d in DOMAINS};r.update(state='complete' if not r['failed_runs'] else 'partial',seconds=time.monotonic()-start);e.save(output,r);e.emit('LAB_SAVED');return r
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('model',choices=['fresh']);p.add_argument('--steps',type=int,default=STEPS);p.add_argument('--output',required=True);a=p.parse_args();assert a.steps==STEPS;run(a.output)
