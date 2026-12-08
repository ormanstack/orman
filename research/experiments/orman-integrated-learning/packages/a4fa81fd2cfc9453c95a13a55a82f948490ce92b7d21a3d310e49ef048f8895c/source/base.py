"""Five independent learning studies, CPU NumPy. No Collect/Brain or network."""
import os
for k in ('OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='1'
import argparse, hashlib, json, tempfile, time, traceback
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
DOMAINS=('digits','wine','iris'); SEEDS=(12001,12002,12003,12004,12005); STEPS=160
STUDIES={
 'mini':('İlk Mini Öğrenici',('linear','mlp','prototype')),
 'transfer':('Bilginin Taşınması',('raw','random_encoder','denoising_encoder')),
 'noise':('Yanlış Bilginin Süzgeci',('clean_reference','noisy_distinct','noisy_repeat','noisy_filter')),
 'continual':('Unutmadan Öğrenmek',('sequential','replay','joint_reference')),
 'unknown':('Bilmediğini Bilmek',('always_answer','distance_reject','margin_reject'))}
TOTAL=len(DOMAINS)*len(SEEDS)*sum(len(a) for _,a in STUDIES.values())
LIMITS={'mini':'8 etiket/sınıf; hazır sayısal özellikler; lineer ve 32 gizli birimli MLP aynı güncelleme sayısı, parametre sayısı farklı. Prototip gradyans kullanmaz.', 'transfer':'Ön eğitim yalnız bilinen sınıfların etiketsiz eğitim gözlemleri; saklı sınıflardan yalnız 4 etiketli çapa/sınıf. Rastgele encoder aynı mimari; ham özellik kontrolü. Bu dil veya alanlar arası aktarım değildir.', 'noise':'Bağımsız yapay %20 etiket hatası; her tekrar yeni oracle yanıtı, gerçek insan hataları korelasyonlu olabilir. Aynı etiket sorgu bütçesi, farklı benzersiz örnek sayısı; clean_reference hatasız tavan, eşit koşul değil.', 'continual':'Sınıflar iki dalga; çıktı sözlüğü önceden tanımlı. Replay eski sınıflardan 4 örnek/sınıf saklar. Joint_reference ilk andan her iki dalgayı görür, nedensel çevrimiçi rakip değildir. 160 güncelleme, 32 örnek/güncelleme.', 'unknown':'Bilinen sınıf eğitim verisinden prototip; yalnız bilinen geliştirme örneklerinden %90 kabul hedefi. Gerçek bilinmeyen sınıf testte; kalibrasyon doğrulanmış olasılık değildir.'}
def emit(k,**v):print(k+' '+json.dumps(v,ensure_ascii=False,allow_nan=False),flush=True)
def save(path,obj):
 p=Path(path);p.parent.mkdir(parents=True,exist_ok=True);fd,tmp=tempfile.mkstemp(dir=p.parent)
 try:
  with os.fdopen(fd,'w',encoding='utf8') as f:json.dump(obj,f,ensure_ascii=False,allow_nan=False)
  os.replace(tmp,p)
 finally:Path(tmp).unlink(missing_ok=True)
def progress(step):emit('LAB_PROGRESS',step=step,steps=STEPS,loss=None,diagnostic=True)
def split(domain,seed):
 p=ROOT/(domain+'.json');d=json.loads(p.read_text());x=np.array(d['x'],float);y=np.array(d['y'],int);rng=np.random.default_rng(seed)
 # Exact duplicate feature rows stay together. Refuse conflicting labels rather than silently leak.
 _,g=np.unique(x,axis=0,return_inverse=True); groups={}
 for i,j in enumerate(g):groups.setdefault(int(j),[]).append(i)
 assert all(len(set(y[ix]))==1 for ix in groups.values()),'conflicting duplicate rows'
 tr=[];va=[];te=[]
 for c in np.unique(y):
  ids=rng.permutation(np.unique(g[y==c]));a=max(1,len(ids)//5);b=max(1,len(ids)//5)
  for dst,gg in ((va,ids[:a]),(te,ids[a:a+b]),(tr,ids[a+b:])):
   dst.extend(i for j in gg for i in groups[int(j)])
 tr,va,te=(np.array(sorted(z),int) for z in (tr,va,te)); assert len(np.unique(np.r_[tr,va,te]))==len(y) and not(set(g[tr])&set(g[va]) or set(g[tr])&set(g[te]) or set(g[va])&set(g[te]))
 classes=np.unique(y); hidden=np.sort(rng.choice(classes,2 if domain=='digits' else 1,replace=False));known=np.setdiff1d(classes,hidden)
 # transfer needs >=2 novel classes to classify. For 3-class domains hold out two.
 transfer_hidden=np.sort(rng.choice(classes,2,replace=False)); transfer_known=np.setdiff1d(classes,transfer_hidden)
 audit=dict(source=d['source'],sha256=hashlib.sha256(p.read_bytes()).hexdigest(),train=tr.tolist(),validation=va.tolist(),test=te.tolist(),known=known.tolist(),hidden=hidden.tolist(),transfer_known=transfer_known.tolist(),transfer_hidden=transfer_hidden.tolist())
 return x,y,tr,va,te,classes,known,hidden,transfer_known,transfer_hidden,audit

def scale(x,train):
 s=x[train].std(0);s[s<1e-8]=1;return np.clip((x-x[train].mean(0))/s,-8,8)
def choose(y,idx,classes,n,rng):
 return np.concatenate([rng.permutation(idx[y[idx]==c])[:n] for c in classes])
def distances(a,b):return np.maximum((a*a).sum(1)[:,None]+(b*b).sum(1)[None,:]-2*a@b.T,0)
def prototypes(x,y,idx,classes):return np.stack([x[idx[y[idx]==c]].mean(0) for c in classes])
def predict_proto(x,y,idx,classes,test):
 d=distances(x[test],prototypes(x,y,idx,classes));return classes[d.argmin(1)],d

def score(pred,truth,classes=None):
 classes=np.unique(truth) if classes is None else classes
 return dict(exact=int((pred==truth).sum()),total=len(truth),accuracy=float(np.mean(pred==truth)),macro=float(np.mean([np.mean(pred[truth==c]==c) for c in classes if np.any(truth==c)])),predictions=pred.tolist(),truth=truth.tolist())

class Model:
 def __init__(self,d,k,h,seed):
  r=np.random.default_rng(seed);self.h=h
  self.w=r.normal(0,1/np.sqrt(d),(d,h or k));self.b=np.zeros(h or k)
  if h:self.v=r.normal(0,1/np.sqrt(h),(h,k));self.c=np.zeros(k)
 def forward(self,x):
  z=x@self.w+self.b
  if self.h:z=np.tanh(z);return z@self.v+self.c,z
  return z,None
 def update(self,x,y,lr=.08):
  a,z=self.forward(x);a-=a.max(1,keepdims=True);p=np.exp(a);p/=p.sum(1,keepdims=True);p[np.arange(len(y)),y]-=1;p/=len(y)
  if self.h:
   dz=(p@self.v.T)*(1-z*z);self.v-=lr*(z.T@p+.001*self.v);self.c-=lr*p.sum(0)
  else:dz=p
  self.w-=lr*(x.T@dz+.001*self.w);self.b-=lr*dz.sum(0)
 def predict(self,x):return self.forward(x)[0].argmax(1)

def train(model,x,y,idx,rng,steps,offset=0):
 for i in range(steps):
  ix=rng.choice(idx,32,replace=True);model.update(x[ix],y[ix]);
  if (offset+i+1)%40==0:progress(offset+i+1)

def mini(arm,seed,data):
 x,y,tr,va,te,cl,*_=data;rng=np.random.default_rng(seed+11);a=choose(y,tr,cl,8,rng);z=scale(x,a)
 if arm=='prototype':pred,_=predict_proto(z,y,a,cl,te);progress(STEPS)
 else:
  model=Model(z.shape[1],len(cl),32 if arm=='mlp' else 0,seed+12);train(model,z,y,a,rng,STEPS);pred=model.predict(z[te])
 return dict(metrics=score(pred,y[te]),anchors=a.tolist(),test=te.tolist(),label_budget=len(a))

def transfer(arm,seed,data):
 x,y,tr,va,te,cl,kn,hi,tk,th,_=data;rng=np.random.default_rng(seed+21);pre=tr[np.isin(y[tr],tk)];a=choose(y,tr,th,4,rng);t=te[np.isin(y[te],th)];z=scale(x,pre)
 if arm!='raw':
  d=z.shape[1];h=32;r=np.random.default_rng(seed+22);w=r.normal(0,1/np.sqrt(d),(d,h));b=np.zeros(h);v=r.normal(0,1/np.sqrt(h),(h,d));c=np.zeros(d)
  if arm=='denoising_encoder':
   for i in range(STEPS):
    ix=r.choice(pre,32,replace=True);target=z[ix];inp=target+r.normal(0,.25,target.shape);hidden=np.tanh(inp@w+b);out=hidden@v+c;err=(out-target)/(len(ix)*d);dh=(err@v.T)*(1-hidden*hidden);v-=.15*hidden.T@err;c-=.15*err.sum(0);w-=.15*inp.T@dh;b-=.15*dh.sum(0)
    if (i+1)%40==0:progress(i+1)
  z=np.tanh(z@w+b)
 pred,_=predict_proto(z,y,a,th,t);progress(STEPS)
 return dict(metrics=score(pred,y[t]),anchors=a.tolist(),pretrain=pre.tolist(),test=t.tolist(),hidden=th.tolist(),label_budget=len(a))

def noise(arm,seed,data):
 x,y,tr,va,te,cl,*_=data;rng=np.random.default_rng(seed+31);n=min(18,min(int((y[tr]==c).sum()) for c in cl));n-=n%3;assert n>=6
 a=choose(y,tr,cl,n,rng); short=np.concatenate([a[y[a]==c][:n//3] for c in cl]);query=np.repeat(short,3) if arm=='noisy_repeat' else a.copy();r=np.random.default_rng(seed+32);lab=y[query].copy();flip=r.random(len(query))<.20
 # same number of oracle calls; clean control ignores scheduled noise
 if arm!='clean_reference':
  for i in np.flatnonzero(flip):lab[i]=r.choice(cl[cl!=lab[i]])
 else:flip[:]=False
 if arm=='noisy_repeat':
  used=short;obs=np.array([r.choice(np.flatnonzero((counts:=np.bincount(row,minlength=len(cl)))==counts.max())) for row in lab.reshape(-1,3)])
 else:used=query;obs=lab.copy()
 z=scale(x,np.unique(query));keep=np.ones(len(used),bool)
 if arm=='noisy_filter':
  dd=distances(z[used],z[used]);np.fill_diagonal(dd,np.inf);neighbors=np.argsort(dd,axis=1)[:,:3];keep=(obs[neighbors]==obs[:,None]).sum(1)>=1
  # Do not invent classes; preserve at least one observation for each observed label.
  for c in np.unique(obs):
   if not np.any(keep&(obs==c)):keep[np.flatnonzero(obs==c)[0]]=True
 selected=used[keep]; labels=obs[keep]; classes=np.unique(labels);p=np.stack([z[selected[labels==c]].mean(0) for c in classes]);pred=classes[distances(z[te],p).argmin(1)];progress(STEPS)
 return dict(metrics=score(pred,y[te]),query=query.tolist(),oracle_labels=lab.tolist(),corrupted=int(flip.sum()),selected=selected.tolist(),selected_labels=labels.tolist(),label_budget=len(query),unique_queries=len(np.unique(query)),removed=int((~keep).sum()),selected_label_errors=int((labels!=y[selected]).sum()),test=te.tolist())

def continual(arm,seed,data):
 x,y,tr,va,te,cl,kn,hi,*_=data;rng=np.random.default_rng(seed+41);old=tr[np.isin(y[tr],kn)];new=tr[np.isin(y[tr],hi)];ot=te[np.isin(y[te],kn)];nt=te[np.isin(y[te],hi)];memory=choose(y,old,kn,4,rng);z=scale(x,old);m=Model(z.shape[1],len(cl),32,seed+42)
 if arm=='joint_reference':first=tr;second=tr
 else:first=old;second=np.r_[new,memory] if arm=='replay' else new
 train(m,z,y,first,rng,80);before=score(m.predict(z[ot]),y[ot]);train(m,z,y,second,rng,80,80);after=score(m.predict(z[ot]),y[ot]);novel=score(m.predict(z[nt]),y[nt]);allscore=score(m.predict(z[te]),y[te]);
 return dict(metrics=allscore,old_before=before,old_after=after,new_after=novel,forgetting=before['macro']-after['macro'],memory=memory.tolist() if arm=='replay' else [],first_pool=first.tolist(),second_pool=second.tolist(),test=te.tolist(),old_test=ot.tolist(),new_test=nt.tolist())

def unknown(arm,seed,data):
 x,y,tr,va,te,cl,kn,hi,*_=data;rng=np.random.default_rng(seed+51);knowntr=tr[np.isin(y[tr],kn)];a=choose(y,tr,kn,8,rng);v=va[np.isin(y[va],kn)];z=scale(x,a);_,dv=predict_proto(z,y,a,kn,v);pred,d=predict_proto(z,y,a,kn,te)
 def risk(dd):
  s=np.sort(dd,axis=1)
  return s[:,0] if arm=='distance_reject' else s[:,0]/np.maximum(s[:,1],1e-12)
 threshold=None
 if arm!='always_answer':threshold=float(np.quantile(risk(dv),.9));pred=np.where(risk(d)>threshold,-1,pred)
 known=np.isin(y[te],kn);truth=np.where(known,y[te],-1);accept=pred!=-1;progress(STEPS)
 return dict(metrics=score(pred,truth),anchors=a.tolist(),calibration=v.tolist(),test=te.tolist(),known_classes=kn.tolist(),threshold=threshold,coverage=float(accept.mean()),accepted_accuracy=float(np.mean(pred[accept]==truth[accept])) if accept.any() else None,unknown_recall=float(np.mean(pred[~known]==-1)),known_false_rejection=float(np.mean(pred[known]==-1)),known_accuracy=float(np.mean(pred[known]==truth[known])))

FUNCS=dict(mini=mini,transfer=transfer,noise=noise,continual=continual,unknown=unknown)
def run(output):
 start=time.monotonic();r=dict(state='running',display_name='Öğrenmenin Beş Yolu',version='five-learning-studies-1',config=dict(domains=DOMAINS,seeds=SEEDS,studies=STUDIES,limitations=LIMITS,common_limitations='Üç küçük gerçek sayısal veri kümesi; digits ve wine daha önce kullanıldı, Iris yeni. Aynı veri kümesindeki seed tekrarları bağımsız dış doğrulama değildir. Sınıf dengeli çapaları oracle seçer; etiket bütçesi yalnız verilen etiketlerdir. Test seçimi ve model parametreleri önceden sabit; test skorları eğitim veya seçim için kullanılmaz. Aynı özellik satırları bölmeler arasında ayrılmaz; yazar/parti bilgisi yok. Doğal dil, otonom öğrenme veya sohbet ölçülmez. Çalışmalar birbirinden bağımsız, ağırlık aktarımı yok.',steps=STEPS),datasets={},runs=[],completed_runs=0,failed_runs=0,collect_reads=0,collect_writes=0,brain_writes=0)
 save(output,r)
 for study,(label,arms) in STUDIES.items():
  emit('LAB_ELI5',text=label+' — bağımsız araştırma başlıyor.')
  for domain in DOMAINS:
   for seed in SEEDS:
    data=split(domain,seed);r['datasets'][f'{domain}-{seed}']=data[-1]
    for arm in arms:
     i=len(r['runs'])+1;t=time.monotonic();method=f'{study}/{arm}';emit('LAB_RUN',index=i,total=TOTAL,method=method,seed=seed,domain=domain,guided=False,label=f'{label} · {domain} · {arm}')
     try:
      result=FUNCS[study](arm,seed,data);m=result['metrics'];row=dict(status='complete',**result,tests={'novel':{'groups':{'all':{'exact':m['exact'],'total':m['total']}}}})
     except Exception as ex:row=dict(status='failed',error=f'{type(ex).__name__}: {ex}',traceback=traceback.format_exc());r['failed_runs']+=1
     row.update(study=study,domain=domain,seed=seed,arm=arm,method=method,seconds=time.monotonic()-t);r['runs'].append(row);r['completed_runs']=i;save(output,r);emit('LAB_SAVED')
 def stats(values):return dict(mean=float(np.mean(values)),std=float(np.std(values)),n=len(values),seed_values=values) if values else dict(mean=None,std=None,n=0,seed_values=[])
 r['summary']={}
 for study,(_,arms) in STUDIES.items():
  r['summary'][study]={}
  for domain in DOMAINS:
   r['summary'][study][domain]={}
   for arm in arms:
    rows=[q for q in r['runs'] if q['status']=='complete' and q['study']==study and q['domain']==domain and q['arm']==arm]; fields={'macro':lambda q:q['metrics']['macro'],'accuracy':lambda q:q['metrics']['accuracy']}
    if study=='continual':fields.update(forgetting=lambda q:q['forgetting'],old_before=lambda q:q['old_before']['macro'],old_after=lambda q:q['old_after']['macro'],new_after=lambda q:q['new_after']['macro'])
    if study=='unknown':fields.update({k:lambda q,k=k:q[k] for k in ('coverage','accepted_accuracy','unknown_recall','known_false_rejection','known_accuracy')})
    if study=='noise':fields.update({k:lambda q,k=k:q[k] for k in ('corrupted','removed','selected_label_errors','label_budget','unique_queries')})
    r['summary'][study][domain][arm]={k:stats([v for q in rows if (v:=f(q)) is not None]) for k,f in fields.items()}
 # All scheduled attempts are archived, even if individual arms fail; failed_runs explicit.
 r.update(state='complete',all_runs_successful=not r['failed_runs'],seconds=time.monotonic()-start);save(output,r);emit('LAB_SAVED');return r
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('model',choices=['fresh']);p.add_argument('--steps',type=int,default=STEPS);p.add_argument('--output',required=True);a=p.parse_args();assert a.steps==STEPS;run(a.output)
