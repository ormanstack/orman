"""Ten independent studies. No application data, network, or shared model state."""
from base import *
import base
DOMAINS=('digits','wine','iris','breast')
SEEDS=(13001,13002,13003,13004,13005)
STEPS=160
STUDIES={
 'sample':('Az Bilginin Gücü',('n1','n2','n4','n8','n16')),
 'capacity':('Küçük Modelin Boyu',('linear','h8','h32','h128')),
 'representation':('Bilginin Görünüşü',('raw','standard','robust')),
 'query':('Doğru Sorunun Peşinde',('random','uncertain','diverse')),
 'sources':('Bağımsız Kanıt',('distinct','same_source','cross_source')),
 'correction':('Yanlışı Düzeltmek',('random','disagreement','oracle_reference')),
 'memory':('Hafızanın Boyu',('m0','m2','m4','m8','m16')),
 'balance':('Eski ve Yeni Dengesi',('natural','balanced','old_heavy')),
 'reject':('Bilmediğini Fark Etmek',('distance','margin','combined')),
 'calibration':('Kendine Ne Kadar Güvenmeli?',('raw','temperature')),
}
LIMITS={
 'sample':'Dengeli oracle çapaları, prototip sınıflandırıcı, en fazla 16 etiket/sınıf. Sınıf sayısı baştan biliniyor; rastgele seçimin tek iç içe sırası her seed için sabit.',
 'capacity':'Aynı 8 çapa/sınıf ve aynı 160 SGD güncellemesi; parametre sayısı ve hesaplama maliyeti farklıdır. Mimari sonucu yalnız bu görevlerle sınırlıdır.',
 'representation':'Aynı 8 çapa/sınıf; ölçek parametreleri yalnız çapalarla hesaplanır. Ham değerler farklı birimlerden etkilenebilir.',
 'query':'Başlangıçta 2 oracle çapa/sınıf, sonra 24 gerçek sorgu; aday havuzda gerçek etiket sorgu anına dek kullanılmaz. Ölçek ilk çapalardan. Sınıfların ilk çapalarla temsil edilmesi gerçek açık dünya değildir.',
 'sources':'Her kaynakta örnek başına sabit %20 hata olasılığı; aynı kaynağın tekrar cevabı deterministik ve korelasyonlu, farklı kaynaklar bağımsız simüle edilir. Eşit sorgu bütçesi, farklı benzersiz örnek sayısı. İnsan kaynakları ölçülmez.',
 'correction':'Başlangıç etiketlerinin %20 olasılıkla bozulduğu yapay senaryo. 12 kusursuz ikinci kaynak sorgusu; oracle_reference hatalı örnekleri önceden bilir, erişilebilir yöntem değil. Düzeltmeler yalnız deney verisinde.',
 'memory':'İki sınıf dalgası, 80+80 SGD adımı; aynı eski ve yeni havuzlar, farklı replay bellek boyutu. Sınıf sözlüğü önceden bilinir. Eski ve yeni doğruluk ayrı ölçülür.',
 'balance':'4 örnek/eski sınıf sabit bellek. İkinci dalgada batch başına doğal, %50 veya %75 eski örnek; aynı güncelleme sayısı. Eski/yeni sınıf sayıları eşit olmayabilir.',
 'reject':'Yalnız bilinen sınıflar eğitim ve kalibrasyonda. Risk eşiği bilinen validation üzerinde %90 kabul hedefiyle seçilir. Combined iki riskin ampirik yüzdeliklerinin maksimumudur; ayrı bir dış doğrulama değildir. İki sınıflı veri hariç.',
 'calibration':'8 etiket/sınıf ile eğitilen aynı 32 gizli birimli model; temperature yalnız validation NLL ile seçilir. ECE 10 eşit genişlikli aralık; küçük örneklerde oynak. Açık dünya güveni ölçülmez.'}
DOM=lambda s: DOMAINS[:-1] if s=='reject' else DOMAINS
TOTAL=sum(len(arms)*len(DOM(s))*len(SEEDS) for s,(_,arms) in STUDIES.items())

def anchors(y,tr,cl,n,seed):return choose(y,tr,cl,n,np.random.default_rng(seed))
def proto_observed(z,idx,lab,test):
 cl=np.unique(lab);p=np.stack([z[idx[lab==c]].mean(0) for c in cl]);return cl[distances(z[test],p).argmin(1)],distances(z[test],p)
def sample(arm,seed,data):
 x,y,tr,va,te,cl,*_=data;n=int(arm[1:]);a0=anchors(y,tr,cl,16,seed+11);a=np.concatenate([a0[y[a0]==c][:n] for c in cl]);z=scale(x,a);pred,_=predict_proto(z,y,a,cl,te);progress(STEPS);return dict(metrics=score(pred,y[te]),anchors=a.tolist(),test=te.tolist(),label_budget=len(a))
def capacity(arm,seed,data):
 x,y,tr,va,te,cl,*_=data;a=anchors(y,tr,cl,8,seed+21);z=scale(x,a);m=Model(z.shape[1],len(cl),0 if arm=='linear' else int(arm[1:]),seed+22);train(m,z,y,a,np.random.default_rng(seed+23),STEPS);params=sum(v.size for v in vars(m).values() if isinstance(v,np.ndarray));return dict(metrics=score(m.predict(z[te]),y[te]),anchors=a.tolist(),test=te.tolist(),parameters=int(params),label_budget=len(a))
def representation(arm,seed,data):
 x,y,tr,va,te,cl,*_=data;a=anchors(y,tr,cl,8,seed+31)
 if arm=='raw':z=x
 elif arm=='standard':z=scale(x,a)
 else:
  med=np.median(x[a],axis=0);iqr=np.quantile(x[a],.75,axis=0)-np.quantile(x[a],.25,axis=0);iqr[iqr<1e-8]=1;z=np.clip((x-med)/iqr,-8,8)
 p,_=predict_proto(z,y,a,cl,te);progress(STEPS);return dict(metrics=score(p,y[te]),anchors=a.tolist(),test=te.tolist())
def query(arm,seed,data):
 x,y,tr,va,te,cl,*_=data;r=np.random.default_rng(seed+41);a=anchors(y,tr,cl,2,seed+42);initial=a.copy();pool=np.setdiff1d(tr,a);z=scale(x,a);asked=[];curve=[]
 for i in range(25):
  if i in (0,4,8,16,24):
   p,_=predict_proto(z,y,a,cl,te);curve.append(dict(queries=i,metrics=score(p,y[te])))
  if i==24:break
  if arm=='random':j=int(r.integers(len(pool)))
  elif arm=='diverse':j=int(np.argmax(distances(z[pool],z[a]).min(1)))
  else:
   _,d=predict_proto(z,y,a,cl,pool);s=np.sort(d,axis=1);j=int(np.argmax(s[:,0]/np.maximum(s[:,1],1e-12)))
  q=int(pool[j]);asked.append(q);a=np.r_[a,q];pool=np.delete(pool,j)
 progress(STEPS);return dict(metrics=curve[-1]['metrics'],curve=curve,anchors=initial.tolist(),asked=asked,test=te.tolist(),label_budget=len(a))
def sources(arm,seed,data):
 x,y,tr,va,te,cl,*_=data;n=min(18,min(int((y[tr]==c).sum()) for c in cl));n-=n%3;a=anchors(y,tr,cl,n,seed+51);short=np.concatenate([a[y[a]==c][:n//3] for c in cl]);r=np.random.default_rng(seed+52)
 # Fixed source-level responses, independently sampled across source identities.
 labels=np.full((3,len(y)),-1,int);labels[:,a]=y[a];flip=r.random((3,len(a)))<.2
 for s,j in zip(*np.where(flip)):
  i=a[j];labels[s,i]=r.choice(cl[cl!=y[i]])
 if arm=='distinct':idx=a;qs=a;ss=np.zeros(len(qs),int);obs=labels[0,a]
 else:
  idx=short;qs=np.repeat(short,3);ss=np.zeros(len(qs),int) if arm=='same_source' else np.tile(np.arange(3),len(short));responses=labels[ss,qs].reshape(-1,3);tie=np.random.default_rng(seed+53);obs=np.array([tie.choice(np.flatnonzero((v:=np.bincount(row,minlength=len(cl)))==v.max())) for row in responses])
 z=scale(x,idx);p,_=proto_observed(z,idx,obs,te);progress(STEPS);return dict(metrics=score(p,y[te]),query=qs.tolist(),source_ids=ss.tolist(),responses=labels[ss,qs].tolist(),selected=idx.tolist(),selected_labels=obs.tolist(),label_errors=int((obs!=y[idx]).sum()),label_budget=len(qs),unique_queries=len(idx),test=te.tolist())
def correction(arm,seed,data):
 x,y,tr,va,te,cl,*_=data;n=min(18,min(int((y[tr]==c).sum()) for c in cl));a=anchors(y,tr,cl,n,seed+61);r=np.random.default_rng(seed+62);obs=y[a].copy();flip=r.random(len(a))<.2
 for i in np.flatnonzero(flip):obs[i]=r.choice(cl[cl!=obs[i]])
 z=scale(x,a);p,_=proto_observed(z,a,obs,te);before=score(p,y[te]);initial=obs.copy();used=[]
 for _ in range(12):
  pool=np.setdiff1d(np.arange(len(a)),used)
  if arm=='random':i=int(r.choice(pool))
  elif arm=='oracle_reference':i=int(r.choice(pool[obs[pool]!=y[a[pool]]])) if np.any(obs[pool]!=y[a[pool]]) else int(r.choice(pool))
  else:
   d=distances(z[a[pool]],z[a]);d[np.arange(len(pool)),pool]=np.inf;nn=np.argsort(d,axis=1)[:,:5];bad=(obs[nn]!=obs[pool,None]).mean(1);i=int(pool[np.argmax(bad)])
  used.append(i);obs[i]=y[a[i]]
 p,_=proto_observed(z,a,obs,te);progress(STEPS);return dict(metrics=score(p,y[te]),before=before,anchors=a.tolist(),initial_labels=initial.tolist(),final_labels=obs.tolist(),queried_positions=used,initial_errors=int((initial!=y[a]).sum()),remaining_errors=int((obs!=y[a]).sum()),test=te.tolist())
def memory_common(arm,seed,data,balanced=False):
 x,y,tr,va,te,cl,kn,hi,*_=data;old=tr[np.isin(y[tr],kn)];new=tr[np.isin(y[tr],hi)];ot=te[np.isin(y[te],kn)];nt=te[np.isin(y[te],hi)];maxmem=anchors(y,old,kn,16,seed+71);n=4 if balanced else int(arm[1:]);mem=np.concatenate([maxmem[y[maxmem]==c][:n] for c in kn]);z=scale(x,old);m=Model(z.shape[1],len(cl),32,seed+72);r=np.random.default_rng(seed+73);train(m,z,y,old,r,80);before=score(m.predict(z[ot]),y[ot]);pool=np.r_[new,mem]
 for j in range(80):
  if not balanced or arm=='natural':ix=r.choice(pool,32,replace=True)
  else:
   k=16 if arm=='balanced' else 24;ix=np.r_[r.choice(mem,k,replace=True),r.choice(new,32-k,replace=True)]
  m.update(z[ix],y[ix]);
  if (j+1)%40==0:progress(80+j+1)
 after=score(m.predict(z[ot]),y[ot]);novel=score(m.predict(z[nt]),y[nt]);return dict(metrics=score(m.predict(z[te]),y[te]),old_before=before,old_after=after,new_after=novel,forgetting=before['macro']-after['macro'],memory=mem.tolist(),old_pool=old.tolist(),new_pool=new.tolist(),test=te.tolist())
def memory(arm,seed,data):return memory_common(arm,seed,data)
def balance(arm,seed,data):return memory_common(arm,seed,data,True)
def reject(arm,seed,data):
 x,y,tr,va,te,cl,kn,hi,*_=data;a=anchors(y,tr,kn,8,seed+81);z=scale(x,a);v=va[np.isin(y[va],kn)];_,dv=predict_proto(z,y,a,kn,v);p,d=predict_proto(z,y,a,kn,te)
 def risks(dd):
  s=np.sort(dd,axis=1);return s[:,0],s[:,0]/np.maximum(s[:,1],1e-12)
 rv=risks(dv);rt=risks(d)
 if arm=='combined':
  def combine(q):return np.maximum(*[np.searchsorted(np.sort(b),a,side='right')/len(b) for a,b in zip(q,rv)])
  a0,b0=combine(rv),combine(rt)
 else:k=0 if arm=='distance' else 1;a0,b0=rv[k],rt[k]
 threshold=float(np.quantile(a0,.9));p=np.where(b0>threshold,-1,p);known=np.isin(y[te],kn);truth=np.where(known,y[te],-1);accept=p!=-1;progress(STEPS);return dict(metrics=score(p,truth),anchors=a.tolist(),calibration=v.tolist(),test=te.tolist(),threshold=threshold,coverage=float(accept.mean()),unknown_recall=float(np.mean(p[~known]==-1)),known_false_rejection=float(np.mean(p[known]==-1)),accepted_accuracy=float(np.mean(p[accept]==truth[accept])) if accept.any() else None)
def calibration(arm,seed,data):
 x,y,tr,va,te,cl,*_=data;a=anchors(y,tr,cl,8,seed+91);z=scale(x,a);m=Model(z.shape[1],len(cl),32,seed+92);train(m,z,y,a,np.random.default_rng(seed+93),STEPS)
 def probs(idx,t):
  v=m.forward(z[idx])[0]/t;v-=v.max(1,keepdims=True);p=np.exp(v);return p/p.sum(1,keepdims=True)
 def nll(p,t):return float(-np.log(np.maximum(p[np.arange(len(t)),t],1e-15)).mean())
 temp=1. if arm=='raw' else float(min(np.geomspace(.25,4,41),key=lambda t:nll(probs(va,t),y[va])));p=probs(te,temp);pr=p.argmax(1);conf=p.max(1);correct=pr==y[te];bins=np.minimum((conf*10).astype(int),9);ece=sum(np.mean(bins==b)*abs(float(conf[bins==b].mean())-float(correct[bins==b].mean())) for b in range(10) if np.any(bins==b));return dict(metrics=score(pr,y[te]),anchors=a.tolist(),calibration=va.tolist(),test=te.tolist(),temperature=temp,nll=nll(p,y[te]),ece=float(ece),brier=float(np.mean(np.sum((p-np.eye(len(cl))[y[te]])**2,axis=1))),confidence=conf.tolist())
FUNCS={s:globals()[s] for s in STUDIES}
FIELDS={'sample':('label_budget',),'capacity':('parameters','label_budget'),'query':('label_budget',),'sources':('label_errors','label_budget','unique_queries'),'correction':('initial_errors','remaining_errors','before.macro'),'memory':('forgetting','old_before.macro','old_after.macro','new_after.macro'),'balance':('forgetting','old_before.macro','old_after.macro','new_after.macro'),'reject':('coverage','unknown_recall','known_false_rejection','accepted_accuracy'),'calibration':('temperature','nll','ece','brier')}
def get(r,key):
 for k in key.split('.'):r=r[k]
 return r

def run(output):
 start=time.monotonic();r=dict(state='running',display_name='Öğrenmenin On Adımı',version='ten-learning-studies-1',config=dict(domains=DOMAINS,seeds=SEEDS,studies=STUDIES,study_domains={s:DOM(s) for s in STUDIES},limitations=LIMITS,steps=STEPS,common_limitations='Dört küçük gerçek sayısal veri kümesi. Üçü önceki araştırmalarda kullanıldı; breast yeni, yalnız sayısal benchmark. Seed tekrarları bağımsız dış doğrulama değildir. Doğal dil, sohbet, gerçek insan geri bildirimi ölçülmez. Sınıf dengeli çapalar oracle tarafından seçilir. Her çalışma bağımsızdır; test sonuçları eğitim ve seçimde kullanılmaz; herhangi bir klinik çıkarım yapılmaz.'),datasets={},runs=[],completed_runs=0,failed_runs=0,collect_reads=0,collect_writes=0,brain_writes=0);save(output,r)
 for s,(label,arms) in STUDIES.items():
  emit('LAB_ELI5',text=label+' — bağımsız araştırma başlıyor.')
  for domain in DOM(s):
   for seed in SEEDS:
    data=split(domain,seed);r['datasets'][f'{domain}-{seed}']=data[-1]
    for arm in arms:
     i=len(r['runs'])+1;t=time.monotonic();method=f'{s}/{arm}';emit('LAB_RUN',index=i,total=TOTAL,method=method,seed=seed,domain=domain,guided=False,label=f'{label} · {domain} · {arm}')
     try:
      result=FUNCS[s](arm,seed,data);m=result['metrics'];row=dict(status='complete',**result,tests={'novel':{'groups':{'all':{'exact':m['exact'],'total':m['total']}}}})
     except Exception as ex:row=dict(status='failed',error=f'{type(ex).__name__}: {ex}',traceback=traceback.format_exc());r['failed_runs']+=1
     row.update(study=s,domain=domain,seed=seed,arm=arm,method=method,seconds=time.monotonic()-t);r['runs'].append(row);r['completed_runs']=i;save(output,r);emit('LAB_SAVED')
 def stats(vals):return dict(mean=float(np.mean(vals)),std=float(np.std(vals)),n=len(vals),seed_values=vals) if vals else dict(mean=None,std=None,n=0,seed_values=[])
 r['summary']={}
 for s,(_,arms) in STUDIES.items():
  r['summary'][s]={}
  for d in DOM(s):
   r['summary'][s][d]={}
   for a in arms:
    rows=[q for q in r['runs'] if q['status']=='complete' and (q['study'],q['domain'],q['arm'])==(s,d,a)];r['summary'][s][d][a]={k:stats([v for q in rows if (v:=get(q,k)) is not None]) for k in ('metrics.macro','metrics.accuracy')+FIELDS.get(s,())}
 r.update(state='complete',all_runs_successful=not r['failed_runs'],seconds=time.monotonic()-start);save(output,r);emit('LAB_SAVED');return r
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('model',choices=['fresh']);p.add_argument('--steps',type=int,default=STEPS);p.add_argument('--output',required=True);a=p.parse_args();assert a.steps==STEPS;run(a.output)
