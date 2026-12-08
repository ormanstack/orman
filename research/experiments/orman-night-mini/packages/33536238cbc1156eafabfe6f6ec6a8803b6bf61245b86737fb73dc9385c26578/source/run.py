"""Night shift: transfer of a learned representation to held-out text intents.
No private/application data. Fixed preregistered arms; no test-driven selection.
"""
from base import *
import base, collections, urllib.request
from text_data import download,features,unit,norm
NAME='Gece Vardiyası · İlk Mini Öğrenici'; VERSION='night-mini-1'; STEPS=16000; base.STEPS=STEPS
DOMAINS=('massive-tr','clinc-en'); SEEDS=tuple(range(17001,17007))
ARMS=('raw_char','raw_hybrid','random_256','supervised_128','supervised_256','supervised_512','pair_128','pair_256','pair_512','shuffled_256')
TOTAL=len(DOMAINS)*len(SEEDS)*len(ARMS)
CLINC='https://raw.githubusercontent.com/clinc/oos-eval/828f8093932c8fe6ca7936c3d2e52903b1c523de/data/data_full.json'
CLINC_HASH='36923c3705a59e08fe9c3883d8bc2dd966ef93e22cb78ac41171782a698d56e0'
BASED=['text-mini-proto','text-mini-unknown','text-boundary-reject','text-boundary-cost','five-learning-transfer','ten-query','ten-correction','ten-memory','integrated-verify']
LIMIT='MASSIVE Turkish reused; CLINC150 independent corpus in English, not an independent Turkish test or direct cross-language weight transfer. Both are single-intent command datasets, not spontaneous chat or general understanding. Fixed hashed inputs, exact dedup only; lexical similarity diagnostic not paraphrase leakage proof. Base and target categories separated per seed; seeds overlap across folds. Labeled base pretraining costs more than raw and random controls; target labels matched. Balanced target seed anchors and oracle query feedback are simulated. No external LLM, no Collect/Dictionary/Brain, no tools executed. No model promotion. Raw and random arms do not train. Equal steps for neural arms but different computation and objective. Open-set threshold fit on known dev; test only evaluation. Explicit CLINC OOS is not used for training. Longer training not guaranteed beneficial.'
STUDIES={
 '1':'Temsilin temeli: ham karakter, karma, rastgele ve öğrenilmiş temsil',
 '2':'Az örnekle yeni kategori: 2/4/8/16 çapa',
 '3':'Öğrenme eğrisi: 1000/4000/8000/16000 adım, yalnız dev',
 '4':'Yeni ilişkiler: saklı kategorilerde aynı/farklı çift AUROC',
 '5':'Yüzey benzerliğinden uzaklaşma: düşük sözcük/karakter benzerliği alt grubu',
 '6':'Bilmediğini bilme: ayrı bilinmeyenler ve CLINC gerçek OOS',
 '7':'Merak: rastgele ve düşük margin ile aynı sorgu bütçesi',
 '8':'Doğrulama: yapay hatalı etiketlerden rastgele/şüpheli seçimle düzeltme',
 '9':'Unutmama: yeni kategoriler eklenirken eski çapaları tutma veya silme',
 '10':'Maliyet ve güven: parametre, süre, risk-kapsama; kapasite kıyası'}

def load(domain):
 if domain=='massive-tr':
  rows,a=download();assert a['turkish_sha256']=='7823b94a69fd1f249e06b3535e33dcf113ad0bb9493439bc2c9131552ac0ef29';return rows,a
 with urllib.request.urlopen(CLINC,timeout=120) as f: raw=f.read(32*1024*1024+1)
 assert len(raw)<=32*1024*1024
 h=hashlib.sha256(raw).hexdigest();assert h==CLINC_HASH, 'CLINC source checksum differs; do not silently substitute'
 d=json.loads(raw);groups=collections.defaultdict(list)
 for key,part in [('train','train'),('val','dev'),('test','test'),('oos_test','test')]:
  for i,(t,y) in enumerate(d[key]):
   t=' '.join(t.lower().split());assert t and isinstance(y,str);groups[t].append((f'{key}:{i}',part,t,'__oos__' if key=='oos_test' else y))
 rows=[]; removed=0
 for g in groups.values():
  if len({(r[1],r[3]) for r in g})!=1:removed+=len(g);continue
  rows.append(g[0]);removed+=len(g)-1
 assert len(set(r[3] for r in rows if r[1]=='train'))>=140
 return rows,dict(url=CLINC,sha256=h,removed_duplicate_or_conflict=removed,counts=dict(collections.Counter(r[1] for r in rows)),source='Larson et al. 2019, https://aclanthology.org/D19-1131/')

def prepare(rows,seed):
 ids=np.array([r[0] for r in rows]);part=np.array([r[1] for r in rows]);labels=np.array([r[3] for r in rows]);tr=np.flatnonzero(part=='train');dv=np.flatnonzero(part=='dev');te=np.flatnonzero(part=='test');rng=np.random.default_rng(seed)
 eligible=sorted(k for k in set(labels[tr]) if sum(labels[tr]==k)>=24 and sum(labels[dv]==k)>=4 and sum(labels[te]==k)>=4)
 assert len(eligible)>=36
 p=rng.permutation(eligible); nb=min(48,len(p)-24); bk=np.sort(p[:nb]);tk=np.sort(p[nb:nb+12]); proxy=np.sort(p[nb+12:nb+18]);hidden=np.array(sorted(set(labels[te])-set(bk)-set(tk)-set(proxy)-{'__oos__'}));assert len(hidden)>=6
 btr=tr[np.isin(labels[tr],bk)];bdv=dv[np.isin(labels[dv],bk)];tv=dv[np.isin(labels[dv],tk)];pv=dv[np.isin(labels[dv],proxy)];kt=te[np.isin(labels[te],tk)];ut=te[np.isin(labels[te],hidden)];ot=te[labels[te]=='__oos__']
 # Fixed per-class pools; target anchors nested; query candidates only target train.
 pools=[rng.permutation(tr[labels[tr]==k]) for k in tk]; anchors=np.stack([p[:16] for p in pools]); query=np.concatenate([p[16:48] for p in pools]);assert all(len(p)>=24 for p in pools)
 # bounded evaluation costs, class-balanced held-out samples
 def cap(ix,n):return np.concatenate([rng.permutation(ix[labels[ix]==k])[:n] for k in sorted(set(labels[ix]))])
 kt=cap(kt,32);ut=cap(ut,24);ot=rng.permutation(ot)[:400];bdv=cap(bdv,24);tv=cap(tv,32);pv=cap(pv,32)
 assert not(set(btr)&set(anchors.ravel()) or set(query)&set(anchors.ravel()));assert not(set(bk)&set(tk) or set(tk)&set(hidden) or set(proxy)&set(hidden));assert len(kt)>0 and len(ut)>0
 ty=np.array([np.searchsorted(tk,k) if k in tk else -1 for k in labels]);by=np.array([np.searchsorted(bk,k) if k in bk else -1 for k in labels]);
 data=dict(btr=btr,bdv=bdv,tv=tv,pv=pv,kt=kt,ut=ut,ot=ot,anchors=anchors,query=query,ty=ty,by=by,bk=bk,tk=tk,proxy=proxy,hidden=hidden,ids=ids)
 audit={k:ids[data[k]].tolist() for k in ('btr','bdv','tv','pv','kt','ut','ot','anchors','query')};audit.update({k:data[k].tolist() for k in ('bk','tk','proxy','hidden')});return data,audit

def proto(z,ix,y,k):
 return unit(np.stack([z[ix[y==c]].mean(0) if np.any(y==c) else np.zeros(z.shape[1],np.float32) for c in range(k)]))
def predict(z,p,ix):
 q=z[ix]@p.T;s=np.sort(q,axis=1);return q.argmax(1),s[:,-1],s[:,-1]-s[:,-2]
def auc(s,y):
 y=np.asarray(y,bool);s=np.asarray(s);order=np.argsort(s);s0=s[order];r=np.empty(len(s));i=0
 while i<len(s):
  j=np.searchsorted(s0,s0[i],side='right');r[order[i:j]]=(i+1+j)/2;i=j
 n=int(y.sum());m=len(y)-n;return float((r[y].sum()-n*(n+1)/2)/(n*m)) if n and m else None

def train_encoder(x,data,arm,seed):
 h=int(arm.rsplit('_',1)[1]);rng=np.random.default_rng(seed+81);dim=x.shape[1];k=len(data['bk']);pool=data['btr'];labels=data['by'][pool];
 # unit-norm hashed input; multiply by sqrt(dim) so standard fan-in init has O(1) activations.
 w=rng.normal(0,1/np.sqrt(dim),(dim,h)).astype(np.float32);b=np.zeros(h,np.float32);v=rng.normal(0,1/np.sqrt(h),(h,k)).astype(np.float32);c=np.zeros(k,np.float32);pars=[w,b,v,c] if not arm.startswith('pair') else [w,b];mom=[np.zeros_like(p) for p in pars];var=[np.zeros_like(p) for p in pars];scale=np.float32(np.sqrt(dim));curve=[]
 def encode(ix):return unit(np.tanh((x[ix]*scale)@w+b))
 if arm=='random_256':progress(STEPS);return encode(np.arange(len(x))),[],int(w.size+b.size),0
 shuffle=arm.startswith('shuffled');labels=rng.permutation(labels) if shuffle else labels;cl=[pool[labels==i] for i in range(k)];assert all(len(a)>0 for a in cl)
 bypool=np.full(len(x),-1);bypool[pool]=labels
 for j in range(1,STEPS+1):
  if arm.startswith('pair'):
   cls=rng.integers(k,size=64);same=np.arange(64)<32;other=np.where(same,cls,(cls+rng.integers(1,k,size=64))%k);i1=np.array([rng.choice(cl[i]) for i in cls]);i2=np.array([rng.choice(cl[i]) for i in other]);xx=x[np.r_[i1,i2]]*scale;z=np.tanh(xx@w+b);diff=z[:64]-z[64:];dist=np.mean(diff*diff,axis=1);coef=np.where(same,1.,np.where(dist<.5,-1.,0.)).astype(np.float32);g=2*diff*coef[:,None]/(64*h);dz=np.concatenate([g,-g])*(1-z*z);grads=[xx.T@dz,dz.sum(0)]
  else:
   ix=rng.choice(pool,128);xx=x[ix]*scale;z=np.tanh(xx@w+b);logit=z@v+c;logit-=logit.max(1,keepdims=True);p=np.exp(logit);p/=p.sum(1,keepdims=True);p[np.arange(len(ix)),bypool[ix]]-=1;p/=len(ix);dz=(p@v.T)*(1-z*z);grads=[xx.T@dz,dz.sum(0),z.T@p,p.sum(0)]
  for a,m,s,g in zip(pars,mom,var,grads):
   m*=.9;m+=.1*g;s*=.999;s+=.001*g*g;a-=.001*(m/(1-.9**j))/(np.sqrt(s/(1-.999**j))+1e-8)
  if j%200==0:progress(j)
  if j in (1000,4000,8000,16000):
   # Only base and target development, never final test, for learning curve.
   a=data['anchors'][:,:8].ravel();y=data['ty'][a];zi=encode(np.r_[a,data['tv']]);pr=proto(zi,np.arange(len(a)),y,len(data['tk']));pred= (zi[len(a):]@pr.T).argmax(1);curve.append(dict(step=j,target_dev=score(pred,data['ty'][data['tv']]),base_dev=None))
   ba=np.concatenate([g[:min(16,len(g))] for g in cl]);zz=encode(np.r_[ba,data['bdv']]);pp=proto(zz,np.arange(len(ba)),bypool[ba],k);curve[-1]['base_dev']=score((zz[len(ba):]@pp.T).argmax(1),data['by'][data['bdv']])
 return encode(np.arange(len(x))),curve,int(sum(p.size for p in pars)),STEPS

def assess(z,xraw,d,seed):
 rng=np.random.default_rng(seed+90);a=d['anchors'];y=d['ty'];k=len(d['tk']);kt=d['kt'];ut=d['ut'];ot=d['ot'];tv=d['tv'];pv=d['pv'];res={};
 # 1/2 novel target classes, matched gold anchor budget.
 for n in (2,4,8,16):
  ix=a[:,:n].ravel();p=proto(z,ix,y[ix],k);pred,_,_=predict(z,p,kt);res[str(n)]=score(pred,y[kt])
 ix=a.ravel();p=proto(z,ix,y[ix],k);pred,sim,margin=predict(z,p,kt);base_score=res['16']
 # 4 same/different relation on target test, no training labels from target test.
 pairs=[];truth=[];groups=[kt[y[kt]==c] for c in range(k)];assert all(len(g)>=2 for g in groups)
 for _ in range(600):
  c=int(rng.integers(k));q=int((c+rng.integers(1,k))%k);i,j=rng.choice(groups[c],2,replace=False);pairs.append((int(i),int(j)));truth.append(1);pairs.append((int(i),int(rng.choice(groups[q]))));truth.append(0)
 pp=np.array(pairs);ps=np.sum(z[pp[:,0]]*z[pp[:,1]],axis=1);pair=dict(auc=auc(ps,truth),pairs=d['ids'][pp].tolist(),truth=truth,scores=ps.tolist())
 # 5 surface-near and far split fixed in raw char space, identical across arms.
 near=(xraw[kt]@xraw[ix].T).max(1)>=.65;surface={key:score(pred[m],y[kt][m]) if m.any() else None for key,m in [('near',near),('far',~near)]}
 # 6/10 refusal and risk coverage. Calibration only target dev. Surrogate dev used for diagnostic AUC, not threshold selection.
 tt=np.r_[kt,ut,ot];gt=np.r_[y[kt],np.full(len(ut)+len(ot),-1)];known=gt>=0;tp,ts,tm=predict(z,p,tt);_,cs,cm=predict(z,p,tv);_,vs,vm=predict(z,p,pv);refusal={}
 for name,s,c,v in [('similarity',ts,cs,vs),('margin',tm,cm,vm)]:
  rec=dict(auc=auc(s,known),proxy_dev_auc=auc(np.r_[c,v],np.r_[np.ones(len(c),bool),np.zeros(len(v),bool)]),scores=s.tolist(),dev_scores=c.tolist(),curves=[])
  for accept in (.7,.8,.9,.95,1.):
   th=float(np.sort(c)[min(len(c)-1,int(np.floor((1-accept)*len(c)+1e-8)))]);out=np.where(s<th,-1,tp);ok=out!=-1;rec['curves'].append(dict(target_accept=accept,threshold=th,known_false_rejection=float((~ok[known]).mean()),known_correct_accept=float((out[known]==gt[known]).mean()),hidden_recall=float((~ok[len(kt):len(kt)+len(ut)]).mean()),explicit_oos_recall=float((~ok[-len(ot):]).mean()) if len(ot) else None,accepted_precision=float((out[ok]==gt[ok]).mean()) if ok.any() else None,coverage=float(ok.mean())))
  refusal[name]=rec
 # 7 active acquisition: matched 48 additional labels, oracle reveals query label only after selection.
 active={}
 for arm in ('random','uncertainty'):
  rr=np.random.default_rng(seed+91);used=a[:,:2].ravel().tolist();remaining=d['query'].copy();trajectory=[];queries=[]
  for step in range(48):
   u=np.array(used);pr=proto(z,u,y[u],k)
   if arm=='random':j=int(rr.integers(len(remaining)))
   else:_,_,m=predict(z,pr,remaining);j=int(m.argmin())
   q=int(remaining[j]);queries.append(q);used.append(q);remaining=np.delete(remaining,j)
   if (step+1)%12==0:
    u=np.array(used);pr=proto(z,u,y[u],k);pred2,_,_=predict(z,pr,kt);trajectory.append(dict(extra=step+1,metrics=score(pred2,y[kt])))
  active[arm]=dict(query_ids=d['ids'][queries].tolist(),labels=y[queries].tolist(),trajectory=trajectory)
 # 8 same initial corrupted labels, matched 24 gold checks. Suspect uses leave-one-out neighbors, no gold until queried.
 rr=np.random.default_rng(seed+92);obs=y[ix].copy();flip=rr.random(len(ix))<.2;obs[flip]=(obs[flip]+rr.integers(1,k,size=int(flip.sum())))%k;mat=z[ix]@z[ix].T;np.fill_diagonal(mat,-np.inf);nbr=np.argsort(mat,axis=1)[:,-5:];risk=(obs[nbr]!=obs[:,None]).mean(1);noise={}
 for arm,check in [('none',np.array([],int)),('random',rr.choice(len(ix),24,replace=False)),('suspect',np.argsort(-risk,kind='stable')[:24]),('clean_reference',np.arange(len(ix)))]:
  ob=obs.copy();ob[check]=y[ix][check];pr=proto(z,ix,ob,k);pred3,_,_=predict(z,pr,kt);noise[arm]=dict(check_indices=check.tolist(),remaining_errors=int((ob!=y[ix]).sum()),labels=ob.tolist(),metrics=score(pred3,y[kt]))
 # 9 fixed representation; compare retention of old anchors, not neural weight forgetting.
 old=a[:6,:8].ravel();new=a[6:,:8].ravel();oi=kt[y[kt]<6];ni=kt[y[kt]>=6];pr=proto(z,old,y[old],6);before=score(predict(z,pr,oi)[0],y[oi]);ret={}
 for arm,oi_store in [('discard',np.array([],int)),('replay_2',a[:6,:2].ravel()),('replay_8',old)]:
  u=np.r_[oi_store,new];pr=proto(z,u,y[u],k);# explicitly mask classes for which no memory remains
  available=np.unique(y[u]);qq=z[kt]@pr[available].T;out=available[qq.argmax(1)];ret[arm]=dict(old=score(out[y[kt]<6],y[oi]),new=score(out[y[kt]>=6],y[ni]),all=score(out,y[kt]),memory_count=len(oi_store))
 return dict(metrics=base_score,sample_curve=res,pair=pair,surface=surface,near_mask=near.tolist(),refusal=refusal,open_truth=gt.tolist(),open_predictions=tp.tolist(),active=active,noise=noise,noise_initial=obs.tolist(),noise_truth=y[ix].tolist(),retention=dict(old_before=before,arms=ret))

def main(output):
 start=time.monotonic();report=dict(state='running',display_name=NAME,version=VERSION,config=dict(domains=DOMAINS,seeds=SEEDS,arms=ARMS,steps=STEPS,studies=STUDIES,limitations=LIMIT,research_kind='yeni ve derinleştirme',based_on=BASED),datasets={},sources={},runs=[],completed_runs=0,failed_runs=0,collect_reads=0,collect_writes=0,brain_writes=0);save(output,report)
 try:
  for domain in DOMAINS:
   emit('LAB_ELI5',text=f'{domain} · kamuya açık veri hazırlanıyor.');rows,src=load(domain);report['sources'][domain]=src;wc=[features(r[2]) for r in rows];w=np.stack([a for a,b in wc]).astype(np.float32);c=np.stack([b for a,b in wc]).astype(np.float32);x=unit(np.concatenate([w,c],axis=1));del wc,w
   for seed in SEEDS:
    d,audit=prepare(rows,seed);report['datasets'][f'{domain}:{seed}']=audit;save(output,report)
    for arm in ARMS:
     i=len(report['runs'])+1;t=time.monotonic();emit('LAB_RUN',index=i,total=TOTAL,method=arm,seed=seed,domain=domain,guided=False,label=f'{domain} · {arm}');progress(0)
     try:
      if arm.startswith('raw_'):z=c if arm=='raw_char' else x;curve=[];params=0;updates=0;progress(STEPS)
      else:z,curve,params,updates=train_encoder(x,d,arm,seed)
      train_seconds=time.monotonic()-t;r=assess(z,c,d,seed);m=r['metrics'];r.update(status='complete',learning_curve=curve,parameters=params,updates=updates,train_seconds=train_seconds,representation_dim=z.shape[1],tests={'novel':{'groups':{'all':{'exact':m['exact'],'total':m['total']}}}})
     except Exception as e:r=dict(status='failed',error=str(e),traceback=traceback.format_exc());report['failed_runs']+=1
     r.update(domain=domain,seed=seed,arm=arm,method=arm,seconds=time.monotonic()-t);report['runs'].append(r);report['completed_runs']=i;save(output,report);emit('LAB_SAVED')
  report.update(state='complete',all_runs_successful=report['failed_runs']==0 and len(report['runs'])==TOTAL,seconds=time.monotonic()-start);save(output,report);emit('LAB_SAVED')
 except Exception as e:
  report.update(state='failed',error=str(e),traceback=traceback.format_exc(),all_runs_successful=False,seconds=time.monotonic()-start);save(output,report);emit('LAB_SAVED');raise
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('model',choices=['fresh']);p.add_argument('--steps',type=int,default=STEPS);p.add_argument('--output',required=True);args=p.parse_args();assert args.steps==STEPS;main(args.output)
