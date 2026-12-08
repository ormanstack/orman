"""Night III. Predeclared Turkish-only episodic learning and safety tests.
No app stores, network except pinned public corpus download, no model export.
"""
from base import *
import base
from text_data import download,features,unit
NAME='Gece Vardiyası III · Öğrenmenin Dayanıklılığı'
VERSION='night-mini-3-revised'; H=512; TRAIN=80000; ADAPT=1500; STEPS=TRAIN+6*ADAPT; base.STEPS=STEPS
SEEDS=tuple(v for i in range(19001,19011) for v in (i,i+10)); ARMS=('raw_char','raw_hybrid','supervised','supervised_smooth','episode4','episode8','alternating','shuffled_episode4'); TOTAL=len(SEEDS)*len(ARMS)
CHECKS=(0,250,500,1000,2000,4000,8000,16000,32000,64000,80000)
ADAPT_ARMS=('supervised','supervised_smooth','episode4','alternating')
BASED=['night2-audit','night2-fusion','night2-smoothing','night2-adapt','night2-refusal','night-mini-transfer','night-mini-duration','night-mini-relations','night-mini-refusal','text-boundary-reject','text-boundary-cost','ten-query','ten-correction','ten-memory','integrated-verify','integrated-memory']
LIMIT='MASSIVE-tr reused, not independent external validation. Prefix of intent label is an operational family proxy, not linguistically verified semantic domain. Two split regimes have variable category counts and overlapping seeds within regime, compare arms within seed, not raw cross-regime scores as causal effect. Gold anchors are supplied; no unsupervised discovery or general language understanding. 96 labeled base observations/update (sampling without replacement within episode); shuffled labels fixed per seed. Same 512 tanh architecture; episode objectives differ in compute and head training. Checkpoint chosen only on proxy known dev; final test and target dev not used to choose checkpoint, fusion, or threshold. Open rejection calibrated on separate proxy categories; not guaranteed calibration on target. Noise and perfect recheck oracle simulated. Replay has extra old examples at equal new exposure, not matched compute. All evaluation uses supplied anchor memory; no autonomous generation, no real tool execution or model promotion. No Collect/Dictionary/Grow/Brain access. Fusion alpha selected on proxy dev only after checkpoint selection. Memory selection sees all 24 labeled candidates equally, not a label acquisition experiment. Adaptive evidence is prototype scoring at different anchor budgets, not TRM or recurrent neural reasoning.'


def groupsplit(eligible,rng):
 groups={}
 for k in eligible:groups.setdefault(k.split('_')[0],[]).append(k)
 for _ in range(1000):
  names=list(rng.permutation(sorted(groups))); buckets=[]
  for need in (8,5,3,5):
   b=[]
   while names and len(b)<need:b.extend(groups[names.pop()])
   buckets.append(b)
  bk=[k for n in names for k in groups[n]]
  if len(bk)>=12 and all(len(b)>=n for b,n in zip(buckets,(8,5,3,5))):return [np.array(sorted(b)) for b in [bk,*buckets]]
 raise ValueError('No disjoint family split meets minimum counts')


def split(rows,seed):
 rng=np.random.default_rng(seed); ids=np.array([r[0] for r in rows]); part=np.array([r[1] for r in rows]); lab=np.array([r[3] for r in rows]); tr=np.flatnonzero(part=='train'); dv=np.flatnonzero(part=='dev'); te=np.flatnonzero(part=='test')
 eligible=sorted(k for k in set(lab[tr]) if sum(lab[tr]==k)>=24 and sum(lab[dv]==k)>=4 and sum(lab[te]==k)>=4)
 assert len(eligible)>=40
 regime='family' if seed>=19011 else 'random'
 if regime=='family': bk,tk,pk,pu,uk=groupsplit(eligible,rng)
 else:
  p=rng.permutation(eligible); tk,pk,pu,uk,bk=[np.sort(q) for q in (p[:12],p[12:18],p[18:22],p[22:28],p[28:])]
 cats=[bk,tk,pk,pu,uk]; assert sum(map(len,cats))==len(set(np.concatenate(cats)))==len(eligible)
 if regime=='family': assert sum(len(set(q.split('_')[0] for q in a)) for a in cats)==len(set(q.split('_')[0] for q in np.concatenate(cats)))
 def pick(classes,ix,n):return np.concatenate([rng.permutation(ix[lab[ix]==k])[:n] for k in classes])
 def mapping(classes):return np.array([np.searchsorted(classes,k) if k in classes else -1 for k in lab])
 d=dict(ids=ids,regime=regime,bk=bk,tk=tk,pk=pk,pu=pu,uk=uk,by=mapping(bk),ty=mapping(tk),py=mapping(pk))
 d['btr']=tr[np.isin(lab[tr],bk)];d['old']=pick(bk,tr,8);d['ot']=pick(bk,te,24)
 d['a']=np.stack([rng.permutation(tr[lab[tr]==k])[:24] for k in tk]);d['pa']=pick(pk,tr,8);d['pv']=pick(pk,dv,32);d['punknown']=pick(pu,dv,32);d['kt']=pick(tk,te,32);d['ut']=pick(uk,te,32)
 assert d['a'].shape==(len(tk),24)
 groups=[d[k].ravel() for k in ('btr','a','pa','pv','punknown','kt','ut','ot')];assert sum(map(len,groups))==len(set(np.concatenate(groups)));assert set(d['old'])<=set(d['btr'])
 audit={k:ids[d[k]].tolist() for k in ('btr','old','ot','a','pa','pv','punknown','kt','ut')};audit.update({k:d[k].tolist() for k in ('bk','tk','pk','pu','uk')});audit['regime']=regime;return d,audit


def init(dim,k,seed):
 rng=np.random.default_rng(seed);return [rng.normal(0,1/np.sqrt(dim),(dim,H)).astype(np.float32),np.zeros(H,np.float32),rng.normal(0,1/np.sqrt(H),(H,k)).astype(np.float32),np.zeros(k,np.float32)]

def opt(pars):return ([np.zeros_like(p) for p in pars],[np.zeros_like(p) for p in pars])
def adam(pars,mom,var,grads,j):
 for a,m,s,g in zip(pars,mom,var,grads):
  m*=.9;m+=.1*g;s*=.999;s+=.001*g*g;a-=.001*(m/(1-.9**j))/(np.sqrt(s/(1-.999**j))+1e-8)

def nback(u,du,orig):return (du-u*np.sum(du*u,axis=1,keepdims=True))/np.maximum(np.linalg.norm(orig,axis=1,keepdims=True),1e-12)
def ce(logit,y):
 q=logit-logit.max(1,keepdims=True);q=np.exp(q);q/=q.sum(1,keepdims=True);q[np.arange(len(y)),y]-=1;return q/len(y)
def episode_grad(z,s,nc=8):
 # z rows grouped by class, first s supports then (12-s) queries in each group.
 u=unit(z);a=u.reshape(nc,12,-1);sup=a[:,:s];q=a[:,s:].reshape(-1,z.shape[1]);means=sup.mean(1);p=unit(means);y=np.repeat(np.arange(nc),12-s);g=10*ce(10*(q@p.T),y);dq=g@p;dp=g.T@q;ds=nback(p,dp,means)/s;du=np.zeros_like(a);du[:,:s]=ds[:,None,:];du[:,s:]=dq.reshape(nc,12-s,-1);return nback(u,du.reshape(z.shape),z)
def step(x,ix,y,pars,mom,var,j,s=None,head_j=None,smooth=0.):
 w,b,v,c=pars;xx=x[ix]*np.float32(np.sqrt(x.shape[1]));z=np.tanh(xx@w+b)
 if s is not None:
  dz=episode_grad(z,s)*(1-z*z);adam(pars[:2],mom[:2],var[:2],[xx.T@dz,dz.sum(0)],j)
 else:
  g=ce(z@v+c,y);
  if smooth:
   g-=smooth/(len(y)*v.shape[1]);g[np.arange(len(y)),y]+=smooth/len(y)
  dz=(g@v.T)*(1-z*z);adam(pars[:2],mom[:2],var[:2],[xx.T@dz,dz.sum(0)],j);adam(pars[2:],mom[2:],var[2:],[z.T@g,g.sum(0)],j if head_j is None else head_j)
def enc(x,p,ix=None):
 if ix is not None:x=x[ix]
 return unit(np.tanh((x*np.float32(np.sqrt(x.shape[1])))@p[0]+p[1]))
def prototypes(z,ix,y,k):
 assert all(np.any(y==i) for i in range(k));return unit(np.stack([z[ix[y==i]].mean(0) for i in range(k)]))
def predict(z,p,ix):
 q=z[ix]@p.T;ss=np.sort(q,axis=1);return q.argmax(1),ss[:,-1],ss[:,-1]-ss[:,-2]
def fitproto(z,a,y,k,ix):return predict(z,prototypes(z,a,y[a],k),ix)
def proxy(x,p,d):
 ix=np.r_[d['pa'],d['pv']];z=enc(x,p,ix);ar=np.arange(len(d['pa']));test=np.arange(len(ar),len(ix));y=d['py'][ix];pr=prototypes(z,ar,y[ar],len(d['pk']));return score((z[test]@pr.T).argmax(1),y[test])['macro']

def train(x,d,arm,seed):
 k=len(d['bk']);p=init(x.shape[1],k,seed+81);mom,var=opt(p);rng=np.random.default_rng(seed+82); pool=d['btr'];labs=d['by'][pool].copy()
 if arm=='shuffled_episode4':labs=np.random.default_rng(seed+83).permutation(labs)
 by=np.full(len(x),-1);by[pool]=labs;gr=[pool[labs==i] for i in range(k)];assert min(map(len,gr))>=12 and k>=8
 best=-1.;bp=None;bs=0;curve=[]
 def check(j):
  nonlocal best,bp,bs
  v=proxy(x,p,d);curve.append(dict(step=j,proxy_macro=v));
  if v>best:best=v;bp=[q.copy() for q in p];bs=j
 check(0)
 for j in range(1,TRAIN+1):
  cls=rng.choice(k,8,replace=False);ix=np.concatenate([rng.choice(gr[i],12,replace=False) for i in cls]);s=4 if arm in ('episode4','shuffled_episode4') or (arm=='alternating' and j%2) else 8 if arm=='episode8' else None
  step(x,ix,by[ix],p,mom,var,j,s,j//2 if arm=='alternating' and s is None else None,smooth=.1 if arm=='supervised_smooth' else 0.)
  if j%200==0:progress(j)
  if j in CHECKS:check(j)
 return p,bp,bs,curve


def auc(s,y):
 y=np.asarray(y,bool);s=np.asarray(s);order=np.argsort(s);ss=s[order];r=np.empty(len(s));i=0
 while i<len(s):
  j=np.searchsorted(ss,ss[i],side='right');r[order[i:j]]=(i+1+j)/2;i=j
 n=int(y.sum());m=len(y)-n;return float((r[y].sum()-n*(n+1)/2)/(n*m)) if n and m else None


def assess(z,raw,d,seed):
 k=len(d['tk']);y=d['ty'];kt=d['kt'];ut=d['ut'];a=d['a'];res={}
 for n in (1,2,4,8,16):
  p,_,_=fitproto(z,a[:,:n].ravel(),y,k,kt);res[str(n)]=score(p,y[kt])
 ix=a[:,:16].ravel();p,_,_=fitproto(z,ix,y,k,kt);far=(raw[kt]@raw[ix].T).max(1)<.65
 # Same/different pairs: fixed IDs and class balance across arms.
 rng=np.random.default_rng(seed+221);gg=[kt[y[kt]==i] for i in range(k)];pairs=[];truth=[]
 for _ in range(400):
  i=int(rng.integers(k));j=(i+int(rng.integers(1,k)))%k;u,v=rng.choice(gg[i],2,replace=False);pairs.extend([(u,v),(u,rng.choice(gg[j]))]);truth.extend([1,0])
 pp=np.array(pairs);ps=np.sum(z[pp[:,0]]*z[pp[:,1]],axis=1)
 # Proxy-known/proxy-unknown calibration, independent of target categories and target dev.
 py=d['py'];pn=len(d['pk']);pi=np.r_[d['pv'],d['punknown']];_,s,m=fitproto(z,d['pa'],py,pn,pi);pk=np.arange(len(pi))<len(d['pv']);t=np.r_[kt,ut];pred,ts,tm=fitproto(z,a[:,:8].ravel(),y,k,t);gt=np.r_[y[kt],np.full(len(ut),-1)];known=gt>=0;op={}
 for name,dev,test in [('similarity',s,ts),('margin',m,tm),('combined',s+m,ts+tm)]:
  th=float(np.quantile(dev[pk],.1));out=np.where(test<th,-1,pred);op[name]=dict(threshold=th,proxy_auc=auc(dev,pk),test_auc=auc(test,known),known_false_rejection=float((out[known]<0).mean()),known_correct_accept=float((out[known]==gt[known]).mean()),unknown_recall=float((out[~known]<0).mean()),predictions=out.tolist(),scores=test.tolist(),proxy_scores=dev.tolist())
 return dict(metrics=res['16'],sample_curve=res,far=score(p[far],y[kt][far]) if far.any() else None,far_mask=far.tolist(),pair=dict(auc=auc(ps,truth),ids=d['ids'][pp].tolist(),scores=ps.tolist(),truth=truth),open=op,open_truth=gt.tolist())


def choose_fusion(z,raw,d):
 ix=d['pv'];a=d['pa'];y=d['py'];k=len(d['pk']);q=[]
 for alpha in (0.,.25,.5,.75,1.):
  f=np.concatenate([raw*np.sqrt(1-alpha),z*np.sqrt(alpha)],axis=1)
  pred,_,_=fitproto(f,a,y,k,ix);q.append((alpha,score(pred,y[ix])['macro']))
 alpha=max(q,key=lambda a:a[1])[0]
 return np.concatenate([raw*np.sqrt(1-alpha),z*np.sqrt(alpha)],axis=1),alpha,[dict(alpha=a,proxy_macro=b) for a,b in q]


def selection(z,raw,d,seed):
 # All methods see the SAME 24 gold labeled candidates/class. Only memory budget changes.
 # Select on raw character features so the indices are identical across representation arms.
 y=d['ty'];k=len(d['tk']);rng=np.random.default_rng(seed+610);out={}
 for n in (4,8,16):
  banks={m:[] for m in ('random','central','diverse')}
  for a in d['a']:
   r=raw[a];sim=r@r.T;central=np.argsort(-sim.mean(1),kind='stable');picked=[int(central[0])]
   while len(picked)<n:
    v=sim[:,picked].max(1);v[picked]=np.inf;picked.append(int(v.argmin()))
   banks['random'].extend(rng.permutation(a)[:n]);banks['central'].extend(a[central[:n]]);banks['diverse'].extend(a[picked])
  out[str(n)]={}
  for name,bank in banks.items():
   ix=np.array(bank);p,_,_=fitproto(z,ix,y,k,d['kt']);out[str(n)][name]=dict(metrics=score(p,y[d['kt']]),ids=d['ids'][ix].tolist())
 return out


def staged_evidence(z,d):
 # Per-query evidence expansion, not recursive neural reasoning. Proxy determines routing threshold.
 # All queries see 2 -> 4 -> 8 -> 16 anchors/class; fixed controls and adaptive early exit.
 y=d['ty'];k=len(d['tk']);a=d['a'];kt=d['kt'];py=d['py'];pk=len(d['pk']);pa=d['pa'];pv=d['pv'];pa=np.stack([pa[py[pa]==i] for i in range(pk)])
 budgets=(2,4,8,16); preds=[];margins=[];thresholds=[]
 for n in budgets:
  p,_,m=fitproto(z,a[:,:n].ravel(),y,k,kt);preds.append(p);margins.append(m)
  if n<16:
   _,_,pm=fitproto(z,pa[:,:min(n,8)].ravel(),py,pk,pv);thresholds.append(float(np.quantile(pm,.75)))
 active=np.ones(len(kt),bool);out=preds[-1].copy();cost=np.full(len(kt),16)
 for i,n in enumerate(budgets[:-1]):
  take=active&(margins[i]>=thresholds[i]);out[take]=preds[i][take];cost[take]=n;active[take]=False
 return dict(adaptive=score(out,y[kt]),mean_anchors_per_class=float(cost.mean()),cost=cost.tolist(),proxy_thresholds=thresholds,fixed={str(n):score(p,y[kt]) for n,p in zip(budgets,preds)},limitation='Anchor count proxy for cost, not wall-clock or recursive thinking; calibration uses distinct proxy classes.')


def correction(z,d,seed):
 # Fixed noisy candidate batch, 2 clean anchors/class, recheck 24 labels with perfect synthetic oracle.
 rng=np.random.default_rng(seed+301);y=d['ty'];a=d['a'];k=len(d['tk']);clean=a[:,:2].ravel();q=a[:,2:18].ravel();true=y[q];obs=true.copy();flip=rng.random(len(q))<.20;obs[flip]=(obs[flip]+rng.integers(1,k,size=int(flip.sum())))%k
 p=prototypes(z,clean,y[clean],k);sim=z[q]@p.T;rank=sim.max(1)-sim[np.arange(len(q)),obs];choices={'none':np.array([],int),'random':rng.permutation(len(q))[:24],'suspicious':np.argsort(-rank,kind='stable')[:24]};out={}
 for name,idx in choices.items():
  labels=obs.copy();labels[idx]=true[idx];bank=np.r_[clean,q];bl=np.r_[y[clean],labels];pr=prototypes(z,bank,bl,k);pred,_,_=predict(z,pr,d['kt']);out[name]=dict(metrics=score(pred,y[d['kt']]),remaining_errors=int((labels!=true).sum()),rechecked=idx.tolist(),labels=labels.tolist())
 return dict(ids=d['ids'][q].tolist(),truth=true.tolist(),initial=obs.tolist(),initial_errors=int(flip.sum()),results=out)


def continual(x,d,p,seed):
 # Three disjoint waves of target categories. Same labeled memory for scoring all variants.
 k=len(d['bk']);t=len(d['tk']);rng=np.random.default_rng(seed+401);waves=np.array_split(rng.permutation(t),3);old=d['old'];a=d['a'][:,:8];labs=np.where(d['by']>=0,d['by'],k+d['ty']);out={}
 for mode in ('frozen','new_only','replay'):
  w,b=p[0].copy(),p[1].copy();seen=[];bank=old.copy();rr=[];r=np.random.default_rng(seed+402);ro=np.random.default_rng(seed+403)
  for n,wave in enumerate(waves):
   new=a[wave].ravel();seen.extend(wave.tolist());active=np.r_[np.arange(k),k+np.array(seen)];priorbank=bank.copy();bank=np.r_[bank,new];labmap=np.full(k+t,-1,int);labmap[active]=np.arange(len(active));yy=labmap[labs];oldtest=d['ot'];newtest=d['kt'][np.isin(d['ty'][d['kt']],wave)];pasttest=d['kt'][np.isin(d['ty'][d['kt']],seen[:-len(wave)])];test=np.r_[oldtest,pasttest,newtest]
   zz=enc(x,[w,b],bank);pr=prototypes(zz,np.arange(len(bank)),yy[bank],len(active));pars=[w,b,(pr.T*8/np.sqrt(H)).astype(np.float32),np.zeros(len(active),np.float32)];mom,var=opt(pars)
   if mode!='frozen':
    for j in range(1,ADAPT+1):
     ix=r.choice(new,32);ix=np.r_[ix,ro.choice(priorbank,32)] if mode=='replay' else ix;step(x,ix,yy[ix],pars,mom,var,j)
     if j%100==0:progress(TRAIN+(0 if mode=='new_only' else 3*ADAPT)+n*ADAPT+j)
   zz=enc(x,pars,np.r_[bank,test]);pr=prototypes(zz,np.arange(len(bank)),yy[bank],len(active));pred=active[(zz[len(bank):]@pr.T).argmax(1)];truth=labs[test];no=len(oldtest);npast=len(pasttest)
   rr.append(dict(wave=n+1,classes=d['tk'][wave].tolist(),bank_ids=d['ids'][bank].tolist(),test_ids=d['ids'][test].tolist(),old=score(pred[:no],truth[:no]),previous=score(pred[no:no+npast],truth[no:no+npast]) if npast else None,new=score(pred[no+npast:],truth[no+npast:]),updates=0 if mode=='frozen' else ADAPT,old_examples=ADAPT*32 if mode=='replay' else 0,new_examples=0 if mode=='frozen' else ADAPT*32))
  out[mode]=rr
 return out


def main(output):
 start=time.monotonic();report=dict(state='running',display_name=NAME,version=VERSION,config=dict(domain='massive-tr',seeds=SEEDS,arms=ARMS,train=TRAIN,hidden=H,batch=96,adapt=ADAPT,adapt_arms=ADAPT_ARMS,checkpoints=CHECKS,limitations=LIMIT,based_on=BASED,research_kind='derinleştirme + episodik amaç + kontrollü bilgi seçimi',source_night2='orman-night-mini-2.json.zip'),datasets={},sources={},runs=[],completed_runs=0,failed_runs=0,collect_reads=0,collect_writes=0,brain_writes=0);save(output,report)
 try:
  emit('LAB_ELI5',text='Yalnız Türkçe açık araştırma verisi hazırlanıyor. Collect ve Brain kullanılmıyor.');rows,src=download();assert src['turkish_sha256']=='7823b94a69fd1f249e06b3535e33dcf113ad0bb9493439bc2c9131552ac0ef29';report['sources']['massive-tr']=src;wc=[features(r[2]) for r in rows];w=np.stack([a for a,b in wc]);c=np.stack([b for a,b in wc]);x=unit(np.concatenate([w,c],axis=1));del wc,w
  for seed in SEEDS:
   d,audit=split(rows,seed);report['datasets'][str(seed)]=audit;save(output,report)
   for arm in ARMS:
    i=len(report['runs'])+1;t=time.monotonic();emit('LAB_RUN',index=i,total=TOTAL,method=arm,seed=seed,domain=d['regime'],guided=False,label=f'{NAME} · {d["regime"]} · {arm}');progress(0)
    try:
     if arm.startswith('raw'):z=c if arm=='raw_char' else x;r=dict(status='complete',selected=assess(z,c,d,seed),correction=correction(z,d,seed),updates=0,parameters=0,train_seconds=0,selection=selection(z,c,d,seed),staged_evidence=staged_evidence(z,d))
     else:
      p,bp,bs,curve=train(x,d,arm,seed);ts=time.monotonic()-t;z=enc(x,bp);r=dict(status='complete',selected=assess(z,c,d,seed),final=assess(enc(x,p),c,d,seed),fusion=assess(np.concatenate([c/np.sqrt(2),z/np.sqrt(2)],axis=1),c,d,seed),correction=correction(z,d,seed),selected_step=bs,proxy_curve=curve,updates=TRAIN,parameters=sum(q.size for q in p),train_seconds=ts)
      f,alpha,fc=choose_fusion(z,c,d);r.update(tuned_fusion=assess(f,c,d,seed),fusion_alpha=alpha,fusion_proxy=fc,selection=selection(z,c,d,seed),staged_evidence=staged_evidence(z,d));
      if arm in ADAPT_ARMS:r['continual']=continual(x,d,bp,seed)
     progress(STEPS);m=r['selected']['metrics'];r.update(metrics=m,tests={'novel':{'groups':{'all':{'exact':m['exact'],'total':m['total']}}}})
    except Exception as e:r=dict(status='failed',error=str(e),traceback=traceback.format_exc());report['failed_runs']+=1
    r.update(domain=d['regime'],seed=seed,arm=arm,method=arm,seconds=time.monotonic()-t);report['runs'].append(r);report['completed_runs']=i;save(output,report);emit('LAB_SAVED')
  report.update(state='complete',all_runs_successful=not report['failed_runs'] and len(report['runs'])==TOTAL,seconds=time.monotonic()-start);save(output,report);emit('LAB_SAVED')
 except Exception as e:
  report.update(state='failed',error=str(e),traceback=traceback.format_exc(),all_runs_successful=False,seconds=time.monotonic()-start);save(output,report);emit('LAB_SAVED');raise
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('model',choices=['fresh']);p.add_argument('--steps',type=int,default=STEPS);p.add_argument('--output',required=True);a=p.parse_args();assert a.steps==STEPS;main(a.output)
