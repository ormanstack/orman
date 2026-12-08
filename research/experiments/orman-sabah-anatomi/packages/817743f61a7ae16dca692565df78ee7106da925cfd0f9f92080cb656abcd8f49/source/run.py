"""Morning shift. Fixed evaluator, paired dev gates, official test only final.
NumPy CPU, no application stores. All writes confined to report directory.
"""
from base import *
import base, legacy as L, text_data as T, linguistics as TR
import collections, unicodedata, re, signal
NAME='Sabah Vardiyası · Öğrenmenin Anatomisi'; VERSION='sabah-anatomi-3'
STEPS=100000; base.STEPS=STEPS
DEV=tuple(range(24001,24013)); FINAL=tuple(range(25001,25013))
ARMS=('smooth','gelu','cosine','spectral','reconstruct','contrastive','episode','variance')
CHECKS=(0,250,1000,4000,16000,32000,40000,64000,80000,100000)
LIMIT='MASSIVE-tr reused, official test used only in final stage of THIS package, not previously unseen corpus. Seeds may share classes; not independent populations. Development decisions use official dev only, separate proxy classes for checkpoint/readout. Family prefix is imperfect domain proxy. Equal batch observations/updates, not equal FLOPs; objective and extra decoder costs differ. No persistent model promotion. Partial and failed runs retained; No wall-clock training limit; fixed run and update counts. No general language understanding, full MLC, TRM, DreamCoder, Tsetlin, JEPA or tokenizer training.'
ROOT=Path(__file__).resolve().parent

def fp(v):return hashlib.sha256(json.dumps(v,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
def metric(p,y):
 m=score(p,y); m['macro_f1']=float(np.mean([2*np.sum((p==i)&(y==i))/max(1,np.sum(p==i)+np.sum(y==i)) for i in np.unique(y)]));return m

def split(rows,seed,final=False):
 d,audit=L.split(rows,seed)
 if not final:
  rng=np.random.default_rng(seed+59); lab=np.array([r[3] for r in rows]); part=np.array([r[1] for r in rows]); dv=np.flatnonzero(part=='dev')
  for key,classes,n in [('kt',d['tk'],32),('ut',d['uk'],32),('ot',d['bk'],24)]:
   d[key]=np.concatenate([rng.permutation(dv[lab[dv]==c])[:n] for c in classes]);audit[key]=d['ids'][d[key]].tolist()
  assert len(np.unique(np.r_[d['kt'],d['ut'],d['ot'],d['pv'],d['punknown']]))==sum(len(d[k]) for k in ('kt','ut','ot','pv','punknown'))
 audit['evaluation_partition']='test' if final else 'dev';return d,audit

def char_tokens(t):
 s='^'+t+'$';return ['c:'+s[i:i+n] for n in (2,3,4,5) for i in range(len(s)-n+1)]
def hash_char(t,dim):
 v=np.zeros(dim,np.float32)
 for q in char_tokens(t):
  h=int.from_bytes(hashlib.blake2b(q.encode(),digest_size=8).digest(),'little');v[h%dim]+=1 if h>>63==0 else -1
 return T.unit(v)
def hash_audit(rows):
 tokens=set(q for r in rows if r[1]=='train' for q in char_tokens(r[2]));hs=[int.from_bytes(hashlib.blake2b(q.encode(),digest_size=8).digest(),'little') for q in tokens]
 return {str(n):dict(unique_features=len(hs),occupied_buckets=len(set(h%n for h in hs)),collision_excess=len(hs)-len(set(h%n for h in hs))) for n in (512,1024,4096,8192)}
def hdc(rows,dim=2048):
 # Ordered trigram binding: position-specific cyclic permutations, elementwise bipolar product, bundle.
 rng=np.random.default_rng(871);symbols=sorted(set('^$'+''.join(r[2] for r in rows if r[1]=='train'))); table={c:rng.choice(np.array([-1,1],np.int8),dim) for c in symbols}; unk=rng.choice(np.array([-1,1],np.int8),dim);cache={};out=[]
 for r in rows:
  s='^'+r[2]+'$';v=np.zeros(dim,np.int32)
  for i in range(len(s)-2):
   g=s[i:i+3]
   if g not in cache:
    if len(cache)>50000:cache.clear()
    cache[g]=table.get(g[0],unk)*np.roll(table.get(g[1],unk),1)*np.roll(table.get(g[2],unk),2)
   v+=cache[g]
  out.append(T.unit(np.sign(v).astype(np.float32)))
 return np.stack(out)

def act(h,kind):
 if kind=='gelu':
  # Smooth tanh GELU approximation and its analytical derivative.
  a=np.float32(np.sqrt(2/np.pi));b=np.float32(.044715);t=np.tanh(a*(h+b*h**3));return .5*h*(1+t), .5*(1+t)+.5*h*(1-t*t)*a*(1+3*b*h*h)
 return np.tanh(h),1-np.tanh(h)**2

def config(arm):
 return dict(activation='gelu' if arm=='gelu' else 'tanh',objective=arm,hidden=512)
def setup(dim,k,seed,arm):
 p=L.init(dim,k,seed+81)
 if arm=='reconstruct':p.append(np.random.default_rng(seed+85).normal(0,1/np.sqrt(512),(512,dim)).astype(np.float32))
 return p

def gradients(x,y,p,arm,teacher=None,oldmask=None):
 w,b,v,c=p[:4];xx=x*np.float32(np.sqrt(x.shape[1]));h=xx@w+b;z,der=act(h,config(arm)['activation']);u=T.unit(z);dz=np.zeros_like(z);gv=np.zeros_like(v);gc=np.zeros_like(c);extra=[]
 if arm=='episode':dz=L.episode_grad(z,4)
 elif arm=='contrastive':
  logits=10*(u@u.T);np.fill_diagonal(logits,-1e9);mask=(y[:,None]==y[None,:]);np.fill_diagonal(mask,False);target=mask/np.maximum(mask.sum(1,keepdims=True),1);q=np.exp(logits-logits.max(1,keepdims=True));q/=q.sum(1,keepdims=True);g=(q-target).astype(np.float32)/len(y);dz=L.nback(u,10*((g+g.T)@u),z)
 else:
  if arm=='cosine':
   vv=T.unit(v.T).T;g=L.ce(10*(u@vv),y);dz=L.nback(u,10*(g@vv.T),z);gv=L.nback(vv.T,10*(g.T@u),v.T).T
  else:
   logits=z@v+c;g=L.ce(logits,y)
   if arm=='smooth':g-=.1/(len(y)*v.shape[1]);g[np.arange(len(y)),y]+=.1/len(y)
   if arm=='spectral':g+=.01*logits/len(y)
   dz=g@v.T;gv=z.T@g;gc=g.sum(0)
  if arm=='reconstruct':
   dec=p[4];err=z@dec-xx;g2=(.2*err/err.size).astype(np.float32);dz+=g2@dec.T;extra=[z.T@g2]
  if arm=='variance':
   centered=z-z.mean(0);sd=np.sqrt((centered**2).mean(0)+1e-4);# variance floor + off-diagonal covariance penalty, NOT full VICReg
   dz+=(-.1/len(z)/z.shape[1]) * centered*(sd<.5)/sd
   cov=centered.T@centered/len(z);np.fill_diagonal(cov,0);dz+=.05*4*(centered@cov)/(len(z)*z.shape[1])
 if teacher is not None and np.any(oldmask):
  q=z[oldmask]-teacher;dz[oldmask]+=.5*2*q/q.size
 dz*=der
 return [xx.T@dz,dz.sum(0),gv,gc,*extra]

def enc(x,p,arm,pre=False):
 h=(x*np.float32(np.sqrt(x.shape[1])))@p[0]+p[1];return h if pre else act(h,config(arm)['activation'])[0]
def choose_support(d,proxy=False):
 if proxy:return d['pa'],d['py'],d['pv'],len(d['pk'])
 return d['a'][:,:16].ravel(),d['ty'],d['kt'],len(d['tk'])
def proto(z,a,y,q,k):return L.fitproto(T.unit(z),a,y,k,q)
def eval_proto(z,d,proxy=False):
 a,y,q,k=choose_support(d,proxy);p,s,m=proto(z,a,y,q,k);return metric(p,y[q])
def ridge_fit(a,b,lam=.1):
 return np.linalg.solve(a.T@a+lam*np.eye(a.shape[1],dtype=a.dtype),a.T@b)
def readout(z,h,d,methods=None):
 # statistics from base training only, proxy decides the readout, no target/test labels for selection.
 a=d['btr'];base_z=z[a];mz=base_z.mean(0);mh=h[a].mean(0);out={'cosine':T.unit(z),'center':T.unit(z-mz),'pre_center':T.unit(h-mh)}
 if methods is None or 'whiten' in methods:
  q=base_z-mz;cov=q.T@q/max(1,len(q));v,V=np.linalg.eigh(cov);floor=max(float(v.mean())*.15,1e-5);out['whiten']=T.unit((z-mz)@(V/np.sqrt(np.maximum(v,0)+floor)))
 if methods is None or 'ridge' in methods:out['ridge']=out['center']
 return out

def readscore(z,d,name,proxy=False):
 if name!='ridge':return eval_proto(z,d,proxy)
 a,y,q,k=choose_support(d,proxy);A=z[a];b=np.eye(k,dtype=np.float32)[y[a]];coef=np.linalg.solve(A@A.T+.1*np.eye(len(A),dtype=np.float32),b);p=(z[q]@A.T@coef).argmax(1);return metric(p,y[q])
def knn(z,d,n=3):
 a,y,q,k=choose_support(d);s=T.unit(z[q])@T.unit(z[a]).T;ix=np.argsort(-s,axis=1)[:,:n];p=np.stack([np.bincount(y[a][r],minlength=k) for r in ix]).argmax(1);return metric(p,y[q])
def cka(a,b):
 a=a-a.mean(0);b=b-b.mean(0);g=a@a.T;h=b@b.T;return float((g*h).sum()/max(np.linalg.norm(g)*np.linalg.norm(h),1e-12))
def geometry(x,z,h,d,ref,seed,full=False):
 rng=np.random.default_rng(seed+994);ix=rng.choice(d['btr'],min(512,len(d['btr'])),replace=False);zz=z[ix];q=zz-zz.mean(0);cov=q.T@q/max(len(q),1);pr=float(np.trace(cov)**2/max(np.sum(cov*cov),1e-12));labs=d['by'][ix];means=np.stack([zz[labs==i].mean(0) for i in np.unique(labs)]);within=np.concatenate([zz[labs==i]-means[j] for j,i in enumerate(np.unique(labs))]);between=means-means.mean(0);wr=float(np.mean(np.sum(within**2,1))/max(np.mean(np.sum(between**2,1)),1e-12));res=dict(participation_ratio=pr,within_between_trace_ratio=wr,tanh_abs_gt_095=float((np.abs(zz)>.95).mean()),mean_abs_cosine=float(np.abs(T.unit(zz)@T.unit(zz).T).mean()),cka_initial=cka(zz,ref[ix]),cka_raw=cka(zz,x[ix]),preactivation_std=float(h[ix].std()))
 if full:
  train=d['btr'][:min(1800,len(d['btr']))];mu=z[train].mean(0);xm=x[train].mean(0);coef=ridge_fit(z[train]-mu,x[train]-xm,.1)
  for key in ('ot','kt'):
   ix2=d[key];truth=x[ix2];pred=(z[ix2]-mu)@coef+xm;res['reconstruction_r2_'+key]=float(1-((truth-pred)**2).sum()/max(((truth-xm)**2).sum(),1e-12))
 return res

def open_metrics(z,d):
 z=T.unit(z);a=d['a'][:,:8].ravel();k=len(d['tk']);p=L.prototypes(z,a,d['ty'][a],k);pa=d['pa'];pp=L.prototypes(z,pa,d['py'][pa],len(d['pk']));pk=np.r_[d['pv'],d['punknown']];test=np.r_[d['kt'],d['ut']];known=np.arange(len(test))<len(d['kt']);proxy_known=np.arange(len(pk))<len(d['pv']);
 def sims(ids,proto):s=z[ids]@proto.T;v=np.sort(s,axis=1);return v[:,-1],v[:,-1]-v[:,-2]
 ps,pm=sims(pk,pp);ts,tm=sims(test,p);out={}
 for name,v,t in [('similarity',ps,ts),('margin',pm,tm)]:
  row=dict(auc=L.auc(t,known));
  for f in (.05,.10):
   th=float(np.quantile(v[proxy_known],f));row[str(f)]=dict(threshold=th,unknown_recall=float((t[~known]<th).mean()),known_false_rejection=float((t[known]<th).mean()))
  out[name]=row
 # Within-class covariance from base only; whitened distances to support centroids.
 bx=z[d['btr']];by=d['by'][d['btr']];bm=np.stack([bx[by==i].mean(0) for i in range(len(d['bk']))]);res=bx-bm[by];cov=res.T@res/len(res);vals,V=np.linalg.eigh(cov);floor=max(float(vals.mean())*.2,1e-6);Q=V/np.sqrt(np.maximum(vals,0)+floor);a1=z@Q
 def conf(a,q,y,k):means=np.stack([a1[a[y[a]==i]].mean(0) for i in range(k)]);return -distances(a1[q],means).min(1)
 v=conf(pa,pk,d['py'],len(d['pk']));t=conf(a,test,d['ty'],k);out['mahalanobis']=dict(auc=L.auc(t,known))
 for f in (.05,.10):
  th=float(np.quantile(v[proxy_known],f));out['mahalanobis'][str(f)]=dict(threshold=th,unknown_recall=float((t[~known]<th).mean()),known_false_rejection=float((t[known]<th).mean()))
 return out

def few(z,d):
 z=T.unit(z);return {str(n):metric(proto(z,d['a'][:,:n].ravel(),d['ty'],d['kt'],len(d['tk']))[0],d['ty'][d['kt']]) for n in (1,2,4,8,16)}
def random_controls(x,d,seed):
 rng=np.random.default_rng(seed+678);w=rng.normal(0,1/np.sqrt(x.shape[1]),(x.shape[1],512)).astype(np.float32);h=(x*np.sqrt(np.float32(x.shape[1])))@w;return {'linear':eval_proto(h,d),'tanh':eval_proto(np.tanh(h),d),'raw_plus_random':eval_proto(np.concatenate([T.unit(x),T.unit(np.tanh(h))],1),d)}
def multi_proto(z,d):
 a=d['a'][:,:16];z=T.unit(z);scores=[]
 for ix in a:
  v=z[ix];first=v[0];second=v[np.argmin(v@first)];cent=T.unit(np.stack([first,second]));
  for _ in range(4):
   lab=(v@cent.T).argmax(1);cent=T.unit(np.stack([v[lab==i].mean(0) if np.any(lab==i) else cent[i] for i in range(2)]))
  scores.append((z[d['kt']]@cent.T).max(1))
 return metric(np.stack(scores,1).argmax(1),d['ty'][d['kt']])
def train(x,d,arm,seed,steps,diagnostic=False,index=None):
 p=setup(x.shape[1],len(d['bk']),seed,arm);mom,var=L.opt(p);rng=np.random.default_rng(seed+82);pool=d['btr'];y=d['by'].copy()
 if arm=='shuffled':y[pool]=rng.permutation(y[pool])
 gr=[pool[y[pool]==i] for i in range(len(d['bk']))];best=-1;bp=None;beststep=0;curve=[];ref=enc(x,p,arm) if diagnostic else None
 for j in range(steps+1):
  if j in CHECKS or j==steps:
   ix=np.r_[d['pa'],d['pv']];z=enc(x[ix],p,arm);pred=L.prototypes(T.unit(z),np.arange(len(d['pa'])),d['py'][d['pa']],len(d['pk']));pm=metric((T.unit(z[len(d['pa']):])@pred.T).argmax(1),d['py'][d['pv']]);pv=pm['macro'];row=dict(step=j,proxy_macro=pv);
   if index is not None:live(index,j,{'learned':pm},'Yeni örneği tanıyabiliyor mu?',f'Ara sınavda {pm["exact"]}/{pm["total"]} doğru; bu nihai sonuç değil.')
   emit('LAB_PROGRESS',step=j,steps=STEPS,loss=None,diagnostic=True,transfer_correct=pm['exact'],transfer_total=pm['total'])
   if pv>best:best=pv;bp=[q.copy() for q in p];beststep=j
   if diagnostic:
    h=enc(x,p,arm,True);zz=act(h,config(arm)['activation'])[0];row.update(geometry(x,zz,h,d,ref,seed,True));row['readouts']={n:readscore(v,d,n)['macro'] for n,v in readout(zz,h,d).items()};row['old_macro']=old_score(zz,d)['macro']
   curve.append(row)
  if j==steps:break
  if j%250==0:
   progress(min(j,STEPS-1))
  cls=rng.choice(len(gr),8,replace=False);ix=np.concatenate([rng.choice(gr[i],12,replace=False) for i in cls]);L.adam(p,mom,var,gradients(x[ix],y[ix],p,arm),j+1)
 return p,bp,beststep,curve

def old_score(z,d):
 a=d['old'];q=d['ot'];return metric(proto(z,a,d['by'],q,len(d['bk']))[0],d['by'][q])
def adaptation(x,d,p,arm,seed):
 # Equal 64 observation batches for all trained arms. Frozen 0 steps. No permanent writes.
 out={};k=len(d['bk']);t=len(d['tk']);waves=np.array_split(np.random.default_rng(seed+99).permutation(t),3);labels=np.where(d['by']>=0,d['by'],k+d['ty']);a=d['a'][:,:8];
 for mode in ('frozen','new_only','replay','distill'):
  w,b=p[0].copy(),p[1].copy();bank=d['old'].copy();seen=[];rr=[];rng=np.random.default_rng(seed+777)
  for wave in waves:
   new=a[wave].ravel();prior=bank.copy();bank=np.r_[bank,new];seen.extend(wave.tolist());active=np.r_[np.arange(k),k+np.array(seen)];mapping=np.full(k+t,-1,int);mapping[active]=np.arange(len(active));yy=mapping[labels];pars=[w,b,np.random.default_rng(seed+len(seen)).normal(0,.04,(512,len(active))).astype(np.float32),np.zeros(len(active),np.float32)];mom,var=L.opt(pars);oldp=[w.copy(),b.copy()];adapt_arm='gelu' if arm=='gelu' else 'supervised'
   if mode!='frozen':
    for j in range(1,1201):
     ix=rng.choice(new,64) if mode=='new_only' else np.r_[rng.choice(new,32),rng.choice(prior,32)];mask=np.arange(len(ix))>=32 if mode=='distill' else None;teach=enc(x[ix[mask]],oldp,adapt_arm) if mask is not None else None;L.adam(pars,mom,var,gradients(x[ix],yy[ix],pars,adapt_arm,teach,mask),j)
   oldq=d['ot'];newq=d['kt'][np.isin(d['ty'][d['kt']],wave)];prevq=d['kt'][np.isin(d['ty'][d['kt']],seen[:-len(wave)])];q=np.r_[oldq,prevq,newq];z=T.unit(enc(x[np.r_[bank,q]],pars,adapt_arm));pro=L.prototypes(z,np.arange(len(bank)),yy[bank],len(active));pred=active[(z[len(bank):]@pro.T).argmax(1)];truth=labels[q];n=len(oldq);m=len(prevq);rr.append(dict(old=metric(pred[:n],truth[:n]),previous=metric(pred[n:n+m],truth[n:n+m]) if m else None,new=metric(pred[n+m:],truth[n+m:]),classes=wave.tolist()))
  out[mode]=rr
 return out

LABEL={'supervised':'Standart öğrenme','smooth':'Yumuşak etiket','gelu':'GELU aktivasyonu','cosine':'Kosinüs eğitimi','spectral':'Logit cezası','reconstruct':'Girdiyi koruma','contrastive':'Karşılaştırarak öğrenme','episode':'Az örnekle öğrenme','variance':'Varyans koruma','shuffled':'Karışık etiket kontrolü'}
# Gates are fixed before the run; selection only uses development results.
TOTAL=12+12*10+24+12+24  # reference diagnostics; screening; deepening; safety/capacity; final pairs
STAGES={'reference':'1 · Bilginin anatomisi','screen':'2 · Öğrenme yöntemleri','deep':'3 · Güçlü adaylar','safety':'4 · Dayanıklılık / kapasite','final':'5 · Son sınav'}

def live(index,step,metrics,question,explanation,phase='development'):
 emit('LAB_LIVE',run=index,step=step,phase=phase,metrics={k:{'correct':int(v['exact']),'total':int(v['total'])} for k,v in metrics.items() if v and v['total']},example={'question':question,'expected':'Bağımsız örnekleri doğru ayırma','actual':explanation,'explanation':'Tek koşu; kesin üstünlük değil.'})

def eval_extra(z,raw,d,seed):
 r={'selection':L.selection(T.unit(z),raw,d,seed),'correction':L.correction(T.unit(z),d,seed),'evidence':L.staged_evidence(T.unit(z),d),'few':few(z,d)}
 # Same per-example evidence budget, permuted across questions, not tuned on target outcomes.
 cost=np.array(r['evidence']['cost']);rng=np.random.default_rng(seed+190);random_cost=rng.permutation(cost);pred=np.zeros(len(cost),int)
 for n in (2,4,8,16):
  p=proto(z,d['a'][:,:n].ravel(),d['ty'],d['kt'],len(d['tk']))[0];pred[random_cost==n]=p[random_cost==n]
 r['evidence']['equal_cost_random']=metric(pred,d['ty'][d['kt']]);return r

def gate(rows,stage,base_arm='supervised',min_pairs=12):
 baseline={r['seed']:r for r in rows if r['stage']==stage and r['arm_id']==base_arm and r['status']=='complete'};out=[]
 for arm in sorted(set(r['arm_id'] for r in rows if r['stage']==stage)):
  cand={r['seed']:r for r in rows if r['stage']==stage and r['arm_id']==arm and r['status']=='complete'};seeds=sorted(set(baseline)&set(cand));diff=[cand[s]['metrics']['macro']-baseline[s]['metrics']['macro'] for s in seeds];n=len(seeds)
  if not n:continue
  arr=np.array(diff);rng=np.random.default_rng(712);means=arr[rng.integers(0,n,(2000,n))].mean(1);delta=float(arr.mean());wins=int((arr>0).sum());old=float(np.mean([cand[s]['old']['macro']-baseline[s]['old']['macro'] for s in seeds]));ood=float(np.mean([cand[s]['open']['similarity']['auc']-baseline[s]['open']['similarity']['auc'] for s in seeds]));out.append(dict(arm=arm,n=n,delta=delta,wins=wins,seed_bootstrap_95=np.quantile(means,[.025,.975]).tolist(),old_delta=old,ood_delta=ood,pass_gate=bool(n>=min_pairs and delta>=.01 and wins>=10 and old>=-.015 and ood>=-.02)))
 return sorted(out,key=lambda r:(r['pass_gate'],r['delta']),reverse=True)

def main(output):
 start=time.monotonic();report=dict(state='running',display_name=NAME,version=VERSION,config=dict(architecture='1024→512 fixed encoder',dev_seeds=DEV,final_seeds=FINAL,screen_updates=40000,deep_updates=100000,deadline_seconds=None,unlimited=True,planned_max_runs=TOTAL,limitations=LIMIT,gate={'minimum_pairs':12,'min_delta':.01,'min_wins':10,'old_tolerance':.015,'ood_tolerance':.02},code_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in ROOT.glob('*.py')}),sources={},datasets={},runs=[],decisions=[],completed_runs=0,failed_runs=0,collect_reads=0,collect_writes=0,brain_writes=0);save(output,report)
 def persist():
  report['seconds']=time.monotonic()-start;report['completed_runs']=sum(r['status']=='complete' for r in report['runs']);report['failed_runs']=sum(r['status']=='failed' for r in report['runs']);save(output,report);emit('LAB_SAVED')
 def announce(t):emit('LAB_ELI5',text=t)
 try:
  announce('Önce ham verinin ve eğitimsiz ağın ne bildiğine bakıyoruz.');rows,src=T.download();assert src['turkish_sha256']=='7823b94a69fd1f249e06b3535e33dcf113ad0bb9493439bc2c9131552ac0ef29';report['sources']['massive-tr']=src;report['hash_audit']=hash_audit(rows);wc=[T.features(r[2]) for r in rows];c=np.stack([b for a,b in wc]);x=T.unit(np.concatenate([np.stack([a for a,b in wc]),c],1));del wc
  # Cache the public feature matrices, never app data. Wide hashes evaluated one at a time.
  datasets={s:split(rows,s,False) for s in DEV};report['datasets'].update({str(s):a for s,(d,a) in datasets.items()});refs={}
  for dim in (1024,4096,8192):
   z=np.stack([hash_char(r[2],dim) for r in rows]);report.setdefault('hash_width',{})[str(dim)]={str(s):eval_proto(z,d)['macro'] for s,(d,a) in datasets.items()};del z
  # Fixed diagnostics, excluded from every gate and checkpoint choice.
  report['turkish_diagnostics']={'limitation':'Synthetic, unreviewed micro-probes; prefix/suffix clipping is not morphological parsing; same fixed probes across seeds, not independent corpora. No general semantic claim.','raw_probes':{'char':TR.evaluate(TR.raw_char),'hybrid':TR.evaluate(TR.hybrid)},'clipping':{}}
  for side in ('prefix4','suffix4'):
   clipped=TR.raw_char([TR.truncate(r[2],side) for r in rows]);report['turkish_diagnostics']['clipping'][side]={str(seed):eval_proto(clipped,d)['macro'] for seed,(d,_) in datasets.items()};del clipped
  report['turkish_diagnostics']['clipping']['full']={str(seed):eval_proto(c,d)['macro'] for seed,(d,_) in datasets.items()};persist()
  hd=hdc(rows);report['hdc']={str(s):few(hd,d) for s,(d,a) in datasets.items()};del hd;persist()
  def execute(stage,arm,seed,steps,reader='cosine',extras=False,diag=False,final=False):
   d,audit=split(rows,seed,True) if final else datasets[seed];report['datasets'][str(seed)]=audit
   i=len(report['runs'])+1;label=STAGES[stage]+' · '+LABEL.get(arm,arm);emit('LAB_RUN',index=i,total=TOTAL,method=label,arm=label,seed=seed,domain=d['regime'],guided=False,label=label);announce(label+'; yeni örnekleri ne kadar doğru tanıdığını ölçüyoruz.');progress(0);t=time.monotonic();r=dict(stage=stage,arm_id=arm,arm=label,seed=seed,domain=d['regime'],evaluation_partition='test' if final else 'dev',fingerprint=fp([stage,arm,seed,steps,reader,audit,report['config']['code_sha256']]))
   try:
    p,bp,bs,curve=train(x,d,arm,seed,steps,diag,index=i);h=enc(x,bp,arm,True);z=act(h,config(arm)['activation'])[0];rd=readout(z,h,d);scores={n:readscore(v,d,n) for n,v in rd.items()};raw=eval_proto(c,d);chosen=scores[reader];r.update(status='complete',metrics=chosen,raw=raw,old=old_score(z,d),open=open_metrics(rd['cosine'],d),few=few(rd['cosine'],d),selected_step=bs,updates=steps,readouts=scores,curve=curve,geometry=geometry(x,z,h,d,enc(x,setup(x.shape[1],len(d['bk']),seed,arm),arm),seed,True),knn=knn(z,d),multi_prototype=multi_proto(z,d),fusion=L.choose_fusion(T.unit(z),c,d)[1]);f,alpha,fc=L.choose_fusion(T.unit(z),c,d);r['fusion_metrics']=eval_proto(f,d);r['fusion_proxy']=fc
    aok=np.asarray(raw['predictions'])==np.asarray(raw['truth']);bok=np.asarray(chosen['predictions'])==np.asarray(chosen['truth']);r['complementarity']={'raw_only_correct':int((aok&~bok).sum()),'learned_only_correct':int((bok&~aok).sum()),'both_correct':int((aok&bok).sum()),'oracle_either_accuracy':float((aok|bok).mean())}
    if final:
     r['turkish_micro_probes']=TR.evaluate(lambda texts: enc(TR.hybrid(texts),bp,arm))
    if diag:r['random_controls']=random_controls(x,d,seed);r['final_checkpoint']=eval_proto(enc(x,p,arm),d)
    if extras:r.update(eval_extra(rd['cosine'],c,d,seed));r['continual']=adaptation(x,d,bp,arm,seed)
    r['tests']={('novel' if final else 'validation'):{'groups':{'all':{'exact':chosen['exact'],'total':chosen['total']}}}}
    live(i,STEPS,{'raw':raw,'learned':chosen,'old':r['old']},'Ham bilgi mi, öğrenilmiş bilgi mi daha güçlü?',f'Ham {100*raw["macro"]:.1f}%, ağ {100*chosen["macro"]:.1f}% (kategori ortalaması).',phase='final' if final else 'development')
    progress(STEPS)
   except Exception as e:r.update(status='failed',error=str(e),traceback=traceback.format_exc())
   r['seconds']=time.monotonic()-t;report['runs'].append(r);persist();return r
  # Recreate checkpoints (old reports did not include weights).
  for s in DEV:
   execute('reference','supervised',s,64000,diag=True)
  diag=[r for r in report['runs'] if r['stage']=='reference' and r['status']=='complete'];reader='cosine';choices=[]
  for n in ('center','pre_center','whiten','ridge'):
   diff=[r['readouts'][n]['macro']-r['readouts']['cosine']['macro'] for r in diag];choices.append(dict(reader=n,n=len(diff),delta=float(np.mean(diff)) if diff else None,wins=int(sum(v>0 for v in diff))))
  eligible=[r for r in choices if r['n']==12 and r['delta']>=.01 and r['wins']>=10]
  if eligible:reader=max(eligible,key=lambda r:r['delta'])['reader']
  report['decisions'].append(dict(gate='reader',selected=reader,candidates=choices));persist()
  # Equal observations; paired order balances seeds. All scheduled runs are attempted.
  for s in DEV:
   for arm in ('supervised',*ARMS,'shuffled'):
    execute('screen',arm,s,40000,reader)
  g=gate(report['runs'],'screen');report['decisions'].append(dict(gate='objective',candidates=g));ranked=[r['arm'] for r in g if r['arm'] not in ('supervised','shuffled') and r['pass_gate']];explore=[r['arm'] for r in g if r['arm'] not in ('supervised','shuffled') and r['n']>=4];selected=(ranked+ [a for a in explore if a not in ranked]+['episode','reconstruct'])[:2];selected=list(dict.fromkeys(selected));report['decisions'].append(dict(gate='deepening',selected=selected,exploratory=not bool(ranked)));persist()
  for s in DEV:
   for arm in selected:
    execute('deep',arm,s,100000,reader)
  # Same dev seed comparisons, exploratory candidates do not become winners without fresh confirmation.
  deep=[r for r in report['runs'] if r['stage']=='deep' and r['status']=='complete'];best=selected[0] if selected else 'supervised';agg={a:float(np.mean([r['metrics']['macro'] for r in deep if r['arm_id']==a])) for a in selected if any(r['arm_id']==a for r in deep)}
  if agg:best=max(agg,key=agg.get)
  report['decisions'].append(dict(gate='safety_and_final',selected=best,deep_dev_means=agg,limitation='Exploratory selection; fresh final seeds and matched baseline required.'));persist()
  # Safety tests kept even if no arm wins; interpreted conditional on representation.
  for s in DEV:
   execute('safety',best,s,16000,reader,extras=True)
  # Never tune after opening official test. Complete all paired seeds.
  for s in FINAL:
   for arm in dict.fromkeys(('supervised',best)):
    execute('final',arm,s,32000,reader,final=True)
  report.update(state='complete',termination='planned_stages_finished',all_runs_successful=all(r['status']=='complete' for r in report['runs']),final_gate_locked=True);persist()
 except KeyboardInterrupt:report.update(state='stopped');persist();raise
 except Exception as e:report.update(state='failed',error=str(e),traceback=traceback.format_exc());persist();raise

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('model',choices=['fresh']);p.add_argument('--steps',type=int,default=STEPS);p.add_argument('--output',required=True);a=p.parse_args();assert a.steps==STEPS;main(a.output)
