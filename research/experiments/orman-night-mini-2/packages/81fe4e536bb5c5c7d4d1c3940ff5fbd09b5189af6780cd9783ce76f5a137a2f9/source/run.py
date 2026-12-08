"""Night II: fixed 512-unit tanh encoder, Turkish-only, no app data.
Checkpoint and mixing choices use held-out proxy categories, never target tests.
"""
from base import *
import base, prior
from text_data import download,features,unit
NAME='Gece Vardiyası II · Öğrenmenin Sınırları'; VERSION='night-mini-2'; TRAIN=32000; STEPS=34000; base.STEPS=STEPS
SEEDS=tuple(range(18001,18013)); H=512
ARMS={'raw_char':None,'raw_hybrid':None,'reference':{},'dropout_15':{'drop':.15},'dropout_35':{'drop':.35},'decay_weak':{'wd':.0001},'decay_strong':{'wd':.001},'label_smoothing':{'smooth':.1},'balanced_sampling':{'balanced':True},'combined':{'drop':.25,'wd':.0001,'smooth':.1,'balanced':True}}
TOTAL=len(SEEDS)*len(ARMS); CHECKPOINTS=(0,250,500,1000,2000,4000,8000,16000,24000,32000); ALPHAS=(0.,.25,.5,.75,1.)
BASED=['night-mini-audit','night-mini-transfer','night-mini-duration','night-mini-relations','night-mini-refusal','ten-memory','integrated-memory']
LIMIT='MASSIVE-tr reused with new seeds, not independent corpus verification; target categories held out from weight learning, proxy categories used for selection, seeds overlap. Only labeled single-intent utterances, not general understanding/chat. Fixed 512-unit encoder; inference fusion adds raw features and is not a standalone learned representation. Comparison at matched 32000 pretraining updates, different training objectives and operations; raw controls train zero. Best proxy checkpoint selected from fixed checkpoints, final checkpoint retained as control. Refusal thresholds fit on target dev known only. Real weight adaptation on two prespecified arms, replay has extra old examples per update at matched new-example exposure; no claims of perfect knowledge validation. No application data, model export, or tool execution.'

def split(rows,seed):
 d,audit=prior.prepare(rows,seed); labels=np.array([r[3] for r in rows]);parts=np.array([r[1] for r in rows]);rng=np.random.default_rng(seed+773); tr=np.flatnonzero(parts=='train');te=np.flatnonzero(parts=='test')
 pa=np.stack([rng.permutation(tr[labels[tr]==k])[:8] for k in d['proxy']]); assert pa.shape==(len(d['proxy']),8)
 py=np.array([np.searchsorted(d['proxy'],k) if k in d['proxy'] else -1 for k in labels]); old=np.stack([rng.permutation(d['btr'][d['by'][d['btr']]==i])[:8] for i in range(len(d['bk']))]); ot=np.concatenate([rng.permutation(te[labels[te]==k])[:24] for k in d['bk']]); assert len(ot)>0
 assert not(set(pa.ravel())&set(d['btr']) or set(pa.ravel())&set(d['anchors'].ravel()) or set(pa.ravel())&set(d['query']) or set(pa.ravel())&set(d['pv'])); assert not(set(ot)&set(d['kt']) or set(ot)&set(d['ut']))
 d.update(pa=pa,py=py,old=old,old_test=ot); audit.update(proxy_anchors=d['ids'][pa].tolist(),old_anchors=d['ids'][old].tolist(),old_test=d['ids'][ot].tolist());return d,audit

def encode(x,w,b,ix=None):
 if ix is not None:x=x[ix]
 return unit(np.tanh((x*np.float32(np.sqrt(x.shape[1])))@w+b))
def fuse(raw,z,a):
 if a==0:return raw
 if a==1:return z
 return np.concatenate([raw*np.float32(np.sqrt(1-a)),z*np.float32(np.sqrt(a))],axis=1)
def pred(z,anchors,y,k,ix):return prior.predict(z,prior.proto(z,anchors,y[anchors],k),ix)
def compact_score(p,y):return score(p,y)
def proxy_eval(x,c,w,b,d):
 a=d['pa'].ravel(); ix=np.r_[a,d['pv']]; zz=encode(x,w,b,ix); raw=c[ix]; y=d['py'][ix]; ar=np.arange(len(a)); v=np.arange(len(a),len(ix)); out={}
 for alpha in ALPHAS:
  z=fuse(raw,zz,alpha); pp=prior.proto(z,ar,y[ar],len(d['proxy'])); p=(z[v]@pp.T).argmax(1); out[str(alpha)]=compact_score(p,y[v])['macro']
 return out

def adam(pars,mom,var,grads,j,wd=0):
 for i,(a,m,s,g) in enumerate(zip(pars,mom,var,grads)):
  if wd and i in (0,2):g=g+wd*a
  m*=.9;m+=.1*g;s*=.999;s+=.001*g*g;a-=.001*(m/(1-.9**j))/(np.sqrt(s/(1-.999**j))+1e-8)

def update(x,ix,y,pars,mom,var,j,rng,cfg):
 w,b,v,c=pars; xx=x[ix]*np.float32(np.sqrt(x.shape[1])); z=np.tanh(xx@w+b); drop=cfg.get('drop',0); mask=(rng.random(z.shape)>=drop).astype(np.float32)/(1-drop) if drop else 1.; zd=z*mask
 logits=zd@v+c;logits-=logits.max(1,keepdims=True);p=np.exp(logits);p/=p.sum(1,keepdims=True); smooth=cfg.get('smooth',0);p-=smooth/v.shape[1];p[np.arange(len(ix)),y]-=1-smooth;p/=len(ix); dz=(p@v.T)*mask*(1-z*z);grads=[xx.T@dz,dz.sum(0),zd.T@p,p.sum(0)];adam(pars,mom,var,grads,j,cfg.get('wd',0))

def train(x,c,d,arm,seed):
 cfg=ARMS[arm];rng=np.random.default_rng(seed+81); aug=np.random.default_rng(seed+82); dim=x.shape[1];k=len(d['bk']);pool=d['btr']; labs=d['by']; groups=[pool[labs[pool]==i] for i in range(k)];w=rng.normal(0,1/np.sqrt(dim),(dim,H)).astype(np.float32);b=np.zeros(H,np.float32);v=rng.normal(0,1/np.sqrt(H),(H,k)).astype(np.float32);bias=np.zeros(k,np.float32);pars=[w,b,v,bias];mom=[np.zeros_like(p) for p in pars];var=[np.zeros_like(p) for p in pars];curve=[];best=None;bestmix=None;bp=None;bmp=None
 def check(j):
  nonlocal best,bestmix,bp,bmp
  p=proxy_eval(x,c,w,b,d); a=max(ALPHAS,key=lambda aa:(p[str(aa)],-aa));cur=dict(step=j,proxy_macro=p,selected_alpha=a);curve.append(cur);u=p['1.0'];m=p[str(a)]
  if best is None or u>best[0]:best=(u,j);bp=[q.copy() for q in pars]
  if bestmix is None or m>bestmix[0]:bestmix=(m,j,a);bmp=[q.copy() for q in pars]
 check(0)
 for j in range(1,TRAIN+1):
  if cfg.get('balanced'):
   cc=rng.integers(k,size=128);ix=np.array([groups[i][rng.integers(len(groups[i]))] for i in cc])
  else:ix=rng.choice(pool,128)
  update(x,ix,labs[ix],pars,mom,var,j,aug,cfg)
  if j%200==0:progress(j)
  if j in CHECKPOINTS:check(j)
 return pars,bp,bmp,curve,best,bestmix

def assess(z,raw,d):
 a=d['anchors'];y=d['ty'];k=len(d['tk']);kt=d['kt'];ut=d['ut'];tv=d['tv'];out={}
 for n in (2,4,8,16):
  ix=a[:,:n].ravel();p,_,_=pred(z,ix,y,k,kt);out[str(n)]=compact_score(p,y[kt])
 ix=a.ravel();p,_,_=pred(z,ix,y,k,kt);near=(raw[kt]@raw[ix].T).max(1)>=.65;far=~near
 # Pair score separates representation quality from prototype accuracy; pairs chosen identically for all arms.
 rng=np.random.default_rng(583+int(d['anchors'][0,0]));groups=[kt[y[kt]==i] for i in range(k)];pairs=[];truth=[]
 for _ in range(400):
  i=int(rng.integers(k));j=(i+int(rng.integers(1,k)))%k;u,v=rng.choice(groups[i],2,replace=False);pairs.extend([(u,v),(u,rng.choice(groups[j]))]);truth.extend([1,0])
 pp=np.array(pairs); ps=np.sum(z[pp[:,0]]*z[pp[:,1]],axis=1);pair=dict(auc=prior.auc(ps,truth),ids=d['ids'][pp].tolist(),scores=ps.tolist(),truth=truth)
 tt=np.r_[kt,ut];gt=np.r_[y[kt],np.full(len(ut),-1)];pp,sim,mar=pred(z,ix,y,k,tt);_,ds,dm=pred(z,ix,y,k,tv);op={}
 for name,s,dev in [('similarity',sim,ds),('margin',mar,dm)]:
  th=float(np.sort(dev)[int(.1*len(dev))]);outp=np.where(s<th,-1,pp);ok=gt>=0;op[name]=dict(threshold=th,auc=prior.auc(s,ok),known_false_rejection=float((outp[ok]<0).mean()),known_correct_accept=float((outp[ok]==gt[ok]).mean()),unknown_recall=float((outp[~ok]<0).mean()),predictions=outp.tolist(),scores=s.tolist(),dev_scores=dev.tolist())
 return dict(metrics=out['16'],sample_curve=out,far=compact_score(p[far],y[kt][far]) if far.any() else None,near_mask=near.tolist(),pair=pair,open=op,open_truth=gt.tolist())

def adapt(x,d,p,seed):
 # Old and new prototypes retained equally for evaluation. Adapt actual weights on target anchors; replay adds 32 old examples/update.
 k=len(d['bk']);t=len(d['tk']); old=d['old'].ravel();new=d['anchors'][:,:8].ravel();bank=np.r_[old,new]; labels=np.full(len(x),-1,int);labels[old]=d['by'][old];labels[new]=k+d['ty'][new];test=np.r_[d['old_test'],d['kt']];truth=np.r_[d['by'][d['old_test']],k+d['ty'][d['kt']]];nold=len(d['old_test']);rng=np.random.default_rng(seed+95);w,b,v,c=p;vh=rng.normal(0,1/np.sqrt(H),(H,t)).astype(np.float32);init=[w,b,np.concatenate([v,vh],axis=1),np.r_[c,np.zeros(t,np.float32)]];res={}
 for arm in ('frozen','new_only','replay'):
  pars=[q.copy() for q in init];mom=[np.zeros_like(q) for q in pars];var=[np.zeros_like(q) for q in pars];r=np.random.default_rng(seed+96);ro=np.random.default_rng(seed+97)
  if arm!='frozen':
   for j in range(1,1001):
    ix=r.choice(new,32);ix=np.r_[ix,ro.choice(old,32)] if arm=='replay' else ix;update(x,ix,labels[ix],pars,mom,var,j,r,{})
    if j%200==0:progress(TRAIN+j+(1000 if arm=='replay' else 0))
  zz=encode(x,*pars[:2],np.r_[bank,test]);pr=prior.proto(zz,np.arange(len(bank)),labels[bank],k+t);out=(zz[len(bank):]@pr.T).argmax(1);res[arm]=dict(old=compact_score(out[:nold],truth[:nold]),new=compact_score(out[nold:],truth[nold:]),updates=0 if arm=='frozen' else 1000,new_examples=0 if arm=='frozen' else 32000,old_examples=32000 if arm=='replay' else 0)
 return res

def main(output):
 start=time.monotonic();report=dict(state='running',display_name=NAME,version=VERSION,config=dict(domain='massive-tr',seeds=SEEDS,arms=ARMS,steps=TRAIN,adapt_steps=2000,hidden=H,checkpoints=CHECKPOINTS,alphas=ALPHAS,limitations=LIMIT,based_on=BASED,research_kind='derinleştirme'),datasets={},sources={},runs=[],completed_runs=0,failed_runs=0,collect_reads=0,collect_writes=0,brain_writes=0);save(output,report)
 try:
  emit('LAB_ELI5',text='Türkçe araştırma verisi hazırlanıyor; kişisel veriler kullanılmıyor.'); rows,src=download();assert src['turkish_sha256']=='7823b94a69fd1f249e06b3535e33dcf113ad0bb9493439bc2c9131552ac0ef29';report['sources']['massive-tr']=src;wc=[features(r[2]) for r in rows];w=np.stack([a for a,b in wc]);c=np.stack([b for a,b in wc]);x=unit(np.concatenate([w,c],axis=1));del wc,w
  for seed in SEEDS:
   d,audit=split(rows,seed);report['datasets'][str(seed)]=audit;save(output,report)
   for arm,cfg in ARMS.items():
    i=len(report['runs'])+1;t=time.monotonic();emit('LAB_RUN',index=i,total=TOTAL,method=arm,seed=seed,domain='massive-tr',guided=False,label=f'{NAME} · {arm}');progress(0)
    try:
     if cfg is None:
      r=dict(status='complete',selected=assess(c if arm=='raw_char' else x,c,d),updates=0,parameters=0,train_seconds=0);progress(STEPS)
     else:
      final,bp,bmp,curve,best,bestmix=train(x,c,d,arm,seed);ts=time.monotonic()-t; r=dict(status='complete',selected=assess(encode(x,*bp[:2]),c,d),final=assess(encode(x,*final[:2]),c,d),fusion=assess(fuse(c,encode(x,*bmp[:2]),bestmix[2]),c,d),proxy_curve=curve,selected_step=best[1],fusion_step=bestmix[1],fusion_alpha=bestmix[2],updates=TRAIN,parameters=sum(q.size for q in final),train_seconds=ts)
      if arm in ('reference','combined'):r['adaptation']=adapt(x,d,bp,seed)
      progress(STEPS)
     m=r['selected']['metrics'];r.update(metrics=m,tests={'novel':{'groups':{'all':{'exact':m['exact'],'total':m['total']}}}})
    except Exception as e:r=dict(status='failed',error=str(e),traceback=traceback.format_exc());report['failed_runs']+=1
    r.update(domain='massive-tr',seed=seed,arm=arm,method=arm,seconds=time.monotonic()-t);report['runs'].append(r);report['completed_runs']=i;save(output,report);emit('LAB_SAVED')
  report.update(state='complete',all_runs_successful=report['failed_runs']==0 and len(report['runs'])==TOTAL,seconds=time.monotonic()-start);save(output,report);emit('LAB_SAVED')
 except Exception as e:
  report.update(state='failed',error=str(e),traceback=traceback.format_exc(),all_runs_successful=False,seconds=time.monotonic()-start);save(output,report);emit('LAB_SAVED');raise
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('model',choices=['fresh']);p.add_argument('--steps',type=int,default=STEPS);p.add_argument('--output',required=True);args=p.parse_args();assert args.steps==STEPS;main(args.output)
