"""Night 03. Fixed scientific work plan, no wall clock deadline; readonly Brain."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import argparse, json, math, time, hashlib, platform, traceback, itertools, sys
from pathlib import Path
import numpy as np
from ahraz_transformer import initialize,forward,TransformerLM
from tokenizer import restore_tokenizer,CharacterTokenizer
from local_brain import snapshot,norm
from protocol import choose,transfer
from engine import *
import worlds
ID='orman-gece-vardiyasi-03';ROOT=Path(__file__).resolve().parent;SEEDS=(42,83,121);STEPS=30000
REAL={
 'causal_weighted':default_arm(), 'causal_answer':default_arm(weight=0.),
 'prefix_answer':default_arm(prefix=True,weight=0.),'prefix_weighted':default_arm(prefix=True),
 'hinge_small':default_arm(hinge=.2,margin=.25),'hinge_large':default_arm(hinge=.5,margin=.5),
 'loop2':default_arm(loops=2),'loop3':default_arm(loops=3),
 'prefix_hinge':default_arm(prefix=True,hinge=.2),'loop2_hinge':default_arm(loops=2,hinge=.2)}
POLS=('uniform','maxloss','alignment','independent','diverse','sequential','random_group')
CURR=('joint','fixed','deficit','dynamic')
CL=('naive_legacy','replay25_legacy','gate25','gate50','gate25_interp','gate_expand','scratch')

def plan():
 j=[{'kind':'preflight','cap':1}]
 j += [{'kind':'audit','seed':s,'cap':1} for s in SEEDS]
 j += [{'kind':'real','seed':s,'arm':a,'cap':1800} for s in SEEDS for a in REAL]
 j += [{'kind':'grok','world':w,'seed':s,'dim':d,'wd':wd,'cap':30000 if w!='compose' else 15000} for w in ('role','morph','compose') for s in SEEDS for d in (48,96) for wd in (0.,.01,.5)]
 j += [{'kind':'contrast','seed':s,'arm':a,'cap':1800} for s in SEEDS for a in ('causal_answer','prefix_answer','hinge_small','loop2','loop3','prefix_hinge')]
 j += [{'kind':'bridge','seed':s,'dim':d,'cap':5000} for s in SEEDS for d in (48,96)]
 j += [{'kind':'concept','seed':s,'arm':a,'cap':1800} for s in SEEDS for a in ('plain','aux','pcgrad')]
 j += [{'kind':'spiral','seed':s,'arm':a,'cap':2000} for s in SEEDS for a in CURR]
 j += [{'kind':'pioneer','seed':s,'arm':a,'cap':1200} for s in SEEDS for a in POLS]
 j += [{'kind':'cl_base','seed':s,'cap':1800} for s in SEEDS]
 j += [{'kind':'continual','seed':s,'arm':a,'cap':3600} for s in SEEDS for a in CL]
 j += [{'kind':'final','cap':1}]
 return [{**v,'id':i+1} for i,v in enumerate(j)]
JOBS=plan();TOTAL=len(JOBS)

def emit(kind,v):print(kind+' '+json.dumps(v,ensure_ascii=False,allow_nan=False),flush=True)
def finite(v):return all(np.isfinite(np.array(x)).all() for x in v.values())
def digest_json(v):return hashlib.sha256(json.dumps(v,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
def provenance(r):return {k:r[k] for k in ('source_id','source_revision','source_hash')}
def group_pairs(rows):return [(r['messages'][-2]['text'],r['messages'][-1]['text'],r['source_id']) for r in rows]
def brain_parts():
 rows=snapshot(os.environ['ORMAN_DATA']);saved=json.loads((ROOT/'frozen_split.json').read_text());lookup={r['source_id']:r for r in rows};p={}
 for k,rs in saved['parts'].items():
  picked=[]
  for x in rs:
   r=lookup.get(x['source_id']);assert r is not None and provenance(r)==x,'Önceki onaylı Brain kaydı değişmiş veya silinmiş: '+x['source_id'];picked.append(r)
  p[k]=group_pairs(picked)
 assert all(len(v)==saved['counts'][k] for k,v in p.items())
 assert len({r[2] for v in p.values() for r in v})==sum(map(len,p.values()))
 for i,v in enumerate(p.values()):
  for vv in list(p.values())[i+1:]:assert not {norm(r[0]) for r in v}&{norm(r[0]) for r in vv}
 return p,{'active_now':len(rows),'frozen_counts':saved['counts'],'source_sha256':saved['source_sha256'],'new_records_not_used':len(set(lookup)-{r[2] for v in p.values() for r in v}),'scope':'last adjacent user/assistant pair per approved conversation; older turns omitted; exposed B_test never used for model selection or fresh final'}
def split_sessions(rows,n):
 # Exact prompt groups stay together. Deterministic ordering, balanced counts.
 gs={}
 for r in rows:gs.setdefault(norm(r[0]),[]).append(r)
 b=[[] for _ in range(n)]
 for k in sorted(gs,key=lambda k:hashlib.sha256(k.encode()).hexdigest()):b[min(range(n),key=lambda i:len(b[i]))]+=gs[k]
 assert all(b);return b

def arrays_variants(rows,tok,seed,n=4):
 rg=np.random.default_rng(seed);return [pack(rows,tok)]+[pack(rows,DropView(tok,rg)) for _ in range(n-1)]
def save_np(p):return freeze(p)
def make_p(xp,c,initial=None,arm=None):
 p={k:xp.array(v) for k,v in (initialize(c) if initial is None else initial).items()}
 if arm is not None and arm['loops']>1 and 'loop_embed' not in p:p['loop_embed']=xp.array(np.zeros((3,c['dim']),np.float32))
 return p

def one_train(xp,p,c,tok,rows,vals,arm,cap,seed,progress,wd=.1,lr=.001,initial_best=True,drop=True,long=False,extra=None):
 rng=np.random.default_rng(seed+716);ar=arrays_variants(rows,tok,seed) if drop else [pack(rows,tok)];wrong=[weak_negative(rows,i) for i in range(len(rows))] if arm['hinge'] else None;wr=arrays_variants(wrong,tok,seed) if wrong and drop else [pack(wrong,tok)] if wrong else None;s=state(p,xp)
 def measure():return [bpc(p,c,tok,v,xp,arm)['bpc'] for v in vals]
 v=measure();score=float(np.mean(v));best=score if initial_best else float('inf');bp=freeze(p);beststep=0;curve=[{'step':0,'val':v,'score':score}];t0=time.monotonic();lastloss=0.;
 points={10,25,50,100,150,200,300,500,750,1000,1300,1800,2500,3500,5000,7000,10000,14000,20000,30000,cap} if long else set(range(100,cap+1,100))|{10,20,40,cap}
 for step in range(1,cap+1):
  i=int(rng.integers(len(ar)));ix=draw(rng,len(rows));aa=inputs(xp,batch(ar[i],ix));ww=inputs(xp,batch(wr[i],ix)) if wr else None;l,g=grad(xp,p,aa,c,arm,ww)
  # Constant LR after warmup; long run must not silently decay to zero.
  p,s=adam(p,g,s,lr*min(1,step/10),wd,xp);realize(xp,p,s);lastloss=float(l.item())
  if step in points:
   v=measure();score=float(np.mean(v));rec={'step':step,'val':v,'score':score,'last_batch_loss':lastloss}
   if long:
    rec['train_bpc']=bpc(p,c,tok,rows[:min(64,len(rows))],xp,arm)['bpc'];rec['norm']=float(math.sqrt(sum(float((np.asarray(a)**2).sum()) for a in p.values())));rec['exact_val_fixed_sample']=exact(p,c,tok,vals[0],xp,arm,cap=24)['correct'];rec['exact_train_fixed_sample']=exact(p,c,tok,rows,xp,arm,cap=24)['correct']
   curve.append(rec)
   if score<best:best=score;bp=freeze(p);beststep=step
   if extra and (step in (500,2500,5000,10000,14000,20000,30000) or step==cap):extra(curve,bp,beststep,best)
   progress(step)
  elif step%100==0:progress(step)
  if not math.isfinite(lastloss):raise FloatingPointError('non-finite training loss')
 assert finite(bp);return bp,{'curve':curve,'best_bpc':best,'best_step':beststep,'updates':cap,'last_loss':lastloss,'seconds':time.monotonic()-t0,'initial_hash':None,'best_hash':digest(bp)}

def category_train(xp,c,tok,world,labels,armname,seed,cap,progress):
 # Auxiliary multi-label readout from last visible prompt. No category supervision on held-out words.
 p=make_p(xp,c);base=default_arm(weight=0.);rng=np.random.default_rng(seed+11);rs=world['train'];arr=pack(rs,tok);auxrows=[r for r in rs if 'Katalog grubu?' in r[0]];aa=pack(auxrows,tok);yy=np.array([labels[r[0].split()[1].rstrip(',')] for r in auxrows],np.float32);d=c['dim']//2
 if armname!='plain':p['catW']=xp.array((rng.standard_normal((d,len(worlds.ATTRS)))*.02).astype(np.float32));p['catb']=xp.zeros((len(worlds.ATTRS),))
 def catloss(pp,a,y):
  x,_,_,_,n=a;_,h=forward(pp,x,c,xp,hidden=True);h=h[xp.arange(x.shape[0]),n-1,:d];z=h@pp['catW']+pp['catb'];return (xp.maximum(z,0)-z*y+xp.log(1+xp.exp(-xp.abs(z)))).mean()
 s=state(p,xp);best=float('inf');bp=None;curve=[];conf=0;conf_count=0
 for st in range(1,cap+1):
  a=inputs(xp,batch(arr,draw(rng,len(rs))));l,g=grad(xp,p,a,c,base);g={k:g[k] if k in g else xp.zeros_like(v) for k,v in p.items()}
  if armname!='plain':
   ii=draw(rng,len(auxrows));bb=inputs(xp,batch(aa,ii));y=xp.array(yy[ii]);lc,h=xp.value_and_grad(lambda pp:catloss(pp,bb,y))(p);xp.eval(lc,h);h={k:h[k] if k in h else xp.zeros_like(v) for k,v in p.items()};keys=[k for k in p if k not in ('catW','catb')];gl={k:g[k] for k in keys};gh={k:h[k] for k in keys};adj,dot=pcgrad(gl,gh,xp);conf+=int(float(dot.item())<0);conf_count+=1
   if armname=='pcgrad':h={**h,**adj}
   g={k:g[k]+.5*h[k] for k in p}
  p,s=adam(p,g,s,.001,.1,xp);realize(xp,p,s)
  if st%100==0 or st==cap:
   val=bpc(p,c,tok,world['val'],xp,base)['bpc'];curve.append({'step':st,'bpc':val});progress(st)
   if val<best:best=val;bp=freeze(p)
 assert bp is not None
 # Readout only meaningful for auxiliary arms; validate explicit attributes in held-out context.
 aux={}
 if armname!='plain':
  for name in ('diag','val'):
   rr=[r for r in world[name] if 'Katalog grubu?' in r[0]];x,y,a,u,n=pack(rr,tok);_,h=forward({k:xp.array(v) for k,v in bp.items()},xp.array(x),c,xp,hidden=True);z=np.array(h)[np.arange(len(rr)),n-1,:d]@bp['catW']+bp['catb'];t=np.array([labels[r[0].split()[1].rstrip(',')] for r in rr]);pred=z>0;tp=int((pred*t).sum());aux[name]={'attribute_micro_f1':2*tp/max(1,int(pred.sum()+t.sum())),'n':len(rr)}
 return bp,{'best_bpc':best,'curve':curve,'negative_gradient_dot_steps':conf,'gradient_comparisons':conf_count,'attribute_readout':aux,'updates':cap}

def spiral_train(xp,c,t,world,seed,policy,cap,progress):
 rng=np.random.default_rng(seed+17);p=make_p(xp,c);s=state(p,xp);arm=default_arm(weight=0.);tasks=('kavram','cumle','sohbet');tr=[[r for r in world['train'] if r[2]==k] for k in tasks];di=[[r for r in world['diag'] if r[2]==k] for k in tasks];va=[[r for r in world['val'] if r[2]==k] for k in tasks];arr=[pack(r,t) for r in tr];age=[0]*3;lp=np.zeros(3);strikes=[0]*3;cool=[0]*3;fails=[0]*3;vis=[0]*3;hist=[]
 def assess(groups):return np.array([bpc(p,c,t,v,xp,arm)['bpc'] for v in groups]);
 loss=assess(di);anchor=loss.copy();bestref=loss.copy();ref=loss.copy();best=float('inf');bp=None
 for b in range(cap//50):
  reason=policy
  if policy=='joint':k=int(rng.integers(3))
  elif policy=='fixed':k=b%3
  elif policy=='deficit':k=int(np.argmax(loss/np.maximum(anchor,1e-6)))
  else:
   stale=[i for i,a in enumerate(age) if a>=6];alarm=[i for i in range(3) if strikes[i]>=2 and not cool[i]]
   if stale:k=max(stale,key=lambda i:age[i]);reason='coverage'
   elif alarm:k=max(alarm,key=lambda i:loss[i]-ref[i]);reason='guard'
   else:
    u=np.maximum(lp,0)*np.maximum(loss/np.maximum(anchor,1e-6),0)+.01*np.array(age);z=np.exp((u-u.max())/.1);prob=.85*z/z.sum()+.15/3;k=int(rng.choice(3,p=prob));reason='progress'
  before=loss.copy();vis[k]+=1;age=[0 if i==k else a+1 for i,a in enumerate(age)]
  for j in range(50):
   # Guard uses half budget for replay from other types; no extra steps.
   kk=int(rng.choice([i for i in range(3) if i!=k])) if reason=='guard' and j%2 else k
   l,g=grad(xp,p,inputs(xp,batch(arr[kk],draw(rng,len(tr[kk])))),c,arm);p,s=adam(p,g,s,.0006,.1,xp);realize(xp,p,s)
  loss=assess(di);rel=(before[k]-loss[k])/max(before[k],1e-6);lp[k]=.5*lp[k]+.5*rel;bestref=np.minimum(bestref,loss);ref=np.minimum(ref,loss);cool=[max(0,a-1) for a in cool];strikes=[strikes[i]+1 if loss[i]-ref[i]>.06 and cool[i]==0 else 0 for i in range(3)]
  if reason=='guard':
   fails[k]=fails[k]+1 if rel<.01 else 0
   if fails[k]>=2:cool[k]=4;fails[k]=0;ref[k]=loss[k] # immutable anchor/bestref separately preserved
  v=assess(va);score=float(v.mean());hist.append({'block':b+1,'task':tasks[k],'reason':reason,'diag':loss.tolist(),'val':v.tolist(),'since_initial':(loss-anchor).tolist(),'since_best':(loss-bestref).tolist()});progress((b+1)*50)
  if score<best:best=score;bp=freeze(p)
 return bp,{'best_bpc':best,'visits':dict(zip(tasks,vis)),'curve':hist,'updates':cap}

def pioneer_train(xp,c,t,initial,rows,diag,val,seed,policy,cap,progress,arm):
 # Exact functional optimizer-state clone; all shadow steps use same optimizer as actual training.
 rng=np.random.default_rng(seed+622);p=make_p(xp,c,initial,arm);s=state(p,xp);arr=pack(rows,t);di=pack(diag,t);N=len(rows);age=np.zeros(N,int);history=[];best=bpc(p,c,t,val,xp,arm)['bpc'];bp=freeze(p);basebest=best;fallback=0;bad=0;shadow_count=0;exposure=np.zeros(N,int);last_diag=bpc(p,c,t,diag,xp,arm)['bpc'];last_val=best
 def actual_loss(pp,idx):return objective(pp,inputs(xp,batch(arr,np.array(idx))),c,xp,arm,None)
 def dg(pp,idx):
  a=inputs(xp,batch(di,np.array(idx)));return objective(pp,a,c,xp,default_arm(prefix=arm['prefix'],loops=arm['loops'],weight=0.))
 def lossgrad(pp,ix):
  l,g=xp.value_and_grad(lambda z:actual_loss(z,ix))(pp);xp.eval(l,g);return l,g
 def shadow(pp,ss,ix):
  nonlocal shadow_count
  _,g=lossgrad(pp,ix);q,ns=adam(pp,g,ss,.0003,.1,xp);realize(xp,q,ns);shadow_count+=1;return q,ns
 for b in range(cap//40):
  cool=np.flatnonzero(age==0);avail=cool if len(cool)>=16 else np.arange(N);cand=rng.choice(avail,min(24,len(avail)),replace=False).tolist();dix=rng.choice(len(diag),max(1,len(diag)//2),replace=False);base=float(dg(p,dix).item());active='uniform' if fallback else policy;fallback=max(0,fallback-1);chosen=[];gain={};grads={};single=[]
  if active=='uniform':chosen=rng.choice(avail,8,replace=False).tolist()
  elif active=='random_group':
   groups=[rng.choice(cand,8,replace=False).tolist() for _ in range(8)];scores=[]
   for ix in groups:q,ss=shadow(p,s,ix);scores.append(base-float(dg(q,dix).item()))
   chosen=groups[int(np.argmax(scores))]
  else:
   if active=='alignment':dl,gd=xp.value_and_grad(lambda z:dg(z,dix))(p);xp.eval(dl,gd)
   for i in cand:
    l,g=lossgrad(p,[i]);
    if active=='maxloss':gain[i]=float(l.item())
    elif active=='alignment':gain[i]=sum(float((g[k]*gd[k]).sum().item()) for k in g)
    else:
     q,ss=adam(p,g,s,.0003,.1,xp);realize(xp,q,ss);shadow_count+=1;gain[i]=base-float(dg(q,dix).item())
    if active=='diverse':
     v=np.concatenate([np.array(g[k]).ravel() for k in sorted(g)]);grads[i]=v/max(float(np.linalg.norm(v)),1e-12)
   order=sorted(cand,key=lambda i:(-gain[i],i))
   if active in ('maxloss','alignment','independent'):chosen=order[:8]
   elif active=='diverse':
    scale=max(max(abs(v) for v in gain.values()),1e-9)
    while len(chosen)<8:
     def score(i):
      cos=[float(grads[i]@grads[j]) for j in chosen];return gain[i]/scale-.5*max([0]+cos)-.3*max([0]+[-x for x in cos])
     chosen.append(max([i for i in order if i not in chosen],key=score))
   else:
    # Sequential lookahead under temporary optimizer state; actual update budget unchanged.
    q=p;ss=s;pool=order[:12]
    for _ in range(8):
     bestv=float('inf');bestid=None;bestq=None;bests=None
     for i in pool:
      if i in chosen:continue
      qq,st=shadow(q,ss,[i]);v=float(dg(qq,dix).item())
      if v<bestv:bestv=v;bestid=i;bestq=qq;bests=st
     chosen.append(bestid);q,ss=bestq,bests
  # Test batch-level shadow benefit for all arms, same number of real updates. Do not claim sum ratio under differing scaling.
  q,ss=shadow(p,s,chosen);batch_gain=base-float(dg(q,dix).item());age=np.maximum(age-1,0);age[chosen]=4
  for j in range(40):
   ix=rng.choice(N,4,replace=False) if rng.random()<.30 else rng.choice(chosen,4,replace=False);exposure[ix]+=1;l,g=lossgrad(p,ix);p,s=adam(p,g,s,.0003,.1,xp);realize(xp,p,s)
  vd=bpc(p,c,t,diag,xp,arm)['bpc'];vv=bpc(p,c,t,val,xp,arm)['bpc'];bad=bad+1 if vd<last_diag and vv>last_val else 0
  if bad>=2:fallback=3;bad=0
  last_diag,last_val=vd,vv;history.append({'block':b+1,'policy':active,'chosen_ids':[rows[i][2] for i in chosen],'diag_bpc':vd,'val_bpc':vv,'shadow_batch_gain':batch_gain,'shadow_steps_so_far':shadow_count,'fallback_blocks':fallback});progress((b+1)*40)
  if vv<best:best=vv;bp=freeze(p)
 return bp,{'best_bpc':best,'initial_val_bpc':basebest,'curve':history,'actual_updates':cap,'shadow_steps':shadow_count,'unique_examples_seen':int((exposure>0).sum()),'total_example_exposures':int(exposure.sum()),'max_example_exposures':int(exposure.max()),'scope':'review selection over already seen approved train pool; not fresh-example acquisition; weak hinge disabled in this block'}

def continual(xp,seed,policy,base_p,base_t,base_c,parts,progress,session_save,session_cap=600,session_n=6):
 a,b,av,bv=[parts[k] for k in ('A_train','B_train','A_val','B_val')];newgroups=split_sessions(b,session_n);newvals=split_sessions(bv,session_n);oldtrain=list(a);oldvals=list(av);tok=base_t;c=dict(base_c);p=freeze(base_p);arm=default_arm();anchor=bpc({k:xp.array(v) for k,v in p.items()},c,tok,av,xp,arm)['bpc'];sessions=[];upd=0
 for i,(new,nv) in enumerate(zip(newgroups,newvals)):
  # Expand with only currently available training text. Identical initial model for all arms.
  before_expand=digest(p);added=0;old_p=freeze(p);old_t=tok;old_c=dict(c);orig=make_p(xp,c,p);base_old=bpc(orig,c,tok,oldvals,xp,arm)['bpc'];base_new=bpc(orig,c,tok,nv,xp,arm)['bpc'];base_anchor=bpc(orig,c,tok,av,xp,arm)['bpc']
  if policy=='gate_expand':
   nt=extend(tok,oldtrain+new,cap=895,add=110);added=nt.vocab_size()-tok.vocab_size();p,c=transfer(p,c,tok,nt,initialize);tok=nt
  start=freeze(p);pp=make_p(xp,c,start);post_expansion={'old':bpc(pp,c,tok,oldvals,xp,arm)['bpc'],'new':bpc(pp,c,tok,nv,xp,arm)['bpc'],'anchor':bpc(pp,c,tok,av,xp,arm)['bpc']};op,np0,ap=base_old,base_new,base_anchor;points=[{'step':0,'old':op,'new':np0,'anchor':ap,'score':.5*(op+np0)}];stored=[start];rng=np.random.default_rng(seed+1000+i);cap=session_cap;newarr=arrays_variants(new,tok,seed+i,2);oldarr=arrays_variants(oldtrain,tok,seed+i+100,2);allarr=arrays_variants(oldtrain+new,tok,seed+i+200,2);ss=state(pp,xp);lr=.001 if policy in ('naive_legacy','replay25_legacy','scratch') else .0003
  if policy=='scratch':pp=make_p(xp,c);ss=state(pp,xp)
  seennew=seenold=0
  for st in range(1,cap+1):
   vi=int(rng.integers(2))
   if policy=='scratch':
    ix=draw(rng,len(oldtrain+new));seennew+=int((ix>=len(oldtrain)).sum());seenold+=int((ix<len(oldtrain)).sum());bt=batch(allarr[vi],ix)
   elif policy=='naive_legacy':bt=batch(newarr[vi],draw(rng,len(new)));seennew+=4
   else:
    no=2 if policy=='gate50' else 1;nn=4-no;ix=draw(rng,len(new),nn);iy=draw(rng,len(oldtrain),no);seennew+=nn;seenold+=no
    # Both arrays independently padded; concatenate before trim via a common width.
    aa=newarr[vi];bb=oldarr[vi];w=max(aa[0].shape[1],bb[0].shape[1]);parts_arr=[]
    for k in range(5):
     x=aa[k][ix];y=bb[k][iy]
     if k<4:x=np.pad(x,((0,0),(0,w-x.shape[1])));y=np.pad(y,((0,0),(0,w-y.shape[1])))
     parts_arr.append(np.concatenate((x,y),axis=0))
    bt=batch(tuple(parts_arr),np.arange(4))
   l,g=grad(xp,pp,inputs(xp,bt),c,arm);pp,ss=adam(pp,g,ss,lr*min(1,st/15),.1,xp);realize(xp,pp,ss)
   if st in (10,20,40,60,100,200,300,400,500,600) or st==cap:
    old=bpc(pp,c,tok,oldvals,xp,arm)['bpc'];nn=bpc(pp,c,tok,nv,xp,arm)['bpc'];anc=bpc(pp,c,tok,av,xp,arm)['bpc'];points.append({'step':st,'old':old,'new':nn,'anchor':anc,'score':.5*(old+nn)});stored.append(freeze(pp));progress(i*cap+st)
  upd+=cap
  if policy=='gate25_interp':
   # Only same-trajectory checkpoints, identical tokenizer; no cross-seed interpolation.
   for j in sorted(range(1,len(points)),key=lambda j:points[j]['new'])[:2]:
    for alpha in (.25,.5,.75):
     q={k:(1-alpha)*start[k]+alpha*stored[j][k] for k in start};qq={k:xp.array(v) for k,v in q.items()};old=bpc(qq,c,tok,oldvals,xp,arm)['bpc'];nn=bpc(qq,c,tok,nv,xp,arm)['bpc'];anc=bpc(qq,c,tok,av,xp,arm)['bpc'];points.append({'step':points[j]['step'],'alpha':alpha,'old':old,'new':nn,'anchor':anc,'score':.5*(old+nn)});stored.append(q)
  if policy in ('naive_legacy','replay25_legacy','scratch'):
   candidates=range(1,len(points)) if policy=='scratch' else range(len(points));j=min(candidates,key=lambda j:points[j]['score']);status='ACCEPTED_UNGATED' if j else 'REJECTED_STEP0'
  else:
   good=[j for j,z in enumerate(points) if j and np0-z['new']>=.03 and z['old']-op<=.05 and z['anchor']-anchor<=.10]
   j=max(good,key=lambda j:np0-points[j]['new']-max(0,points[j]['old']-op)) if good else 0;status='ACCEPTED' if j else 'FAIL_STABILITY' if any(np0-z['new']>=.03 for z in points[1:]) else 'FAIL_PLASTICITY'
  p=stored[j];accepted=points[j];proposed_vocab=tok.vocab_size();
  if not j and policy=='gate_expand':p,c,tok=old_p,old_c,old_t
  rec={'session':i+1,'status':status,'start_hash':digest(start),'before_vocab_change_hash':before_expand,'end_hash':digest(p),'chosen':accepted,'points':points,'new_exposures':seennew,'old_exposures':seenold,'new_count':len(new),'new_val_count':len(nv),'vocab':tok.vocab_size(),'proposed_added_tokens':added,'proposed_vocab':proposed_vocab,'post_expansion_before_training':post_expansion,'expansion_rolled_back':bool(not j and policy=='gate_expand'),'lr':lr,'new_gain':np0-accepted['new'],'old_change':accepted['old']-op,'anchor_change':accepted['anchor']-anchor};sessions.append(rec);oldtrain+=new;oldvals+=nv;session_save(rec,p,c,tok)
 pp=make_p(xp,c,p);score=bpc(pp,c,tok,av+bv,xp,arm)['bpc'];return p,c,tok,{'sessions':sessions,'best_bpc':score,'updates':upd,'accepted_sessions':sum(r['status'].startswith('ACCEPTED') for r in sessions),'total_sessions':len(sessions),'anchor_bpc':anchor,'final_anchor_bpc':bpc(pp,c,tok,av,xp,arm)['bpc']}

def preflight(xp):
 # Exercise the actual runtime path on every architecture/loss used before the expensive jobs.
 rs=[('Ali ne yaptı?','İtti','1'),('Ece ne yaptı?','Gördü','2'),('Mert ne yaptı?','Aradı','3'),('Can ne yaptı?','Bekledi','4')];t=fit(rs,180);c=cfg(t,42);p=make_p(xp,c);ar=pack(rs,t);wa=pack([weak_negative(rs,i) for i in range(len(rs))],t);a=inputs(xp,ar);w=inputs(xp,wa);checks=[]
 for name,arm in REAL.items():
  pp=make_p(xp,c,arm=arm);l,g=grad(xp,pp,a,c,arm,w);q,s=adam(pp,g,state(pp,xp),.001,.1,xp);realize(xp,q,s);assert finite(q) and digest(q)!=digest(pp) and math.isfinite(float(l.item()));checks.append(name)
 arm=default_arm();l,g=grad(xp,p,a,c,arm);s=state(p,xp);q,st=adam(p,g,s,.001,.1,xp);realize(xp,q,st);q2,st2=adam(p,g,s,.001,.1,xp);realize(xp,q2,st2);assert digest(q)==digest(q2) and st[2]==st2[2]==1 and s[2]==0
 # Match functional AdamW against tested MLX library on two steps, record exact difference.
 import mlx.optimizers as optim
 opt=optim.AdamW(learning_rate=.001,weight_decay=.1,bias_correction=True);ref=opt.apply_gradients(g,p);xp.eval(ref,opt.state);diff=max(float(np.max(np.abs(np.array(ref[k])-np.array(q[k])))) for k in q);assert math.isfinite(diff) and diff<1e-4,diff
 l2,g2=grad(xp,q,a,c,arm);qnext,snext=adam(q,g2,st,.001,.1,xp);ref2=opt.apply_gradients(g2,ref);xp.eval(ref2,opt.state,qnext,snext[0],snext[1]);diff2=max(float(np.max(np.abs(np.array(ref2[k])-np.array(qnext[k])))) for k in qnext);assert math.isfinite(diff2) and diff2<1e-4,diff2
 # Actual shared-trunk multi-label auxiliary grad (short actual run) and true scheduler path.
 world,labels=worlds.concept_world();tt=fit(world['train'],256);cc=cfg(tt,42);bp,met=category_train(xp,cc,tt,world,labels,'pcgrad',42,2,lambda z:None);assert finite(bp) and met['gradient_comparisons']==2
 bp,met=spiral_train(xp,cc,tt,world,42,'dynamic',50,lambda z:None);assert finite(bp)
 # Group selection uses actual gradient, copied optimizer state, and no main update until selected.
 wr=worlds.role_world();rt=fit(wr['train'][:40],256);rc=cfg(rt,42);pp=initialize(rc);pr=[(q,a,str(i)) for i,(q,a,_) in enumerate(wr['train'][:32])];bp,met=pioneer_train(xp,rc,rt,pp,pr,wr['diag'][:8],wr['val'][:8],42,'sequential',40,lambda z:None,default_arm());assert finite(bp) and met['shadow_steps']>0
 tiny={'A_train':rs[:2],'A_val':[('Ali kim?','Ali','v1'),('Ece kim?','Ece','v2')],'B_train':[('zzzz zzzz ne?','zzzz','b1'),('qqqq qqqq ne?','qqqq','b2')],'B_val':[('zzzz nerede?','zzzz','v3'),('qqqq nerede?','qqqq','v4')]};ctok=fit(tiny['A_train'],160);ccfg=cfg(ctok,42);bp,cc,tt,cm=continual(xp,42,'gate_expand',initialize(ccfg),ctok,ccfg,tiny,lambda z:None,lambda *a:None,session_cap=2,session_n=2);assert len(cm['sessions'])==2 and finite(bp)
 return {'continual_two_short_sessions':True,'arms_gradient_checked':checks,'functional_adamw_max_diff':[diff,diff2],'shared_trunk_pcgrad_two_updates':True,'dynamic_one_block':True,'sequential_real_gradient_block':True}

def technical():
 assert len(JOBS)==len({j['id'] for j in JOBS}) and JOBS[-1]['kind']=='final';assert max(j['cap'] for j in JOBS)==STEPS
 prior=json.loads((ROOT/'prior_candidates.json').read_text());assert len(prior)==3
 for m in prior:
  assert hashlib.sha256(base64.b64decode(m['checkpoint']['weights'])).hexdigest()==m['checkpoint']['sha256'];t=restore_tokenizer(m['tokenizer']);p=TransformerLM.restore(m['model_config'],m['checkpoint']['weights']).p;rr=m['retrospective_pairs'][:3];a=pack(rr,t);assert np.isfinite(np.asarray(forward(p,a[0],m['model_config']))).all();assert math.isfinite(bpc(p,m['model_config'],t,rr,np,default_arm())['bpc'])
 for f in (worlds.role_world,worlds.morph_world,worlds.compose_world,worlds.bridge_world):
  w=f();assert not ({r[0] for r in w['train']} & {r[0] for r in w['final']});t=fit(w['train'],512);c=cfg(t,42);p=initialize(c);rs=w['train'][:4];a=pack(rs,t);wrong=pack([weak_negative(rs,i) for i in range(len(rs))],t)
  for arm in REAL.values():
   pp=make_p(np,c,arm=arm);assert math.isfinite(float(objective(pp,a,c,np,arm,wrong)))
  assert math.isfinite(bpc(p,c,t,w['val'][:4],np,default_arm())['bpc']);assert exact(p,c,t,w['val'][:2],np,default_arm())['n']==2
  assert all(len(pack(v[:8],t)[0])==min(8,len(v)) for v in w.values())
  if f==worlds.role_world:assert frozen_probe(p,c,t,w['train'][:32],w['val'][:8],np,default_arm())['last_hidden']['n']==8
 w,labels=worlds.concept_world();t=fit(w['train'],256);c=cfg(t,42);p=initialize(c);assert all(r[0].split()[1].rstrip(',') in labels for r in w['train'] if 'Katalog grubu?' in r[0]);assert all(any(r[2]==task for r in w[k]) for k in ('train','diag','val','final') for task in ('kavram','cumle','sohbet'))
 nt=extend(t,[('zzzz zzzz zzzz','zzzz')],895);assert nt.vocab_size()>t.vocab_size();q,cc=transfer(p,c,t,nt,initialize);assert np.array_equal(p['E'],q['E'][:len(p['E'])]);g={k:np.ones_like(v) for k,v in p.items()};h={k:-v for k,v in g.items()};adj,dot=pcgrad(g,h,np);assert float(dot)<0 and max(float(np.abs(v).max()) for v in adj.values())<1e-5;s=state(p,np);q,ss=adam(p,g,s,.001,.1,np);assert digest(p)!=digest(q) and ss[2]==1 and s[2]==0
 assert choose([dict(step=0,old=2.,new=3.),dict(step=1,old=2.01,new=2.9)],2.)[1]=='ACCEPTED'
 print('technical: plan, previous model hashes, all loss/mask forwards, split, corpus, generation, expansion, functional optimizer, projection, gate passed',flush=True)
 return {'technical_checks':['plan','prior_hashes','all_loss_forwards','split','generation','expansion','optimizer_reference','gradient_projection','gate'],'planned_jobs':TOTAL,'planned_update_upper_bound':sum(j['cap'] for j in JOBS if j['kind'] not in ('audit','preflight','final'))}

def main(output,technical_only=False):
 out=Path(output);start=time.monotonic();rep={'version':ID,'state':'running','runs':[],'models':[],'working_checkpoints':{},'brain_writes':0,'tool_calls':0,'eligible_for_gate_decision':False,'plan':JOBS,'protocol':{'no_wall_time_limit':True,'progress_unit':'completed planned experiments; in-experiment steps are separate','three_seeds':SEEDS,'fresh_final':'fresh authored dialogue prompts and controlled held-out groups; not used in selection; prior exposed tests excluded','synthetic_only':'role, morphology, composed relations, explicit attributes; no synthetic Brain writes','privacy':'private report contains model weights and possibly user text; do not public offload','limitations':['real arms last adjacent turn only; weak real negatives not guaranteed incompatible','synthetic concept labels explicitly stated in context; no claim of unsupervised lexical knowledge','causal activation interventions, full orthogonal lexical projection and MC-dropout BALD deferred; auxiliary category geometry and PCGrad are limited prototypes','Dictionary is raw in 0.9.74; sentence approvals for narrow light intent are not general-language approval. Only controlled synthetic list/sentence tasks used.','local technical mode NumPy only; actual MLX preflight at Start']}}
 def save():
  rep['elapsed_seconds']=time.monotonic()-start;tmp=out.with_suffix('.tmp');tmp.write_text(json.dumps(rep,ensure_ascii=False,allow_nan=False),encoding='utf-8');os.replace(tmp,out)
 def keep(key,p,c,t,arm,score,stage):
  rep['working_checkpoints'][key]={'checkpoint':checkpoint(p),'model_config':c,'tokenizer':t.config(),'arm':arm,'score':score,'stage':stage,'hash':digest(p)}
 def begin(job):
  emit('LAB_RUN',{'index':job['id'],'total':TOTAL,'arm':' · '.join(str(v) for k,v in job.items() if k not in ('id','cap'))});emit('LAB_PROGRESS',{'step':0,'steps':job['cap'],'overall_completed':job['id']-1,'overall_planned':TOTAL,'overall_unit':'Deney'});emit('LAB_ELI5',{'text':{'preflight':'Önce gerçek Metal bağlantılarını ve yeni mekanizmaları sınar.','audit':'Eski Ahraz soruyu kullanıyor mu, ağırlık değiştirmeden ölçer.','real':'Soru-cevap ilişkisini farklı öğrenme yöntemleriyle araştırır.','grok':'Uzun eğitimde ezberin ötesinde genelleme ortaya çıkıyor mu?','contrast':'Kontrollü rol dünyasında karşıt öğrenme ve hesaplama derinliğini sınar.','bridge':'Ayrı öğretilen üyelik ve kuralları yeni bileşimlerde birleştirir.','concept':'Kavram ve kelime bilgisini birlikte korumayı araştırır.','spiral':'Hangi bilgi türüne ne zaman çalışmalı?','pioneer':'Geçici eğitimlerle örnek seçimini karşılaştırır.','cl_base':'Sürekli öğrenmenin ortak başlangıç ağırlıkları.','continual':'Yeni bilgiyi edinirken eski bilgiyi korur mu?','final':'Seçimler kilitlendi, ayrı son sınavı çalıştırır.'}[job['kind']]})
 def prog(job,n):emit('LAB_PROGRESS',{'step':min(n,job['cap']),'steps':job['cap'],'overall_completed':job['id']-1,'overall_planned':TOTAL,'overall_unit':'Deney'})
 def done(job,data):
  rep['runs'].append({**job,'status':'complete',**data});assert len(rep['runs'])==job['id'];save();emit('LAB_PROGRESS',{'step':job['cap'],'steps':job['cap'],'overall_completed':job['id'],'overall_planned':TOTAL,'overall_unit':'Deney'})
 try:
  if technical_only:rep.update(technical());rep['state']='technical_only';save();return
  import mlx.core as mx
  if platform.system()!='Darwin' or platform.machine()!='arm64' or not mx.metal.is_available():raise RuntimeError('Apple Silicon MLX Metal gerekli.')
  mx.set_default_device(mx.gpu);xp=mx;begin(JOBS[0]);rep['preflight']=preflight(xp);parts,meta=brain_parts();rep['snapshot']=meta;tr=parts['A_train']+parts['B_train'];diag=parts['A_val'];val=parts['B_val'];prior=json.loads((ROOT/'prior_candidates.json').read_text());pm={m['seed']:m for m in prior};rt=restore_tokenizer(prior[0]['tokenizer']);assert all(m['tokenizer']==prior[0]['tokenizer'] for m in prior);assert all(len(pack(v,rt)[0])==len(v) for v in (tr,diag,val));ws={k:f() for k,f in [('role',worlds.role_world),('morph',worlds.morph_world),('compose',worlds.compose_world),('bridge',worlds.bridge_world)]};cw,labels=worlds.concept_world();ts={k:fit(w['train'],512) for k,w in ws.items()};ct=fit(cw['train'],512);real_best={};synth_best={};concept_best={};spiral_best={};pioneer_best={};clbase={};clbest={};audit_best={};base_arm=default_arm();rep['protocol']['data_counts']={k:{kk:len(vv) for kk,vv in w.items()} for k,w in ws.items()};rep['protocol']['data_counts']['concept']={k:len(v) for k,v in cw.items()};done(JOBS[0],{'checks':rep['preflight'],'brain_counts':meta['frozen_counts']})
  for job in JOBS[1:]:
   begin(job);kind=job['kind'];seed=job.get('seed');progress=lambda n:prog(job,n);cap=job['cap']
   if kind=='audit':
    m=pm[seed];c=m['model_config'];p=TransformerLM.restore(c,m['checkpoint']['weights']).p;pp=make_p(xp,c,p);a=audit(pp,c,rt,val,xp,base_arm,True);retro=audit(pp,c,rt,m['retrospective_pairs'],xp,base_arm);kk,yy=memory(pp,c,rt,tr,xp,base_arm);mem=knn_eval(pp,c,rt,val,xp,base_arm,kk,yy);lam=min(mem,key=mem.get);a['knn_validation']=mem;a['knn_vectors']=len(kk);a['knn_chosen_lambda']=float(lam);a['knn_generation']=[{'q':q,'reference':ans,'generated':generate(pp,c,rt,q,xp,base_arm,memory=(kk,yy,float(lam)))} for q,ans,_ in val[:12]];audit_best[seed]=float(lam);done(job,{'audit':a,'retrospective_exposed_exam':retro})
   elif kind=='real':
    arm=REAL[job['arm']];c=cfg(rt,seed);p=make_p(xp,c,arm=arm);ih=digest(p);bp,m=one_train(xp,p,c,rt,tr,[val],arm,cap,seed,progress);m['initial_hash']=ih;pp=make_p(xp,c,bp,arm);a=audit(pp,c,rt,val,xp,arm);rk=rank(pp,c,rt,val,xp,arm);m.update(context=a,rank=rk,parameters=sum(v.size for v in bp.values()));score=(rk['top1'] if rk['top1'] is not None else 0, rk['top3'] if rk['top3'] is not None else 0, -m['best_bpc']);m['selection_key']=list(score)
    # Preserve two independent criteria per seed; BPC control and conditional rank leader.
    for mode,metric in [('rank',score),('bpc',(-m['best_bpc'],))]:
     key=(seed,mode)
     if key not in real_best or metric>real_best[key][0]:real_best[key]=(metric,bp,c,arm,job['arm']);keep('real_'+str(seed)+'_'+mode,bp,c,rt,arm,m['best_bpc'],'real_'+job['arm'])
    done(job,m)
   elif kind=='grok':
    w=ws[job['world']];t=ts[job['world']];c=cfg(t,seed,job['dim']);arm=default_arm(weight=0.);p=make_p(xp,c)
    def mid(cur,bp,bs,sc):
     rep['active_long_run']={'job':job,'curve':cur,'best_step':bs,'best_bpc':sc,'checkpoint':checkpoint(bp),'model_config':c,'tokenizer':t.config(),'hash':digest(bp)};save()
    bp,m=one_train(xp,p,c,t,w['train'],[w['val']],arm,cap,seed,progress,wd=job['wd'],drop=False,long=True,extra=mid);rep.pop('active_long_run',None);key=(job['world'],seed);pp=make_p(xp,c,bp);e=exact(pp,c,t,w['val'],xp,arm,cap=64);m['val_exact_selected_sample']={k:v for k,v in e.items() if k!='records'};score=(e['correct'],-m['best_bpc']);m['selection_key']=list(score)
    if key not in synth_best or score>synth_best[key][0]:synth_best[key]=(score,bp,c,t,arm);keep('synthetic_'+job['world']+'_'+str(seed),bp,c,t,arm,m['best_bpc'],'grok_'+job['world'])
    done(job,m)
   elif kind=='contrast':
    w=ws['role'];t=ts['role'];c=cfg(t,seed);arm=REAL[job['arm']];p=make_p(xp,c,arm=arm);bp,m=one_train(xp,p,c,t,w['train'],[w['val']],arm,cap,seed,progress,drop=False);pp=make_p(xp,c,bp,arm);e=exact(pp,c,t,w['val'],xp,arm,cap=64);m['val_exact_selected_sample']={k:v for k,v in e.items() if k!='records'};m['frozen_linear_probe']=frozen_probe(pp,c,t,w['train'],w['val'],xp,arm);score=(e['correct'],-m['best_bpc']);key=('contrast',seed)
    if key not in synth_best or score>synth_best[key][0]:synth_best[key]=(score,bp,c,t,arm);keep('synthetic_contrast_'+str(seed),bp,c,t,arm,m['best_bpc'],'contrast_'+job['arm'])
    done(job,m)
   elif kind=='bridge':
    w=ws['bridge'];t=ts['bridge'];c=cfg(t,seed,job['dim']);arm=default_arm(weight=0.);p=make_p(xp,c);bp,m=one_train(xp,p,c,t,w['train'],[w['val']],arm,cap,seed,progress,drop=False);pp=make_p(xp,c,bp);e=exact(pp,c,t,w['val'],xp,arm,cap=64);m['val_exact_selected_sample']={k:v for k,v in e.items() if k!='records'};score=(e['correct'],-m['best_bpc']);key=('bridge',seed)
    if key not in synth_best or score>synth_best[key][0]:synth_best[key]=(score,bp,c,t,arm);keep('synthetic_bridge_'+str(seed),bp,c,t,arm,m['best_bpc'],'bridge')
    done(job,m)
   elif kind=='concept':
    c=cfg(ct,seed,96);bp,m=category_train(xp,c,ct,cw,labels,job['arm'],seed,cap,progress);arm=default_arm(weight=0.);key=seed
    if key not in concept_best or m['best_bpc']<concept_best[key][0]:concept_best[key]=(m['best_bpc'],bp,c,arm,job['arm']);keep('concept_'+str(seed),bp,c,ct,arm,m['best_bpc'],'concept_'+job['arm'])
    done(job,m)
   elif kind=='spiral':
    c=cfg(ct,seed,96);bp,m=spiral_train(xp,c,ct,cw,seed,job['arm'],cap,progress);arm=default_arm(weight=0.);key=seed
    if key not in spiral_best or m['best_bpc']<spiral_best[key][0]:spiral_best[key]=(m['best_bpc'],bp,c,arm,job['arm']);keep('spiral_'+str(seed),bp,c,ct,arm,m['best_bpc'],'spiral_'+job['arm'])
    done(job,m)
   elif kind=='pioneer':
    _,p,c,arm,tag=real_best[(seed,'rank')];arm={**arm,'hinge':0.};bp,m=pioneer_train(xp,c,rt,p,tr,diag,val,seed,job['arm'],cap,progress,arm);m['initial_arm']=tag;m['initial_hash']=digest(p);m['end_hash']=digest(bp)
    if seed not in pioneer_best or m['best_bpc']<pioneer_best[seed][0]:pioneer_best[seed]=(m['best_bpc'],bp,c,arm,job['arm']);keep('pioneer_'+str(seed),bp,c,rt,arm,m['best_bpc'],'pioneer_'+job['arm'])
    done(job,m)
   elif kind=='cl_base':
    t=fit(parts['A_train'],256);c=cfg(t,seed);p=make_p(xp,c);bp,m=one_train(xp,p,c,t,parts['A_train'],[parts['A_val']],base_arm,cap,seed,progress);clbase[seed]=(bp,c,t);keep('cl_base_'+str(seed),bp,c,t,base_arm,m['best_bpc'],'cl_base');done(job,m)
   elif kind=='continual':
    p,c,t=clbase[seed];rep['active_sessions']=[]
    def ss(rec,p,cc,tt):rep['active_sessions'].append(rec);rep['active_checkpoint']={'job':job['id'],'session':rec['session'],'checkpoint':checkpoint(p),'model_config':cc,'tokenizer':tt.config(),'hash':digest(p)};save()
    bp,cc,tt,m=continual(xp,seed,job['arm'],p,t,c,parts,progress,ss);rep.pop('active_sessions',None);rep.pop('active_checkpoint',None)
    if seed not in clbest or m['best_bpc']<clbest[seed][0]:clbest[seed]=(m['best_bpc'],bp,cc,tt,job['arm']);keep('continual_'+str(seed),bp,cc,tt,base_arm,m['best_bpc'],'continual_'+job['arm'])
    done(job,m)
   elif kind=='final':
    # Lock all candidates before any final forward pass; no test-dependent selection.
    lock={k:v['hash'] for k,v in rep['working_checkpoints'].items()};rep['selection_lock']=digest_json(lock);rep['selected_hashes']=lock;save();existing={norm(r[0]) for v in parts.values() for r in v}|{norm(q) for m in prior for q,_ in m['retrospective_pairs']};fresh=[r for r in worlds.FRESH if norm(r[0]) not in existing];assert len(fresh)>=12;results=[]
    # Include both real and Pioneer leaders, all seeds. Preserve previous-model baseline on same final.
    for seed in SEEDS:
     for mode in ('rank','bpc'):
      _,bp,c,arm,tag=real_best[(seed,mode)];pp=make_p(xp,c,bp,arm);results.append({'seed':seed,'family':'real_'+mode,'arm':tag,'audit':audit(pp,c,rt,fresh,xp,arm,True)})
     _,bp,c,arm,tag=pioneer_best[seed];pp=make_p(xp,c,bp,arm);results.append({'seed':seed,'family':'pioneer','arm':tag,'audit':audit(pp,c,rt,fresh,xp,arm,True)})
     m=pm[seed];c=m['model_config'];p=TransformerLM.restore(c,m['checkpoint']['weights']).p;pp=make_p(xp,c,p);kk,yy=memory(pp,c,rt,tr,xp,base_arm);lam=audit_best[seed];results.append({'seed':seed,'family':'previous_knn','lambda_locked':lam,'final_bpc_by_locked_lambda':knn_eval(pp,c,rt,fresh,xp,base_arm,kk,yy)[str(lam)],'base':audit(pp,c,rt,fresh,xp,base_arm,True),'knn_generations':[{'q':q,'reference':a,'generated':generate(pp,c,rt,q,xp,base_arm,memory=(kk,yy,lam))} for q,a in fresh[:12]]})
     _,bp,c,t,tag=clbest[seed];pp=make_p(xp,c,bp);results.append({'seed':seed,'family':'continual','arm':tag,'audit':audit(pp,c,t,fresh,xp,base_arm,True)})
    syn=[]
    for (w,seed),(score,bp,c,t,arm) in synth_best.items():
     pp=make_p(xp,c,bp);ww=ws['role' if w=='contrast' else w];syn.append({'world':w,'seed':seed,'bpc':bpc(pp,c,t,ww['final'],xp,arm)['bpc'],'exact':exact(pp,c,t,ww['final'],xp,arm)})
    for typ,bb in [('concept',concept_best),('spiral',spiral_best)]:
     for seed,(sc,bp,c,arm,tag) in bb.items():pp=make_p(xp,c,bp);syn.append({'world':typ,'seed':seed,'arm':tag,'bpc':bpc(pp,c,ct,cw['final'],xp,arm)['bpc'],'exact':exact(pp,c,ct,cw['final'],xp,arm)})
    rep['final']={'real_fresh_n':len(fresh),'real':results,'synthetic':syn,'selection_locked':True,'warning':'new authored test, not human-reviewed; many valid conversational replies; no promotion from final; synthetic selected checkpoints only'}
    # Keep compact active candidate set; do not automatically publish weights. Retain private working leaders for audit.
    for seed in SEEDS:
     for k in ('real_'+str(seed)+'_rank','pioneer_'+str(seed),'continual_'+str(seed)):
      m=rep['working_checkpoints'][k];rep['models'].append({'name':k,'seed':seed,**{v:m[v] for v in ('checkpoint','model_config','tokenizer','arm','score','stage','hash')},'try_compatible':False,'eligible_for_gate_decision':False})
    # Avoid duplicate base64 blobs in final archive; keep references to promoted report entries only.
    for m in rep['models']:rep['working_checkpoints'][m['name']].pop('checkpoint',None)
    assert len(rep['runs'])==TOTAL-1;rep['state']='complete';done(job,{'selection_locked':True,'fresh_n':len(fresh),'models':len(rep['models'])})
 except KeyboardInterrupt:
  rep['state']='interrupted';save();raise
 except BaseException:
  rep['state']='error';rep['error']=traceback.format_exc();save();raise
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('mode',nargs='?',default='fresh');ap.add_argument('--steps',type=int,default=STEPS);ap.add_argument('--output',required=True);ap.add_argument('--technical',action='store_true');a=ap.parse_args();assert a.steps==STEPS;main(a.output,a.technical)
