"""Independent synthetic learning diagnostics. NumPy only; no live data or model."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'): os.environ[k]='1'
import argparse, json, time, hashlib, traceback, itertools
from pathlib import Path
import numpy as np
SEEDS=tuple(range(2101,2113)); BATCH=32; STEPS=14400; MAXSTEPS=86400; V=13; L=16; NVAL=8
RULES=('xor','gate'); ARCHS=('oracle','learned','bag'); EYE=np.eye(V,dtype=np.float32); CUE=np.eye(V,dtype=np.float32)
LIMIT='Sentetik, gözlenebilir rol belirteçleri; gerçek Türkçe değil. Hazır rol yalnız teşhis. Genel MLP, açık çarpım/XOR özelliği yok. Dikkat önceki tokenı görür; rol maskesi verilmez (padding hariç). Yeni birleşimler yeni sözcük değildir. 128 hücreli dünya, 32 saklı; bağımsız birim dünya/seed, tek tek tekrar değil. Sıralı kollarda her fazda eşit toplam bütçe veya eşit yeni maruziyet ayrı. Gate etiketi güvenilir sentetik üreticiden; kaynak doğrulaması değil. Karar kalibrasyonu ve audit ayrı; canlı Grow/Collect yok. Süre donanıma bağlı, tam koşu burada ölçülmedi.'
def emit(k,**v):print(k+' '+json.dumps(v,ensure_ascii=False,allow_nan=False),flush=True)
def save(path,obj):
 p=Path(path);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix('.tmp');t.write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False,indent=2));os.replace(t,p)
def world(seed,rule,exceptions=0):
 r=np.random.default_rng([seed,19]);t=np.array([(m,a,b) for m in range(8) for a in range(4) for b in range(4)]);phase=t[:,1]*2+t[:,0]%2
 for _ in range(10000):
  held=np.sort(r.choice(128,32,replace=False));train=np.setdiff1d(np.arange(128),held);tt=t[train]
  if all(len(np.unique(tt[:,[i,j]],axis=0))==n for i,j,n in ((0,1,32),(0,2,32),(1,2,16))) and min(np.bincount(phase[train],minlength=8))>=8:break
 else:raise RuntimeError('split')
 def bits(n):
  x=np.zeros(n,int);x[r.permutation(n)[:n//2]]=1;return x
 bm,ba,bb=bits(8),bits(4),bits(4);m,a,b=t.T;clean=(bm[m]^ba[a]^bb[b]) if rule=='xor' else np.where(ba[a]==1,bb[b],bm[m]);y=clean.copy()
 ex=np.array([r.choice(train[phase[train]==i]) for i in range(8)],int) if exceptions else np.array([],int);y[ex]^=1
 return dict(t=t,phase=phase,train=train,held=held,ex=ex,y=y,clean=clean)
def bank(w,ids,seed,part,reps=8):
 r=np.random.default_rng([seed,part,73]);ids=np.repeat(ids,reps);n=len(ids);t=w['t'][ids];x=np.full((n,L),12,np.int16);pos=np.empty((n,3),np.int16)
 # Four cue-value pairs, random order and varying irrelevant filler positions. All roles share value vocabulary.
 for i,row in enumerate(t):
  pairs=[(8,int(row[0])),(9,int(row[1])),(10,int(row[2])),(11,int(r.integers(8)))];order=r.permutation(4);j=int(r.integers(3))
  for k in order:
   x[i,j:j+2]=pairs[k]
   if k<3:pos[i,k]=j+1
   j+=2+int(r.integers(2))
 # padding/filler token 12 is masked; no role positions provided to learned encoder.
 val=EYE[x][...,:NVAL];prev=np.zeros((n,L,4),np.float32);prev[:,1:]=EYE[x[:,:-1]][...,8:12];mask=x!=12
 gold=np.take_along_axis(val,pos[...,None],axis=1);bag=val.sum(1)/4
 return dict(ids=ids,y=w['y'][ids],x=x,pos=pos,val=val,prev=prev,mask=mask,gold=gold,bag=bag)
def sub(b,ix):return {k:v[ix] for k,v in b.items()}
def init(seed,width,arch):
 r=np.random.default_rng([seed,29,width]);N=lambda shape,s:r.normal(0,s,shape).astype(np.float32)
 p=[N((3*NVAL,width),np.sqrt(2/(3*NVAL))),np.zeros(width,np.float32),N((width,2),np.sqrt(2/width)),np.zeros(2,np.float32)]
 if arch=='learned':p.append(N((4,3),.15))
 return p
def forward(p,b,arch):
 att=None
 if arch=='oracle':z=b['gold'].reshape(-1,3*NVAL)
 elif arch=='bag':z=np.tile(b['bag'],(1,3))
 else:
  scores=b['prev']@p[4];scores=np.where(b['mask'][...,None],scores,-1e9);scores-=scores.max(1,keepdims=True);att=np.exp(scores);att/=att.sum(1,keepdims=True);z=(att.transpose(0,2,1)@b['val']).reshape(-1,3*NVAL)
 # A general two-affine-layer ReLU network; no multiplication between role vectors.
 pre=z@p[0]+p[1];h=np.maximum(pre,0);log=h@p[2]+p[3];return log,(z,pre,h,att)
def lossgrad(p,b,arch):
 y=b['y'];log,(z,pre,h,att)=forward(p,b,arch);log-=log.max(1,keepdims=True);q=np.exp(log);q/=q.sum(1,keepdims=True);loss=float(-np.log(np.maximum(q[np.arange(len(y)),y],1e-30)).mean());q[np.arange(len(y)),y]-=1;q/=len(y);g=(q@p[2].T)*(pre>0);gr=[z.T@g,g.sum(0),h.T@q,q.sum(0)]
 if arch=='learned':
  gz=(g@p[0].T).reshape(-1,3,NVAL);ga=b['val']@gz.transpose(0,2,1);gs=att*(ga-(att*ga).sum(1,keepdims=True));gr.append(b['prev'].reshape(-1,4).T@gs.reshape(-1,3))
 return loss,gr
def optstate(p):return [np.zeros_like(a) for a in p],[np.zeros_like(a) for a in p]
def update(p,b,arch,opt,st,i,freeze=None):
 loss,gr=lossgrad(p,b,arch)
 if freeze is not None:
  # Only input rows for previously unseen marker values can change.
  g=gr[0].copy();gr=[np.zeros_like(a) for a in p];gr[0][freeze]=g[freeze]
 if opt=='sgd':
  for a,g in zip(p,gr):a-=.12*g
 else:
  m,v=st;lr=.003
  for a,g,mi,vi in zip(p,gr,m,v):
   mi*=.9;mi+=.1*g;vi*=.999;vi+=.001*g*g;a-=lr*(mi/(1-.9**i))/(np.sqrt(vi/(1-.999**i))+1e-8)
 if not np.isfinite(loss):raise RuntimeError('nonfinite loss')
 return loss
def metrics(p,b,arch):
 z,(_,_,_,att)=forward(p,b,arch);pred=z.argmax(1);good=pred==b['y'];ids=b['ids'];zz=z-z.max(1,keepdims=True);ce=float(np.mean(np.log(np.exp(zz).sum(1))-zz[np.arange(len(zz)),b['y']]));out={'accuracy':float(good.mean()),'cross_entropy':ce,'group_all':float(np.mean([good[ids==i].all() for i in np.unique(ids)])),'n':len(ids)}
 if att is not None:
  mass=np.take_along_axis(att,b['pos'][:,None,:],axis=1).squeeze(1);out['role_mass']=mass.mean(0).tolist();matrix=np.stack([att[np.arange(len(att)),b['pos'][:,j],:].mean(0) for j in range(3)]);out['role_mass_best_permutation']=float(max(np.mean([matrix[j,k] for j,k in enumerate(perm)]) for perm in itertools.permutations(range(3))));out['attention_entropy']=float((-att*np.log(np.maximum(att,1e-30))).sum(1).mean())
 return out
def design():
 out=[]
 def add(block,**kw):out.append(dict(block=block,**kw))
 for rule in RULES:
  for width in (32,128):
   for opt in ('sgd','adam'):
    for coverage in ('held','full'):add('01 Optimizasyon',rule=rule,width=width,opt=opt,coverage=coverage,arch='oracle',exceptions=0,protocol='joint',steps=STEPS)
  for arch in ARCHS:
   for opt in ('sgd','adam'):add('02 Rol bağlama',rule=rule,width=64,opt=opt,coverage='held',arch=arch,exceptions=0,protocol='joint',steps=STEPS)
  for arch in ('oracle','learned'):
   for ex in (0,8):add('03 İstisna',rule=rule,width=64,opt='adam',coverage='held',arch=arch,exceptions=ex,protocol='joint',steps=STEPS)
   for protocol in ('joint','seq','replay','extra'):add('04 Süreklilik',rule=rule,width=64,opt='adam',coverage='held',arch=arch,exceptions=0,protocol=protocol,steps=STEPS)
  for arch in ('oracle','learned'):add('05 Uzun optimizasyon',rule=rule,width=64,opt='adam',coverage='held',arch=arch,exceptions=0,protocol='joint',steps=MAXSTEPS)
  for mode in ('trained','shuffled','random','full'):add('06 Önceki bilginin katkısı',rule=rule,mode=mode,width=64,opt='adam',arch='oracle',steps=STEPS)
 return sorted(out,key=lambda c:c['block'])
def label(c):return c['block']+' · '+c['rule']+' · '+(' / '.join(str(c[k]) for k in ('arch','width','opt','coverage','exceptions','protocol','mode') if k in c))
def learning(seed,c,scale=1,progress=lambda *a:None):
 w=world(seed,c['rule'],c.get('exceptions',0));arch=c['arch'];p=init(seed,c['width'],arch);st=optstate(p);steps=max(8,int(c['steps']*scale));r=np.random.default_rng([seed,81]);seen=bank(w,np.setdiff1d(w['train'],w['ex']),seed,501,4);held=bank(w,w['held'],seed,502,8);exc=bank(w,w['ex'],seed,503,8) if len(w['ex']) else None
 ids=np.arange(128) if c['coverage']=='full' else w['train'];train=bank(w,ids,seed,101,12);protocol=c['protocol'];order=np.random.default_rng([seed,92]).permutation(8);exposures=np.zeros(8,int);hist=[];count=0;phasehist=[];stagebank=[bank(w,ids[w['phase'][ids]==i],seed,601+i,4) for i in range(8)];by=[np.flatnonzero(w['phase'][train['ids']]==i) for i in range(8)];check=set([max(1,int(i*steps/c['steps'])) for i in (1440,7200,14400,43200,86400) if i<=c['steps']]+[steps]);t=time.monotonic()
 for i in range(1,steps+1):
  stage=min(7,(i-1)*8//steps);cur=order[stage];u=r.random(BATCH);v=r.random(BATCH);old=order[:stage];oldstage=r.choice(old if len(old) else [cur],size=BATCH);allix=(u*len(train['y'])).astype(int);newix=by[cur][(u*len(by[cur])).astype(int)];oldix=np.array([by[j][int(v[k]*len(by[j]))] for k,j in enumerate(oldstage)]) if protocol in ('replay','extra') and stage else newix
  if protocol=='joint':ix=allix
  elif protocol=='seq' or not stage:ix=newix
  elif protocol=='replay':ix=np.r_[newix[:BATCH//2],oldix[:BATCH//2]]
  else:ix=np.r_[newix,oldix]
  loss=update(p,sub(train,ix),arch,c['opt'],st,i);count+=len(ix);exposures+=np.bincount(w['phase'][train['ids'][ix]],minlength=8)
  if i%max(1,steps//24)==0:progress(i,steps,loss)
  if i in check:
   h={'step':i,'loss':loss,'train':metrics(p,train,arch),'held':metrics(p,held,arch)};hist.append(h);progress(i,steps,loss)
  if i==steps or (i*8//steps)!=((i-1)*8//steps):phasehist.append({'step':i,'lesson':int(cur),'per_phase':[metrics(p,b,arch)['accuracy'] for b in stagebank]})
 ret=[phasehist[-1]['per_phase'][int(order[j])]-phasehist[j]['per_phase'][int(order[j])] for j in range(min(7,len(phasehist)-1))] if protocol!='joint' else []
 ref={}
 if c['coverage']=='held':
  tt=w['t'];yy=w['y'];tr=w['train'];he=w['held'];prior=int(yy[tr].mean()>=.5);ref['majority']=float((yy[he]==prior).mean())
  for u,v in ((0,1),(0,2),(1,2)):
   preds=[]
   for a,b in tt[he][:,[u,v]]:
    hit=tr[(tt[tr,u]==a)&(tt[tr,v]==b)];preds.append(int(yy[hit].mean()>=.5) if len(hit) else prior)
   ref[f'pair_{u}{v}']=float((np.array(preds)==yy[he]).mean())
 return dict(seed=seed,config=c,params=sum(a.size for a in p),examples=count,seconds=time.monotonic()-t,history=hist,baseline=ref,seen=metrics(p,seen,arch),held=metrics(p,held,arch),held_is_generalization=c['coverage']!='full',exceptions=metrics(p,exc,arch) if exc is not None else None,phase_history=phasehist,retention=ret,phase_exposures=exposures.tolist(),held_cells=w['t'][w['held']].tolist())
def transfer(seed,c,scale=1,progress=lambda *a:None):
 # New values 6,7 in marker role only. Bridge shows just context A=0; audit other A values.
 w=world(seed,c['rule']);t=w['t'];old=np.flatnonzero(t[:,0]<6);bridge=np.flatnonzero((t[:,0]>=6)&(t[:,1]==0));audit=np.flatnonzero((t[:,0]>=6)&(t[:,1]!=0));base=bank(w,old,seed,101,8);teach=bank(w,bridge,seed,102,8);test=bank(w,audit,seed,503,8);oldtest=bank(w,old,seed,504,4);p=init(seed,c['width'],'oracle');r=np.random.default_rng([seed,82]);steps=max(8,int(c['steps']*scale));presteps=steps//2;poststeps=steps-presteps;count=0;start=time.monotonic();st=optstate(p);mode=c['mode']
 if mode!='random':
  for i in range(1,presteps+1):
   ix=r.integers(len(base['y']),size=BATCH);b=sub(base,ix)
   if mode=='shuffled':b['y']=np.random.default_rng([seed,i,91]).permutation(b['y'])
   update(p,b,'oracle','adam',st,i);count+=BATCH
 before=metrics(p,test,'oracle');old_before=metrics(p,oldtest,'oracle');st=optstate(p);r=np.random.default_rng([seed,83]);frozen=[6,7] if mode!='full' else None
 for i in range(1,poststeps+1):
  loss=update(p,sub(teach,r.integers(len(teach['y']),size=BATCH)),'oracle','adam',st,i,freeze=frozen);count+=BATCH
  if i==poststeps or i%max(1,poststeps//4)==0:progress(presteps+i,steps,loss)
 return dict(seed=seed,config=c,params=sum(a.size for a in p),examples=count,seconds=time.monotonic()-start,before=before,held=metrics(p,test,'oracle'),seen=metrics(p,teach,'oracle'),old_before=old_before,old_after=metrics(p,oldtest,'oracle'),held_cells=t[audit].tolist(),held_is_generalization=True)

# Gate block: separate synthetic binary tasks, no model or state from earlier blocks.
GATE_WORLDS=200; NULLS=39; GATE_STEPS=160; KINDS=('clean','shuffled','flipped','noise30','partial_flip','damage')
def gate_world(seed):
 r=np.random.default_rng([seed,200]);weights=r.normal(size=(2,4));weights/=np.linalg.norm(weights,axis=1,keepdims=True)
 def bank2(domain,n,part):
  q=np.random.default_rng([seed,domain,part,201]);v=q.normal(size=(n,4));z=np.zeros((n,8),np.float32);z[:,domain*4:domain*4+4]=v;y=(v@weights[domain]>0).astype(np.float32);return z,y
 return bank2
def logistic_fit(p,x,y,ix):
 z=np.clip(p@x[ix].T,-30,30);q=1/(1+np.exp(-z));p-=.15*((q-y[:,ix])@x[ix])/len(ix)
def gate_run(seed,scale=1,progress=lambda *a:None):
 bank2=gate_world(seed);ox,oy=bank2(0,256,1);nx,ny=bank2(1,256,1);og,ogy=bank2(0,512,2);ng,ngy=bank2(1,512,2);oa,oay=bank2(0,512,3);na,nay=bank2(1,512,3);r=np.random.default_rng([seed,202]);steps=max(4,int(GATE_STEPS*scale));parent=r.normal(0,.05,(1,8)).astype(np.float32)
 for ix in r.integers(256,size=(steps,BATCH)):logistic_fit(parent,ox,oy[None],ix)
 # All children share the same inputs and schedule; old replay is present for all, damage reverses old labels.
 names=list(KINDS)+[f'null{i}' for i in range(NULLS)];p=np.repeat(parent,len(names),axis=0);x=np.concatenate([nx,ox]);labels=[]
 for j,k in enumerate(names):
  q=np.random.default_rng([seed,203,j]);y=ny.copy();old=oy.copy()
  if k=='shuffled' or k.startswith('null'):y=q.permutation(y)
  elif k=='flipped':y=1-y
  elif k=='noise30':ix=q.choice(len(y),round(.3*len(y)),replace=False);y[ix]=1-y[ix]
  elif k=='partial_flip':y[nx[:,4]>0]=1-y[nx[:,4]>0]
  elif k=='damage':old=1-old
  labels.append(np.r_[y,old])
 labels=np.array(labels);schedule=np.concatenate([r.integers(256,size=(steps,BATCH//2)),256+r.integers(256,size=(steps,BATCH//2))],1)
 for i,ix in enumerate(schedule,1):
  logistic_fit(p,x,labels,ix)
  if i==steps:progress(i,steps,0.)
 def correct(w,x,y):return ((w@x.T>0)==y[None]).astype(np.float32)
 ngood=correct(p,ng,ngy);ogood=correct(p,og,ogy);pb=correct(parent,ng,ngy)[0];ob=correct(parent,og,ogy)[0];scores=ngood.mean(1);null=scores[len(KINDS):]
 def lo(v):return float(v.mean()-1.96*v.std(ddof=1)/np.sqrt(len(v)))
 rows=[]
 for j,k in enumerate(names):
  ref=null if j<len(KINDS) else np.delete(null,j-len(KINDS));pv=float((1+np.count_nonzero(ref>=scores[j]))/(1+len(ref)));checks={'gain':lo(ngood[j]-pb)>.02,'above_chance':lo(ngood[j])>.5,'null_rank':pv<=.05,'old':lo(ogood[j]-ob)>=-.03};rows.append(dict(kind=k,gate_new=float(scores[j]),gate_old=float(ogood[j].mean()),p_rank=pv,checks=checks,accepted=all(checks.values())))
 newaudit=correct(p,na,nay).mean(1);oldaudit=correct(p,oa,oay).mean(1);oldbase=float(correct(parent,oa,oay).mean())
 for j,row in enumerate(rows):row.update(audit_new=float(newaudit[j]),audit_old_delta=float(oldaudit[j]-oldbase))
 return dict(seed=seed,config={'block':'07 Kabul kalibrasyonu'},examples=steps*BATCH*(1+len(names)),candidates=rows,parent_new=float(pb.mean()),parent_old=float(ob.mean()),models=1+len(names))

def run(output,seeds=SEEDS,scale=1,blocks=None,gate_worlds=GATE_WORLDS):
 t=time.monotonic();cfgs=[c for c in design() if blocks is None or c['block'].split()[0] in blocks];tasks=[(s,c) for c in cfgs for s in (seeds[:4] if c['block'].startswith('05') else seeds)];tasks+= [(s,{'block':'07 Kabul kalibrasyonu'}) for s in range(8001,8001+gate_worlds)] if blocks is None or '07' in blocks else []
 rep=dict(state='running',version='learning-ladder-1',display_name='Öğrenmenin Basamakları',config={'seeds':list(seeds),'scale':scale,'limitations':LIMIT,'planned_runs':len(tasks),'gate_worlds':gate_worlds,'nulls':NULLS},runs=[],actual_examples_completed=0,failed_runs=0);save(output,rep)
 for idx,(seed,c) in enumerate(tasks,1):
  arm=label(c) if 'rule' in c else c['block'];emit('LAB_RUN',index=idx,total=len(tasks),arm=arm,seed=seed)
  def progress(i,n,loss):emit('LAB_PROGRESS',step=min(STEPS,max(1,round(i/n*STEPS))),steps=STEPS,loss=loss)
  try:
   row=gate_run(seed,scale,progress) if c['block'].startswith('07') else transfer(seed,c,scale,progress) if c['block'].startswith('06') else learning(seed,c,scale,progress)
   rep['actual_examples_completed']+=row['examples'];row['status']='complete'
   if 'held' in row:row['final']={'groups':{name:{'exact':int(round(row[name]['accuracy']*row[name]['n'])),'total':row[name]['n']} for name in ('seen','held')}}
   rep['runs'].append(row)
  except Exception as e:
   rep['failed_runs']+=1;rep['runs'].append(dict(seed=seed,config=c,status='failed',error=str(e),traceback=traceback.format_exc()))
  rep['completed_runs']=idx;save(output,rep);emit('LAB_SAVED')
 summaries={}
 for row in rep['runs']:
  if 'error' in row:continue
  c=row['config'];k=label(c) if 'rule' in c else c['block'];summaries.setdefault(k,[]).append(row)
 def avg(v):return float(np.mean(v))
 report={}
 for k,rs in summaries.items():
  if 'candidates' in rs[0]:
   report[k]={'worlds':len(rs),'models':sum(r['models'] for r in rs),'types':{kind:{'n':len(rr),'accepted':sum(v['accepted'] for v in rr),'audit_unsafe_accepted':sum(v['accepted'] and v['audit_old_delta']<-.03 for v in rr),'mean_audit_new':avg([v['audit_new'] for v in rr])} for kind in (*KINDS,'null') for rr in [[v for r in rs for v in r['candidates'] if v['kind']==kind or (kind=='null' and v['kind'].startswith('null'))]]}}
  else:
   report[k]={'n':len(rs),'held_is_generalization':rs[0]['held_is_generalization'],'params':rs[0]['params'],'seen':avg([r['seen']['accuracy'] for r in rs]),'held':avg([r['held']['accuracy'] for r in rs]),'held_group_all':avg([r['held']['group_all'] for r in rs]),'held_by_seed':[r['held']['accuracy'] for r in rs],'examples':sum(r['examples'] for r in rs),'seconds':sum(r['seconds'] for r in rs)}
   if 'old_after' in rs[0]:report[k]['old_delta']=avg([r['old_after']['accuracy']-r['old_before']['accuracy'] for r in rs]);report[k]['before']=avg([r['before']['accuracy'] for r in rs])
   if rs[0].get('exceptions') is not None:report[k]['exceptions']=avg([r['exceptions']['accuracy'] for r in rs])
   if rs[0].get('retention'):report[k]['worst_retention']=min(v for r in rs for v in r['retention']);report[k]['mean_retention']=avg([v for r in rs for v in r['retention']])
 rep.update(state='complete' if not rep['failed_runs'] else 'error',summary=report,seconds=time.monotonic()-t);save(output,rep);emit('LAB_ELI5',text='Bağımsız basamaklar tamamlandı. Öğrenme, rol, istisna, süreklilik, aktarım ve kabul ayrı ayrı ölçüldü.');emit('LAB_SAVED');return rep
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('model',nargs='?',default='fresh');p.add_argument('--steps',type=int,default=STEPS);p.add_argument('--output',required=True);a=p.parse_args();
 if a.steps!=STEPS:raise ValueError('manifest steps mismatch')
 r=run(a.output)
 if r['failed_runs']:raise SystemExit(1)
