"""Synthetic compositional binding; no real language or production Grow."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'): os.environ[k]='1'
import argparse,json,time,traceback,hashlib
from pathlib import Path
import numpy as np
SEEDS=tuple(range(1101,1113)); STEPS=180; BATCH=32; PHASES=8; GROUPS=48; V=19; L=10; E=12
# tokens 0:8 marker, 8:12 shared context values, 12:14 direction, 14:19 observable cue tokens
ARCH={'bag':'Sözcük Torbası','local':'Yerel Bağ MLP','oracle':'İşaretli Etkileşim','learned':'Öğrenilen Bağ ve Etkileşim'}
PROTOCOL={'joint':'Birlikte','seq':'Sıralı','replay':'Dengeli Hatırlatma','extra':'Ek Hatırlatma'}
LIMIT='Sentetik üçlü XOR; gerçek Türkçe değil. Girdide rol işaretçisi olarak gözlenebilir yapay cue tokenları var; öğrenilen kol hazır rol maskesi almaz, fakat önceki token ve 3 sorgu tasarım önbilgisidir. İşaretli kol oracle teşhisidir. Bağlam değerleri iki rolde ortak sözlükten gelir. İstisnalar rastgele seçilen görülmüş üçlülerdir; görülmemiş keyfi istisna tahmin edilmez. Testte yeni üçlüler ve yeni dizilişler, yeni sözcükler değil. Eğitim/sınav aynı sentetik dilbilgisi; bağımsız uzman kör panel değil. Mimari parametre/FLOP eşit değil. Dengeli hatırlatma toplam bütçe eşit, ek hatırlatma yeni örnek bütçesi eşit. Gate veya kaynak doğrulaması uygulanmaz.'
I=np.eye(V); CI=np.eye(5); VI=np.eye(14)
def emit(k,**v):print(k+' '+json.dumps(v,ensure_ascii=False,allow_nan=False),flush=True)
def save(path,obj):
 p=Path(path);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix('.tmp');t.write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False,indent=2));os.replace(t,p)
def world(seed):
 r=np.random.default_rng([seed,19]);triples=np.array([(m,a,b) for m in range(8) for a in range(4) for b in range(4)]);phase=2*triples[:,1]+triples[:,0]%2
 for _ in range(10000):
  held=r.choice(128,32,replace=False); train=np.setdiff1d(np.arange(128),held);t=triples[train]
  if all(len(np.unique(t[:,[i,j]],axis=0))==n for i,j,n in [(0,1,32),(0,2,32),(1,2,16)]) and min(np.bincount(phase[train],minlength=8))>=8:break
 else:raise RuntimeError('split not found')
 ex=np.array([r.choice(train[phase[train]==i]) for i in range(8)])
 def bits(n):a=np.zeros(n,int);a[r.permutation(n)[n//2:]]=1;return a
 bm,ba,bb=bits(8),bits(4),bits(4);y=bm[triples[:,0]]^ba[triples[:,1]]^bb[triples[:,2]];y[ex]^=1
 return dict(triples=triples,phase=phase,held=held,train=train,exceptions=ex,relation=y)
def bank(w,ids,seed,part,repeats=GROUPS):
 r=np.random.default_rng([seed,part,73]);n=len(ids)*2*repeats;idx=np.repeat(ids,2*repeats);d=np.tile(np.repeat([0,1],repeats),len(ids));m,a,b=w['triples'][idx].T;noise=r.integers(0,4,n);values=np.stack([m,8+a,8+b,12+d,8+noise],1);perm=np.argsort(r.random((n,5)),axis=1);x=np.empty((n,L),int);x[:,::2]=14+perm;x[:,1::2]=np.take_along_axis(values,perm,1);y=2*w['relation'][idx]+d
 return x,y,idx
# independent audit order, distractor changes only, paired for counterfactual metric
def counter(x):
 z=x.copy();rows,pos=np.where(z==18);z[rows,pos+1]=8+(z[rows,pos+1]-8+1)%4;return z

def init(seed,arch):
 r=np.random.default_rng([seed,29]);N=lambda s:r.normal(0,.15,s);h=48 if arch=='bag' else 24 if arch=='local' else 32;dim=V if arch=='bag' else V+70 if arch=='local' else V+4*E
 p=[N((dim,h)),np.zeros(h),N((h,4)),np.zeros(4)]
 if arch in ('oracle','learned'):p.append(N((V,E)))
 if arch=='learned':p.extend([N((V,3)),N((V,3))])
 return p

def forward(p,x,arch):
 oh=I[x];bag=oh.mean(1)*2;cache=None
 if arch=='bag':z=bag
 elif arch=='local':
  # explicit adjacent-pair features, cue types supplied as feature design, not label
  pairs=(CI[x[:,::2]-14][:,:,:,None]*VI[x[:,1::2]][:,:,None,:]).sum(1).reshape(len(x),70);z=np.concatenate([bag,pairs],1)
 else:
  prev=np.concatenate([np.full((len(x),1),-1),x[:,:-1]],1);prevhot=np.zeros_like(oh);prevhot[:,1:]=oh[:,:-1];emb=p[4][x]
  if arch=='oracle':att=np.stack([prev==14+j for j in range(3)],2).astype(float)
  else:
   score=oh@p[5]+prevhot@p[6];score-=score.max(1,keepdims=True);att=np.exp(score);att/=att.sum(1,keepdims=True)
  pooled=np.einsum('blr,ble->bre',att,emb);a,b,c=np.tanh(pooled).transpose(1,0,2);z=np.concatenate([bag,a,b,c,a*b*c],1);cache=(oh,prevhot,emb,att,a,b,c)
 h=np.tanh(z@p[0]+p[1]);return h@p[2]+p[3],(z,h,cache)
def loss_grad(p,x,y,arch):
 logits,(z,h,cache)=forward(p,x,arch);logits-=logits.max(1,keepdims=True);q=np.exp(logits);q/=q.sum(1,keepdims=True);loss=float(-np.log(np.maximum(q[np.arange(len(y)),y],1e-30)).mean());q[np.arange(len(y)),y]-=1;q/=len(y);g=(q@p[2].T)*(1-h*h);gr=[z.T@g,g.sum(0),h.T@q,q.sum(0)]
 if cache is not None:
  oh,prevhot,emb,att,a,b,c=cache;ga,gb,gc,gprod=np.split((g@p[0].T)[:,V:],4,axis=1);gp=np.stack([(ga+gprod*b*c)*(1-a*a),(gb+gprod*a*c)*(1-b*b),(gc+gprod*a*b)*(1-c*c)],1);ge=np.einsum('blr,bre->ble',att,gp);gr.append(oh.reshape(-1,V).T@ge.reshape(-1,E))
  if arch=='learned':
   gt=np.einsum('ble,bre->blr',emb,gp);gs=att*(gt-(att*gt).sum(1,keepdims=True));gr.extend([oh.reshape(-1,V).T@gs.reshape(-1,3),prevhot.reshape(-1,V).T@gs.reshape(-1,3)])
 return loss,gr

def update(p,x,y,arch):
 loss,gr=loss_grad(p,x,y,arch)
 for a,g in zip(p,gr):a-=.12*g
 if not np.isfinite(loss):raise RuntimeError('nonfinite loss')
 return loss

def prediction(p,x,arch):return np.concatenate([forward(p,x[i:i+256],arch)[0].argmax(1) for i in range(0,len(x),256)])
def metrics(p,b,arch,cf=False):
 x,y,ids=b;pred=prediction(p,x,arch);good=pred==y;v={'joint':float(good.mean()),'relation':float((pred//2==y//2).mean()),'direction':float((pred%2==y%2).mean()),'group_all':float(np.mean([good[ids==i].all() for i in np.unique(ids)])),'n':len(y)}
 if cf:
  p2=prediction(p,counter(x),arch);v.update(distractor_consistency=float((pred==p2).mean()),distractor_both=float((good&(p2==y)).mean()))
 return v

def schedule(seed,stage,order,protocol,steps,sizes):
 rng=np.random.default_rng([seed,stage,71]);cur=order[stage];old=np.array(order[:stage]);out=[]
 for _ in range(steps):
  nr=rng.random(BATCH);pr=rng.random(BATCH);oc=rng.choice(old if len(old) else [cur],size=BATCH);jc=rng.choice(order,size=BATCH)
  if protocol=='joint':cs=jc;u=nr
  elif protocol=='seq' or stage==0:cs=np.full(BATCH,cur);u=nr
  elif protocol=='replay':cs=np.r_[np.full(BATCH//2,cur),oc[:BATCH//2]];u=np.r_[nr[:BATCH//2],pr[:BATCH//2]]
  elif protocol=='extra':cs=np.r_[np.full(BATCH,cur),oc];u=np.r_[nr,pr]
  else:raise ValueError(protocol)
  out.append((cs,(u*np.asarray(sizes)[cs]).astype(int)))
 return out

def run(output,seeds=SEEDS,steps=STEPS,repeats=GROUPS,archs=tuple(ARCH),protocols=tuple(PROTOCOL)):
 t=time.monotonic();total=len(seeds)*len(archs)*len(protocols);rep={'state':'running','version':'living-interaction-proof-1','display_name':'Etkileşimin Kanıtı','config':{'seeds':list(seeds),'steps_per_phase':steps,'phases':PHASES,'limitations':LIMIT,'planned_runs':total,'audit_repeats':8},'runs':[],'actual_examples_completed':0};save(output,rep);idx=0
 try:
  for seed in seeds:
   w=world(seed);order=np.random.default_rng([seed,41]).permutation(PHASES).tolist();train=[bank(w,w['train'][w['phase'][w['train']]==i],seed,10+i,repeats) for i in range(PHASES)];sizes=[len(b[1]) for b in train];regular=np.setdiff1d(w['train'],w['exceptions']);audit={'seen':bank(w,regular,seed,900,8),'heldout':bank(w,w['held'],seed,901,8),'exceptions':bank(w,w['exceptions'],seed,902,8)};stage_audit=[bank(w,w['train'][w['phase'][w['train']]==i],seed,910+i,4) for i in range(PHASES)]
   for arch in archs:
    for protocol in protocols:
     idx+=1;emit('LAB_RUN',index=idx,total=total,arm=ARCH[arch]+' · '+PROTOCOL[protocol],seed=seed);p=init(seed,arch);stages=[];counts=np.zeros(PHASES,int);initial_hash=hashlib.sha256(b''.join(a.tobytes() for a in p)).hexdigest();h=hashlib.sha256()
     for stage,cur in enumerate(order):
      for i,(cs,ix) in enumerate(schedule(seed,stage,order,protocol,steps,sizes)):
       x=np.stack([train[c][0][j] for c,j in zip(cs,ix)]);y=np.array([train[c][1][j] for c,j in zip(cs,ix)]);loss=update(p,x,y,arch);counts+=np.bincount(cs,minlength=PHASES);h.update(cs.tobytes());h.update(ix.tobytes());rep['actual_examples_completed']+=len(cs)
       if (i+1)%60==0 or i+1==steps:emit('LAB_PROGRESS',step=max(1,round((stage*steps+i+1)*STEPS/(PHASES*steps))),steps=STEPS,loss=loss)
      stages.append({'stage':stage,'lesson':cur,'exposures':counts.tolist(),'old':{str(c):metrics(p,stage_audit[c],arch)['joint'] for c in order[:stage+1]}})
     final={k:metrics(p,b,arch,True) for k,b in audit.items()};ret={str(c):stages[-1]['old'][str(c)]-stages[i]['old'][str(c)] for i,c in enumerate(order[:-1])};rr={'seed':seed,'arch':arch,'protocol':protocol,'params':sum(a.size for a in p),'order':order,'heldout_triples':w['triples'][w['held']].tolist(),'exception_triples':w['triples'][w['exceptions']].tolist(),'initial_hash':initial_hash,'schedule_hash':h.hexdigest(),'examples':int(counts.sum()),'stages':stages,'final_audit':final,'retention':ret,'final':{'groups':{k:{'exact':int(round(v['joint']*v['n'])),'total':v['n']} for k,v in final.items()}}};rep['runs'].append(rr);save(output,rep);emit('LAB_SAVED')
  summary={}
  for a in archs:
   for m in protocols:
    rows=[r for r in rep['runs'] if r['arch']==a and r['protocol']==m];summary[a+'-'+m]={'n':len(rows),'params':rows[0]['params'],'mean_examples':float(np.mean([r['examples'] for r in rows])),'panels':{k:{j:float(np.mean([r['final_audit'][k][j] for r in rows])) for j in ('joint','relation','direction','group_all','distractor_consistency','distractor_both')} for k in ('seen','heldout','exceptions')},'mean_retention':float(np.mean([v for r in rows for v in r['retention'].values()])),'worst_retention':min(v for r in rows for v in r['retention'].values())}
  rep.update(state='complete',summary=summary,completed_runs=idx,failed_runs=0,seconds=time.monotonic()-t);save(output,rep);emit('LAB_ELI5',text='Yeni üçlüler, öğrenilmiş istisnalar ve çeldirici dayanıklılığı ayrı ölçüldü.');emit('LAB_SAVED');return rep
 except Exception as e:rep.update(state='error',error=str(e),traceback=traceback.format_exc(),completed_runs=idx);save(output,rep);raise
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('model',nargs='?',default='fresh');p.add_argument('--steps',type=int,default=STEPS);p.add_argument('--output',required=True);a=p.parse_args();
 if a.steps!=STEPS:raise ValueError('manifest steps mismatch')
 run(a.output)
