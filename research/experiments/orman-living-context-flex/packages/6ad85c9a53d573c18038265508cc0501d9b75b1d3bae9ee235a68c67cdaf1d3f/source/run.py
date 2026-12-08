"""Controlled context interaction pilot; no Turkish data or live Grow."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'): os.environ[k]='1'
import argparse,json,time,traceback,hashlib
from pathlib import Path
import numpy as np
SEEDS=tuple(range(901,921)); STEPS=300; BATCH=32; GROUPS=64; DIM=20; WIDTH=48; EMB=8
ARCH={'linear':'Doğrusal','mlp':'Düz MLP','pair':'Hazır Etkileşim','interaction':'Öğrenilen Etkileşim'}
PROTOCOL={'joint':'Birlikte','seq':'Sıralı','replay':'Dengeli Hatırlatma','extra':'Ek Hatırlatma'}
LIMIT='Sentetik XOR benzeri ilişki; bağlam, belirteç ve yön kimlikleri hazır girdiler. Gerçek Türkçe, kaynak güveni, Grow gate veya üretim commit testi değil. Birlikte kolu tüm dersleri baştan görür; üst referans, canlı öğrenme değil. Dengeli hatırlatma toplam gösterimi eşitler fakat yeni gösterimi azaltır; ek hatırlatma yeni gösterimi eşitler fakat toplam hesap artar. Hazır etkileşim elle verilen çift özelliğidir; öğrenilen etkileşim mimarisinde çarpım yapısı tasarım yanlılığıdır. Parametreler yaklaşık eşit yalnız düz MLP/öğrenilen etkileşim; FLOP eşitliği yok. Görülmemiş çiftler bilinen bağlam ve belirteçlerin yeni birleşimidir; yeni sözcük/bağlam değil. Etiket kuralı deney üreticisinde hazır; dış kör sınav yok. Seedler sentetik görev ailesi içi tekrardır, bağımsız dil kanıtı değil.'
def emit(k,**v):print(k+' '+json.dumps(v,ensure_ascii=False,allow_nan=False),flush=True)
def save(path,obj):
 p=Path(path);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix('.tmp');t.write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False,indent=2));os.replace(t,p)
def mapping(seed):
 r=np.random.default_rng([seed,13]);m=r.permutation(8);c=r.permutation(4);base=np.zeros(8,int);base[m[4:]]=1;flip=np.zeros(4,int);flip[c[2:]]=1
 # Each context hides one marker from each class, each marker hidden exactly once.
 held={int(c[i]):(int(m[i]),int(m[i+4])) for i in range(4)}
 return base,flip,held
def bank(seed,phase,context,groups,heldout=False,shift=False):
 base,flip,held=mapping(seed);markers=[m for m in range(8) if (m in held[context])==heldout];r=np.random.default_rng([seed,phase,context,19,int(heldout)]);n=r.normal(size=(groups,6));n=n*1.4+.3 if shift else n
 x=np.zeros((groups,len(markers)*2,DIM));y=np.empty(x.shape[:2],int)
 for j,m in enumerate(markers):
  for d in (0,1):
   k=2*j+d;x[:,k,m]=1;x[:,k,8+context]=1;x[:,k,12+d]=1;x[:,k,14:]=n;y[:,k]=2*(base[m]^flip[context])+d
 return x,y
def flat(b):return b[0].reshape(-1,DIM),b[1].reshape(-1)
def init(seed,arch):
 r=np.random.default_rng([seed,27]);normal=lambda s:r.normal(0,.15,s)
 if arch=='linear':return [normal((DIM,4)),np.zeros(4)]
 if arch=='pair':return [normal((DIM+32,4)),np.zeros(4)]
 h=WIDTH if arch=='mlp' else 32;d=DIM if arch=='mlp' else DIM+EMB
 p=[normal((d,h)),np.zeros(h),normal((h,4)),np.zeros(4)]
 if arch=='interaction':p.extend([normal((8,EMB)),normal((4,EMB))])
 return p
def compute(p,x,arch):
 a=b=None;z=x
 if arch=='pair':z=np.concatenate((x,(x[:,:8,None]*x[:,None,8:12]).reshape(-1,32)),axis=1)
 if arch=='interaction':a=np.tanh(x[:,:8]@p[4]);b=np.tanh(x[:,8:12]@p[5]);z=np.concatenate((x,a*b),axis=1)
 if arch in ('linear','pair'):return z@p[0]+p[1],(z,None,a,b)
 h=np.tanh(z@p[0]+p[1]);return h@p[2]+p[3],(z,h,a,b)
def loss_grad(p,x,y,arch):
 logits,(z,h,a,b)=compute(p,x,arch);logits-=logits.max(1,keepdims=True);q=np.exp(logits);q/=q.sum(1,keepdims=True);loss=float(-np.log(np.maximum(q[np.arange(len(y)),y],1e-30)).mean());q[np.arange(len(y)),y]-=1;q/=len(y)
 if h is None:return loss,[z.T@q,q.sum(0)]
 g=(q@p[2].T)*(1-h*h);gr=[z.T@g,g.sum(0),h.T@q,q.sum(0)]
 if arch=='interaction':
  dz=(g@p[0].T)[:,DIM:];gr.extend([x[:,:8].T@(dz*b*(1-a*a)),x[:,8:12].T@(dz*a*(1-b*b))])
 return loss,gr
def update(p,x,y,arch):
 loss,gr=loss_grad(p,x,y,arch)
 for a,g in zip(p,gr):a-=.10*g
 if not np.isfinite(loss):raise RuntimeError('nonfinite loss')
 return loss
def metrics(p,b,arch):
 x,y=b;pred=compute(p,x.reshape(-1,DIM),arch)[0].argmax(1).reshape(y.shape);correct=pred==y
 return {'joint':float(correct.mean()),'relation':float((pred//2==y//2).mean()),'direction':float((pred%2==y%2).mean()),'group_all':float(correct.all(1).mean()),'n':int(y.size)}
def schedule(seed,phase,order,protocol,steps,batch=BATCH):
 rng=np.random.default_rng([seed,phase,71]);cur=order[phase];allctx=np.asarray(order);old=np.asarray(order[:phase]);out=[]
 for i in range(steps):
  # Same new samples for seq and extra. Replay uses first half, same total budget.
  nr=rng.integers(GROUPS*12,size=batch);pr=rng.integers(GROUPS*12,size=batch);oc=rng.choice(old if len(old) else [cur],size=batch);jc=rng.choice(allctx,size=batch)
  if protocol=='joint':cs=jc;ix=nr
  elif protocol=='seq' or phase==0:cs=np.full(batch,cur);ix=nr
  elif protocol=='replay':cs=np.concatenate((np.full(batch//2,cur),oc[:batch//2]));ix=np.concatenate((nr[:batch//2],pr[:batch//2]))
  elif protocol=='extra':cs=np.concatenate((np.full(batch,cur),oc));ix=np.concatenate((nr,pr))
  else:raise ValueError(protocol)
  out.append((cs,ix))
 return out
def run(output,seeds=SEEDS,steps=STEPS,groups=GROUPS,archs=tuple(ARCH),protocols=tuple(PROTOCOL)):
 t=time.monotonic();total=len(seeds)*len(archs)*len(protocols);rep={'state':'running','version':'living-context-flex-1','display_name':'Anlamın Esnekliği','config':{'seeds':list(seeds),'steps_per_phase':steps,'phases':4,'groups':groups,'limitations':LIMIT,'planned_runs':total},'runs':[],'actual_examples_completed':0};save(output,rep);idx=0
 try:
  for seed in seeds:
   order=np.random.default_rng([seed,41]).permutation(4).tolist();train=[flat(bank(seed,1,c,GROUPS)) for c in range(4)];tx=np.stack([a for a,b in train]);ty=np.stack([b for a,b in train]);base,flip,held=mapping(seed)
   # Separate audit bank generated only for evaluation; no model selection or gating.
   audit={c:{k:bank(seed,900,c,groups,heldout=(k=='heldout'),shift=True) for k in ('seen','heldout')} for c in range(4)}
   for arch in archs:
    for protocol in protocols:
     idx+=1;arm=ARCH[arch]+' · '+PROTOCOL[protocol];emit('LAB_RUN',index=idx,total=total,arm=arm,seed=seed);p=init(seed,arch);stages=[];counts=np.zeros(4,int);initial_hash=hashlib.sha256(b''.join(a.tobytes() for a in p)).hexdigest();h=hashlib.sha256()
     for stage,cur in enumerate(order):
      sch=schedule(seed,stage,order,protocol,steps)
      for i,(cs,ix) in enumerate(sch):
       loss=update(p,tx[cs,ix],ty[cs,ix],arch);counts+=np.bincount(cs,minlength=4);h.update(cs.tobytes());h.update(ix.tobytes());rep['actual_examples_completed']+=len(cs)
       if (i+1)%50==0 or i+1==steps:emit('LAB_PROGRESS',step=max(1,round((stage*steps+i+1)*STEPS/(4*steps))),steps=STEPS,loss=loss)
      stages.append({'stage':stage,'context':cur,'exposures':counts.tolist(),'audit':{str(c):{k:metrics(p,b,arch) for k,b in a.items()} for c,a in audit.items()}})
     final=stages[-1]['audit'];retention={str(c):final[str(c)]['seen']['joint']-stages[i]['audit'][str(c)]['seen']['joint'] for i,c in enumerate(order[:-1])};rr={'seed':seed,'arch':arch,'protocol':protocol,'order':order,'heldout_pairs':{str(c):list(v) for c,v in held.items()},'params':sum(a.size for a in p),'initial_hash':initial_hash,'schedule_hash':h.hexdigest(),'examples':int(counts.sum()),'stages':stages,'final_audit':final,'retention':retention,'final':{'groups':{'Bilinen çift':{'exact':int(round(sum(v['seen']['joint']*v['seen']['n'] for v in final.values()))),'total':sum(v['seen']['n'] for v in final.values())},'Yeni birleşim':{'exact':int(round(sum(v['heldout']['joint']*v['heldout']['n'] for v in final.values()))),'total':sum(v['heldout']['n'] for v in final.values())}}}};rep['runs'].append(rr);save(output,rep);emit('LAB_SAVED')
  summary={}
  for a in archs:
   for m in protocols:
    rows=[r for r in rep['runs'] if r['arch']==a and r['protocol']==m];summary[a+'-'+m]={'n':len(rows),'params':rows[0]['params'],'mean_examples':float(np.mean([r['examples'] for r in rows])),'seen':{k:float(np.mean([v['seen'][k] for r in rows for v in r['final_audit'].values()])) for k in ('joint','relation','direction','group_all')},'heldout':{k:float(np.mean([v['heldout'][k] for r in rows for v in r['final_audit'].values()])) for k in ('joint','relation','direction','group_all')},'mean_retention':float(np.mean([v for r in rows for v in r['retention'].values()])), 'worst_retention':min(v for r in rows for v in r['retention'].values())}
  rep.update(state='complete',summary=summary,completed_runs=idx,failed_runs=0,seconds=time.monotonic()-t);save(output,rep);emit('LAB_ELI5',text='Birlikte ve sıralı öğrenmenin bağlam sonuçları ayrı raporlandı.');emit('LAB_SAVED');return rep
 except Exception as e:rep.update(state='error',error=str(e),traceback=traceback.format_exc(),completed_runs=idx);save(output,rep);raise
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('model',nargs='?',default='fresh');p.add_argument('--steps',type=int,default=STEPS);p.add_argument('--output',required=True);a=p.parse_args();
 if a.steps!=STEPS:raise ValueError('manifest steps mismatch')
 run(a.output)
