import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):os.environ[key]='1'
import argparse,time,hashlib,traceback,re
import numpy as np
import proof_model as m
import asym_world as w
SEEDS=tuple(range(501,521));STEPS=200;BASE_STEPS=400;BATCH=16
ARMS={'trained':'Öğrenmiş ebeveyn · dondur','null_parent':'Karışık ebeveyn · dondur','random_parent':'Eğitimsiz ebeveyn · dondur','full':'Öğrenmiş ebeveyn · tam güncelle','null_bridge':'Öğrenmiş ebeveyn · karışık ders'}
LIMIT='Geliştirme pilotu, iki ilişki ve iki yeni belirteç çifti. Yeni zaman ifadeleri eski belirteçlerle örtüşür; gerçek sözcüksel sıfır-örnek testi değildir. Aynı belirteç her iki yönde, ancak köprü yalnız öncül ilk konumda. Eğitim/denetim olayları ayrık; yeni olaylar elle yazıldı, uzman onayı yok. Devrik anlatım ve geniş zaman doğallığı değişebilir. Biçim/konum ipuçları hâlâ vardır: belirteç-sonda kuralı güçlü teşhis referansıdır. İki aileye koşullu GA, doğal Türkçeye genellenmez. Kaynak güveni ve ardışık gerçek commit/rollback bu deneyin konusu değil. Collect değişmez.'
def digest(p):return hashlib.sha256(b''.join(x.tobytes() for x in p)).hexdigest()
def extend(e,rows):
 q=m.Encoder([],e.mode);q.vocab=dict(e.vocab)
 for key in sorted({k for r in rows for k in m.features(r['text'],e.mode)}-set(q.vocab)):q.vocab[key]=len(q.vocab)
 return q
def expand(p,n):return [np.pad(p[0],((0,n-len(p[0])),(0,0))),*[x.copy() for x in p[1:]]]
def update(p,x,y,frozen=None):
 if frozen is None:return m.update(p,x,y)
 # Only the genuinely new feature rows receive gradients; no update/restore illusion.
 h=np.tanh(x@p[0]+p[1]);z=h@p[2]+p[3];z-=z.max(1,keepdims=True);q=np.exp(z);q/=q.sum(1,keepdims=True);loss=float(-np.log(np.maximum(q[np.arange(len(y)),y],1e-20)).mean());q[np.arange(len(y)),y]-=1;q/=len(y);g=(q@p[2].T)*(1-h*h);p[0][frozen:]-=.15*(x[:,frozen:].T@g+.0001*p[0][frozen:]);return loss

def score(p,rows):
 y=m.yof(rows);p=np.asarray(p);c=p==y;result={'joint':float(c.mean()),'relation':float((p//2==y//2).mean()),'direction':float((p%2==y%2).mean()),'scene_all':float(np.mean([c[g].all() for g in m.groups(rows,'scene').values()])), 'predictions':p.tolist()}
 for pos in (1,2):
  sel=y%2==pos-1;result['pos'+str(pos)+'_joint']=float(c[sel].mean()) if sel.any() else None
 return result

def baselines(bridge,rows,e):
 # Learned marker->relation mapping; abstain for uncovered markers, report coverage.
 table={r['marker']:r['relation'] for r in bridge};keys=sorted(table,key=lambda k:(-len(k),k));dictionary=[];rule=[];hits=[]
 for r in rows:
  text=m.w.lower(r['text']);key=next((k for k in keys if re.search(r'(?<!\w)'+re.escape(k)+r'(?!\w)',text)),None);hits.append(key is not None)
  if key is None:dictionary.append(-1);rule.append(-1);continue
  rel=table[key];dictionary.append(rel*2);rule.append(rel*2+int(text.rstrip(' .!?').endswith(key)))
 # all rows in these panels have known bridge markers. Avoid using -1 with modular score.
 if not all(hits):raise ValueError('uncovered reference marker')
 b=e.pack(bridge);q=e.pack(rows);nearest=m.yof(bridge)[(q@b.T).argmax(1)]
 return {'marker':score(dictionary,rows),'marker_end_rule':score(rule,rows),'nearest':score(nearest,rows),'coverage':float(np.mean(hits))}

def paired(a,b,rows,seed=98):
 y=m.yof(rows);sel=y%2==1;g=[np.array(ix)[sel[ix]] for ix in m.groups(rows,'scene').values()];aa=np.asarray(a);bb=np.asarray(b);d=np.array([[((x[i]==y[i]).astype(float)-(z[i]==y[i]).astype(float)).mean() for i in g] for x,z in zip(aa,bb)]);rng=np.random.default_rng(seed);n,k=d.shape;v=[d[np.ix_(rng.integers(n,size=n),rng.integers(k,size=k))].mean() for _ in range(2000)];return {'delta':float(d.mean()),'ci95':np.quantile(v,[.025,.975]).tolist()}

def run(output,seeds=SEEDS,steps=STEPS,base_steps=BASE_STEPS,families=tuple(w.NOVEL)):
 start=time.monotonic();base=w.rows(w.TRAIN,w.BASE,'train');old=w.rows(w.FRESH[32:],w.BASE,'old');panels={f:w.rows(w.FRESH[:32],{f:w.NOVEL[f]},'audit') for f in families};e=m.Encoder(base,'ordered');x=e.pack(base);y=m.yof(base);total=len(seeds)*(2+len(families)*len(ARMS));rep={'state':'running','version':'living-asymmetric-transfer-1','display_name':'Öğrenmenin Kaynağı','config':{'seeds':list(seeds),'steps':steps,'base_steps':base_steps,'batch':BATCH,'planned_runs':total,'limitations':LIMIT,'train_hash':m.w.fingerprint(base),'old_hash':m.w.fingerprint(old),'panel_hashes':{str(f):m.w.fingerprint(r) for f,r in panels.items()}},'train_rows':base,'audit_questions':panels,'old_questions':old,'runs':[],'parents':[],'references':[],'bridges':{},'actual_examples_completed':0};m.save(output,rep);idx=0
 def begin(name,seed,**kw):
  nonlocal idx;idx+=1;m.emit('LAB_RUN',index=idx,total=total,arm=name,seed=seed,**kw)
 def fit(p,xx,yy,sched,frozen=None):
  for s,ii in enumerate(sched,1):
   loss=update(p,xx[ii],yy[ii],frozen);rep['actual_examples_completed']+=len(ii)
   if s==len(sched) or s%50==0:m.emit('LAB_PROGRESS',step=round(s*STEPS/len(sched)),steps=STEPS,loss=loss)
 def pred(p,enc,rows):return m.forward(p,enc.pack(rows)).argmax(1)
 try:
  for seed in seeds:
   initial=m.initial(len(e.vocab),seed,True);parents={'random_parent':[a.copy() for a in initial]};sched=np.random.default_rng([seed,42]).integers(len(y),size=(base_steps,32))
   for key,labels in [('trained',y),('null_parent',m.permute(base,y,seed,1))]:
    begin('Doğru temel' if key=='trained' else 'Karışık temel',seed);p=[a.copy() for a in initial];fit(p,x,labels,sched);parents[key]=p;rep['parents'].append({'seed':seed,'kind':key,'hash':digest(p),'old':score(pred(p,e,old),old),'label_hash':hashlib.sha256(labels.tobytes()).hexdigest(),'schedule_hash':hashlib.sha256(sched.tobytes()).hexdigest()})
   hashes={k:digest(v) for k,v in parents.items()}
   for f,rows in panels.items():
    b=w.bridge(f,seed);rep['bridges'][f'{seed}/{f}']=b;enc=extend(e,b);xx=enc.pack(b);yy=m.yof(b);ss=np.random.default_rng([seed,f,35]).integers(len(b),size=(steps,BATCH));rep['references'].append({'seed':seed,'family':f,**baselines(b,rows,enc)})
    for method,name in ARMS.items():
     begin(name,seed,family=f);key=method if method in parents else 'trained';p=parents[key];q=expand(p,len(enc.vocab));frozen=None if method=='full' else len(e.vocab);labels=m.permute(b,yy,seed,f) if method=='null_bridge' else yy;fit(q,xx,labels,ss,frozen)
     unchanged=all(digest(parents[k])==v for k,v in hashes.items());locked=bool(np.array_equal(q[0][:len(e.vocab)],p[0]) and all(np.array_equal(a,b) for a,b in zip(q[1:],p[1:]))); 
     if not unchanged or (frozen is not None and not locked):raise RuntimeError('parent/freeze violated')
     a=score(pred(q,enc,rows),rows);o=score(pred(q,enc,old),old);before=score(pred(p,e,old),old);zero=score(pred(p,e,rows),rows)
     rep['runs'].append({'seed':seed,'family':f,'method_id':method,'parameters':sum(v.size for v in q),'parent_unchanged':unchanged,'locked_unchanged':locked,'parent_hash':digest(p),'child_hash':digest(q),'schedule_hash':hashlib.sha256(ss.tobytes()).hexdigest(),'label_hash':hashlib.sha256(labels.tobytes()).hexdigest(),'audit':a,'zero':zero,'old':o,'old_before':before,'old_delta':o['joint']-before['joint'],'final':{'groups':{'Görülmemiş yön':{'exact':round(a['pos2_joint']*len(rows)/2),'total':len(rows)//2},'Eski bilgi':{'exact':round(o['joint']*len(old)),'total':len(old)}}}})
    m.emit('LAB_ELI5',text=f'{seed} · ifade {f}: tek yön öğretildi, ters yön sınandı.');m.save(output,rep);m.emit('LAB_SAVED')
  summary={}
  for f,rows in panels.items():
   rr={k:[r for r in rep['runs'] if r['family']==f and r['method_id']==k] for k in ARMS};ref=[r for r in rep['references'] if r['family']==f];summary[str(f)]={'methods':{k:{**{metric:float(np.mean([r['audit'][metric] for r in v])) for metric in ('joint','relation','direction','scene_all','pos1_joint','pos2_joint')},'old_delta':float(np.mean([r['old_delta'] for r in v])),'zero_pos2':float(np.mean([r['zero']['pos2_joint'] for r in v]))} for k,v in rr.items()},'references':{k:{metric:float(np.mean([r[k][metric] for r in ref])) for metric in ('joint','pos2_joint','relation','direction')} for k in ('marker','marker_end_rule','nearest')},'paired_reverse':{k:paired([r['audit']['predictions'] for r in rr['trained']],[r['audit']['predictions'] for r in rr[k]],rows) for k in ARMS if k!='trained'}}
  rep.update(state='complete',summary=summary,completed_runs=idx,failed_runs=0,seconds=time.monotonic()-start);m.save(output,rep);m.emit('LAB_SAVED');return rep
 except Exception as e:rep.update(state='error',error=str(e),traceback=traceback.format_exc(),completed_runs=idx);m.save(output,rep);raise
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('model',nargs='?',default='fresh');p.add_argument('--steps',type=int,default=STEPS);p.add_argument('--output',required=True);a=p.parse_args();
 if a.steps!=STEPS:raise ValueError('manifest steps mismatch')
 run(a.output)
