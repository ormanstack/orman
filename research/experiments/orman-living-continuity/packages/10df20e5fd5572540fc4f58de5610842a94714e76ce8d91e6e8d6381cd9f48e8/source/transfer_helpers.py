import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):os.environ[key]='1'
import argparse,time,hashlib,traceback
import numpy as np
import transfer_world as tw
import proof_model as m
w=tw.w
SEEDS=tuple(range(301,311)); BASE_STEPS=400; STEPS=100; BATCH=16; NULLS=3
ARMS=[('mlp','MLP',True)]
LIMIT='Kontrollü neden/zaman pilotu, bağımsız dilbilimci onayı ve kör sınav yok. 6/7 önceki paneldeki ifadeler, 8/9 yeni yazılmış; tümünde yeni 16 olay. k bir olay grubudur (8 etiketli cümle), tek cümle değildir. Aynı seed ve ailede iç içe k kümeleri. Tam sözlük yalnız temel ve k köprü girdisinden kurulur; yeni özelliklere sıfır ağırlık eklenir; normalizasyon değişebilir. Köprüye özgü sıfırdan kol aynı başlangıç ve k eğitimi alır ama temel eğitim almaz; toplam hesap eşit değil. Null, sahne içinde birleşik etiket permütasyonudur, üç gerçek yeniden eğitim/koşul; tüm null türlerinin üst sınırını kanıtlamaz. Güven aralıkları sabit ifade ailesi koşulludur. Marker referansı altın eğitim belirteçlerini kullanır, sinir ağı kullanmaz. Örtük bağ, koşul, doğal diyalog ve kaynak doğrulama ölçülmez. Collect değişmez.'
def extend(enc,rows):
 e=m.Encoder([],enc.mode);e.vocab=dict(enc.vocab)
 for k in sorted({k for r in rows for k in m.features(r['text'],e.mode)}-set(e.vocab)):e.vocab[k]=len(e.vocab)
 return e
def expand(p,d):
 q=[x.copy() for x in p];old=q[0];q[0]=np.pad(old,((0,d-old.shape[0]),(0,0)));return q
def smallscore(p,rows):
 s=m.score(p,rows);return s

def run(output,seeds=SEEDS,steps=STEPS,base_steps=BASE_STEPS,nulls=NULLS,arms=ARMS,families=tw.FAMILIES,ks=tw.KS):
 start=time.monotonic();base=w.rows('train',range(5));old=w.rows('fresh',[0,1]);panels={f:tw.fresh(f) for f in families};enc=m.Encoder(base,'ordered');x=enc.pack(base);y=m.yof(base);total=len(seeds)*len(arms)*(1+len(families)*sum(k>0 for k in ks)*(2+nulls));rep={'state':'running','version':'living-transfer-proof-1','display_name':'Aktarımın Kanıtı','config':{'seeds':list(seeds),'base_steps':base_steps,'steps':steps,'batch':BATCH,'nulls':nulls,'ks':list(ks),'families':list(families),'planned_runs':total,'limitations':LIMIT,'base_hash':w.fingerprint(base),'panel_hashes':{str(f):w.fingerprint(v) for f,v in panels.items()},'old_hash':w.fingerprint(old)},'audit_questions':{str(f):v for f,v in panels.items()},'old_questions':old,'marker_overlap':{str(f):tw.overlap(base,v) for f,v in panels.items()},'runs':[],'zero':[],'references':[],'bridge_sets':{},'actual_examples_completed':0};m.save(output,rep);idx=0
 def fit(p,xx,yy,schedule):
  for s,ii in enumerate(schedule,1):
   loss=m.update(p,xx[ii],yy[ii]);rep['actual_examples_completed']+=len(ii)
   if s==len(schedule) or s%50==0:m.emit('LAB_PROGRESS',step=round(s*STEPS/len(schedule)),steps=STEPS,actual_step=s,actual_steps=len(schedule),loss=loss)
 def begin(arm,seed,**kw):
  nonlocal idx;idx+=1;m.emit('LAB_RUN',index=idx,total=total,arm=arm,seed=seed,**kw)
 def record(seed,key,kind,f,k,p,ex,rows):
  a=smallscore(m.forward(p,ex.pack(rows)).argmax(1),rows);o=smallscore(m.forward(p,ex.pack(old)).argmax(1),old);return {'seed':seed,'method_id':key,'kind':kind,'family':f,'k':k,'parameters':sum(t.size for t in p),'audit':a,'old':o,'final':{'groups':{'Yeni olay / yeni ifade':{'exact':round(a['all']*len(rows)),'total':len(rows)},'Eski ifade':{'exact':round(o['all']*len(old)),'total':len(old)}}}}
 try:
  for seed in seeds:
   sched=np.random.default_rng([seed,42]).integers(len(y),size=(base_steps,32))
   prepared={}
   for f,rows in panels.items():
    for k in ks:
     b=tw.bridge(f,seed,k);e=extend(enc,b);pool=base+b;xx=e.pack(pool);z=e.pack(rows);pred,cov=m.lookup(pool,rows);ref={'seed':seed,'family':f,'k':k,'nearest':smallscore(m.yof(pool)[(z@xx.T).argmax(1)],rows),'dictionary':dict(smallscore(pred,rows),coverage=cov)};rep['references'].append(ref);rep['bridge_sets'][f'{seed}/{f}/{k}']=[r['id'] for r in b];prepared[(f,k)]=(b,e,e.pack(b),z,e.pack(old))
   for key,name,mlp in arms:
    begin('Temel '+name,seed);init=m.initial(x.shape[1],seed,mlp);p=[t.copy() for t in init];fit(p,x,y,sched);rep['runs'].append({'seed':seed,'method_id':key,'kind':'base','parameters':sum(t.size for t in p),'old':smallscore(m.forward(p,enc.pack(old)).argmax(1),old)});parent_hash=hashlib.sha256(b''.join(t.tobytes() for t in p)).hexdigest()
    for f,rows in panels.items():
     zero=record(seed,key,'zero',f,0,p,enc,rows);rep['zero'].append(zero)
     for k in ks:
      if k==0:continue
      b,e,xx,z,oo=prepared[(f,k)];yy=m.yof(b);ss=np.random.default_rng([seed,f,k,87]).integers(len(b),size=(steps,BATCH));labels=[('clean',yy),('scratch',yy)]+[(f'null{j}',m.permute(b,yy,seed+f,j)) for j in range(1,nulls+1)]
      for kind,labels_y in labels:
       begin(name+' '+('Köprü' if kind=='clean' else 'Köprüden Sıfır' if kind=='scratch' else 'Karıştırılmış Köprü'),seed,family=f,bridge_k=k);q=expand(init if kind=='scratch' else p,len(e.vocab));fit(q,xx,labels_y,ss);a=smallscore(m.forward(q,z).argmax(1),rows);o=smallscore(m.forward(q,oo).argmax(1),old);rep['runs'].append({'seed':seed,'method_id':key,'kind':kind,'family':f,'k':k,'parameters':sum(t.size for t in q),'audit':a,'old':o,'schedule_hash':hashlib.sha256(ss.tobytes()).hexdigest(),'label_hash':hashlib.sha256(labels_y.tobytes()).hexdigest(),'final':{'groups':{'Yeni olay / yeni ifade':{'exact':round(a['all']*len(rows)),'total':len(rows)},'Eski ifade':{'exact':round(o['all']*len(old)),'total':len(old)}}}})
     assert parent_hash==hashlib.sha256(b''.join(t.tobytes() for t in p)).hexdigest()
    m.emit('LAB_ELI5',text=f'{name} seed {seed}: köprü deneyleri tamamlandı; temel model korundu.')
   m.save(output,rep);m.emit('LAB_SAVED')
  summary={}
  for key,name,_ in arms:
   summary[key]={}
   for f,rows in panels.items():
    by={};summary[key][str(f)]=by;zero=[r for r in rep['zero'] if r['family']==f and r['method_id']==key]
    for k in ks:
     rr=[r for r in rep['runs'] if r.get('family')==f and r.get('k')==k and r['method_id']==key];clean=zero if k==0 else [r for r in rr if r['kind']=='clean'];null=[r for r in rr if r['kind'].startswith('null')];scratch=[r for r in rr if r['kind']=='scratch'];refs=[r for r in rep['references'] if r['family']==f and r['k']==k];metrics=('all','relation','direction','scene_all','paired_all','minimal_all','direction_first_joint','direction_second_joint');pred=lambda ls:[r['audit']['predictions'] for r in ls];avg=lambda ls:{a:float(np.mean([r['audit'][a] for r in ls])) for a in metrics} if ls else None
     entry={'clean':avg(clean),'scratch':avg(scratch),'null':avg(null),'null_relation_q95':float(np.quantile([r['audit']['relation'] for r in null],.95)) if null else None,'nearest_relation':float(np.mean([r['nearest']['relation'] for r in refs])),'dictionary_relation':float(np.mean([r['dictionary']['relation'] for r in refs])),'old_joint':float(np.mean([r['old']['all'] for r in clean])),'vs_zero_relation':m.bootstrap(pred(clean),pred(zero),rows),'vs_nearest_relation':m.bootstrap(pred(clean),[r['nearest']['predictions'] for r in refs],rows)}
     if scratch:entry['vs_scratch_relation']=m.bootstrap(pred(clean),pred(scratch),rows)
     if null:entry['vs_first_null_relation']=m.bootstrap(pred(clean),pred([r for r in null if r['kind']=='null1']),rows)
     by[str(k)]=entry
  rep.update(state='complete',summary=summary,completed_runs=idx,failed_runs=0,seconds=time.monotonic()-start);m.save(output,rep);m.emit('LAB_SAVED');return rep
 except Exception as e:rep.update(state='error',error=str(e),traceback=traceback.format_exc(),completed_runs=idx);m.save(output,rep);raise
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('model',nargs='?',default='fresh');p.add_argument('--steps',type=int,default=STEPS);p.add_argument('--output',required=True);a=p.parse_args();assert a.steps==STEPS;run(a.output)
