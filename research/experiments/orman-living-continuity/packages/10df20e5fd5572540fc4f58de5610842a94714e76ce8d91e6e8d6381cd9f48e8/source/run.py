import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):os.environ[key]='1'
import argparse,time,hashlib,traceback
import numpy as np
import continuity_world as cw
import transfer_helpers as th
import proof_model as m
w=cw.w;tw=cw.tw
SEEDS=tuple(range(301,311));BASE_STEPS=400;STEPS=100;BATCH=16;NULLS=2
ARMS={'full':('Tam Güncelleme',False,False),'replay':('Hatırlatma',True,False),'freeze':('Yeni Ağırlıklar',False,True),'both':('Hatırlatma + Yeni Ağırlıklar',True,True)}
LIMIT='Kontrollü iki ilişki, dört ifade ailesi; dış kör sınav veya uzman onayı yok. Gate olayları önceki geliştirme/denetim kümelerinden; son audit 16 yeni elle yazılmış olaydır, aynı şablonları kullanır. Gate ve audit olayları eğitim ve birbirinden ayrık. Yeni cümlelerin doğallığı doğrulanmadı. Replay toplam gösterim ve adım eşit, yeni örnek gösterimi yarı yarıya; bu yüzden replay farkı yeni gösterim miktarını da içerir. Dondurma yalnız yeni giriş satırlarını günceller; normalizasyon ve yeni özellikler nedeniyle eski tahminler değişebilir. Her yöntemin 2 karıştırılmış etiketli eşit bütçeli null çocuğu vardır; sonlu null dağılımı. Gate pilot: sabit ifade ailesinde olay-küme bootstrap alt sınırları, sonlu adaylar için Bonferroni düzeltmesi; küçük küme sayısı ve önceki panel kullanımı nedeniyle kesin güvence değil. Son audit kararda kullanılmaz. Kaynak güvenilirliği, gerçek sohbet, sürekli otonom Grow ölçülmez; Collect ve çalışan Grow değişmez.'
def digest(p):return hashlib.sha256(b''.join(x.tobytes() for x in p)).hexdigest()
def update(p,x,y,frozen):
 if frozen is None:return m.update(p,x,y)
 old=[p[0][:frozen].copy(),*[v.copy() for v in p[1:]]];loss=m.update(p,x,y);p[0][:frozen]=old[0]
 for a,b in zip(p[1:],old[1:]):a[:]=b
 return loss

def schedule(seed,f,k,steps,nb,no):
 rng=np.random.default_rng([seed,f,k,987]);return rng.integers(nb,size=(steps,BATCH)),rng.integers(no,size=(steps,BATCH//2))
def scene_matrix(pred,rows):
 y=m.yof(rows);return np.array([np.mean(np.asarray(pred)[ix]==y[ix]) for ix in m.groups(rows,'scene').values()])
def gate(parent,child,nulls,rows,seed=99):
 # No source/arm label enters; paired correctness at event level.
 pn,po=parent;cn,co=child;rn,ro=rows
 a=scene_matrix(cn,rn);b=scene_matrix(pn,rn);c=scene_matrix(co,ro);d=scene_matrix(po,ro)
 rng=np.random.default_rng(seed);idx=rng.integers(len(a),size=(4096,len(a)));idxo=rng.integers(len(c),size=(4096,len(c)))
 alpha=.05/(len(ARMS)*(3+len(nulls)))
 def lo(v,i):return float(np.quantile(v[i].mean(1),alpha))
 bounds={'absolute':lo(a,idx),'gain':lo(a-b,idx),'old':lo(c-d,idxo),'null':[lo(a-scene_matrix(n[0],rn),idx) for n in nulls]}
 checks={'above_chance':bounds['absolute']>.27,'gain':bounds['gain']>.02,'old':bounds['old']>=-.03,'null':min(bounds['null'])>.02}
 return {'accepted':all(checks.values()),'checks':checks,'bounds':bounds,'alpha_per_bound':alpha,'new_joint':float(a.mean()),'old_delta':float((c-d).mean())}
def evaluate(p,enc,rows):return tuple(m.forward(p,enc.pack(rows[k])).argmax(1) for k in ('new','old'))
def scored(pred,rows):return {k:m.score(v,rows[k]) for k,v in zip(('new','old'),pred)}
def run(output,seeds=SEEDS,steps=STEPS,base_steps=BASE_STEPS,nulls=NULLS,families=cw.FAMILIES,ks=cw.KS,arms=ARMS):
 if nulls<1:raise ValueError('null required')
 t=time.monotonic();base=w.rows('train',range(5));enc=m.Encoder(base,'ordered');x=enc.pack(base);y=m.yof(base);total=len(seeds)*(1+len(families)*len(ks)*len(arms)*(1+nulls));panels={f:cw.panels(f) for f in families};rep={'state':'running','version':'living-continuity-1','display_name':'Öğrenmenin Sürekliliği','config':{'seeds':list(seeds),'steps':steps,'base_steps':base_steps,'batch':BATCH,'planned_runs':total,'nulls':nulls,'ks':list(ks),'families':list(families),'limitations':LIMIT,'base_hash':w.fingerprint(base),'panel_hashes':{str(f):{s:{k:w.fingerprint(v) for k,v in p.items()} for s,p in d.items()} for f,d in panels.items()}},'questions':panels,'runs':[],'parents':[],'references':[],'actual_examples_completed':0};m.save(output,rep);idx=0
 def begin(name,seed,**kw):
  nonlocal idx;idx+=1;m.emit('LAB_RUN',index=idx,total=total,arm=name,seed=seed,**kw)
 def fit(p,xx,yy,ss,oldx=None,oldy=None,osched=None,frozen=None):
  for s,ii in enumerate(ss,1):
   if oldx is None:bx,by=xx[ii],yy[ii]
   else:bx=np.concatenate((xx[ii[:BATCH//2]],oldx[osched[s-1]]));by=np.concatenate((yy[ii[:BATCH//2]],oldy[osched[s-1]]))
   loss=update(p,bx,by,frozen);rep['actual_examples_completed']+=len(by)
   if s==len(ss) or s%50==0:m.emit('LAB_PROGRESS',step=round(s*STEPS/len(ss)),steps=STEPS,loss=loss)
 try:
  for seed in seeds:
   begin('Temel MLP',seed);p=m.initial(x.shape[1],seed,True);bs=np.random.default_rng([seed,42]).integers(len(y),size=(base_steps,32));fit(p,x,y,bs);ph=digest(p);rep['parents'].append({'seed':seed,'hash':ph,'parameters':sum(v.size for v in p)})
   for f in families:
    rows=panels[f];g=rows['gate'];a=rows['continuity_audit'];gr=(g['new'],g['old']);pg=evaluate(p,enc,g)
    for k in ks:
     b=tw.bridge(f,seed,k);e=th.extend(enc,b);xx=e.pack(b);yy=m.yof(b);ox=e.pack(base);ss,osched=schedule(seed,f,k,steps,len(b),len(base));expanded=th.expand(p,len(e.vocab));pg_exp=evaluate(expanded,e,g);pending=[]
     for method,(name,replay,freeze) in arms.items():
      nullg=[];candidates=[]
      for j in range(nulls+1):
       begin(name if j==0 else name+' · Null',seed,family=f,bridge_k=k,null_index=j);q=th.expand(p,len(e.vocab));labels=yy if j==0 else m.permute(b,yy,seed+f,j);fit(q,xx,labels,ss,ox if replay else None,y if replay else None,osched if replay else None,len(enc.vocab) if freeze else None);assert digest(p)==ph
       if freeze:assert np.array_equal(q[0][:len(enc.vocab)],p[0]) and all(np.array_equal(u,v) for u,v in zip(q[1:],p[1:]))
       gp=evaluate(q,e,g);rec={'seed':seed,'family':f,'k':k,'method_id':method,'null_index':j,'parameters':sum(v.size for v in q),'parent_unchanged':True,'schedule_hash':hashlib.sha256(ss.tobytes()+osched.tobytes()).hexdigest(),'label_hash':hashlib.sha256(labels.tobytes()).hexdigest(),'new_presentations':steps*(BATCH//2 if replay else BATCH),'replay_presentations':steps*(BATCH//2 if replay else 0),'gate':scored(gp,g),'final':{'groups':{'Yeni ilişki':{'exact':int((gp[0]//2==m.yof(g['new'])//2).sum()),'total':len(g['new'])},'Eski ortak hedef':{'exact':int((gp[1]==m.yof(g['old'])).sum()),'total':len(g['old'])}}}}
       candidates.append((rec,q,gp));
       if j:nullg.append(gp)
      rec,q,gp=candidates[0];rec['decision']=gate(pg,gp,nullg,gr,seed+f+k);rec['committed_hash']=digest(q) if rec['decision']['accepted'] else ph;pending.append(candidates)
     # Freeze all decisions in this scenario before reading any audit predictions.
     pa=evaluate(p,enc,a);pa_exp=evaluate(expanded,e,a);pool=base+b;dictionary,cov=m.lookup(pool,a['new']);nearest=m.yof(pool)[(e.pack(a['new'])@e.pack(pool).T).argmax(1)];rep['references'].append({'seed':seed,'family':f,'k':k,'parent_gate':scored(pg,g),'expanded_parent_gate':scored(pg_exp,g),'parent_audit':scored(pa,a),'expanded_parent_audit':scored(pa_exp,a),'dictionary':dict(m.score(dictionary,a['new']),coverage=cov),'nearest':m.score(nearest,a['new'])})
     for candidates in pending:
      for rec,q,gp in candidates:
       ap=evaluate(q,e,a);rec['audit']=scored(ap,a);rec['audit_old_delta']=rec['audit']['old']['all']-float(np.mean(pa[1]==m.yof(a['old'])));
       if rec['null_index']==0:rec['committed_audit']=rec['audit'] if rec['decision']['accepted'] else scored(pa,a)
       rep['runs'].append(rec)
     m.emit('LAB_ELI5',text=f'Seed {seed}, ifade {f}, k={k}: dört koruma yolu sınandı; ebeveyn değişmedi.');m.save(output,rep);m.emit('LAB_SAVED')
  summary={}
  for method in arms:
   summary[method]={}
   for k in ks:
    rr=[r for r in rep['runs'] if r['method_id']==method and r['k']==k and r['null_index']==0];nn=[r for r in rep['runs'] if r['method_id']==method and r['k']==k and r['null_index']>0];avg=lambda fn:float(np.mean([fn(r) for r in rr]));summary[method][str(k)]={'count':len(rr),'accepted':sum(r['decision']['accepted'] for r in rr),'new_relation':avg(lambda r:r['audit']['new']['relation']),'new_joint':avg(lambda r:r['audit']['new']['all']),'new_scene_all':avg(lambda r:r['audit']['new']['scene_all']),'old_joint':avg(lambda r:r['audit']['old']['all']),'old_delta':avg(lambda r:r['audit_old_delta']),'committed_old_joint':avg(lambda r:r['committed_audit']['old']['all']),'committed_new_joint':avg(lambda r:r['committed_audit']['new']['all']),'null_joint':float(np.mean([r['audit']['new']['all'] for r in nn])),'accepted_audit_old_regression_gt_3pp':sum(r['decision']['accepted'] and r['audit_old_delta']<-.03 for r in rr)}
  rep.update(state='complete',summary=summary,completed_runs=idx,failed_runs=0,seconds=time.monotonic()-t);m.save(output,rep);m.emit('LAB_SAVED');return rep
 except Exception as exc:rep.update(state='error',error=str(exc),traceback=traceback.format_exc(),completed_runs=idx);m.save(output,rep);raise
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('model',nargs='?',default='fresh');p.add_argument('--steps',type=int,default=STEPS);p.add_argument('--output',required=True);a=p.parse_args();assert a.steps==STEPS;run(a.output)
