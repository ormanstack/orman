"""Sequential transaction and behavior-retention pilot; synthetic, not Turkish."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'): os.environ[key]='1'
import argparse, hashlib, json, tempfile, time, traceback
from pathlib import Path
import numpy as np
SEEDS=tuple(range(801,821)); STEPS=100; BASE_STEPS=200; BATCH=32; GROUPS=512; WIDTH=32; DIM=18; NULLS=4
METHODS={'full':'Tam Güncelleme','replay':'Hatırlatma','freeze':'Yeni Ağırlıklar'}
KINDS=('clean','flipped','shuffled','noise30','partial')
# Family 0 base; 1/2 compatible new markers; 3/4 old markers with reversed mapping in new context.
FAMILIES={0:(0,(0,1),0),1:(0,(2,3),0),2:(0,(4,5),0),3:(1,(0,1),1),4:(2,(0,1),1)}
LIMIT='Sentetik sayısal pilot; belirteç ve bağlam kimlikleri, yön işareti hazır özelliklerdir. Doğal Türkçe veya soyut anlam kanıtı değil. Her ailede bağlam gözlenebilir; çelişki yalnız yapay dünyada. Gate ve audit bağımsız rastgele olay grupları, aynı üretici; dış kör panel ve gerçek kaynak doğrulaması yok. Gate alt sınırı grup düzeyinde normal yaklaşım (z=2.58), ardışık veya çoklu karar için resmi hata garantisi yok. Dört null sonlu referans; adaylar ve kollar aynı seed/ebeveyni paylaşır, bağımsız deneme sayılmaz. Hatırlatma aynı yeni maruziyet + ek eski maruziyet; toplam hesap eşit değil. Dondurma eski özellik satırlarını ve başlığı kilitler; ayrı mimari değil. Gerçek atomik dosya snapshot/yeniden okuma yalnız Lab geçici dizininde; üretim Grow, Collect, Brain değişmez. Audit tüm zincir kararları bittikten sonra okunur; çökme sırasında devam, eşzamanlı yazar ve güç kesintisi kapsam dışı.'
def emit(k,**v): print(k+' '+json.dumps(v,ensure_ascii=False,allow_nan=False),flush=True)
def save(path,obj):
 p=Path(path);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix('.tmp');t.write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False,indent=2));os.replace(t,p)
def digest(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def state_hash(p,known,learned):
 h=hashlib.sha256(json.dumps([list(known),list(learned)]).encode());
 for a in p:h.update(a.tobytes())
 return h.hexdigest()
def write_snapshot(path,p,known,learned):
 path=Path(path);tmp=path.with_suffix('.tmp')
 with tmp.open('wb') as f:
  np.savez(f,w=p[0],b=p[1],u=p[2],c=p[3],known=np.array(known,dtype='int64'),learned=np.array(learned,dtype='int64'));f.flush();os.fsync(f.fileno())
 os.replace(tmp,path)
 return digest(path)
def read_snapshot(path):
 with np.load(path,allow_pickle=False) as z:
  p=[z[k].copy() for k in ('w','b','u','c')];known=z['known'].tolist();learned=z['learned'].tolist()
 if [a.shape for a in p]!=[(DIM,WIDTH),(WIDTH,),(WIDTH,4),(4,)] or any(not np.isfinite(a).all() for a in p):raise ValueError('snapshot invalid')
 if sorted(set(known))!=known or any(i<0 or i>=DIM for i in known) or not learned or learned[0]!=0 or len(set(learned))!=len(learned) or any(i not in FAMILIES for i in learned):raise ValueError('snapshot metadata invalid')
 return p,known,learned
def initial(seed):
 r=np.random.default_rng([seed,17]);return [r.normal(0,.12,(DIM,WIDTH)),np.zeros(WIDTH),r.normal(0,.12,(WIDTH,4)),np.zeros(4)]
def bank(seed,phase,family,n,shift=False):
 # Independent event groups; each group contains both markers × both directions.
 context,markers,flip=FAMILIES[family];r=np.random.default_rng([seed,phase,family,74]);nuisance=r.normal(0,1,(n,7));
 if shift:nuisance=nuisance*1.35+.35
 x=np.zeros((n,4,DIM));y=np.empty((n,4),int)
 for j,marker in enumerate(markers):
  for d in (0,1):
   k=2*j+d;x[:,k,marker]=1;x[:,k,6+context]=1;x[:,k,9]=1-2*d;x[:,k,10]=2*d-1;x[:,k,11:]=nuisance;y[:,k]=2*(j^flip)+d
 return x,y
def features_for(families):
 return sorted(set(range(9,18))|{m for f in families for m in FAMILIES[f][1]}|{6+FAMILIES[f][0] for f in families})
def mask(x,known):
 z=x.copy();z[...,list(set(range(DIM))-set(known))]=0;return z
def forward(p,x):return np.tanh(x@p[0]+p[1])@p[2]+p[3]
def update(p,x,y,freeze=None):
 h=np.tanh(x@p[0]+p[1]);z=h@p[2]+p[3];z-=z.max(1,keepdims=True);q=np.exp(z);q/=q.sum(1,keepdims=True);loss=float(-np.log(np.maximum(q[np.arange(len(y)),y],1e-20)).mean());q[np.arange(len(y)),y]-=1;q/=len(y);g=(q@p[2].T)*(1-h*h);dw=x.T@g
 if freeze is None:
  p[0]-=.12*dw;p[1]-=.12*g.sum(0);p[2]-=.12*(h.T@q);p[3]-=.12*q.sum(0)
 else:p[0][freeze]-=.12*dw[freeze]
 if not np.isfinite(loss):raise RuntimeError('nonfinite loss')
 return loss
def scores(p,known,b):
 x,y=b;return (forward(p,mask(x,known)).argmax(-1)==y)
def lower(d):
 d=np.asarray(d,float);return float(d.mean()-2.58*d.std(ddof=1)/np.sqrt(len(d))) if len(d)>1 else float(d.mean())
def gate(before,after,nulls,old_before,old_after):
 # No candidate/source identifiers. Both directions must improve or be retained above floor.
 dirs=[]
 for k in (0,1):
  a=after[:,k::2].mean(1);b=before[:,k::2].mean(1);ns=[v[:,k::2].mean(1) for v in nulls]
  dirs.append({'accuracy':float(a.mean()),'absolute_lower':lower(a),'gain_lower':lower(a-b),'null_lower':min(lower(a-v) for v in ns)})
 old={str(f):{'delta':float((old_after[f].mean(1)-v.mean(1)).mean()),'lower':lower(old_after[f].mean(1)-v.mean(1))} for f,v in old_before.items()}
 gain=lower(after.mean(1)-before.mean(1));joint=lower(after.mean(1));null=min(lower(after.mean(1)-v.mean(1)) for v in nulls)
 checks={'joint_gain':gain>.02,'joint_floor':joint>.52,'joint_null':null>.02,'each_direction':all(v['absolute_lower']>.50 and v['null_lower']>0 and v['gain_lower']>=-.03 for v in dirs),'old':all(v['lower']>=-.03 for v in old.values())}
 return {'accepted':all(checks.values()),'checks':checks,'gain_lower':gain,'joint_lower':joint,'null_lower':null,'directions':dirs,'old':old,'joint':float(after.mean())}
def corrupt(y,kind,r):
 y=y.copy()
 if kind=='flipped':return y^2
 if kind=='shuffled' or kind.startswith('null'):return np.array([r.permutation(v) for v in y])
 if kind=='noise30':
  flat=y.reshape(-1);ix=r.choice(len(flat),size=round(.3*len(flat)),replace=False);flat[ix]^=2
 return y
def train_candidate(parent,known,new_known,learned,seed,stage,family,method,kind,steps,progress):
 p=[a.copy() for a in parent];x,y=bank(seed,100+stage,family,64);x=mask(x,new_known);r=np.random.default_rng([seed,stage,78]);labels=corrupt(y,kind,np.random.default_rng([seed,stage,91, (0 if not kind.startswith('null') else int(kind[4:])+1)]));xx=x.reshape(-1,DIM);yy=labels.reshape(-1)
 # Match new example count. Partial uses same random marker/event schedule, but only direction 0.
 schedule=r.integers(len(yy),size=(steps,BATCH));schedule=(schedule//2)*2 if kind=='partial' else schedule
 replay=[]
 if method=='replay':
  for f in learned:
   a,b=bank(seed,400+stage,f,64);replay.append((mask(a,new_known).reshape(-1,DIM),b.reshape(-1)))
  rx=np.concatenate([a for a,b in replay]);ry=np.concatenate([b for a,b in replay]);rs=r.integers(len(ry),size=(steps,BATCH))
 free=sorted(set(new_known)-set(known)) if method=='freeze' else None
 for i,ix in enumerate(schedule):
  bx,by=xx[ix],yy[ix]
  if replay:bx=np.concatenate((bx,rx[rs[i]]));by=np.concatenate((by,ry[rs[i]]))
  loss=update(p,bx,by,free)
  if (i+1)%50==0 or i+1==steps:progress(i+1,steps,loss,len(bx)*(i+1))
 if free is not None and (not np.array_equal(p[0][known],parent[0][known]) or any(not np.array_equal(a,b) for a,b in zip(p[1:],parent[1:]))):raise RuntimeError('freeze violation')
 return p,steps*BATCH*(2 if replay else 1),hashlib.sha256(schedule.tobytes()).hexdigest()
def metrics(c):return {'joint':float(c.mean()),'dir0':float(c[:,::2].mean()),'dir1':float(c[:,1::2].mean()),'group_all':float(c.all(1).mean()),'groups':len(c)}
def choose(records):
 eligible=[r for r in records if r['decision']['accepted']]
 return max(eligible,key=lambda r:(r['decision']['joint_lower'],r['decision']['gain_lower'])) if eligible else None

def run(output,seeds=SEEDS,steps=STEPS,base_steps=BASE_STEPS,groups=GROUPS,methods=tuple(METHODS),stages=4,null_count=NULLS):
 if not 1<=stages<=4 or null_count<1:raise ValueError('bad config')
 start=time.monotonic();total=len(seeds)*(1+len(methods)*stages*(len(KINDS)+null_count));rep={'state':'running','version':'grow-learning-chain-1','display_name':'Öğrenmenin Zinciri','config':{'seeds':list(seeds),'steps':steps,'base_steps':base_steps,'groups':groups,'nulls':null_count,'methods':list(methods),'stages':stages,'planned_runs':total,'limitations':LIMIT},'runs':[],'parents':[],'chains':[],'actual_examples_completed':0};save(output,rep);idx=0
 def begin(arm,seed,**kw):
  nonlocal idx;idx+=1;emit('LAB_RUN',index=idx,total=total,arm=arm,seed=seed,**kw)
 def progress(i,n,loss,_=None):emit('LAB_PROGRESS',step=max(1,round(i*STEPS/n)),steps=STEPS,loss=loss)
 try:
  Path(output).parent.mkdir(parents=True,exist_ok=True)
  with tempfile.TemporaryDirectory(prefix='chain-snapshots-',dir=Path(output).parent) as td:
   root=Path(td)
   for seed in seeds:
    known=features_for([0]);base=initial(seed);x,y=bank(seed,1,0,128);x=mask(x,known).reshape(-1,DIM);y=y.reshape(-1);r=np.random.default_rng([seed,21]);begin('Temel Eğitim',seed)
    for i in range(base_steps):
     ix=r.integers(len(y),size=BATCH);loss=update(base,x[ix],y[ix]);rep['actual_examples_completed']+=BATCH
     if (i+1)%50==0 or i+1==base_steps:progress(i+1,base_steps,loss)
    basefile=root/f'{seed}-base.npz';write_snapshot(basefile,base,known,[0]);rep['parents'].append({'seed':seed,'hash':digest(basefile),'state_hash':state_hash(base,known,[0])});order=np.random.default_rng([seed,45]).permutation([1,2,3,4]).tolist()[:stages]
    for method in methods:
     folder=root/f'{seed}-{method}';folder.mkdir();active=folder/'active.npz';write_snapshot(active,base,known,[0]);pending=[];chain={'seed':seed,'method':method,'order':order,'stages':[]};rep['chains'].append(chain)
     for stage,family in enumerate(order,1):
      parent,old_known,learned=read_snapshot(active);ph=digest(active);ps=state_hash(parent,old_known,learned);new_learned=learned+[family];new_known=features_for(new_learned);g=bank(seed,200+stage,family,groups);ob={f:bank(seed,200+stage,f,groups) for f in learned};before=scores(parent,old_known,g);old_before={f:scores(parent,old_known,b) for f,b in ob.items()};before_path=folder/f'{stage}-before.npz';write_snapshot(before_path,parent,old_known,learned);controls=[];control_records=[];control_old=[];candidates=[];paths={}
      for kind in [f'null{j}' for j in range(null_count)]+list(KINDS):
       begin('Yeniden Eğitim Null' if kind.startswith('null') else METHODS[method],seed,stage=stage,family=family,candidate=kind)
       p,count,sh=train_candidate(parent,old_known,new_known,learned,seed,stage,family,method,kind,steps,progress);rep['actual_examples_completed']+=count;cp=folder/f'{stage}-{kind}.npz';ch=write_snapshot(cp,p,new_known,new_learned);q,k,l=read_snapshot(cp)
       if state_hash(q,k,l)!=state_hash(p,new_known,new_learned) or digest(active)!=ph or state_hash(parent,old_known,learned)!=ps:raise RuntimeError('transaction/roundtrip violation')
       after=scores(q,k,g);oa={f:scores(q,k,b) for f,b in ob.items()};record={'seed':seed,'method':method,'stage':stage,'family':family,'kind':kind,'parent_hash':ph,'child_hash':ch,'roundtrip_verified':True,'parent_unchanged_during_training':digest(active)==ph,'examples':count,'schedule_hash':sh,'gate_target':metrics(after),'gate_old':{str(f):metrics(a) for f,a in oa.items()},'final':{'groups':{'Yeni ders':{'exact':int(after.sum()),'total':after.size}}}};rep['runs'].append(record);paths[kind]=cp
       if kind.startswith('null'):controls.append(after);control_records.append(record);control_old.append(oa)
       else:record['decision']=gate(before,after,controls,old_before,oa);candidates.append(record)
      if len(controls)>1:
       for j,rec in enumerate(control_records):rec['null_leave_one_out_decision']=gate(before,controls[j],[v for k,v in enumerate(controls) if k!=j],old_before,control_old[j])
      # Candidates compared without source information; shuffled tie order independently of quality.
      perm=np.random.default_rng([seed,stage,991]).permutation(len(candidates));selected=choose([candidates[i] for i in perm]);
      if selected is not None:
       chosen=paths[selected['kind']];expected=digest(chosen);os.replace(chosen,active)
       if digest(active)!=expected:raise RuntimeError('commit bytes differ')
       # Keep a separate exact audit copy after commit; no audit read yet.
       paths[selected['kind']]=folder/f'{stage}-selected.npz';paths[selected['kind']].write_bytes(active.read_bytes())
      else:expected=ph
      if digest(active)!=expected:raise RuntimeError('rollback bytes differ')
      finalp,finalk,finall=read_snapshot(active);expected_learned=new_learned if selected else learned
      if finall!=expected_learned or finalk!=features_for(expected_learned):raise RuntimeError('commit metadata mismatch')
      after_path=folder/f'{stage}-after.npz';after_path.write_bytes(active.read_bytes());
      for rec in candidates:rec['selected']=rec is selected
      stage_rec={'stage':stage,'family':family,'selected_kind':selected['kind'] if selected else None,'before_hash':ph,'after_hash':digest(active),'expected_hash':expected,'transaction_verified':digest(active)==expected,'known_features':finalk,'learned_families':finall,'gate_before':metrics(before),'accepted_candidates':[r['kind'] for r in candidates if r['decision']['accepted']]};chain['stages'].append(stage_rec);pending.append((stage,family,before_path,after_path,paths,stage_rec,candidates))
      emit('LAB_ELI5',text=f'{METHODS[method]} · ders {stage}: '+('aday kaydedildi.' if selected else 'adaylar reddedildi; önceki dosya korundu.'));save(output,rep);emit('LAB_SAVED')
     # All decisions in this chain fixed before audit data are generated/read.
     for stage,family,bp,ap,paths,sr,candidates in pending:
      p,k,l=read_snapshot(bp);q,kk,ll=read_snapshot(ap);target=bank(seed,600+stage,family,groups,True);oldbanks={f:bank(seed,600+stage,f,groups,True) for f in l};b=scores(p,k,target);a=scores(q,kk,target);sr['audit_before']=metrics(b);sr['audit_after']=metrics(a);sr['audit_old_delta']={str(f):float(scores(q,kk,v).mean()-scores(p,k,v).mean()) for f,v in oldbanks.items()}
      for rec in candidates:
       cp,ck,cl=read_snapshot(paths[rec['kind']]);rec['audit_target']=metrics(scores(cp,ck,target));rec['audit_old_delta']={str(f):float(scores(cp,ck,v).mean()-scores(p,k,v).mean()) for f,v in oldbanks.items()}
     p,k,l=read_snapshot(active);chain['final_hash']=digest(active);chain['final_learned']=l;chain['final_audit']={str(f):metrics(scores(p,k,bank(seed,900,f,groups,True))) for f in FAMILIES};chain['base_audit_delta']=chain['final_audit']['0']['joint']-metrics(scores(base,known,bank(seed,900,0,groups,True)))['joint'];chain['retention_from_commit']={}
     for stage,family,bp,ap,paths,sr,candidates in pending:
      if sr['selected_kind'] is not None:
       pp,pk,pl=read_snapshot(ap);bb=bank(seed,900,family,groups,True);chain['retention_from_commit'][str(family)]=chain['final_audit'][str(family)]['joint']-metrics(scores(pp,pk,bb))['joint']
     save(output,rep)
   summary={}
   for method in methods:
    rr=[r for r in rep['runs'] if r['method']==method and 'decision' in r];cc=[c for c in rep['chains'] if c['method']==method];summary[method]={'candidate_accept':{kind:{'accepted':sum(r['decision']['accepted'] for r in rr if r['kind']==kind),'selected':sum(r['selected'] for r in rr if r['kind']==kind),'total':sum(r['kind']==kind for r in rr)} for kind in KINDS},'null_leave_one_out':{'accepted':sum(r['null_leave_one_out_decision']['accepted'] for r in rep['runs'] if r['method']==method and 'null_leave_one_out_decision' in r),'total':sum(r['method']==method and 'null_leave_one_out_decision' in r for r in rep['runs'])},'transactions':sum(len(c['stages']) for c in cc),'commits':sum(s['selected_kind'] is not None for c in cc for s in c['stages']),'audit_regressions':sum(min(s['audit_old_delta'].values())<-.03 for c in cc for s in c['stages'] if s['selected_kind'] is not None),'mean_base_delta':float(np.mean([c['base_audit_delta'] for c in cc])),'mean_final_all_families':float(np.mean([v['joint'] for c in cc for v in c['final_audit'].values()])), 'by_family':{str(f):{'clean_audit_joint':float(np.mean([r['audit_target']['joint'] for r in rr if r['family']==f and r['kind']=='clean'])),'clean_audit_dir1':float(np.mean([r['audit_target']['dir1'] for r in rr if r['family']==f and r['kind']=='clean']))} for f in sorted({r['family'] for r in rr})}}
   rep.update(state='complete',summary=summary,completed_runs=idx,failed_runs=0,seconds=time.monotonic()-start);save(output,rep);emit('LAB_SAVED');return rep
 except Exception as e:rep.update(state='error',error=str(e),traceback=traceback.format_exc(),completed_runs=idx);save(output,rep);raise
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('model',nargs='?',default='fresh');p.add_argument('--steps',type=int,default=STEPS);p.add_argument('--output',required=True);a=p.parse_args();
 if a.steps!=STEPS:raise ValueError('manifest steps mismatch')
 run(a.output)
