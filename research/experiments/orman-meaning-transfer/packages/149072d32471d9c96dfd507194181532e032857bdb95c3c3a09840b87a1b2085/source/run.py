"""Transfer controls: fixed predeclared design; no access to Collect or Brain."""
import bridge_base as b
import argparse, hashlib, itertools, json, math, re, time
from pathlib import Path
import numpy as np
from collections import defaultdict
STEPS=800; SEEDS=(8101,8102,8103,8104,8105); FOLDS=tuple(b.CONDS)
ARMS=('scratch','text_budget_matched','concept_first','shuffled_first','concept_reset','shuffled_reset','mixed','shuffled_mixed')
TOTAL=len(SEEDS)*len(FOLDS)*len(ARMS)
NAMES={'Deniz':'e','Bora':'ya','Selin':'e','Can':'a','Duru':'ya','Ada':'ya','Barış':'a','Ceren':'e'}
NOVEL={'Sema':'ya','Mina':'ya','Umut':'a','Ayhan':'a','İdil':'e','Lale':'ye'}
ROOT=Path(__file__).resolve().parent
PRIMARY=set(range(1,19))|set(range(23,28))|{31,35,36}
SPECIAL={28,29,32,33,34}; DEBT=set(range(19,23))
LIMIT='Dar iki kişi görevi: yapan ve hedeflenen alıcı aynı olayın katılımcıları; olumsuz olayda gerçekleşen aktarım iddia edilmez. Kavramsal veride ortak iki çıktı ve konumlu özellikler tasarım gereği var. Dış panel tasarımcı tarafından görüldü, model eğitimine girmez; küçük, bağlamları model görmez, bağımsız insan doğrulaması yok; yeni bir nihai kör sınav gerekir. 5 seed ve 4 kat aynı paneli yeniden ölçer, bağımsız 20 dil örneklemi değildir. Kurallı kontrol dar şema içindir. Sınır örnekleri mevcut iki çıktı ile temsil edilemez. Sonuçlar genel Türkçe anlama veya Brain kabulü değildir.'

def table(name):
 lines=(ROOT/name).read_text(encoding='utf8').splitlines();return [list(map(str.strip,x.split('|'))) for x in lines[1:] if x.strip()]
def panel():
 inp=table('panel_inputs.txt');key=table('panel_key.txt');assert len(inp)==len(key)==48
 banks=defaultdict(list); audit=[]
 for a,k in zip(inp,key):
  assert len(a)==4 and len(k)==7 and a[:2]==k[:2]
  sid,g,text,context=a;num=int(sid[1:]);actor,recipient,pol=k[2:5]
  group='primary' if num in PRIMARY else 'special' if num in SPECIAL else 'debt' if num in DEBT else 'quarantine' if num==44 else 'boundary'
  audit.append(dict(id=sid,group=g,category=group,text=text,context=context,original_key=k[2:]))
  if group in ('primary','special','debt'):
   # Gold names used ONLY to convert label to first/second person mention, never passed to feature extractor.
   ma=re.search(r'(?<!\w)'+re.escape(actor)+r'(?!\w)',text); mr=re.search(r'(?<!\w)'+re.escape(recipient)+r'(?!\w)',text)
   assert ma and mr and actor!=recipient and pol in ('olumlu','olumsuz'),sid
   y=[int(ma.start()>mr.start()),int(pol=='olumsuz')]
   banks['panel_'+group].append(dict(text=text,y=y,id=sid,group=g))
 assert set(x['id'] for x in audit)=={f'S{i:02}' for i in range(1,49)}
 return dict(banks),audit

def dataset(held):
 pairs=list(itertools.combinations(NAMES,2));test=[p for i,p in enumerate(pairs) if i%4==0];train=[p for p in pairs if p not in test];conds=[x for x in FOLDS if x!=held]
 data={'train':b.turkish(NAMES,train,b.VERBS,conds),'held_pair':b.turkish(NAMES,test,b.VERBS,FOLDS),'composition':b.turkish(NAMES,train,b.VERBS,[held]),'new_names':b.turkish(NOVEL,list(itertools.combinations(NOVEL,2)),b.VERBS,FOLDS),'new_verb':b.turkish(NAMES,test,b.NOVEL_VERBS,FOLDS),'combined':b.turkish(NOVEL,list(itertools.combinations(NOVEL,2)),b.NOVEL_VERBS,FOLDS),'concept':b.dataset()['concept']}
 seen=set()
 for n,rows in data.items():
  texts={r['text'] for r in rows};assert len(texts)==len(rows) and not seen&texts,n;seen|=texts
 return data

def panel_score(y,p,rows):
 result=b.score(y,p);hit=(y==p).all(axis=1);groups=defaultdict(list)
 for i,r in enumerate(rows):groups[r['group']].append(i)
 result['group_all']={'total':len(groups),'correct':sum(bool(hit[v].all()) for v in groups.values()),'details':{k:{'correct':int(hit[v].sum()),'total':len(v)} for k,v in groups.items()}}
 result['predictions']=[{'id':r['id'],'expected':y[i].tolist(),'predicted':p[i].tolist(),'exact':bool(hit[i])} for i,r in enumerate(rows)]
 return result

def rule(rows):
 out=[]
 for r in rows:
  s=r['text']; names=list(re.finditer(r"\b[A-ZÇĞİÖŞÜ][a-zçğıöşü]+(?:'[a-zçğıöşü]+)?",s));# role cue only; sentence-start ordinary words may be capitalized
  # -A marked proper noun gives directed target, other person assumed actor. Do not look at key.
  targets=[m for m in names if re.search(r"'(?:y?[ae])$",m.group())]
  if len(targets)==1:
   # No parsing of sentence-initial verbs or adverbs; intentionally shallow.
   idx=names.index(targets[0]);actor=int(idx==0)
  else:actor=0
  lower=s.translate(str.maketrans({'I':'ı','İ':'i'})).lower();neg=int(bool(re.search(r'm[ae]d[ıiuü]\b',lower)))
  out.append([actor,neg])
 return np.array(out,dtype=np.int64)

def train(arm,seed,steps,banks,data):
 rng=np.random.default_rng(seed);half=steps//2; D=b.DIM;W=b.WIDTH;B=b.BATCH
 p=[(rng.standard_normal((D,W))*math.sqrt(2/D)).astype('f'),np.zeros(W,'f'),(rng.standard_normal((W,4))*math.sqrt(2/W)).astype('f'),np.zeros(4,'f')]
 init_head=[a.copy() for a in p[2:]]; m=[np.zeros_like(a) for a in p];v=[np.zeros_like(a) for a in p];t=0
 cx,cy=banks['concept'];tx,ty=banks['train'];cr=np.random.default_rng(seed+10000);tr=np.random.default_rng(seed+20000);sr=np.random.default_rng(seed+30000);shuffled=cy[sr.permutation(len(cy))]
 counts={'concept':0,'turkish':0};reset=None
 def predict(x):return (np.maximum(x@p[0]+p[1],0)@p[2]+p[3]).reshape(-1,2,2).argmax(axis=2)
 for step in range(1,steps+1):
  if arm=='scratch' and step<=half:
   if step==half:b.emit('LAB_PROGRESS',step=step,steps=steps,loss=None,diagnostic=True)
   continue
  use_c=(arm in ('concept_first','shuffled_first','concept_reset','shuffled_reset') and step<=half) or (arm in ('mixed','shuffled_mixed') and step%2==1)
  x,y,r=(cx,shuffled if arm.startswith('shuffled') else cy,cr) if use_c else (tx,ty,tr)
  counts['concept' if use_c else 'turkish']+=1
  ids=r.integers(len(y),size=B);xx=x[ids];yy=y[ids];h0=xx@p[0]+p[1];h=np.maximum(h0,0);z=(h@p[2]+p[3]).reshape(-1,2,2);z-=z.max(axis=2,keepdims=True);pr=np.exp(z);pr/=pr.sum(axis=2,keepdims=True)
  ii=np.arange(B)[:,None];jj=np.arange(2)[None,:];loss=-float(np.log(np.maximum(pr[ii,jj,yy],1e-30)).mean());pr[ii,jj,yy]-=1;dz=pr.reshape(-1,4)/(2*B);dh=(dz@p[2].T)*(h0>0);g=[xx.T@dh,dh.sum(axis=0),h.T@dz,dz.sum(axis=0)]
  t+=1
  for j in range(4):
   m[j]=.9*m[j]+.1*g[j];v[j]=.999*v[j]+.001*g[j]**2;p[j]-=.003*(m[j]/(1-.9**t))/(np.sqrt(v[j]/(1-.999**t))+1e-8)
  if step==half:
   if arm.endswith('_reset'):
    before=[a.copy() for a in p];p[2:]=[a.copy() for a in init_head];reset={'encoder_unchanged':all(np.array_equal(a,q) for a,q in zip(before[:2],p[:2])),'head_is_initial':all(np.array_equal(a,q) for a,q in zip(init_head,p[2:])),'head_changed':any(not np.array_equal(a,q) for a,q in zip(before[2:],p[2:]))}
   # All active arms restart optimizer at the same phase boundary, including mixed and text-budget control.
   m=[np.zeros_like(a) for a in p];v=[np.zeros_like(a) for a in p];t=0
  if step%max(1,steps//4)==0 or step==steps:b.emit('LAB_PROGRESS',step=step,steps=steps,loss=loss)
 assert all(np.isfinite(a).all() for a in p)
 metrics={}
 for name,(x,y) in banks.items():
  pred=predict(x);metrics[name]=panel_score(y,pred,data[name]) if name.startswith('panel_') else b.score(y,pred,data[name])
 return dict(metrics=metrics,updates=counts,examples=B*sum(counts.values()),head_reset=reset,parameters=sum(a.size for a in p))

def run(output,steps=STEPS,seeds=SEEDS,folds=FOLDS):
 start=time.monotonic();pan,audit=panel();total=len(seeds)*len(folds)*len(ARMS)
 report=dict(state='running',display_name='Anlamın Taşınması Operasyonu',version='meaning-transfer-1',config=dict(steps=steps,batch=b.BATCH,seeds=seeds,folds=folds,arms=ARMS,planned_runs=total,limitations=LIMIT),panel_audit=audit,panel_hashes={n:hashlib.sha256((ROOT/n).read_bytes()).hexdigest() for n in ('panel_inputs.txt','panel_key.txt','advisor_notes.txt')},panel_baseline={},datasets={},runs=[],failed_runs=0,collect_reads=0,collect_writes=0,brain_writes=0,actual_examples_completed=0)
 for n,rows in pan.items():
  _,y=b.features(rows);report['panel_baseline'][n]=panel_score(y,rule(rows),rows)
 b.save(output,report);b.emit('LAB_ELI5',text='Kavramsal bilgi çıktı katmanından mı, öğrenilen temsilden mi geliyor? Dört saklı birleşim, sekiz yöntem ve dış Türkçe paneli. Collect kapalı.')
 i=0
 for fold in folds:
  data=dataset(fold); traintexts={r['text'] for r in data['train']+data['concept']}; assert not any(r['text'] in traintexts for rows in pan.values() for r in rows)
  data.update(pan);banks={k:b.features(v) for k,v in data.items()};foldid=','.join(map(str,fold))
  report['datasets'][foldid]={k:{'count':len(v),'sha256':b.stable(v),'conditions':{str(c):sum(r['y']==list(c) for r in v) for c in FOLDS}} for k,v in data.items()}
  report['datasets'][foldid]['rule_baseline']={k:b.score(y,rule(data[k]),data[k]) for k,(x,y) in banks.items() if k not in ('concept',) and not k.startswith('panel_')}
  for seed,arm in itertools.product(seeds,ARMS):
   i+=1;t0=time.monotonic();b.emit('LAB_RUN',index=i,total=total,arm=arm,seed=seed,fold=foldid)
   try:
    result=train(arm,seed,steps,banks,data);m=result['metrics'];row=dict(status='complete',**result,tests={k:{'groups':{'all':{'exact':m[n]['exact'],'total':m[n]['total']}}} for k,n in [('near','held_pair'),('novel','composition')]})
   except Exception as e:
    row=dict(status='failed',error=f'{type(e).__name__}: {e}',examples=0);report['failed_runs']+=1;b.emit('LAB_PROGRESS',step=steps,steps=steps,loss=None)
   row.update(arm=arm,seed=seed,fold=foldid,seconds=time.monotonic()-t0);report['runs'].append(row);report['actual_examples_completed']+=row['examples'];report['completed_runs']=i;b.save(output,report);b.emit('LAB_SAVED')
 summary={};paired={};keys=list(data)
 comparisons=[('concept_first','shuffled_first'),('concept_first','text_budget_matched'),('concept_reset','shuffled_reset'),('concept_reset','scratch'),('mixed','shuffled_mixed'),('mixed','text_budget_matched'),('concept_first','concept_reset')]
 for arm in ARMS:
  rr=[r for r in report['runs'] if r['arm']==arm and r['status']=='complete'];summary[arm]={}
  if not rr:continue
  for k in keys:
   ms=[r['metrics'][k] for r in rr];summary[arm][k]=dict(mean_exact=float(np.mean([m['accuracy'] for m in ms])),mean_role=float(np.mean([m['role_correct']/m['total'] for m in ms])),mean_polarity=float(np.mean([m['polarity_correct']/m['total'] for m in ms])),fold_means={f:float(np.mean([r['metrics'][k]['accuracy'] for r in rr if r['fold']==f])) for f in {r['fold'] for r in rr}},n_runs=len(rr))
 for k in keys:
  by={(r['arm'],r['fold'],r['seed']):r['metrics'][k]['accuracy'] for r in report['runs'] if r['status']=='complete'};paired[k]={}
  for a,c in comparisons:
   ds=[{'fold':f,'seed':s,'delta':by[a,f,s]-by[c,f,s]} for f in report['datasets'] for s in seeds if (a,f,s) in by and (c,f,s) in by];paired[k][a+'_minus_'+c]={'pairs':ds,'mean_delta':float(np.mean([d['delta'] for d in ds])) if ds else None,'wins':sum(d['delta']>0 for d in ds),'ties':sum(d['delta']==0 for d in ds)}
 report.update(state='complete',summary=summary,paired_deltas=paired,seconds=time.monotonic()-start,status_note='partial' if report['failed_runs'] else 'all_runs_complete');b.save(output,report);b.emit('LAB_SAVED');return report
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('model',choices=['fresh']);p.add_argument('--steps',type=int,default=STEPS);p.add_argument('--output',required=True);a=p.parse_args();assert a.steps==STEPS;run(a.output,a.steps)
