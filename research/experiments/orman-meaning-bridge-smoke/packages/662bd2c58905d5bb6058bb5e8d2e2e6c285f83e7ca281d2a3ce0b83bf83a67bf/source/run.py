"""Controlled transfer smoke. No Collect or Brain access. NumPy only."""
import os
for k in ('OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='1'
import argparse, hashlib, itertools, json, math, tempfile, time
from pathlib import Path
import numpy as np
STEPS=800; BATCH=32; DIM=512; WIDTH=64; SEEDS=(7201,7202,7203)
ARMS=('scratch','concept_first','shuffled_first','mixed','text_budget_matched')
TOTAL=len(ARMS)*len(SEEDS)
# Explicitly reviewed small author-generated Turkish grammar; no role inputs at inference.
NAMES={'Deniz':'e','Ece':'ye','Bora':'ya','Selin':'e','Can':'a','Duru':'ya','Mert':'e','Ada':'ya'}
NOVEL={'Sema':'ya','Kerem':'e','Ozan':'a','İpek':'e','Mina':'ya','Umut':'a'}
VERBS=(('verdi','vermedi'),('gönderdi','göndermedi'))
NOVEL_VERBS=(('iletti','iletmedi'),)
LIMIT=('Yazar tarafından oluşturulmuş dar Türkçe şablonları; bağımsız doğal dil paneli değil. '
       'Kavramsal ön eğitim yeni bir yapay gösterimdir; eski Lab ağırlıkları veya mimarisi aktarılmıyor. '
       'Çıktı ilk/ikinci kişi sırasına göre kaynak rolü ve olumlu/olumsuz eylem; serbest varlık çıkarımı veya gerçek dünya doğruluğu değil. '
       'Ortak görev ve sıralı girdi temsili tasarım gereği verilmiş; aktarım başarısızlığı tüm kavramsal öğrenmeyi çürütmez. '
       'Seed tekrarları aynı veri üzerinde; smoke sonuçları model seçimi veya Brain kabulü değildir.')
def emit(k,**v): print(k+' '+json.dumps(v,ensure_ascii=False,allow_nan=False),flush=True)
def save(path,obj):
 p=Path(path);p.parent.mkdir(parents=True,exist_ok=True);fd,tmp=tempfile.mkstemp(prefix='.bridge-',dir=p.parent)
 try:
  with os.fdopen(fd,'w',encoding='utf8') as f:json.dump(obj,f,ensure_ascii=False,allow_nan=False,indent=2)
  os.replace(tmp,p)
 finally:Path(tmp).unlink(missing_ok=True)
def stable(obj):return hashlib.sha256(json.dumps(obj,ensure_ascii=False,sort_keys=True).encode()).hexdigest()
def turkish(names,pairs,verbs,conditions):
 rows=[]
 for a,b in pairs:
  for source,recipient in ((a,b),(b,a)):
   for pos,neg in conditions:
    for v in verbs:
     target=recipient+"'"+names[recipient];words=[source,target] if pos==0 else [target,source]
     rows.append(dict(text=' '.join(words+[v[neg]])+'.',y=[pos,neg],pair=sorted((a,b))))
 return rows
CONDS=list(itertools.product(range(2),repeat=2)); TRAIN_CONDS=[x for x in CONDS if x!=(1,1)]
def dataset():
 pairs=list(itertools.combinations(NAMES,2));held=[p for i,p in enumerate(pairs) if i%4==0];train=[p for p in pairs if p not in held]
 out={'train':turkish(NAMES,train,VERBS,TRAIN_CONDS),
      'held_pair':turkish(NAMES,held,VERBS,CONDS),
      'composition':turkish(NAMES,train,VERBS,[(1,1)]),
      'new_names':turkish(NOVEL,list(itertools.combinations(NOVEL,2)),VERBS,CONDS),
      'new_verb':turkish(NAMES,held,NOVEL_VERBS,CONDS),
      'combined':turkish(NOVEL,list(itertools.combinations(NOVEL,2)),NOVEL_VERBS,CONDS)}
 # Concept symbols have no Turkish morphemes, names or predicate words. Same two semantic heads.
 concepts=[]
 for a,b in itertools.combinations([f'qx{i}' for i in range(8)],2):
  for source,recipient in ((a,b),(b,a)):
   for pos,neg in CONDS:
    for v in (('zup','wok'),('gex','nuf')):
     s=source+'~';t=recipient+'#';words=[s,t] if pos==0 else [t,s]
     concepts.append(dict(text=' '.join(words+[v[neg]])+'.',y=[pos,neg],pair=sorted((a,b))))
 out['concept']=concepts
 seen=set()
 for name,rows in out.items():
  texts={x['text'] for x in rows}
  assert len(texts)==len(rows) and not seen&texts, name
  seen|=texts
 return out

def bucket(s):return int.from_bytes(hashlib.blake2b(s.encode(),digest_size=8).digest(),'little')%DIM
def features(rows):
 x=np.zeros((len(rows),DIM),np.float32)
 for i,r in enumerate(rows):
  words=r['text'].translate(str.maketrans({'I':'ı','İ':'i'})).lower().rstrip('.').split()
  for j,w in enumerate(words):
   z='^'+w+'$'; keys=[f'{j}:word:{w}']
   keys += [f'{j}:gram:{z[k:k+n]}' for n in (1,2,3) for k in range(len(z)-n+1)]
   for key in keys:x[i,bucket(key)]+=1
  x[i]/=max(1.,float(np.linalg.norm(x[i])))
 return x,np.array([r['y'] for r in rows],dtype=np.int64)

def score(y,p,rows=None):
 hit=y==p;both=hit.all(axis=1); n=len(y)
 groups={}
 for a,b in CONDS:
  mask=(y[:,0]==a)&(y[:,1]==b)
  if mask.any():groups[f'{a},{b}']={'exact':int(both[mask].sum()),'total':int(mask.sum())}
 contrast={}
 if rows is not None:
  # Full four-way counterfactual set: same source/recipient and lexeme; all variants correct.
  sets={}
  for i,r in enumerate(rows):
   words=r['text'].rstrip('.').split();pos,neg=r['y'];source=words[pos];recipient=words[1-pos]
   verb=words[2];lemma=next((v[0] for v in VERBS+NOVEL_VERBS+ (('zup','wok'),('gex','nuf')) if verb in v),verb)
   sets.setdefault((source,recipient,lemma),[]).append(i)
  full=[ids for ids in sets.values() if len(ids)==4 and {tuple(y[i]) for i in ids}==set(CONDS)]
  contrast={'complete_sets':len(full),'all_four_correct':sum(bool(both[ids].all()) for ids in full)}
 return {'contrast':contrast,'total':n,'exact':int(both.sum()),'accuracy':float(both.mean()),'role_correct':int(hit[:,0].sum()),'polarity_correct':int(hit[:,1].sum()),'groups':groups,'macro_condition_accuracy':float(np.mean([g['exact']/g['total'] for g in groups.values()]))}

def train(arm,seed,steps,banks,data):
 rng=np.random.default_rng(seed); half=steps//2
 p=[(rng.standard_normal((DIM,WIDTH))*math.sqrt(2/DIM)).astype('f'),np.zeros(WIDTH,'f'),(rng.standard_normal((WIDTH,4))*math.sqrt(2/WIDTH)).astype('f'),np.zeros(4,'f')]
 m=[np.zeros_like(a) for a in p];v=[np.zeros_like(a) for a in p];t=0
 cx,cy=banks['concept'];tx,ty=banks['train']
 # Separate RNG streams; Turkish batches identical at equal language exposure across arms.
 cr=np.random.default_rng(seed+10000);tr=np.random.default_rng(seed+20000);sr=np.random.default_rng(seed+30000)
 shuffled=cy[sr.permutation(len(cy))] # joint labels permuted, exact class balance preserved
 counts={'concept':0,'turkish':0};last_loss=None;checkpoint=None
 def predict(x):return (np.maximum(x@p[0]+p[1],0)@p[2]+p[3]).reshape(-1,2,2).argmax(axis=2)
 for step in range(1,steps+1):
  if arm=='scratch' and step<=half:
   if step==half:emit('LAB_PROGRESS',step=step,steps=steps,loss=None,diagnostic=True)
   continue
  use_concept=(arm in ('concept_first','shuffled_first') and step<=half) or (arm=='mixed' and step%2==1)
  x,y,r=(cx,shuffled if arm=='shuffled_first' else cy,cr) if use_concept else (tx,ty,tr)
  counts['concept' if use_concept else 'turkish']+=1
  ids=r.integers(len(y),size=BATCH);xx=x[ids];yy=y[ids];h0=xx@p[0]+p[1];h=np.maximum(h0,0);z=(h@p[2]+p[3]).reshape(-1,2,2);z-=z.max(axis=2,keepdims=True);pr=np.exp(z);pr/=pr.sum(axis=2,keepdims=True)
  ii=np.arange(BATCH)[:,None];jj=np.arange(2)[None,:];last_loss=-float(np.log(np.maximum(pr[ii,jj,yy],1e-30)).mean());pr[ii,jj,yy]-=1;dz=pr.reshape(-1,4)/(2*BATCH);dh=(dz@p[2].T)*(h0>0);g=[xx.T@dh,dh.sum(axis=0),h.T@dz,dz.sum(axis=0)]
  t+=1
  for j in range(4):
   m[j]=.9*m[j]+.1*g[j];v[j]=.999*v[j]+.001*g[j]**2;p[j]-=.003*(m[j]/(1-.9**t))/(np.sqrt(v[j]/(1-.999**t))+1e-8)
  if step==half:
   checkpoint={'concept':score(cy,predict(cx)),'turkish_train':score(ty,predict(tx))}
   # Reset optimizer state at phase boundary for all arms except continuous mixed.
   if arm!='mixed':m=[np.zeros_like(a) for a in p];v=[np.zeros_like(a) for a in p];t=0
  if step%max(1,steps//8)==0 or step==steps:emit('LAB_PROGRESS',step=step,steps=steps,loss=last_loss)
 if not all(np.isfinite(a).all() for a in p):raise ValueError('Nonfinite weights')
 results={name:score(y,predict(x),data[name]) for name,(x,y) in banks.items()}
 return dict(metrics=results,checkpoint=checkpoint,updates=counts,examples=BATCH*sum(counts.values()),parameters=sum(a.size for a in p))

def run(output,steps=STEPS):
 if steps<2 or steps%2:raise ValueError('Even steps required')
 start=time.monotonic();data=dataset();banks={k:features(v) for k,v in data.items()}
 report=dict(state='running',display_name='Anlam Köprüsü · İlk Geçiş',version='meaning-bridge-smoke-1',config=dict(steps=steps,batch=BATCH,seeds=SEEDS,arms=ARMS,dim=DIM,width=WIDTH,limitations=LIMIT,planned_runs=TOTAL),dataset={k:{'count':len(v),'sha256':stable(v),'conditions':{f'{a},{b}':sum(x['y']==[a,b] for x in v) for a,b in CONDS},'sample':v[:2]} for k,v in data.items()},brain_writes=0,collect_reads=0,collect_writes=0,runs=[],failed_runs=0,actual_examples_completed=0)
 save(output,report);emit('LAB_ELI5',text='Kavramsal örneklerle Türkçe cümleler arasında rol ve olumsuzluk aktarımını sınayacağız; gerçek Collect verisi kullanılmıyor.')
 for i,(seed,arm) in enumerate(itertools.product(SEEDS,ARMS),1):
  emit('LAB_RUN',index=i,total=TOTAL,arm=arm,seed=seed);t0=time.monotonic()
  try:
   result=train(arm,seed,steps,banks,data);held=result['metrics']['held_pair'];comp=result['metrics']['composition']
   row=dict(arm=arm,seed=seed,status='complete',**result,tests={'near':{'groups':{'all':{'exact':held['exact'],'total':held['total']}}},'novel':{'groups':{'all':{'exact':comp['exact'],'total':comp['total']}}}})
  except Exception as e:
   row=dict(arm=arm,seed=seed,status='failed',error=f'{type(e).__name__}: {e}',examples=0);report['failed_runs']+=1;emit('LAB_PROGRESS',step=steps,steps=steps,loss=None)
  row['seconds']=time.monotonic()-t0;report['runs'].append(row);report['actual_examples_completed']+=row['examples'];report['completed_runs']=i;save(output,report);emit('LAB_SAVED')
 summary={}
 for arm in ARMS:
  rows=[r for r in report['runs'] if r['arm']==arm and r['status']=='complete']
  if rows:summary[arm]={k:{'mean_exact':float(np.mean([r['metrics'][k]['accuracy'] for r in rows])),'mean_role':float(np.mean([r['metrics'][k]['role_correct']/r['metrics'][k]['total'] for r in rows])),'mean_polarity':float(np.mean([r['metrics'][k]['polarity_correct']/r['metrics'][k]['total'] for r in rows])),'seed_exact':[r['metrics'][k]['accuracy'] for r in rows]} for k in banks}
 paired={}
 for k in ('held_pair','composition','new_names','new_verb','combined'):
  by={(r['arm'],r['seed']):r['metrics'][k]['accuracy'] for r in report['runs'] if r['status']=='complete'}
  paired[k]={f'{a}_minus_{b}':[by[a,s]-by[b,s] for s in SEEDS if (a,s) in by and (b,s) in by] for a,b in [('concept_first','scratch'),('concept_first','shuffled_first'),('concept_first','text_budget_matched'),('mixed','scratch'),('mixed','text_budget_matched')]}
 report.update(state='complete',summary=summary,paired_deltas=paired,seconds=time.monotonic()-start,status_note='partial' if report['failed_runs'] else 'all_runs_complete');save(output,report);emit('LAB_SAVED');return report
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('model',choices=['fresh']);p.add_argument('--steps',type=int,default=STEPS);p.add_argument('--output',required=True);a=p.parse_args()
 if a.steps!=STEPS:raise SystemExit('Manifest bütçesi uyuşmuyor')
 run(a.output,a.steps)
