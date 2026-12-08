import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):os.environ[key]='1'
import argparse,hashlib,json,re,time,traceback
from collections import defaultdict,Counter
from pathlib import Path
import numpy as np
import world as w
SEEDS=tuple(range(301,311)); STEPS=400; BATCH=32; NULLS=5; WIDTH=32
ARMS=[('linear_plain','Doğrusal Düz','plain',False),('linear_ordered','Doğrusal Sıralı','ordered',False),('mlp_plain','MLP Düz','plain',True),('mlp_ordered','MLP Sıralı','ordered',True)]
LIMIT='Elle hazırlanmış kontrollü iki açık ilişki; doğal Türkçe, örtük anlam, koşul ve kaynak doğrulaması ölçülmez. Olay ve kip/yön dengeli, ama anlamsal uygunluk bağımsız uzman tarafından doğrulanmadı. Yeni ifade aileleri iki adet; bağımsız kör panel değil, bu deney için önceden dondurulmuş geliştirme panelidir. Sözcük/alt-sözcük örtüşmesi mümkündür. Model girdisinde altın bağlaç, olay konumu, kip veya sınıf yok; sözlük referansı yalnızca eğitimde etiketlenmiş bağlaç listesini bilir. Tam sözlük tüm kollarda OOV atar; parametre sayıları eşit değildir. Null sahne içi birleşik etiket permütasyonu ve gerçek yeniden eğitimdir; aynı veri, başlangıç ve eğitim sırası kullanılır. Güven aralıkları seed ve olay yeniden örneklemesine koşulludur; iki yeni ifade ailesine genellenmez. Collect değişmez.'
def save(p,d):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix('.tmp');t.write_text(json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False));os.replace(t,p)
def emit(k,**v):print(k+' '+json.dumps(v,ensure_ascii=False,allow_nan=False),flush=True)
def features(s,mode):
 ts=re.findall(r'\w+',w.lower(s));f=Counter()
 for i,t in enumerate(ts):
  f['w:'+t]+=1
  for n in (1,2,3):
   for j in range(len(t)-n+1):f['g:'+t[j:j+n]]+=.35
  if mode=='ordered':
   f[f'pos:{min(i,3)}:{t}']+=.6;f[f'end:{min(len(ts)-1-i,3)}:{t}']+=.6
   if i:f['pair:'+ts[i-1]+' '+t]+=.8;f['suffixpair:'+ts[i-1][-3:]+' '+t[-3:]]+=.35
 return f
class Encoder:
 def __init__(self,rows,mode):
  self.mode=mode;self.vocab={k:i for i,k in enumerate(sorted({k for r in rows for k in features(r['text'],mode)}))}
 def pack(self,rows):
  x=np.zeros((len(rows),len(self.vocab)),np.float32)
  for i,r in enumerate(rows):
   for k,v in features(r['text'],self.mode).items():
    if k in self.vocab:x[i,self.vocab[k]]=v
  x/=np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-8)
  return x

def yof(rows):return np.array([r['label'] for r in rows],int)
def groups(rows,key):
 d=defaultdict(list)
 for i,r in enumerate(rows):d[r[key]].append(i)
 return d

def permute(rows,y,seed,j):
 r=np.random.default_rng([seed,j,812]);z=y.copy()
 for ix in groups(rows,'scene').values():z[ix]=r.permutation(y[ix])
 return z

def initial(d,seed,mlp):
 r=np.random.default_rng([seed,34]);return [r.normal(0,.08,(d,WIDTH)).astype('f'),np.zeros(WIDTH,'f'),r.normal(0,.08,(WIDTH,4)).astype('f'),np.zeros(4,'f')] if mlp else [np.zeros((d,4),'f'),np.zeros(4,'f')]
def forward(p,x):return np.tanh(x@p[0]+p[1])@p[2]+p[3] if len(p)==4 else x@p[0]+p[1]
def update(p,x,y):
 h=np.tanh(x@p[0]+p[1]) if len(p)==4 else x
 z=h@p[-2]+p[-1];z-=z.max(1,keepdims=True);q=np.exp(z);q/=q.sum(1,keepdims=True);loss=float(-np.log(np.maximum(q[np.arange(len(y)),y],1e-20)).mean());q[np.arange(len(y)),y]-=1;q/=len(y)
 if len(p)==4:
  g=(q@p[2].T)*(1-h*h);p[0]-=.15*(x.T@g+.0001*p[0]);p[1]-=.15*g.sum(0)
 p[-2]-=.15*(h.T@q+.0001*p[-2]);p[-1]-=.15*q.sum(0);return loss

def score(pred,rows):
 y=yof(rows);pred=np.asarray(pred);correct=pred==y;rel=pred//2==y//2;di=pred%2==y%2
 scene=groups(rows,'scene');fam=groups(rows,'family');pairs=defaultdict(list);minimal=defaultdict(list)
 for i,r in enumerate(rows):
  pairs[(r['scene'],r['family'],r['tense'],r['relation'])].append(i);minimal[(r['scene'],r['family'],r['tense'],r['antecedent_pos'])].append(i)
 return {'all':float(correct.mean()),'relation':float(rel.mean()),'direction':float(di.mean()),'direction_first_joint':float(correct[y%2==0].mean()),'direction_second_joint':float(correct[y%2==1].mean()),'scene_all':float(np.mean([correct[ix].all() for ix in scene.values()])), 'paired_all':float(np.mean([correct[ix].all() for ix in pairs.values()])), 'minimal_all':float(np.mean([correct[ix].all() for ix in minimal.values()])), 'by_family':{str(k):{'all':float(correct[ix].mean()),'relation':float(rel[ix].mean()),'direction':float(di[ix].mean())} for k,ix in fam.items()},'predictions':pred.tolist()}

def lookup(train,rows):
 table=defaultdict(Counter)
 for r in train:table[r['marker']][r['label']]+=1
 keys=sorted(table,key=lambda s:(-len(s),s));fallback=int(np.bincount(yof(train)).argmax());pred=[];hits=[]
 for r in rows:
  text=w.lower(r['text']);key=next((k for k in keys if re.search(r'(?<!\w)'+re.escape(k)+r'(?!\w)',text)),None)
  pred.append(table[key].most_common(1)[0][0] if key is not None else fallback);hits.append(key is not None)
 return np.array(pred),float(np.mean(hits))
def bootstrap(a,b,rows,seed=800):
 # paired seed x scene bootstrap; fixed family panel, conditional interval
 y=yof(rows);ix=list(groups(rows,'scene').values());delta=np.array([[np.mean((pa[g]//2==y[g]//2).astype(float)-(pb[g]//2==y[g]//2).astype(float)) for g in ix] for pa,pb in zip(np.asarray(a),np.asarray(b))]);rng=np.random.default_rng(seed);n,m=delta.shape;v=[float(delta[np.ix_(rng.integers(n,size=n),rng.integers(m,size=m))].mean()) for _ in range(1000)];return {'delta':float(delta.mean()),'ci95':np.quantile(v,[.025,.975]).tolist()}

def run(output,seeds=SEEDS,steps=STEPS,nulls=NULLS,arms=ARMS):
 start=time.monotonic();train=w.rows('train',range(5));panels=w.panels();y=yof(train);total=len(seeds)*len(arms)*(1+nulls);rep={'state':'running','display_name':'Anlamın Kanıtı','version':'living-meaning-proof-1','config':{'seeds':list(seeds),'steps':steps,'batch':BATCH,'nulls_per_seed_arm':nulls,'planned_runs':total,'limitations':LIMIT,'train_hash':w.fingerprint(train),'panel_hashes':{k:w.fingerprint(v) for k,v in panels.items()}},'audit_questions':panels,'train_rows':train,'runs':[],'baselines':{},'actual_examples_completed':0};save(output,rep)
 encs={mode:Encoder(train,mode) for mode in {a[2] for a in arms}};packs={mode:(e.pack(train),{k:e.pack(rows) for k,rows in panels.items()}) for mode,e in encs.items()};idx=0
 try:
  for k,rows in panels.items():
   p,h=lookup(train,rows);rep['baselines'][k]={'majority':score(np.zeros(len(rows),int),rows),'marker_dictionary':dict(score(p,rows),coverage=h)}
   for mode,(x,z) in packs.items():rep['baselines'][k]['nearest_'+mode]=score(y[(z[k]@x.T).argmax(1)],rows)
  for seed in seeds:
   schedule=np.random.default_rng([seed,42]).integers(len(y),size=(steps,BATCH));sh=hashlib.sha256(schedule.tobytes()).hexdigest()
   for key,name,mode,mlp in arms:
    x,z=packs[mode]
    for j in range(nulls+1):
     idx+=1;labels=y if j==0 else permute(train,y,seed,j);p=initial(x.shape[1],seed,mlp);param=sum(t.size for t in p);emit('LAB_RUN',index=idx,total=total,arm=name if j==0 else 'Yeniden Eğitim Null',seed=seed, null_index=j);t=time.monotonic()
     for s,ii in enumerate(schedule,1):
      loss=update(p,x[ii],labels[ii]);rep['actual_examples_completed']+=len(ii)
      if s%50==0 or s==steps:emit('LAB_PROGRESS',step=s,steps=steps,loss=loss)
     results={k:score(forward(p,v).argmax(1),panels[k]) for k,v in z.items()};r={'seed':seed,'method_id':key,'arm':name if j==0 else 'Yeniden Eğitim Null','null_index':j,'parameters':param,'dimension':x.shape[1],'schedule_hash':sh,'seconds':time.monotonic()-t,'audit':results,'final':{'groups':{'Yeni olay / bilinen ifade':{'exact':round(results['audit_seen']['all']*len(panels['audit_seen'])),'total':len(panels['audit_seen'])},'Yeni olay / yeni ifade':{'exact':round(results['audit_new']['all']*len(panels['audit_new'])),'total':len(panels['audit_new'])}}}}
     rep['runs'].append(r);save(output,rep);emit('LAB_SAVED');emit('LAB_ELI5',text=f'{r["arm"]}: bilinen ifade %{results["audit_seen"]["all"]*100:.1f}, yeni ifade %{results["audit_new"]["all"]*100:.1f} (ilişki ve yön birlikte).')
  summary={}
  for key,name,mode,mlp in arms:
   rr=[r for r in rep['runs'] if r['method_id']==key];real=[r for r in rr if not r['null_index']];null=[r for r in rr if r['null_index']];summary[key]={}
   for k,rows in panels.items():
    b=rep['baselines'][k];best=max(b,key=lambda v:b[v]['relation']);pred=[r['audit'][k]['predictions'] for r in real];summary[key][k]={'means':{m:float(np.mean([r['audit'][k][m] for r in real])) for m in ('all','relation','direction','scene_all','paired_all','minimal_all','direction_first_joint','direction_second_joint')},'null_relation_quantiles':np.quantile([r['audit'][k]['relation'] for r in null],[.025,.5,.95,.975]).tolist() if null else [],'best_simple_relation_reference':best,'vs_best_reference_relation':bootstrap(pred,[b[best]['predictions']]*len(real),rows)}
  rep.update(state='complete',summary=summary,completed_runs=idx,failed_runs=0,seconds=time.monotonic()-start);save(output,rep);emit('LAB_SAVED');return rep
 except Exception as e:rep.update(state='error',error=str(e),traceback=traceback.format_exc(),completed_runs=len(rep['runs']));save(output,rep);raise
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('model',nargs='?',default='fresh');p.add_argument('--steps',type=int,default=STEPS);p.add_argument('--output',required=True);a=p.parse_args();assert a.steps==STEPS;run(a.output)
