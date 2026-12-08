"""First text learner: official public data only, no application DB access."""
from base import *
import re, unicodedata, tarfile, urllib.request, collections
import base
NAME='Metne İlk Adım'; VERSION='text-mini-1'; STEPS=100; base.STEPS=STEPS
SEEDS=tuple(range(15001,15006)); BUDGETS=(4,8,16)
ARMS=('word_proto','char_proto','hybrid_proto','hybrid_linear','hybrid_mlp','shuffled_proto')
TOTAL=len(SEEDS)*len(BUDGETS)*len(ARMS)
URL='https://amazon-massive-nlu-dataset.s3.amazonaws.com/amazon-massive-dataset-1.1.tar.gz'
LIMIT='MASSIVE localized assistant commands, not spontaneous dialogue or general semantics. 12 intents sampled from train classes with >=16 distinct examples; all other intents treated as unknown. Gold anchors and known-only dev calibration; no new intent discovery, no noise, no continual learning. Exact normalized duplicates across splits are excluded globally; near duplicates may remain. Hash features are fixed, not fitted on test. Word vs char vs hybrid differ in information; linear/MLP same 100 updates, not equal parameter count. Test metrics are diagnostic; future independent final evaluation required.'

def norm(s):
 return ' '.join(unicodedata.normalize('NFC',s).translate(str.maketrans({'I':'ı','İ':'i'})).lower().split())

def parse(raw):
 rows=[]; seen_ids=set(); groups=collections.defaultdict(list)
 for line in raw.decode('utf-8').splitlines():
  if not line.strip():continue
  r=json.loads(line); i=str(r['id']); p=r['partition']; t=norm(r['utt']); label=r['intent']
  if r.get('locale')!='tr-TR' or p not in ('train','dev','test') or not isinstance(label,str) or i in seen_ids or not t:raise ValueError('Unexpected MASSIVE row/schema')
  seen_ids.add(i);groups[t].append((i,p,t,label))
 removed=0
 for g in groups.values():
  if len({r[1] for r in g})>1 or len({r[3] for r in g})>1:
   removed+=len(g);continue
  rows.append(sorted(g)[0]);removed+=len(g)-1
 rows.sort(key=lambda r:r[0]); return rows,removed

def download():
 # GET only, no credentials or local information. Temporary archive outside immutable package.
 with tempfile.TemporaryDirectory(prefix='orman-public-massive-') as tmp:
  p=Path(tmp)/'massive.tar.gz'; h=hashlib.sha256(); size=0
  with urllib.request.urlopen(URL,timeout=120) as res,p.open('wb') as f:
   while True:
    b=res.read(1024*1024)
    if not b:break
    size+=len(b)
    if size>512*1024*1024:raise ValueError('Public archive exceeds 512 MiB limit')
    h.update(b);f.write(b)
  with tarfile.open(p,'r:gz') as z:
   matches=[m for m in z if m.isfile() and m.name.lstrip('./')=='1.1/data/tr-TR.jsonl']
   if len(matches)!=1 or matches[0].size>64*1024*1024:raise ValueError('Unexpected Turkish archive member')
   f=z.extractfile(matches[0]);raw=f.read()
  rows,removed=parse(raw)
  counts=collections.Counter(r[1] for r in rows)
  if not all(counts[p]>100 for p in ('train','dev','test')):raise ValueError('Unexpected split sizes')
  return rows,dict(url=URL,archive_sha256=h.hexdigest(),turkish_sha256=hashlib.sha256(raw).hexdigest(),archive_bytes=size,counts=dict(counts),removed_duplicate_or_conflict=removed,license='CC BY 4.0, Amazon.com Inc. or affiliates')

DIM=512
def unit(x):return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12)
def hashed(items):
 v=np.zeros(DIM,dtype=np.float32)
 for t in items:
  h=int.from_bytes(hashlib.blake2b(t.encode(),digest_size=8).digest(),'little');v[h%DIM]+=1 if (h>>63)==0 else -1
 return unit(v)
def features(t):
 words=re.findall(r'\w+',t,flags=re.UNICODE); w=hashed(['w:'+x for x in words]+['b:'+a+' '+b for a,b in zip(words,words[1:])]);s='^'+t+'$'; c=hashed('c:'+s[i:i+n] for n in (2,3,4,5) for i in range(len(s)-n+1));return w,c

def score_open(pred,truth,conf,threshold):
 known=truth>=0; reject=conf<threshold; out=np.where(reject,-1,pred)
 return dict(metrics=score(out,truth),unknown_recall=float(reject[~known].mean()),known_false_rejection=float(reject[known].mean()),known_accepted_accuracy=float((out[known&~reject]==truth[known&~reject]).mean()) if (known&~reject).any() else None,threshold=float(threshold),confidence=conf.tolist())

def predict(arm,seed,x,a,y,dev,te):
 k=len(np.unique(y));rng=np.random.default_rng(seed+17)
 if arm=='shuffled_proto':y=rng.permutation(y)
 if arm.endswith('proto'):
  p=unit(np.stack([x[a[y==c]].mean(0) for c in range(k)]));logit=lambda ix:x[ix]@p.T
  params=int(p.size);progress(STEPS)
 else:
  model=Model(x.shape[1],k,32 if arm=='hybrid_mlp' else 0,seed+18)
  for j in range(STEPS):
   q=rng.integers(len(a),size=32);model.update(x[a[q]],y[q],lr=.1)
   if (j+1)%20==0:progress(j+1)
  logit=lambda ix:model.forward(x[ix])[0]
  params=sum(v.size for v in vars(model).values() if isinstance(v,np.ndarray))
 def decode(ix):
  z=logit(ix);s=np.sort(z,axis=1);return z.argmax(1),s[:,-1]-s[:,-2]
 _,dv=decode(dev);p,tv=decode(te);return p,tv,float(np.quantile(dv,.1)),int(params)

def main(output):
 start=time.monotonic();report=dict(state='running',display_name=NAME,version=VERSION,config=dict(seeds=SEEDS,budgets=BUDGETS,arms=ARMS,limitations=LIMIT,research_kind='doğrulama',based_on=['living-real-order-char','living-real-context-baseline','living-real-vocab','ten-capacity','integrated-verify','integrated-unknown']),datasets={},runs=[],completed_runs=0,failed_runs=0,collect_reads=0,collect_writes=0,brain_writes=0);save(output,report)
 try:
  emit('LAB_PROGRESS',step=0,steps=STEPS,loss=None,diagnostic=True)
  rows,audit=download(); ids=np.array([r[0] for r in rows]);part=np.array([r[1] for r in rows]);lab=np.array([r[3] for r in rows]);wc=[features(r[2]) for r in rows];w=np.stack([a for a,b in wc]);c=np.stack([b for a,b in wc]);h=unit(np.concatenate([w,c],axis=1));tr=np.flatnonzero(part=='train');va=np.flatnonzero(part=='dev');te=np.flatnonzero(part=='test');counts=collections.Counter(lab[tr]);eligible=sorted(k for k,v in counts.items() if v>=max(BUDGETS));assert len(eligible)>=13;report['source']=audit
  for seed in SEEDS:
   rng=np.random.default_rng(seed);known=np.sort(rng.choice(eligible,12,replace=False)); pools=[rng.permutation(tr[lab[tr]==v])[:max(BUDGETS)] for v in known];dev=va[np.isin(lab[va],known)];truth=np.array([np.searchsorted(known,v) if v in known else -1 for v in lab[te]]);assert (truth>=0).any() and (truth<0).any() and len(dev)>0;assert set(lab[te][truth>=0])==set(known)
   report['datasets'][str(seed)]=dict(known=known.tolist(),unknown=sorted(set(lab[te])-set(known)),test_ids=ids[te].tolist(),dev_ids=ids[dev].tolist(),max_anchor_ids=[ids[p].tolist() for p in pools]);save(output,report)
   for b in BUDGETS:
    a=np.concatenate([p[:b] for p in pools]);y=np.repeat(np.arange(len(known)),b)
    for arm in ARMS:
     i=len(report['runs'])+1;t=time.monotonic();emit('LAB_RUN',index=i,total=TOTAL,method=arm,seed=seed,domain='massive-tr',guided=False,label=f'{NAME} · {b} · {arm}')
     try:
      x=w if arm=='word_proto' else c if arm=='char_proto' else h
      pred,conf,threshold,params=predict(arm,seed,x,a,y,dev,te);kn=truth>=0;m=score(pred[kn],truth[kn]);o=score_open(pred,truth,conf,threshold);r=dict(status='complete',metrics=m,open=o,parameter_count=params,anchor_ids=ids[a].tolist(),tests={'novel':{'groups':{'all':{'exact':m['exact'],'total':m['total']}}}})
     except Exception as e:r=dict(status='failed',error=str(e),traceback=traceback.format_exc());report['failed_runs']+=1
     r.update(domain='massive-tr',method=arm,arm=arm,seed=seed,budget=b,seconds=time.monotonic()-t);report['runs'].append(r);report['completed_runs']=i;save(output,report);emit('LAB_SAVED')
  summary={}
  for b in BUDGETS:
   summary[str(b)]={}
   for arm in ARMS:
    rr=[r for r in report['runs'] if r['status']=='complete' and r['arm']==arm and r['budget']==b]; vals={k:[f(r) for r in rr] for k,f in [('macro',lambda r:r['metrics']['macro']),('unknown_recall',lambda r:r['open']['unknown_recall']),('known_false_rejection',lambda r:r['open']['known_false_rejection']),('parameters',lambda r:r['parameter_count'])]};summary[str(b)][arm]={k:dict(mean=float(np.mean(v)) if v else None,std=float(np.std(v)) if v else None,n=len(v),seed_values=v) for k,v in vals.items()}
  report.update(state='complete',summary=summary,all_runs_successful=report['failed_runs']==0 and len(report['runs'])==TOTAL,seconds=time.monotonic()-start);save(output,report);emit('LAB_SAVED')
 except Exception as e:
  report.update(state='failed',error=str(e),traceback=traceback.format_exc(),all_runs_successful=False,seconds=time.monotonic()-start);save(output,report);emit('LAB_SAVED');raise
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('model',choices=['fresh']);p.add_argument('--steps',type=int,default=STEPS);p.add_argument('--output',required=True);a=p.parse_args();assert a.steps==STEPS;main(a.output)
