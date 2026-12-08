"""Unpaired subword discovery -> weak event grounding -> structured-data transfer and interventions."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import argparse,collections as C,itertools,json,math,time,tempfile,zlib
import numpy as np
from world import make,SCENARIOS,SIZES
from run_helpers import emit,save
SEEDS=range(90000,90096);TOTAL=len(SEEDS)*len(SCENARIOS);STEPS=3
ARMS=['scene-only','nearest-raw','raw','pieces','raw-pieces','raw-pieces-swap','raw-gold','null-scenes','raw-extra','raw-structured','pieces-extra','pieces-structured']
LIMITS=['Synthetic words and unordered candidate events, not natural Turkish. Randomly assigned strings, order and allomorphs vary by world. The learner receives character boundaries, discrete event axes, candidate event IDs and number of values; these are substantial priors, not discovered concepts.','Unpaired corpus gives surface types only; BPE discovers reusable character chunks, not necessarily linguistic morphemes. Fixed merge budget and hashing are hand-designed. Gold segmentation is a privileged comparison, not a ceiling on accuracy.','Support examples for novel objects are given at semantic training only; zero-shot identity is not claimed. Held words never in corpus or semantic training. Candidate scenes may be ambiguous or noisy; accuracy is not a proof of unique identifiability.','Structured records provide one labeled event axis, not real Collect data, and are compared with extra weak scenes on exactly the same words and record count; information in bits is not equal. No true user data is read.','Swap intervention destroys learned segment channel on test words while retaining raw channel; it tests reliance, not whether the representation is uniquely correct. Null-scenes permutes whole training scene sets, preserving marginals.','Synthetic irregular forms are unproductive exceptions; regular and exception scores separately. Paired seed bootstrap intervals conditional on generator; no multiplicity adjustment. All predictions retained; no claims about natural language or full autonomy.']
PRIMARY=[('clean','known','raw-pieces','raw'),('clean','known','raw-pieces','raw-pieces-swap'),('clean','known','pieces-structured','pieces-extra'),('clean','novel','pieces-structured','pieces-extra')]

def bpe(corpus):
 data=[tuple(w) for w in corpus];merges=[]
 for _ in range(150):
  counts=C.Counter(p for seq in data for p in zip(seq,seq[1:]))
  if not counts:break
  pair,count=min(counts.items(),key=lambda x:(-x[1],x[0]));joined=''.join(pair)
  # Compression heuristic: occurrences saved versus cost of spelling a reusable unit.
  if count<=max(3,len(joined)+1):break
  merges.append(pair);data=[merge(seq,pair) for seq in data]
 return merges

def merge(seq,pair):
 out=[];i=0
 while i<len(seq):
  if i+1<len(seq) and (seq[i],seq[i+1])==pair:out.append(seq[i]+seq[i+1]);i+=2
  else:out.append(seq[i]);i+=1
 return tuple(out)

def segment(w,merges):
 seq=tuple(w)
 for p in merges:seq=merge(seq,p)
 return seq

def boundaries(seq):return set(np.cumsum([len(s) for s in seq])[:-1].tolist())
def structure_metrics(pred,gold):
 tp=fp=fn=exact=0
 for p,g in zip(pred,gold):
  a,b=boundaries(p),boundaries(g);tp+=len(a&b);fp+=len(a-b);fn+=len(b-a);exact+=a==b
 return dict(tp=tp,fp=fp,fn=fn,exact=int(exact),total=len(pred),f1=2*tp/max(1,2*tp+fp+fn),tokens=sum(map(len,pred)))

def hashidx(s,n):return zlib.crc32(s.encode())%n

def feature(words,pieces=None,dim=384):
 x=np.zeros((len(words),dim),dtype=np.float32)
 for i,w in enumerate(words):
  if pieces is None:
   s='^'+w+'$';fs=[f'g:{s[j:j+k]}' for k in (1,2,3,4) for j in range(len(s)-k+1)]+['w:'+w]
  else:
   seq=pieces[w];fs=['p:'+t for t in seq]+['first:'+seq[0],'last:'+seq[-1]]+['adj:'+a+'|'+b for a,b in zip(seq,seq[1:])]
  for f in set(fs):x[i,hashidx(f,dim)]+=1
 x/=np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1);return x

def softmax(x):
 z=np.exp(x-x.max(1,keepdims=True));return z/z.sum(1,keepdims=True)

def fit(x,scene_rows,struct_rows,idx,epochs=64):
 # Weak supervision: maximize probability mass of candidate scene sets. Structured labels constrain one axis only.
 ids=np.array([idx[w] for w,_ in scene_rows]+[idx[w] for w,_,_ in struct_rows]);xx=x[ids];n=len(ids);m=len(scene_rows)
 cs=np.array([c for _,c in scene_rows],dtype=int); ar=np.arange(m)[:,None]; offsets=np.cumsum([0]+list(SIZES));outdim=int(offsets[-1]);y=[]
 for ax,k in enumerate(SIZES):
  arr=np.zeros((m,4,k),dtype=np.float32);arr[ar,np.arange(4)[None,:],cs[:,:,ax]]=1;y.append(arr)
 w=np.zeros((xx.shape[1],outdim),np.float32);b=np.zeros(outdim,np.float32);mw=np.zeros_like(w);vw=np.zeros_like(w);mb=np.zeros_like(b);vb=np.zeros_like(b)
 for t in range(1,epochs+1):
  logits=xx@w+b; ps=[softmax(logits[:,offsets[a]:offsets[a+1]]) for a in range(3)]
  joint=np.ones((m,4),np.float32)
  for a,p in enumerate(ps):joint*=p[ar,cs[:,:,a]]
  posterior=joint/np.maximum(joint.sum(1,keepdims=True),1e-20);gs=[]
  for a,p in enumerate(ps):
   g=np.zeros_like(p);g[:m]=p[:m]-(y[a]*posterior[:,:,None]).sum(1)
   for j,(_,axis,value) in enumerate(struct_rows,m):
    if axis==a:g[j]=p[j];g[j,value]-=1
   gs.append(g)
  g=np.concatenate(gs,axis=1)/n;dw=xx.T@g+.001*w;db=g.sum(0)
  mw=.9*mw+.1*dw;vw=.999*vw+.001*dw*dw;mb=.9*mb+.1*db;vb=.999*vb+.001*db*db
  rate=.035*math.sqrt(1-.999**t)/(1-.9**t);w-=rate*mw/(np.sqrt(vw)+1e-7);b-=rate*mb/(np.sqrt(vb)+1e-7)
 return w,b

def predict(x,params):
 w,b=params;logits=x@w+b;off=np.cumsum([0]+list(SIZES));ps=[softmax(logits[:,off[a]:off[a+1]]) for a in range(3)]
 return np.stack([p.argmax(1) for p in ps],1).tolist(),np.prod(np.stack([p.max(1) for p in ps],1),1).tolist()

def nearest(x,base,idx,test):
 ids=[idx[w] for w,_ in base];sim=x[test]@x[ids].T;weights=np.maximum(sim,0)**4;weights+=1e-6;out=[];probs=[]
 for a,k in enumerate(SIZES):
  mat=np.array([[sum(c[a]==j for c in cs)/len(cs) for j in range(k)] for _,cs in base],np.float32);p=weights@mat;p/=p.sum(1,keepdims=True);out.append(p.argmax(1));probs.append(p.max(1))
 return np.stack(out,1).tolist(),np.prod(probs,axis=0).tolist()

def metrics(pred,truth,groups,conf):
 p=np.asarray(pred);t=np.asarray(truth);c=np.asarray(conf);out={}
 for group,ix in groups.items():
  same=p[ix]==t[ix];exact=same.all(1);high=c[ix]>=.8
  out[group]=dict(correct=int(exact.sum()),total=len(ix),object=int(same[:,0].sum()),axis1=int(same[:,1].sum()),axis2=int(same[:,2].sum()),high=int(high.sum()),high_wrong=int((high&~exact).sum()),brier_sum=float(((c[ix]-exact)**2).sum()))
 return out

def one(seed,scenario,index=1,progress=False,epochs=64):
 if progress:emit('LAB_RUN',dict(index=index,total=TOTAL,arm=scenario,seed=seed))
 d=make(seed,scenario);words=sorted(set(d['support_words']+d['words']));idx={w:i for i,w in enumerate(words)};test=[idx[w] for w in d['words']];merges=bpe(d['corpus']);pieces={w:segment(w,merges) for w in words};gp={w:d['gold'][w] for w in words}
 predseg=[pieces[w] for w in d['words']];goldseg=[gp[w] for w in d['words']];structure={}
 for g,ix in d['groups'].items():
  gs=[goldseg[i] for i in ix];structure[g]={a:structure_metrics([p[i] for i in ix],gs) for a,p in [('bpe',predseg),('characters',[tuple(w) for w in d['words']]),('whole',[(w,) for w in d['words']])]}
 if progress:emit('LAB_PROGRESS',dict(step=1,steps=STEPS))
 raw=feature(words);piece=feature(words,pieces,192);gold=feature(words,gp,192);hybrid=np.concatenate([raw,piece],1)/math.sqrt(2);oracle=np.concatenate([raw,gold],1)/math.sqrt(2)
 rng=np.random.default_rng(seed+712);shift=int(rng.integers(1,len(test)));perm=np.roll(np.array(test),shift);swap=np.concatenate([raw[test],piece[perm]],1)/math.sqrt(2)
 # Store all test predictions and confidences; all arms share hidden truth and test grouping.
 results={}
 def record(a,p,c):results[a]=dict(predictions=p,confidence=c,groups=metrics(p,d['truth'],d['groups'],c))
 def train(a,x,rows,struct=(),testx=None):
  params=fit(x,rows,struct,idx,epochs);p,c=predict(x[test] if testx is None else testx,params);record(a,p,c);return params
 train('scene-only',np.zeros((len(words),1),np.float32),d['base']);record('nearest-raw',*nearest(raw,d['base'],idx,test));train('raw',raw,d['base']);train('pieces',piece,d['base']);params=train('raw-pieces',hybrid,d['base']);record('raw-pieces-swap',*predict(swap,params));train('raw-gold',oracle,d['base']);train('null-scenes',hybrid,d['null'])
 if progress:emit('LAB_PROGRESS',dict(step=2,steps=STEPS))
 for name,x in [('raw',raw),('pieces',hybrid)]:
  train(name+'-extra',x,d['base']+d['extra']);train(name+'-structured',x,d['base'],d['structured'])
 if progress:emit('LAB_PROGRESS',dict(step=3,steps=STEPS))
 m=results['pieces-structured']['groups']['all']
 return dict(seed=seed,scenario=scenario,arm=scenario,status='complete',layout=d['layout'],corpus_size=len(d['corpus']),base_records=len(d['base']),extra_records=len(d['extra']),structured_records=len(d['structured']),exceptions=d['exceptions'],merges=merges,word_surfaces=d['words'],gold_segments=goldseg,discovered_segments=predseg,structure=structure,truth=d['truth'],groups=d['groups'],arms=results,tests=dict(final=dict(groups=dict(all=dict(exact=m['correct'],total=m['total'])))))

def summarize(runs):
 rng=np.random.default_rng(900);agg=[];pairs=[];struct=[]
 comparisons=[('raw-pieces','raw'),('raw-pieces','raw-pieces-swap'),('raw-pieces','null-scenes'),('raw-pieces','nearest-raw'),('raw-pieces','raw-gold'),('pieces-structured','pieces-extra'),('raw-structured','raw-extra'),('pieces-structured','raw-structured'),('pieces-extra','raw-extra')]
 for s in SCENARIOS:
  rs=[r for r in runs if r['scenario']==s]
  if not rs:continue
  for g in sorted(set().union(*(r['groups'] for r in rs))):
   sub=[r for r in rs if g in r['groups']]
   for a in ARMS:
    ms=[r['arms'][a]['groups'][g] for r in sub];v={k:sum(m[k] for m in ms) for k in ms[0]};agg.append(dict(scenario=s,group=g,arm=a,**v,accuracy=v['correct']/v['total'],mean_brier=v['brier_sum']/v['total']))
   for a in ('bpe','characters','whole'):
    ms=[r['structure'][g][a] for r in sub];v={k:sum(m[k] for m in ms) for k in ('tp','fp','fn','exact','total','tokens')};struct.append(dict(scenario=s,group=g,method=a,**v,f1=2*v['tp']/max(1,2*v['tp']+v['fp']+v['fn'])))
   for a,b in comparisons:
    v=np.array([(r['arms'][a]['groups'][g]['correct']-r['arms'][b]['groups'][g]['correct'])/r['arms'][a]['groups'][g]['total'] for r in sub]);lo,hi=np.quantile(v[rng.integers(0,len(v),(10000,len(v)))].mean(1),[.025,.975]);pairs.append(dict(scenario=s,group=g,comparison=a+'-minus-'+b,n_seeds=len(v),difference=float(v.mean()),ci95=[float(lo),float(hi)],primary=(s,g,a,b) in PRIMARY,practical_positive=bool(v.mean()>=.03 and lo>0),interpretation='üstünlük sinyali' if lo>0 else 'geride kalma sinyali' if hi<0 else 'fark gösterilemedi'))
 return dict(aggregates=agg,structure=struct,paired_seed_bootstrap=pairs,conclusion='Birincil ölçümler: temiz bilinen köklerde raw-pieces vs raw ve testte parça müdahalesi; temiz bilinen/yeni köklerde pieces-structured vs pieces-extra. Pratik katkı için +3 puan ve alt %95 sınırı >0 önceden seçildi; aksi durum kesin başarısızlık değil. Diğer ölçümler tanısal; eşli aralıklar çoklu karşılaştırma düzeltmesiz.')

def run(path,plan=None,progress=True,epochs=64):
 start=time.monotonic();r=dict(version='bicimden-anlama-1',display_name='Biçimden Anlama Vardiyası',experiment='Biçimden Anlama Vardiyası',state='running',config=dict(seeds=list(SEEDS),scenarios=SCENARIOS,arms=ARMS,steps=STEPS,epochs=epochs,limitations=LIMITS,primary=PRIMARY),runs=[])
 try:
  for i,(seed,s) in enumerate(plan if plan is not None else itertools.product(SEEDS,SCENARIOS),1):
   r['runs'].append(one(seed,s,i,progress,epochs))
   if i%32==0:save(path,r)
  r['summary']=summarize(r['runs']);r['state']='complete'
 except BaseException as e:r['state']='error';r['error']=repr(e);raise
 finally:r['elapsed_seconds']=time.monotonic()-start;save(path,r)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('mode',nargs='?',default='fresh');p.add_argument('--steps',type=int,default=STEPS);p.add_argument('--output');p.add_argument('--self-test',action='store_true');a=p.parse_args()
 if a.self_test:
  with tempfile.TemporaryDirectory() as tmp:
   path=os.path.join(tmp,'r.json');run(path,list(itertools.product([17,18],SCENARIOS)),False,12);r=json.load(open(path));assert r['state']=='complete' and len(r['runs'])==12
   for row in r['runs']:
    d=make(row['seed'],row['scenario']);assert not set(d['words'])&set(d['corpus']+d['support_words']);assert [w for w,_ in d['extra']]==[w for w,_,_ in d['structured']];assert sorted(c for _,c in d['base'])==sorted(c for _,c in d['null']);assert set(row['arms'])==set(ARMS)
    for a,v in row['arms'].items():assert v['groups']==metrics(v['predictions'],row['truth'],row['groups'],v['confidence'])
    assert row['structure']['all']['bpe']==structure_metrics(row['discovered_segments'],row['gold_segments']);assert all(''.join(p)==w for p,w in zip(row['discovered_segments'],row['word_surfaces']))
   print('12 worlds, 144 arm evaluations; held surfaces, matched records, null marginal, predictions and segmentation metrics verified.')
 elif a.output and a.steps==STEPS:run(a.output)
 else:raise SystemExit('Expected --steps 3 --output path')
