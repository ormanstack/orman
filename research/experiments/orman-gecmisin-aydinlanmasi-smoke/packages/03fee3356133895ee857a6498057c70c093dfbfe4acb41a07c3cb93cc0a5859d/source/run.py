"""Delayed-key replay with shared pre-search, equal unique candidate evaluation cap.
No exam labels or features used in search. Fresh simulated donor tasks precede replay.
"""
import argparse, hashlib, itertools, json, math, statistics, time, traceback
from pathlib import Path
import numpy as np
import miras_engine as m
ID='orman-gecmisin-aydinlanmasi-smoke'; N=64; CAP=96; EARLY=48; FINALISTS=8
REG=('related','novel','noise','outside'); ARMS=('frozen','cold_replay','learned_replay','generic_replay','shuffled_replay')
def emit(tag,v): print(tag+' '+json.dumps(v,ensure_ascii=False),flush=True)
def canon_ids(t):
 if isinstance(t,int): return t
 return (t[0],*sorted((canon_ids(t[1]),canon_ids(t[2])),key=m.key))
def candidate_stream(n,seed):
 r=np.random.default_rng(seed)
 yield from range(n)
 pairs=[canon_ids((op,a,b)) for a,b in itertools.combinations(range(n),2) for op in m.OPS]; r.shuffle(pairs)
 yield from pairs
 # The first stage only needs 48 candidates. A shuffled fallback supports larger caps.
 for k in (3,4):
  for p in itertools.permutations(range(n),k):
   for ops in itertools.product(m.OPS,repeat=k-1):
    t=p[0]
    for op,i in zip(ops,p[1:]):t=canon_ids((op,t,i))
    yield t

def continuation(pool,n,seed):
 # Strong data-guided baseline: extend promising old candidates, trying 3- and 4-leaf trees.
 rng=np.random.default_rng(seed+21)
 ranked=sorted(pool.values(),key=lambda q:q[:3]); beams=[q[3] for q in ranked if q[1]==2][:16]
 def extensions(t):
  variants=[]
  for i in range(n):
   if i not in m.leaves(t):
    variants.extend(canon_ids((op,t,i)) for op in m.OPS)
  rng.shuffle(variants)
  for v in variants:
   yield v
   if m.size(v)==3:
    ext=[canon_ids((op,v,i)) for i in range(n) if i not in m.leaves(v) for op in m.OPS];rng.shuffle(ext)
    yield from ext[:2]
 for layer in itertools.zip_longest(*(extensions(t) for t in beams)):
  for t in layer:
   if t is not None:yield t
 yield from candidate_stream(n,seed)

def macros(n,lib,seed):
 r=np.random.default_rng(seed); ps=list(itertools.permutations(range(n),3));r.shuffle(ps)
 seen=set();out=[]
 # Interleave reusable 3-leaf motifs and 4-leaf compositions. No exam access.
 for p in ps:
  for a in lib:
   t=canon_ids(m.sub(a,p))
   for v in (t,)+tuple(canon_ids((op,t,i)) for i in range(n) if i not in p for op in m.OPS):
    key=m.key(v)
    if key not in seen:seen.add(key);out.append(v)
 return out

def fit_add(pool,stream,n_add,X,y):
 count=0;nodes=0
 for t in stream:
  k=m.key(t)
  if k in pool:continue
  loss=int(np.sum(m.evaluate(t,X)!=y));pool[k]=(loss+.15*m.size(t),m.size(t),k,t)
  count+=1;nodes+=(2*m.size(t)-1)*len(X)
  if count>=n_add:break
 if count!=n_add:raise RuntimeError('candidate stream exhausted')
 return nodes

def pick(pool,V,vy):
 shortlist=sorted(pool.values(),key=lambda q:q[:3])[:FINALISTS]
 base=min((q for q in pool.values() if q[1]==1),key=lambda q:q[:3]);
 # Always eight validation evaluations, including one simple alternative.
 finalists=[base]+[q for q in shortlist if q[2]!=base[2]][:FINALISTS-1]
 assert len(finalists)==FINALISTS
 scores=[(int(np.sum(m.evaluate(q[3],V)!=vy))+.35*(q[1]-1),q) for q in finalists]
 best=min(scores,key=lambda v:(v[0],*v[1][:3]));
 if best[1][1]>1 and scores[0][0]-best[0]<1:best=scores[0]
 return best[1][3],sum((2*q[1]-1)*len(V) for q in finalists)

def prepare(seed,fam,reg):
 r=np.random.default_rng(seed);p=r.choice(6,4,replace=False).tolist(); motif=m.PATTERNS[fam if reg!='novel' else (fam+1)%4]
 rule=('and' if fam%2 else 'xor',m.sub(motif,p[:3]),p[3]);noise=.035
 if reg=='noise':rule=p[0];noise=.30
 if reg=='outside':rule=('xor',('xor',('xor',('xor',0,1),2),3),4)
 X,t,y,tr,v1,v2,te=m.data(seed+39,6,rule,noise)
 # Old records only: 12 discovery, 16 validation. No new target records after donor tasks.
 xx,yy=X[tr[:12]],y[tr[:12]]; V,vy=X[np.r_[v1,v2]],y[np.r_[v1,v2]]
 pool={};nodes=fit_add(pool,candidate_stream(6,seed),EARLY,xx,yy);old,vnodes=pick(pool,V,vy)
 return (X,t,te,xx,yy,V,vy,pool,nodes+vnodes,old,seed)

def replay(pre,raw):
 X,t,te,xx,yy,V,vy,pool,oldnodes,old,seed=pre
 lib=tuple(m.freeze(x) for x in json.loads(raw));
 def perturb(x):return x if isinstance(x,int) else (m.OPS[(m.OPS.index(x[0])+1)%3],perturb(x[1]),perturb(x[2]))
 libs={'cold_replay':(), 'learned_replay':lib,'generic_replay':tuple(m.GENERIC),'shuffled_replay':tuple(perturb(x) for x in lib)}
 # No exam scoring until decisions for all arms are frozen.
 chosen={'frozen':(old,EARLY,oldnodes)}
 for arm,bank in libs.items():
  pp=dict(pool);nodes=oldnodes; added=0
  if bank:
   stream=[t for t in macros(6,bank,seed+7) if m.key(t) not in pp]
   q=min((CAP-EARLY)//2,len(stream))
   if q:nodes+=fit_add(pp,stream,q,xx,yy);added=q
  nodes+=fit_add(pp,continuation(pool,6,seed),CAP-EARLY-added,xx,yy)
  assert len(pp)==CAP
  tree,nv=pick(pp,V,vy);chosen[arm]=(tree,CAP,nodes+nv)
 return {a:{'correct':int(np.sum(m.evaluate(tree,X[te])==t[te])),'total':len(te),'tree':tree,'candidates':n,'node_rows':nodes} for a,(tree,n,nodes) in chosen.items()}

def main(output,n,quick):
 start=time.monotonic();d={'version':ID,'display_name':'Orman — Geçmişin Aydınlanması / Smoke','state':'running','runs':[],'worlds':[], 'config':{'lineages':n,'candidate_cap':CAP,'early_cap':EARLY,'dev_only':quick,'source_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.iterdir() if p.suffix in ('.py','.json')}}};
 try:
  emit('LAB_RUN',{'index':1,'total':2,'arm':'Gecikmiş anlam ve eski kayıtların yeniden incelenmesi'});emit('LAB_ELI5',{'text':'Orman önce eski kayıtları anlamlandırıyor. Sonra başka görevlerden öğrendiği anlam parçalarıyla aynı kayıtları yeniden inceliyor.'})
  for i in range(n):
   seed=(2469000000 if quick else 2469100000)+i*10000;fam=i%4
   pre=[prepare(seed+3000+j*100,fam,reg) for j,reg in enumerate(REG)]
   raw,trace=m.source(seed,fam)
   d['worlds'].append({'seed':seed,'family':fam,'library':json.loads(raw),'library_sha256':hashlib.sha256(raw).hexdigest(),'donor_trace':trace,'targets':{reg:replay(p,raw) for reg,p in zip(REG,pre)}})
   emit('LAB_PROGRESS',{'step':i+1,'steps':n,'overall_completed':i+1,'overall_planned':n,'overall_unit':'bağımsız öğrenme zinciri'})
  d['runs'].append({'arm':'Yeniden inceleme','status':'complete','exact':0,'total':0});emit('LAB_RUN',{'index':2,'total':2,'arm':'Eşleştirilmiş sonuçların denetimi'})
  d['summary']={};d['paired']={};d['nonempty_library']=sum(bool(w['library']) for w in d['worlds']);pairs=[('cold_replay','frozen'),('learned_replay','cold_replay'),('learned_replay','generic_replay'),('learned_replay','shuffled_replay')];z=statistics.NormalDist().inv_cdf(1-.05/(2*len(REG)*len(pairs)))
  for reg in REG:
   rows=[w['targets'][reg] for w in d['worlds']];d['summary'][reg]={a:{'accuracy':float(np.mean([r[a]['correct']/r[a]['total'] for r in rows])),'mean_candidates':float(np.mean([r[a]['candidates'] for r in rows])),'mean_node_rows':float(np.mean([r[a]['node_rows'] for r in rows]))} for a in ARMS}
   for a,b in pairs:
    v=np.array([r[a]['correct']/r[a]['total']-r[b]['correct']/r[b]['total'] for r in rows]);mu=float(v.mean());se=float(v.std(ddof=1)/math.sqrt(n)) if n>1 else None;d['paired'][reg+'_'+a+'_vs_'+b]={'n':n,'mean_gain':mu,'lower':mu-z*se if se is not None else None,'upper':mu+z*se if se is not None else None,'wins':int((v>0).sum()),'ties':int((v==0).sum())}
  d['limitations']='Smoke, descriptive. Same unique candidate count and finalist count among replay arms; node-row costs, candidate enumeration and wall time not equal. Frozen arm has half candidate budget, descriptive only. Donor learning costs separate. Shared designed motifs, fixed Boolean grammar, no natural Turkish, no 100-night loop. No new target observations after donor learning. Same validation set used to choose finalists at both stages; exam held out.';d['runs'].append({'arm':'Rapor','status':'complete','exact':0,'total':0});d['state']='complete'
 except KeyboardInterrupt:d['state']='interrupted';raise
 except BaseException:d['state']='error';d['error']=traceback.format_exc();raise
 finally:d['elapsed_seconds']=time.monotonic()-start;Path(output).write_text(json.dumps(d,ensure_ascii=False))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('mode',nargs='?',default='fresh');p.add_argument('--steps',type=int,default=N);p.add_argument('--output',required=True);p.add_argument('--quick',action='store_true');a=p.parse_args();main(a.output,4 if a.quick else a.steps,a.quick)
