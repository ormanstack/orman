"""Controlled linked morphology: boundary distributions, discovered character masks, active acquisition."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import argparse,collections as C,itertools,json,math,time,tempfile
import numpy as np
from world import ROOTS,V,BACK,HARD,lastv,standard,nonce
from run_helpers import emit,save
SEEDS=range(89000,89128)
SCENARIOS=['clean','sparse','no-contrast','noise','wrong-pair','held-vowel','held-final','combined']
# (boundary mode, feature mode, acquisition policy)
ARMS={'hard-known':('hard','known','random'),'soft-known':('soft','known','random'),'hard-discovered':('hard','discover','random'),'soft-discovered':('soft','discover','random'),'soft-raw':('soft','raw','random'),'soft-shuffled':('soft','shuffle','random'),'soft-active':('soft','discover','active'),'gold-known':('gold','known','random')}
OPS=['PL','LOC','ABL','DAT']; BUDGETS=[0,4,12,24]; TOTAL=len(SEEDS)*len(SCENARIOS); STEPS=len(BUDGETS)
GROUPS=['boundary','new-op','new-chain','old-chain','chain-parse']
LIMITS=['Regular concatenative synthetic morphology, not natural language understanding. Same-lexeme pair IDs, operation labels and order supplied. Root prefix and suffix length <=5 are structural priors. Synthetic noise and incorrect pair labels.','Known arms receive vowel inventory, not gold vowel harmony or hard-consonant class. Gold-known sees training roots only. Discover arms use generic character-context masks; candidate family and operation roles (PL anchor, LOC/ABL onset grouping) are designed, not independently discovered. Mask selection uses leave-one-inferred-root-out training heuristic; alternate segmentations of a pair may cross those folds; not an independent validation score.','Query stage sees a LOC surface and asks for PL of the same lexeme; no gold root, hidden answer or test word exposed to policy. Extra DAT examples fixed at 16 across methods. Active/random share pool, budgets and initial observations. Active uncertainty score is heuristic, not calibrated.','Evaluation roots held out; nonce words generated, held vowel/final group determined by evaluator only. All methods receive root for generation tasks, not parsing. Abstentions incorrect.','Seed-paired intervals conditional on generator; no independent natural-language generalization claim. Intermediate counts, final predictions, acquired IDs, discovered masks and diagnostics retained.']
def suffix(w,o):
 if o=='DAT':return ('y' if w[-1] in V else '')+('a' if lastv(w) in BACK else 'e')
 return standard(w,o)
def form(w,o):
 for q in o.split('+'):w+=suffix(w,q)
 return w
def make(seed,s):
 r=np.random.default_rng(seed); real=list(r.permutation(ROOTS)); nn=nonce(r,360,set(ROOTS)); held=str(r.choice(list(V))) if s=='held-vowel' else str(r.choice(list('tkşçpdsnzrlm'))) if s=='held-final' else None
 def allow(w):return lastv(w)!=held if s=='held-vowel' else w[-1]!=held if s=='held-final' else True
 avail=[w for w in real+nn if allow(w)]; base=avail[:64]; pool=avail[64:112]; new=avail[112:128]; used=set(base+pool+new); testreal=[w for w in real if w not in used][:32]; testnonce=[w for w in nn if w not in used][:48]
 # Ensure held subgroup has actual examples even if real pool consumed.
 if held:
  hn=[w for w in nn if w not in used and not allow(w)][:24]; testnonce=(hn+[w for w in testnonce if w not in hn])[:48]
 def pair(w,a,b,corrupt):
  x,y=form(w,a),form(w,b)
  if corrupt and s in ('wrong-pair','combined') and r.random()<.15:y=form(str(r.choice([z for z in base if z!=w])),b)
  elif corrupt and s in ('noise','combined') and r.random()<.15:y=y[:-1]+str(r.choice(list('aeğz')))
  return (a,b,x,y)
 rows=[]
 for w in base:
  p=0 if s=='no-contrast' else .15 if s in ('sparse','combined') else 1
  a,b=('PL',str(r.choice(['LOC','ABL']))) if r.random()<p else ('LOC','ABL');rows.append(pair(w,a,b,True))
 queries=[pair(w,'LOC','PL',False) for w in pool];extra=[pair(w,'PL','DAT',True) for w in new]
 ws=testreal+testnonce;return rows,base,queries,pool,extra,new,ws,len(testreal),held

def candidates(row):
 a,b,x,y=row;i=0
 while i<min(len(x),len(y)) and x[i]==y[i]:i+=1
 return [(x[:k],x[k:],y[k:]) for k in range(max(1,len(x)-5,len(y)-5),min(i,len(x)-1,len(y)-1)+1)]
def normalize(d):
 s=sum(d.values());return {k:v/s for k,v in d.items()} if s else {}
def post(row,counts):
 a,b,x,y=row;cs=candidates(row)
 # Symmetric smoothing; root length preference counters arbitrary truncation.
 def score(c):
  w,u,v=c;return sum(math.log((counts[o].get(t,0)+.12)/(sum(counts[o].values())+.12*(len(counts[o])+8))) for o,t in [(a,u),(b,v)])-.60*(len(u)+len(v))
 if not cs:return []
 ss=[score(c) for c in cs];m=max(ss);p=normalize({c:math.exp(v-m) for c,v in zip(cs,ss)});return list(p.items())
def fit_bound(rows,roots,mode):
 d={o:C.Counter() for o in OPS}
 for row in rows:
  a,b,_,_=row;cs=candidates(row)
  if cs:
   _,u,v=cs[-1];d[a][u]+=1;d[b][v]+=1
 if mode=='gold':
  ts=[]
  for (a,b,x,y),w in zip(rows,roots):
   for o,f in [(a,x),(b,y)]:
    if f.startswith(w) and len(f)>len(w):ts.append((w,o,f[len(w):],1.))
 else:
  for _ in range(3):
   nd={o:C.Counter() for o in OPS}
   for row in rows:
    a,b,_,_=row;p=post(row,d)
    if mode=='hard' and p:p=[max(p,key=lambda z:(z[1],len(z[0][0])))] ;p=[(p[0][0],1.)]
    for (w,u,v),z in p:nd[a][u]+=z;nd[b][v]+=z
   d=nd
  ts=[]
  for row in rows:
   a,b,_,_=row;p=post(row,d)
   if mode=='hard' and p:p=[(max(p,key=lambda z:(z[1],len(z[0][0])))[0],1.)]
   for (w,u,v),z in p:ts.extend([(w,a,u,z),(w,b,v,z)])
 d={o:C.Counter() for o in OPS}
 for w,o,t,z in ts:d[o][t]+=z
 return d,ts

def single(f,o,d):
 c={f[:-len(t)]:n*math.exp(-.6*len(t)) for t,n in d[o].items() if t and len(t)<len(f) and f.endswith(t)}
 return normalize(c)
def mode_dist(c):return max(c,key=lambda k:(c[k],k)) if c else None
def ent(c):return -sum(p*math.log(p) for p in c.values() if p>0)
def last_mask(w,mask):return next((x for x in reversed(w) if x in mask),'?')
def mask_candidates(ts):
 # Context geometry from inferred root strings only; no predefined alphabet or vowel list.
 words=C.Counter()
 for w,o,t,z in ts:words[w]+=z
 chars=sorted(set(''.join(words)));n=len(chars)
 if n<2:return [frozenset(chars)]
 idx={x:i for i,x in enumerate(chars)}; mat=np.zeros((n,2*n+3));freq=np.zeros(n)
 for w,z in words.items():
  for j,x in enumerate(w):
   i=idx[x];freq[i]+=z
   mat[i,idx[w[j-1]] if j else 2*n]+=z
   mat[i,n+idx[w[j+1]] if j+1<len(w) else 2*n+1]+=z
   if j==len(w)-1:mat[i,2*n+2]+=z
 norm=mat/(freq[:,None]+1e-9); norm/=np.maximum(np.linalg.norm(norm,axis=1,keepdims=True),1e-9)
 sim=norm@norm.T; vals,vec=np.linalg.eigh(sim); out=set()
 for col in [-1,-2]:
  v=vec[:,col];order=np.argsort(v)
  for k in sorted(set([max(1,n//4),max(1,n//3),max(1,n//2),max(1,2*n//3)])):
   if k<n:out.add(frozenset(chars[i] for i in order[:k]));out.add(frozenset(chars[i] for i in order[-k:]))
  for sign in [-1,1]:
   m=frozenset(chars[i] for i in range(n) if sign*v[i]>0)
   if m and len(m)<n:out.add(m)
 out.add(frozenset(chars));return sorted(out,key=lambda m:(len(m),''.join(sorted(m))))
def select_mask(ts):
 # Leave-one-inferred-root-out PL prediction, weighted counts; complexity tie-break. Alternative segmentations from the same pair may occur in both folds; training-only heuristic, not a held-out score.
 pl=[(w,t,z) for w,o,t,z in ts if o=='PL']; masks=mask_candidates(ts)
 if not pl:return masks[0],0.
 def score(m):
  allc=C.defaultdict(C.Counter);by=C.defaultdict(C.Counter);glob=C.Counter();wg=C.defaultdict(C.Counter)
  for w,t,z in pl:
   k=last_mask(w,m);allc[k][t]+=z;by[(w,k)][t]+=z;glob[t]+=z;wg[w][t]+=z
  hit=0.;total=0.
  for w,t,z in pl:
   k=last_mask(w,m);c=allc[k]-by[(w,k)];c=c or (glob-wg[w]);hit+=z*(mode_dist(c)==t);total+=z
  return hit/max(total,1e-9)-.002*len(m)
 best=max(masks,key=lambda m:(score(m),-len(m),''.join(sorted(m))));return best,score(best)
def model(ts,feature,seed):
 if feature=='known':mask=frozenset(V);selection=None
 elif feature=='raw':mask=frozenset();selection=None
 else:
  mask,selection=select_mask(ts)
  if feature=='shuffle':
   chars=sorted(set(''.join(w for w,o,t,z in ts)));r=np.random.default_rng(seed+82);mask=frozenset(r.choice(chars,size=min(len(mask),len(chars)),replace=False).tolist()) if chars else frozenset()
 pl=C.defaultdict(C.Counter); onset=C.defaultdict(C.Counter)
 for w,o,t,z in ts:
  if o=='PL':pl[last_mask(w,mask)][t]+=z
  if o in ('LOC','ABL'):onset[w[-1]][t[0]]+=z
 def keys(w,o):
  keys=[]
  if feature!='raw':
   v=last_mask(w,mask);p=mode_dist(pl.get(v,{}));f=mode_dist(onset.get(w[-1],{}))
   group=(p,f) if o in ('LOC','ABL') else (p,w[-1] in mask) if o=='DAT' else (p,)
   if None not in group:keys.append(('class',)+group)
   keys.append(('mask',v,w[-1] if o in ('LOC','ABL') else w[-1] in mask if o=='DAT' else ''))
  return keys+[('tail2',w[-2:]),('tail1',w[-1]),('global',)]
 m={o:C.defaultdict(C.Counter) for o in OPS}
 def add(w,o,t,z):
  for k in keys(w,o):m[o][k][t]+=z
 for w,o,t,z in ts:add(w,o,t,z)
 def dist(w,o):
  # No defaultdict insertions during evaluation.
  for k in keys(w,o):
   if m[o].get(k):return normalize(m[o][k])
  return {}
 return mask,selection,add,dist

def generate(w,op,dist):
 for o in op.split('+'):
  t=mode_dist(dist(w,o))
  if t is None:return None
  w+=t
 return w
def chain_inventory(d,ops):
 out=C.Counter()
 for t in itertools.product(*(d[o].items() for o in ops)):
  tail=''.join(k for k,n in t);out[tail]+=math.prod(n for k,n in t)*math.exp(-.6*len(tail))
 return out
def parse_chain(x,y,chains):
 def opts(f,tails):
  return {f[:-len(t)]:n for t,n in tails.items() if len(t)<len(f) and f.endswith(t)}
 a,b=opts(x,chains[0]),opts(y,chains[1]);return mode_dist({w:a[w]*b[w] for w in a.keys()&b.keys()})
def evaluate(rows,roots,extra,new,ws,arm,seed):
 bound,feature,policy=ARMS[arm];d,ts=fit_bound(rows,roots,bound);mask,score,add,dist=model(ts,feature,seed);nd=C.Counter();newmass=0.
 # Frozen earlier representation reused for new operation; posterior over familiar PL root.
 for (a,b,x,y),gold in zip(extra,new):
  p={gold:1.} if bound=='gold' else single(x,a,d)
  if bound=='hard' and p:p={mode_dist(p):1.}
  for w,z in p.items():
   if y.startswith(w) and len(y)>len(w):add(w,b,y[len(w):],z);nd[y[len(w):]]+=z;newmass+=z
 d['DAT']=nd;pred={g:[] for g in GROUPS};chains=[chain_inventory(d,['PL',q]) for q in ['DAT','ABL']]
 for w in ws:
  row=('LOC','ABL',form(w,'LOC'),form(w,'ABL'));p=post(row,d);pred['boundary'].append(max(p,key=lambda z:(z[1],len(z[0][0])))[0][0] if p else None)
  for g,op in [('new-op','DAT'),('new-chain','PL+DAT'),('old-chain','PL+ABL')]:pred[g].append(generate(w,op,dist))
  pred['chain-parse'].append(parse_chain(form(w,'PL+DAT'),form(w,'PL+ABL'),chains))
 return pred,dict(mask=''.join(sorted(mask)),selection_score=score,new_training_mass=newmass,base_training_mass=sum(z for w,o,t,z in ts),audit_mask_true_vowels=len(mask&set(V)),audit_mask_size=len(mask)),d,dist

def select_query(ids,visible,d,dist):
 # Only LOC strings available. Diversity bonus for novel visible suffix/characters, no hidden PL.
 def score(i):
  x=visible[i];p=single(x,'LOC',d)
  if not p:return 3.+.01*len(set(x))
  q=C.Counter()
  for w,z in p.items():
   v=dist(w,'PL')
   if not v:q['?']+=z
   for t,n in v.items():q[t]+=z*n
  return ent(p)+ent(normalize(q))+2*q.get('?',0)+.05*(len(p)>1)
 return max(ids,key=lambda i:(score(i),-i))
def truth_for(ws):return {g:[w if g in ('boundary','chain-parse') else form(w,{'new-op':'DAT','new-chain':'PL+DAT','old-chain':'PL+ABL'}[g]) for w in ws] for g in GROUPS}
def metrics(p,t,groups):
 return {g+'-'+name:dict(correct=sum(p[g][i]==t[g][i] for i in ix),total=len(ix),answered=sum(p[g][i] is not None for i in ix)) for g in GROUPS for name,ix in groups.items()}
def one(seed,s,index=1,progress=False):
 rows,base,qs,pool,extra,new,ws,nreal,held=make(seed,s);t=truth_for(ws);groups={'all':list(range(len(ws))),'nonce':list(range(nreal,len(ws))),'real':list(range(nreal)),'held':[i for i,w in enumerate(ws) if held and (lastv(w)==held if s=='held-vowel' else w[-1]==held)]}; groups={k:v for k,v in groups.items() if v};r=np.random.default_rng(seed+100);order=r.permutation(len(qs)).tolist();out=dict(seed=seed,scenario=s,arm=s,status='complete',held=held,groups=groups,truth=t,arms={a:[] for a in ARMS}); selected={a:[] for a in ARMS}
 if progress:emit('LAB_RUN',dict(index=index,total=TOTAL,arm=s,seed=seed))
 for j,k in enumerate(BUDGETS,1):
  for a,(_,_,policy) in ARMS.items():
   ids=selected[a]
   # Batch greedy policy using previous checkpoint representation; no hidden answer within batch.
   if policy=='active' and len(ids)<k:
    oldrows=rows+[qs[i] for i in ids];oldroots=base+[pool[i] for i in ids];d,ts=fit_bound(oldrows,oldroots,'soft');_,_,_,dist=model(ts,'discover',seed)
    # Score every candidate once; use top-ranked batch, no repeat queries.
    remain=[i for i in range(len(qs)) if i not in ids]
    while len(ids)<k:
     i=select_query(remain,[q[2] for q in qs],d,dist);ids.append(i);remain.remove(i)
   elif policy=='random':ids[:]=order[:k]
   p,diag,_,_=evaluate(rows+[qs[i] for i in ids],base+[pool[i] for i in ids],extra,new,ws,a,seed)
   v=dict(budget=k,groups=metrics(p,t,groups),diagnostics=diag,query_ids=list(ids))
   if j==STEPS:v['predictions']=p
   out['arms'][a].append(v)
  if progress:emit('LAB_PROGRESS',dict(step=j,steps=STEPS))
 m=out['arms']['soft-active'][-1]['groups']['new-chain-all'];out['tests']=dict(final=dict(groups=dict(all=dict(exact=m['correct'],total=m['total']))));return out

def summarize(runs):
 agg=[];pairs=[];rng=np.random.default_rng(890)
 comparisons=[('clean',0,'new-chain-nonce','soft-discovered','soft-known'),('clean',0,'new-chain-nonce','soft-discovered','soft-raw'),('clean',0,'new-chain-nonce','soft-discovered','soft-shuffled')]
 for s in SCENARIOS:
  rs=[r for r in runs if r['scenario']==s]
  if not rs:continue
  for j,k in enumerate(BUDGETS):
   for a in ARMS:
    for g in sorted(set().union(*(r['arms'][a][j]['groups'] for r in rs))):
     ms=[r['arms'][a][j]['groups'][g] for r in rs if g in r['arms'][a][j]['groups']];m={key:sum(x[key] for x in ms) for key in ms[0]};agg.append(dict(scenario=s,budget=k,arm=a,group=g,**m,accuracy=m['correct']/m['total'],coverage=m['answered']/m['total']))
  for j in [0,3]:
   for g,a,b in [('boundary-nonce','soft-discovered','hard-discovered'),('new-chain-nonce','soft-discovered','hard-discovered'),('new-chain-nonce','soft-discovered','soft-known'),('new-chain-nonce','soft-discovered','soft-raw'),('new-chain-nonce','soft-discovered','soft-shuffled'),('new-chain-nonce','soft-active','soft-discovered'),('new-chain-nonce','soft-known','gold-known'),('new-chain-held','soft-discovered','soft-known')]:comparisons.append((s,j,g,a,b))
 for s,j,g,a,b in dict.fromkeys(comparisons):
  rs=[r for r in runs if r['scenario']==s and g in r['arms'][a][j]['groups']]
  if not rs:continue
  v=np.array([(r['arms'][a][j]['groups'][g]['correct']-r['arms'][b][j]['groups'][g]['correct'])/r['arms'][a][j]['groups'][g]['total'] for r in rs]);lo,hi=np.quantile(v[rng.integers(0,len(v),(10000,len(v)))].mean(1),[.025,.975]);pairs.append(dict(scenario=s,budget=BUDGETS[j],group=g,comparison=a+'-minus-'+b,n_seeds=len(v),difference=float(v.mean()),ci95=[float(lo),float(hi)],interpretation='üstünlük sinyali' if lo>0 else 'geride kalma sinyali' if hi<0 else 'fark gösterilemedi'))
 return dict(aggregates=agg,paired_seed_bootstrap=pairs,conclusion='Birincil: clean bütçe 0 nonce yeni zincir soft-discovered vs soft-raw; sparse/no-contrast bütçe 24 soft-active vs soft-discovered önceden tanımlı ikincil; diğerleri tanısal. Eşli CI tek başına çoklu karşılaştırma düzeltmesi değildir.')
def run(path,plan=None,progress=True):
 start=time.monotonic();r=dict(version='turkcenin-kesif-zinciri-1',experiment='Türkçenin Keşif Zinciri',display_name='Türkçenin Keşif Zinciri',state='running',config=dict(seeds=list(SEEDS),scenarios=SCENARIOS,arms=ARMS,budgets=BUDGETS,limitations=LIMITS),runs=[])
 try:
  for i,(seed,s) in enumerate(plan if plan is not None else itertools.product(SEEDS,SCENARIOS),1):
   r['runs'].append(one(seed,s,i,progress))
   if i%64==0:save(path,r)
  r['summary']=summarize(r['runs']);r['state']='complete'
 except BaseException as e:r['state']='error';r['error']=repr(e);raise
 finally:r['elapsed_seconds']=time.monotonic()-start;save(path,r)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('mode',nargs='?',default='fresh');p.add_argument('--steps',type=int,default=STEPS);p.add_argument('--output');p.add_argument('--self-test',action='store_true');a=p.parse_args()
 if a.self_test:
  with tempfile.TemporaryDirectory() as tmp:
   f=os.path.join(tmp,'r.json');run(f,list(itertools.product([17],SCENARIOS)),False);r=json.load(open(f));assert r['state']=='complete' and len(r['runs'])==8
   for row in r['runs']:
    rows,base,qs,pool,extra,new,ws,nreal,held=make(row['seed'],row['scenario']);assert len(set(base+pool+new))==128 and not set(ws)&set(base+pool+new)
    for a,check in row['arms'].items():
     assert check[-1]['groups']==metrics(check[-1]['predictions'],row['truth'],row['groups'])
     for i,m in enumerate(check):assert len(set(m['query_ids']))==BUDGETS[i] and all(0<=j<len(qs) for j in m['query_ids'])
     if a!='soft-active':assert check[-1]['query_ids']==row['arms']['soft-discovered'][-1]['query_ids']
    assert row['arms']['soft-active'][0]['groups']==row['arms']['soft-discovered'][0]['groups']
  print('8 worlds, 256 checkpoints; metrics, query budget, matched controls and disjoint roots verified.')
 elif a.output and a.steps==STEPS:run(a.output)
 else:raise SystemExit('Expected --steps 4 --output path')
