"""Bounded symbolic abstraction transfer; independent test combinations never used in fit."""
import argparse, hashlib, itertools, json, os, time, traceback
from collections import Counter
from pathlib import Path
import numpy as np
ID='orman-anlamin-mirasi-smoke'; N=64; BUDGET=384
ARMS=('cold','learned','generic','shuffled'); REG=('related','novel','noise','outside'); SIZES=(4,8,16,24)
OPS=('and','or','xor')
PATTERNS=[('and',('xor',0,1),2),('xor',('and',0,1),2),('or',('xor',0,1),2),('xor',('or',0,1),2)]
GENERIC=[('and',('and',0,1),2),('or',('or',0,1),2),('xor',('xor',0,1),2),('or',('and',0,1),2)]
def emit(tag,obj): print(tag+' '+json.dumps(obj,ensure_ascii=False),flush=True)
def key(x):return json.dumps(x,separators=(',',':'))
def freeze(x):return tuple(map(freeze,x)) if isinstance(x,list) else x
def leaves(t):return [t] if isinstance(t,int) else leaves(t[1])+leaves(t[2])
def size(t):return len(leaves(t))
def substitute(t,p):return p[t] if isinstance(t,int) else (t[0],substitute(t[1],p),substitute(t[2],p))
def abstract(t):
 p={}
 def rec(x):
  if isinstance(x,int):
   if x not in p:p[x]=len(p)
   return p[x]
  return (x[0],rec(x[1]),rec(x[2]))
 return rec(t)
def canon(t):
 # Commutative node canonicalization, followed by alpha-renaming; no labels.
 def c(x):
  if isinstance(x,int):return x
  a,b=c(x[1]),c(x[2]);return (x[0],*sorted((a,b),key=key))
 return abstract(c(t))
def evaluate(t,X):
 if isinstance(t,int):return X[:,t]
 a,b=evaluate(t[1],X),evaluate(t[2],X)
 return {'and':np.bitwise_and,'or':np.bitwise_or,'xor':np.bitwise_xor}[t[0]](a,b)
def data(seed,n,rule,noise):
 r=np.random.default_rng(seed);X=np.array(list(itertools.product((0,1),repeat=n)),dtype=np.uint8);perm=r.permutation(len(X)); k=len(X)//2;v=len(X)//4
 y=evaluate(rule,X) if rule is not None else np.zeros(len(X),dtype=np.uint8)
 observed=y^(r.random(len(y))<noise).astype(np.uint8)
 return X,y,observed,perm[:k],perm[k:k+v],perm[k+v:]
def fit(X,y,tr,val,library,budget=BUDGET):
 # A macro is an abstract tree, not a table of target answers. All evaluated candidates pay the same row budget.
 n=X.shape[1]; seen=set(); pool=[]; work=0
 def add(t):
  nonlocal work
  if work>=budget:return
  p=evaluate(t,X);k=p.tobytes()
  if k in seen:return
  seen.add(k);work+=1;err=int(np.sum(p[tr]!=y[tr]));pool.append((err+.15*size(t),size(t),key(t),t,p))
 for i in range(n):add(i)
 # Equal caps, shared atom seeds; learned/fixed macro candidates spend budget, not free scores.
 for m in library:
  for p in itertools.permutations(range(n),len(set(leaves(m)))):
   add(substitute(m,p))
   if work>=budget:break
  if work>=budget:break
 # Training-only residual ranking, bounded iterative extension; expand same beam in all arms.
 for _ in range(4):
  if work>=budget:break
  beam=sorted(pool,key=lambda q:q[:3])[:16];prev=work
  for _,_,_,t,_p in beam:
   if size(t)>=4:continue
   for i in range(n):
    if i in leaves(t):continue
    for op in OPS:add((op,t,i))
    if work>=budget:break
   if work>=budget:break
  if work==prev:break
 ranked=sorted(pool,key=lambda q:q[:3]);base=min((q for q in pool if q[1]==1),key=lambda q:q[:3]);short=ranked[:8];
 # Independent validation block; baseline is included, no test answers.
 def score(q):return int(np.sum(q[4][val]!=y[val]))+.35*(q[1]-1)
 winner=min([base]+short,key=lambda q:(score(q),q[0],q[2]));
 if winner[1]>1 and score(base)-score(winner)<1.0:winner=base
 return winner[3],winner[4],work,len(short)+1,float(score(base)-score(winner))
def source(seed,fam):
 counts=Counter();trace=[]
 for i in range(8):
  r=np.random.default_rng(seed+17*i);p=r.choice(5,3,replace=False).tolist();rule=substitute(PATTERNS[fam],p) if i<6 else int(p[0]);X,t,y,tr,v,te=data(seed+1000+i,5,rule,.025 if i<6 else .25)
  tree,pred,w,vw,gain=fit(X,y,tr,v,(),BUDGET)
  a=canon(tree);eligible=size(tree)==3 and len(set(leaves(tree)))==3 and gain>=1.0
  if eligible:counts[key(a)]+=1
  trace.append({'task':i,'selected':tree,'abstract':a,'accepted_for_library':eligible,'validation_gain':gain,'work':w,'validation_work':vw})
 # At least two independently generated donor tasks; serialization boundary is real.
 library=[json.loads(k) for k,c in counts.most_common() if c>=2][:2];raw=json.dumps(library,separators=(',',':')).encode();return raw,trace

def target(seed,reg,fam,raw):
 r=np.random.default_rng(seed);p=r.choice(6,4,replace=False).tolist();m=PATTERNS[fam] if reg!='novel' else GENERIC[(fam+3)%4];rule=('and' if fam%2 else 'xor',substitute(m,p[:3]),p[3]);noise=.035
 if reg=='noise':rule=int(p[0]);noise=.30
 if reg=='outside':rule=('xor',('xor',('xor',('xor',0,1),2),3),4)
 X,t,y,tr,v,te=data(seed+39,6,rule,noise);lib=tuple(freeze(x) for x in json.loads(raw));
 def perturb(x):return x if isinstance(x,int) else (OPS[(OPS.index(x[0])+1)%3],perturb(x[1]),perturb(x[2]))
 libs={'cold':(),'learned':lib,'generic':tuple(GENERIC[:len(lib)]),'shuffled':tuple(perturb(x) for x in lib)}
 out={}
 for a in ARMS:
  rows=[]
  for k in SIZES:
   tree,pred,w,vw,gain=fit(X,y,tr[:k],v,libs[a]);rows.append({'examples':k,'correct':int(np.sum(pred[te]==t[te])),'total':len(te),'work':w*k+vw*len(v),'candidate_evals':w,'selected':tree,'validation_gain':gain,'complex':size(tree)>1})
  out[a]=rows
 return {'regime':reg,'splits':[tr.tolist(),v.tolist(),te.tolist()],'arms':out}
def main(path,n,quick):
 start=time.monotonic();report={'version':ID,'display_name':'Orman — Anlamın Mirası / Smoke','state':'running','runs':[],'worlds':[],'config':{'worlds':n,'budget':BUDGET,'sizes':SIZES,'dev_only':quick,'source_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.iterdir() if p.suffix in ('.py','.json')}}};total=n*len(REG)*len(ARMS)*len(SIZES);done=0
 try:
  emit('LAB_RUN',{'index':1,'total':2,'arm':'Soyutlama ve yeni kavramlara aktarım'});emit('LAB_ELI5',{'text':'Önceki görevlerden çıkan anlam parçaları, yeni görevlerin ayrı gözlem ve sınav kayıtlarında sınanıyor.'})
  for i in range(n):
   seed=(2468100000 if quick else 2468200000)+i*10000;fam=i%4;raw,trace=source(seed,fam);w={'seed':seed,'library':json.loads(raw),'library_sha256':hashlib.sha256(raw).hexdigest(),'donor_trace':trace,'targets':[]}
   for j,reg in enumerate(REG):
    w['targets'].append(target(seed+3000+j*100,reg,fam,raw));done+=len(ARMS)*len(SIZES);emit('LAB_PROGRESS',{'step':done,'steps':total,'overall_completed':done,'overall_planned':total,'overall_unit':'öğrenici-kavram-bütçe sınaması'})
   report['worlds'].append(w)
  report['runs'].append({'arm':'Aktarım','status':'complete','exact':0,'total':0});emit('LAB_RUN',{'index':2,'total':2,'arm':'Bağımsız yaşam bazında karşılaştırma'})
  report['summary']={reg:{a:[{'examples':k,'accuracy':float(np.mean([t['arms'][a][j]['correct']/t['arms'][a][j]['total'] for w in report['worlds'] for t in w['targets'] if t['regime']==reg])),'mean_work':float(np.mean([t['arms'][a][j]['work'] for w in report['worlds'] for t in w['targets'] if t['regime']==reg])),'complex_rate':float(np.mean([t['arms'][a][j]['complex'] for w in report['worlds'] for t in w['targets'] if t['regime']==reg]))} for j,k in enumerate(SIZES)] for a in ARMS} for reg in REG}
  report['nonempty_library']=sum(bool(w['library']) for w in report['worlds']);report['paired']={}
  for reg in REG:
   ts=[next(t for t in w['targets'] if t['regime']==reg) for w in report['worlds']]
   for a in ARMS[1:]:
    dif=np.array([np.mean([x['correct']/x['total']-y['correct']/y['total'] for x,y in zip(t['arms'][a],t['arms']['cold'])]) for t in ts]);report['paired'][reg+'_'+a]={'mean_curve_gain':float(dif.mean()),'wins':int((dif>0).sum()),'ties':int((dif==0).sum()),'n':len(dif)}
  report['limitations']='Exploratory independent lineages, no confirmed inference. Binary label rules, fixed grammar, bounded search, shared motif prior designed by generator. Validation size fixed and counts toward information. Candidate caps equal, actual work may differ; CPU parity not established. No hindsight or real Turkish; source exam scores not used; no natural tool execution.';report['runs'].append({'arm':'Rapor','status':'complete','exact':0,'total':0});report['state']='complete'
 except KeyboardInterrupt:report['state']='interrupted';raise
 except BaseException:report['state']='error';report['error']=traceback.format_exc();raise
 finally:
  report['elapsed_seconds']=time.monotonic()-start;Path(path).write_text(json.dumps(report,ensure_ascii=False))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('mode',nargs='?',default='fresh');p.add_argument('--steps',type=int,default=N);p.add_argument('--output',required=True);p.add_argument('--quick',action='store_true');a=p.parse_args();main(a.output,4 if a.quick else a.steps,a.quick)
