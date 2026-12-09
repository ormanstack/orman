"""Paired abstraction-transfer test; frozen evaluation only, all labels hidden until scored."""
import argparse, hashlib, itertools, json, time, traceback, statistics, math
from pathlib import Path
from collections import Counter
import numpy as np
ID='orman-anlamin-mirasi'; N=1024; BUDGET=384
OPS=('and','or','xor'); SIZES=(4,8,16,24)
PATTERNS=[('and',('xor',0,1),2),('xor',('and',0,1),2),('or',('xor',0,1),2),('xor',('or',0,1),2)]
GENERIC=[(a,(b,0,1),2) for a in OPS for b in OPS]
REG=('related','novel','noise','outside'); ARMS=('cold','balanced_raw','learned_gate','generic_gate','shuffled_gate','strong_generic_gate')
def emit(tag,x): print(tag+' '+json.dumps(x,ensure_ascii=False),flush=True)
def key(x):return json.dumps(x,separators=(',',':'))
def freeze(x):return tuple(map(freeze,x)) if isinstance(x,list) else x
def leaves(t):return [t] if isinstance(t,int) else leaves(t[1])+leaves(t[2])
def size(t):return len(leaves(t))
def sub(t,p):return int(p[t]) if isinstance(t,int) else (t[0],sub(t[1],p),sub(t[2],p))
def canon(t):
 def c(x):
  if isinstance(x,int):return x
  return (x[0],*sorted((c(x[1]),c(x[2])),key=key))
 p={}
 def a(x):
  if isinstance(x,int):
   if x not in p:p[x]=len(p)
   return p[x]
  return (x[0],a(x[1]),a(x[2]))
 return a(c(t))
def evaluate(t,X):
 if isinstance(t,int):return X[:,t]
 a,b=evaluate(t[1],X),evaluate(t[2],X)
 return {'and':np.bitwise_and,'or':np.bitwise_or,'xor':np.bitwise_xor}[t[0]](a,b)
def data(seed,n,rule,noise):
 r=np.random.default_rng(seed);X=np.array(list(itertools.product((0,1),repeat=n)),dtype=np.uint8);p=r.permutation(len(X));k=len(X)//2;v=len(X)//4
 y=evaluate(rule,X);obs=y^(r.random(len(y))<noise).astype(np.uint8)
 return X,y,obs,p[:k],p[k:k+v//2],p[k+v//2:k+v],p[k+v:]
def search(X,y,V,vy,library,budget,seed):
 # Search gets only discovery rows; validation scores used after search, never exam inputs.
 n=X.shape[1];seen=set();pool=[];work=0;nodes=0;validwork=0
 def add(t):
  nonlocal work,nodes
  if work>=budget:return
  k=key(t)
  if k in seen:return
  seen.add(k);p=evaluate(t,X);work+=1;nodes+=(2*size(t)-1)*len(X)
  pool.append((int(np.sum(p!=y))+.15*size(t),size(t),k,t))
 for i in range(n):add(i)
 # Give abstractions a bounded share, round-robin over motifs, not an unlimited prior.
 r=np.random.default_rng(seed);ps=list(itertools.permutations(range(n),3));r.shuffle(ps)
 for p in ps:
  for m in library:
   if work>=budget//3:break
   add(sub(m,p))
  if work>=budget//3 or not library:break
 for _ in range(5):
  prev=work;beam=sorted(pool,key=lambda q:q[:3])[:24]
  for _,_,_,t in beam:
   if size(t)>=4:continue
   for i in range(n):
    if i in leaves(t):continue
    for op in OPS:add((op,t,i))
    if work>=budget:break
   if work>=budget:break
  if work>=budget or work==prev:break
 base=min((q for q in pool if q[1]==1),key=lambda q:q[:3]);short=sorted(pool,key=lambda q:q[:3])[:8]
 def score(q):
  nonlocal validwork
  validwork+=(2*q[1]-1)*len(V)
  return int(np.sum(evaluate(q[3],V)!=vy))+.35*(q[1]-1)
 choices=[(score(q),q) for q in [base]+short];bs=choices[0][0];s,w=min(choices,key=lambda v:(v[0],*v[1][:3]));
 if w[1]>1 and bs-s<1.0:s,w=choices[0]
 return w[3],work,nodes+validwork,float(bs-s)
def source(seed,fam):
 counts=Counter();trace=[]
 for i in range(8):
  r=np.random.default_rng(seed+17*i);p=r.choice(5,3,replace=False).tolist();rule=sub(PATTERNS[fam],p) if i<6 else p[0]
  X,t,y,tr,v1,v2,te=data(seed+1000+i,5,rule,.025 if i<6 else .25)
  tree,w,n,g=search(X[tr],y[tr],X[np.r_[v1,v2]],y[np.r_[v1,v2]],(),BUDGET,seed+i)
  a=canon(tree);ok=size(tree)==3 and len(set(leaves(tree)))==3 and g>=1.0
  if ok:counts[key(a)]+=1
  trace.append({'task':i,'selected':tree,'abstract':a,'eligible':ok,'validation_gain':g,'candidates':w,'node_rows':n})
 lib=[json.loads(k) for k,c in counts.most_common() if c>=2][:2];raw=key(lib).encode();return raw,trace
def target(seed,reg,fam,raw):
 r=np.random.default_rng(seed);p=r.choice(6,4,replace=False).tolist();m=PATTERNS[fam] if reg!='novel' else PATTERNS[(fam+1)%4];rule=('and' if fam%2 else 'xor',sub(m,p[:3]),p[3]);noise=.035
 if reg=='noise':rule=p[0];noise=.30
 if reg=='outside':rule=('xor',('xor',('xor',('xor',0,1),2),3),4)
 X,t,y,tr,v1,v2,te=data(seed+39,6,rule,noise);lib=tuple(freeze(x) for x in json.loads(raw));
 def perturb(x):return x if isinstance(x,int) else (OPS[(OPS.index(x[0])+1)%3],perturb(x[1]),perturb(x[2]))
 libs={'learned':lib,'generic':tuple(GENERIC[:len(lib)]),'shuffled':tuple(perturb(x) for x in lib),'strong_generic':tuple(GENERIC)}
 out={a:[] for a in ARMS}
 for k in SIZES:
  xx,yy=X[tr[:k]],y[tr[:k]];V,vy=X[v1],y[v1];G,gy=X[v2],y[v2]
  base,bw,bn,_=search(xx,yy,V,vy,(),BUDGET//2,seed+k)
  cold,cw,cn,_=search(xx,yy,X[np.r_[v1,v2]],y[np.r_[v1,v2]],(),BUDGET,seed+k)
  def record(a,tree,w,n,used,gap):
   # exam feature/label access only after all decisions for this arm are frozen
   out[a].append({'examples':k,'correct':int(np.sum(evaluate(tree,X[te])==t[te])),'total':len(te),'candidates':w,'node_rows':n,'selected':tree,'macro_branch_used':used,'gate_gain':gap,'complex':size(tree)>1})
  record('cold',cold,cw,cn,False,None)
  def loss(t):return int(np.sum(evaluate(t,G)!=gy))+.35*(size(t)-1)
  bs=loss(base)
  for name,library in libs.items():
   alt,aw,an,_=search(xx,yy,V,vy,library,BUDGET//2,seed+k)
   gain=bs-loss(alt); n=bn+an+(2*size(base)+2*size(alt)-2)*len(G);w=bw+aw
   if name=='learned':
    # Identical search branches; only acceptance threshold differs.
    use=gain>0 and bool(library);record('balanced_raw',alt if use else base,w,n,use,gain)
   use=gain>=1.0 and bool(library);record(name+'_gate',alt if use else base,w,n,use,gain)
 return {'regime':reg,'splits':[tr.tolist(),v1.tolist(),v2.tolist(),te.tolist()],'arms':out}
def main(path,n,quick):
 start=time.monotonic();r={'version':ID,'display_name':'Orman — Anlamın Mirası / Ana Lab','state':'running','runs':[],'worlds':[],'config':{'worlds':n,'budget':BUDGET,'sizes':SIZES,'dev_only':quick,'source_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.iterdir() if p.suffix in ('.py','.json')}}};done=0;total=n*len(REG)*len(ARMS)*len(SIZES)
 try:
  emit('LAB_RUN',{'index':1,'total':2,'arm':'Öğrenilmiş soyutlama ve güvenli aktarım'});emit('LAB_ELI5',{'text':'Orman eski anlam parçalarını yeni kavramlarda deniyor; bağımsız kanıt desteklemiyorsa eski öğrenme yoluna dönüyor.'})
  for i in range(n):
   seed=(2468300000 if quick else 2468400000)+i*10000;fam=i%4;raw,trace=source(seed,fam);w={'seed':seed,'family':fam,'library':json.loads(raw),'library_sha256':hashlib.sha256(raw).hexdigest(),'donor_trace':trace,'targets':[]}
   for j,reg in enumerate(REG):w['targets'].append(target(seed+3000+j*100,reg,fam,raw));done+=len(ARMS)*len(SIZES)
   r['worlds'].append(w);emit('LAB_PROGRESS',{'step':i+1,'steps':n,'overall_completed':done,'overall_planned':total,'overall_unit':'öğrenici-kavram-bütçe sınaması'})
  r['runs'].append({'arm':'Aktarım','status':'complete','exact':0,'total':0});emit('LAB_RUN',{'index':2,'total':2,'arm':'Eşleştirilmiş sonuçların denetimi'})
  r['summary']={};r['paired']={};r['nonempty_library']=sum(bool(w['library']) for w in r['worlds'])
  # Predeclared family of 20 comparisons, independent lineage as unit. Bonferroni normal intervals; descriptive if small n.
  pairs=[('learned_gate',b) for b in ('cold','balanced_raw','generic_gate','shuffled_gate','strong_generic_gate')];z=statistics.NormalDist().inv_cdf(1-.05/(2*len(REG)*len(pairs)))
  for j,reg in enumerate(REG):
   ts=[w['targets'][j] for w in r['worlds']];r['summary'][reg]={}
   for a in ARMS:
    r['summary'][reg][a]=[{'examples':k,'accuracy':float(np.mean([t['arms'][a][h]['correct']/t['arms'][a][h]['total'] for t in ts])),'mean_candidates':float(np.mean([t['arms'][a][h]['candidates'] for t in ts])),'mean_node_rows':float(np.mean([t['arms'][a][h]['node_rows'] for t in ts])),'branch_rate':float(np.mean([t['arms'][a][h]['macro_branch_used'] for t in ts]))} for h,k in enumerate(SIZES)]
   for a,b in pairs:
    d=np.array([np.mean([x['correct']/x['total']-y['correct']/y['total'] for x,y in zip(t['arms'][a],t['arms'][b])]) for t in ts]);mu=float(d.mean());se=float(d.std(ddof=1)/math.sqrt(n)) if n>1 else None;lo=mu-z*se if se is not None else None;hi=mu+z*se if se is not None else None
    r['paired'][reg+'_'+a+'_vs_'+b]={'n':n,'mean_curve_gain':mu,'lower':lo,'upper':hi,'wins':int((d>0).sum()),'ties':int((d==0).sum()),'supported_3pp':bool(n>=128 and lo is not None and lo>.03),'noninferior_2pp':bool(n>=128 and lo is not None and lo>-.02)}
  r['analysis']={'primary':'related learned_gate vs cold and strong_generic_gate: lower > .03; novel learned_gate vs cold: lower > -.02','family_size':len(REG)*len(pairs),'confidence':'approximate Bonferroni normal intervals over independent lineages; not a proof of CPU parity','passed':bool(r['paired']['related_learned_gate_vs_cold']['supported_3pp'] and r['paired']['related_learned_gate_vs_strong_generic_gate']['supported_3pp'] and r['paired']['novel_learned_gate_vs_cold']['noninferior_2pp'])}
  r['limitations']='Fixed Boolean grammar, related donor motifs designed by generator, separate fit per budget; 16 validation rows count as information. Same candidate cap, different candidate and node-row usage; wall CPU not equal. Strong generic macro bank has all nine operator-pair types but bounded search. No hindsight or real Turkish. Source learning costs reported separately, no source costs in target budget. No external access.';r['runs'].append({'arm':'Rapor','status':'complete','exact':0,'total':0});r['state']='complete'
 except KeyboardInterrupt:r['state']='interrupted';raise
 except BaseException:r['state']='error';r['error']=traceback.format_exc();raise
 finally:r['elapsed_seconds']=time.monotonic()-start;Path(path).write_text(json.dumps(r,ensure_ascii=False))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('mode',nargs='?',default='fresh');p.add_argument('--steps',type=int,default=N);p.add_argument('--output',required=True);p.add_argument('--quick',action='store_true');a=p.parse_args();main(a.output,8 if a.quick else a.steps,a.quick)
