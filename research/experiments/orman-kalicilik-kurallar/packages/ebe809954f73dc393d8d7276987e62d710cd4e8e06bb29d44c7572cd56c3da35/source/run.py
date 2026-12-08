"""Controlled rule learning and consolidation; no Turkish or neural-weight claim."""
import os
for v in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'): os.environ[v]='1'
import argparse,json,time,hashlib,io
from pathlib import Path
import numpy as np
SEEDS=list(range(31001,31021)); WORLDS=['sign','shift','permutation']; NOISE=[0.,.1,.2,.3]; KS=[1,2,4,8,16,32,64]; DIMS=[64,128,256]; METHODS=['nearest','sign','shift','permutation','selected']; STEPS=12; TOTAL=len(SEEDS)*len(WORLDS)*len(NOISE)

def emit(k,o): print(k+' '+json.dumps(o,ensure_ascii=False,allow_nan=False,separators=(',',':')),flush=True)
def save(p,o):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix('.tmp');q.write_text(json.dumps(o,ensure_ascii=False,allow_nan=False,separators=(',',':')),encoding='utf-8');os.replace(q,p)
def bits(r,n,d):return (r.integers(0,2,(n,d),dtype=np.int8)*2-1).astype(np.int8)
def new_rule(r,d,world):
 p=np.arange(d,dtype=np.int16)
 if world=='shift':p=np.roll(p,int(r.integers(1,d)))
 if world=='permutation':p=r.permutation(d).astype(np.int16)
 return p,bits(r,1,d)[0]
def apply(rule,x):return x[:,rule[0]]*rule[1]
def fit(x,y,method):
 d=x.shape[1]; c=y.astype(np.int32).T@x.astype(np.int32)
 if method=='sign':p=np.arange(d,dtype=np.int16)
 elif method=='shift':
  ix=np.arange(d); shifts=np.stack([np.roll(ix,s) for s in range(d)])
  p=shifts[np.argmax(np.abs(c[ix,shifts]).sum(1))].astype(np.int16)
 elif method=='permutation':
  # Independent coordinate matching, not a constrained bijection. Ambiguities are not magically resolved.
  p=np.abs(c).argmax(1).astype(np.int16)
 else:raise ValueError(method)
 s=np.where(c[np.arange(d),p]>=0,1,-1).astype(np.int8)
 return p,s

def nearest(x,y,q):return y[(q.astype(np.int32)@x.astype(np.int32).T).argmax(1)]
def choose(x,y):
 # Deterministic inner split on support only; no clean oracle or final query used.
 if len(x)<4:return 'sign'
 n=max(1,len(x)//4);a=x[:-n];b=y[:-n];q=x[-n:];t=y[-n:]
 return max(('sign','shift','permutation'),key=lambda m: float(np.mean(apply(fit(a,b,m),q)==t)))
def evaluate(pred,t,decoys=None):
 ok=(pred==t); exact=ok.all(1)
 out={'correct':int(exact.sum()),'total':len(t),'bits_correct':int(ok.sum()),'bits_total':int(ok.size)}
 if decoys is not None:
  # Strict win: ties are failures. Candidate bank is diagnostic only, not used to generate predictions.
  a=ok.sum(1);b=(pred[:,None,:]==decoys).sum(2);win=(a[:,None]>b).all(1)
  out['candidate_correct']=int(win.sum());out['candidate_total']=len(t)
 return out

def hard_decoys(r,t):
 q,d=t.shape;out=np.repeat(t[:,None,:],6,axis=1)
 for j,k in enumerate([1,2,4,8,16,32]):
  for i in range(q):out[i,j,r.choice(d,k,replace=False)]*=-1
 return out

def fresh(r,n,d,seen):
 rows=[]
 while len(rows)<n:
  for a in bits(r,max(16,n-len(rows)),d):
   k=a.tobytes()
   if k not in seen:seen.add(k);rows.append(a)
   if len(rows)==n:break
 return np.stack(rows)

def dataset(seed,d,world,noise,nq=128,maxk=64):
 # Same inputs, rules and noise uniforms across noise levels. Worlds share seed, not exact rules.
 r=np.random.default_rng(seed*1009+d+WORLDS.index(world)*1000003);seen=set();data=[]
 for i in range(4):
  rule=new_rule(r,d,world);x=fresh(r,maxk,d,seen);q=fresh(r,nq,d,seen);y=apply(rule,x);y=y*np.where(r.random(y.shape)<noise,-1,1).astype(np.int8);t=apply(rule,q)
  data.append(dict(rule=rule,x=x,y=y,q=q,t=t,decoys=hard_decoys(r,t)))
 return data,fresh(r,nq,d,seen)

def trained(data,k,m):
 x,y=data['x'][:k],data['y'][:k]
 if m=='nearest':return (x.copy(),y.copy()),'nearest'
 chosen=choose(x,y) if m=='selected' else m
 return fit(x,y,chosen),chosen

def predict(state,m,q):return nearest(*state,q) if m=='nearest' else apply(state,q)
def state_blob(state):
 b=io.BytesIO();np.savez(b,a=state[0],b=state[1]);return b.getvalue()
def from_blob(b):
 with np.load(io.BytesIO(b),allow_pickle=False) as z:return z['a'].copy(),z['b'].copy()
def digest(state):return hashlib.sha256(state[0].tobytes()+state[1].tobytes()).hexdigest()
def dose(data,ks):
 out=[]
 for k in ks:
  for m in METHODS:
   s,chosen=trained(data,k,m);p=predict(s,m,data['q']);v=evaluate(p,data['t'],data['decoys']);v.update(support=k,method=m,selected_family=chosen,bytes=sum(x.nbytes for x in s))
   if m!='nearest':
    v['operator_coordinate_correct']=int(((s[0]==data['rule'][0])&(s[1]==data['rule'][1])).sum());v['operator_coordinate_total']=len(s[0]);v['operator_unique_inputs']=len(np.unique(s[0]))
   out.append(v)
 return out

def composition(data,q,k):
 # No composed input-output examples are supplied. Evaluate all fixed sequences, including reversals.
 sequences=[(0,1),(1,0),(0,2),(2,0),(1,2,3),(3,2,1),(0,1,2,3),(3,2,1,0)]
 out=[]
 for m in METHODS:
  ss=[trained(a,k,m)[0] for a in data]
  for seq in sequences:
   t=q.copy();p=q.copy()
   for j in seq:t=apply(data[j]['rule'],t);p=predict(ss[j],m,p)
   out.append({'method':m,'sequence':list(seq),**evaluate(p,t)})
  for seq in [(0,1),(0,2),(1,2,3),(0,1,2,3)]:
   rev=seq[::-1];ts=[];ps=[]
   for order in [seq,rev]:
    t=q.copy();p=q.copy()
    for j in order:t=apply(data[j]['rule'],t);p=predict(ss[j],m,p)
    ts.append(t);ps.append(p)
   diff=(ts[0]!=ts[1]).any(1);pair=(ps[0]==ts[0]).all(1)&(ps[1]==ts[1]).all(1)&diff
   out.append({'method':m,'order_pair':list(seq),'correct':int(pair.sum()),'total':int(diff.sum()),'commuting_queries':int((~diff).sum())})
 return out

def consolidation(data,k):
 out=[]
 for m in METHODS:
  for j,a in enumerate(data):
   s,chosen=trained(a,k,m);before=predict(s,m,a['q']);b=state_blob(s);h=digest(s);del s
   # Episodic learner may not retain its support after purge. Parameterized rule is reconstructed only from saved bytes.
   if m=='nearest':after=None;stored=0;identical=None
   else:
    s=from_blob(b);assert digest(s)==h;after=predict(s,m,a['q']);stored=sum(x.nbytes for x in s);identical=bool(np.array_equal(before,after));assert identical
   out.append({'method':m,'rule':j,'selected_family':chosen,'before':evaluate(before,a['t']),'after':evaluate(after,a['t']) if after is not None else {'correct':0,'total':len(a['t']),'bits_correct':0,'bits_total':int(a['t'].size),'abstained':len(a['t'])},'stored_payload_bytes':stored,'serialized_bytes':len(b) if m!='nearest' else 0,'support_payload_bytes':int(a['x'][:k].nbytes+a['y'][:k].nbytes),'bit_identical_predictions':identical,'state_sha256':h if m!='nearest' else None})
 return out

def waves(data,k):
 # Explicit task ID. Compare full slots, FIFO capacity 2, shared fit with all examples, and shared new-only fit.
 # Shared fits have no task IDs and are intentionally interference controls, not equal-compute competitors.
 out=[]
 for m in ['sign','shift','permutation','selected']:
  slots=[];hashes=[]
  for w,a in enumerate(data):
   s,_=trained(a,k,m);slots.append(s);hashes.append(digest(s));assert [digest(v) for v in slots]==hashes
   xx=np.concatenate([v['x'][:k] for v in data[:w+1]]);yy=np.concatenate([v['y'][:k] for v in data[:w+1]])
   pooled=fit(xx,yy,choose(xx,yy) if m=='selected' else m)
   for j,v in enumerate(data[:w+1]):
    for arm,state in [('full_slots',slots[j]),('fifo2',slots[j] if j>=w-1 else None),('shared_all',pooled),('shared_new',slots[-1])]:
     score=evaluate(apply(state,v['q']),v['t']) if state is not None else {'correct':0,'total':len(v['t']),'bits_correct':0,'bits_total':int(v['t'].size),'abstained':len(v['t'])}
     size=sum(sum(x.nbytes for x in z) for z in slots) if arm=='full_slots' else sum(sum(x.nbytes for x in z) for z in slots[-2:]) if arm=='fifo2' else sum(x.nbytes for x in (pooled if arm=='shared_all' else slots[-1]))
     out.append({'method':m,'arm':arm,'wave':w,'rule':j,'payload_bytes':size,**score})
 return out

def total(rows):return {'correct':sum(r['correct'] for r in rows),'total':sum(r['total'] for r in rows)}
def run_one(seed,world,noise,dims=DIMS,ks=KS,nq=128,run_index=1):
 rec={'seed':seed,'world':world,'noise':noise,'status':'complete','dimensions':[]};metrics={};t0=time.monotonic()
 # Full tasks for each dimension. Live aggregates use selected family; current dimension, metrics reset each dimension.
 for di,d in enumerate(dims):
  metrics={};data,q=dataset(seed,d,world,noise,nq,max(ks));k=max(ks);part={'dimension':d}
  for j,(key,msg,fn) in enumerate([('dose','Az örnekle dönüşümü öğrenip yakın çeldiricilere karşı sınayacağız.',lambda:dose(data[0],ks)),('composition','Ayrı öğrenilen dönüşümleri yeni sıralarda birleştiriyoruz.',lambda:composition(data,q,k)),('consolidation','Geçici örnekleri kaldırıp saklanan kuralı yeniden açıyoruz.',lambda:consolidation(data,k)),('waves','Yeni kurallar geldikçe eski kuralların korunmasını ölçüyoruz.',lambda:waves(data,k))],1):
   emit('LAB_ELI5',{'text':f'{d} boyut · {msg}'});v=fn();part[key]=v
   if key=='dose':metric=total([r for r in v if r['method']=='selected' and r['support']==k])
   elif key=='composition':metric=total([r for r in v if r['method']=='selected' and 'sequence' in r])
   elif key=='consolidation':metric=total([r['after'] for r in v if r['method']=='selected'])
   else:metric=total([r for r in v if r['method']=='selected' and r['arm']=='full_slots' and r['wave']==3 and r['rule']<3])
   metrics[key]=metric;step=di*4+j;emit('LAB_PROGRESS',{'step':step,'steps':len(dims)*4});emit('LAB_LIVE',{'run':run_index,'step':step,'phase':f'{d} boyut','metrics':metrics})
  rec['dimensions'].append(part)
 rec['run_seconds']=time.monotonic()-t0;rec['tests']={'final':{'groups':{'all':total([r for part in rec['dimensions'] for r in part['dose'] if r['method']=='selected' and r['support']==max(ks)])}}};return rec

def run(output):
 t=time.monotonic();o={'version':'kalicilik-kurallar-1','experiment':'Öğrenmenin Kalıcılığı — Kuralların Vardiyası','state':'running','config':{'seeds':SEEDS,'worlds':WORLDS,'noise':NOISE,'dimensions':DIMS,'support_counts':KS,'methods':METHODS,'query_count':128,'rule_count':4,'primary':'exact full output; hard candidate strict win secondary','limitations':['Synthetic bipolar rules; no Turkish or neural weight learning.','Family-specific methods are inductive-bias controls; selected uses only an inner split of noisy support.','No test tuning or adaptive model promotion; new seeds in this package are exploratory confirmation of fixed hypotheses, not independently collected natural data.','Memory payload excludes runtime metadata; full slots and FIFO budgets differ intentionally; pooled fits have extra support access and do not receive rule IDs.','Consolidation serializes and reloads rule parameters without support in the inference function; no deployment or durable model saved. Episodic purge intentionally abstains.','Bit flips are not human label mistakes. Exact output is intentionally strict; bit accuracy and candidate accuracy secondary.']},'runs':[]}
 try:
  for seed in SEEDS:
   for world in WORLDS:
    for noise in NOISE:
     i=len(o['runs'])+1;emit('LAB_RUN',{'index':i,'total':TOTAL,'arm':world,'seed':seed});rec=run_one(seed,world,noise,run_index=i);o['runs'].append(rec);save(output,o)
  o['state']='complete'
 except KeyboardInterrupt:o['state']='stopped';raise
 except Exception as e:o['state']='error';o['error']=repr(e);raise
 finally:o['elapsed_seconds']=time.monotonic()-t;save(output,o)

def self_test():
 r=np.random.default_rng(7);x=bits(r,128,16)
 for w in WORLDS:
  a=new_rule(r,16,w);y=apply(a,x);s=fit(x,y,w);assert np.array_equal(apply(s,x),y);assert digest(from_blob(state_blob(s)))==digest(s)
 t=bits(r,8,64);dec=hard_decoys(r,t);assert evaluate(t,t,dec)['candidate_correct']==8
 assert evaluate(-t,t,dec)['correct']==0
 # End-to-end structural fixture, distinct synthetic seed, reduced query and support size.
 z=run_one(7,'shift',.1,dims=[64],ks=[1,4,8],nq=8);assert len(z['dimensions'][0]['dose'])==15;assert len(z['dimensions'][0]['waves'])==160;assert all(x['bit_identical_predictions'] for x in z['dimensions'][0]['consolidation'] if x['method']!='nearest')
 print('Self-test passed: exact recovery, serialization, hard candidates and reduced end-to-end fixture.')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('mode',nargs='?',default='fresh');p.add_argument('--steps',type=int,default=STEPS);p.add_argument('--output');p.add_argument('--self-test',action='store_true');a=p.parse_args()
 if a.self_test:self_test()
 elif a.steps==STEPS and a.output:run(a.output)
 else:raise SystemExit('Expected --steps 12 and --output')
