"""Orman HDC mechanism diagnostic; no natural-language claim or model weights."""
import os
for v in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'): os.environ[v]='1'
import argparse, json, time, hashlib
from pathlib import Path
import numpy as np
SEEDS=list(range(29001,29013)); ARMS=['Bağımsız kodlar','İlişkili kodlar']; DIMS=[256,1024,4096]; LOADS=[1,4,16,64,128]; KS=[1,2,4,8,16,32]; M=256; STEPS=4; TOTAL=24

def emit(k,o):print(k+' '+json.dumps(o,ensure_ascii=False,allow_nan=False,separators=(',',':')),flush=True)
def save(p,o):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix('.tmp');q.write_text(json.dumps(o,ensure_ascii=False,allow_nan=False,indent=2),encoding='utf-8');os.replace(q,p)
def bipolar(r,n,d):return (2*r.integers(0,2,(n,d),dtype=np.int8)-1).astype(np.float32)
def book(r,n,d,corr):
 x=bipolar(r,n,d)
 if corr:
  i=r.choice(d,d//4,replace=False);x[:,i]=bipolar(r,1,len(i))
 assert len(np.unique(x,axis=0))==n
 return x

def scores(q,bank,truth):
 s=q@bank.T;top=s.max(axis=1,keepdims=True);tied=(s==top).sum(1)>1;p=s.argmax(1);ok=(p==truth)&~tied
 return {'correct':int(ok.sum()),'total':len(ok),'ties':int(tied.sum()),'correct_mask':ok.astype(int).tolist()}
def capacity(seed,corr):
 out=[]
 for d in DIMS:
  r=np.random.default_rng(seed+d);keys=book(r,max(LOADS),d,corr);bank=book(r,M,d,corr);ids=r.permutation(M)[:max(LOADS)]
  for k in LOADS:
   mem=(keys[:k]*bank[ids[:k]]).sum(0);res=scores(keys[:k]*mem,bank,ids[:k]);out.append({'dimension':d,'load':k,'candidate_count':M,**res})
 return out

def roles(seed,corr):
 r=np.random.default_rng(seed+411);d=1024;bank=book(r,128,d,corr);role=book(r,2,d,False);a=r.integers(128,size=128);b=(a+r.integers(1,128,size=128))%128
 # same two entities, opposite semantic assignment; role IDs explicitly given
 mem1=bank[a]*role[0]+bank[b]*role[1];mem2=bank[b]*role[0]+bank[a]*role[1];truth=np.stack([a,b],1).ravel();m=np.stack([mem1,mem2],1).reshape(-1,d)
 bag=np.repeat(bank[a]+bank[b],2,axis=0)
 out={k:scores(q,bank,truth) for k,q in [('bound',m*role[0]),('wrong_role',m*role[1]),('bag',bag)]}
 for v in out.values():v['pair_correct']=int(np.array(v['correct_mask']).reshape(-1,2).all(1).sum());v['pair_total']=len(a)
 return out

def mapping(seed,corr,noise):
 r=np.random.default_rng(seed+712);d=1024;x=book(r,KS[-1]+128,d,corr);transform=bipolar(r,1,d)[0];xs=x[:KS[-1]];xt=x[KS[-1]:];ys=xs*transform;yt=xt*transform
 # only support outputs corrupted; all queries clean. Candidate list is supplied to all methods.
 obs=ys*np.where(r.random(ys.shape)<noise,-1.,1.).astype(np.float32)
 distract=book(r,128,d,corr);bank=np.concatenate([yt,distract]);perm=r.permutation(len(bank));truth=np.argsort(perm)[:len(yt)];bank=bank[perm]
 out=[]
 for k in KS:
  # Sum rather than sign avoids arbitrary tie decisions at even K.
  est=(xs[:k]*obs[:k]).sum(0);shuffle=obs[:k][np.roll(np.arange(k),1)] if k>1 else obs[:k];bad=(xs[:k]*shuffle).sum(0)
  nn=(xt@xs[:k].T).argmax(1);q=xt*est
  out.append({'support':k,'noise':noise,'binding':scores(q,bank,truth),'nearest':scores(obs[nn],bank,truth),'shuffled':scores(xt*bad,bank,truth),'identity':scores(xt,bank,truth),'bit_agreement':float(np.mean(np.sign(est)==transform)),'ties_in_operator':int((est==0).sum())})
 return out

def metric(v):return {k:v[k] for k in ('correct','total')}
def run(output):
 start=time.monotonic();o={'version':'iliski-matematigi-1','experiment':'İlişkilerin Matematiği','state':'running','config':{'seeds':SEEDS,'arms':ARMS,'dimensions':DIMS,'loads':LOADS,'support_counts':KS,'candidate_count_capacity':M,'noise_rates':[0,.30],'correlated_code':'25% shared coordinates independently per codebook','limitations':['Explicit role IDs and candidate dictionaries; not learned from Turkish.','Shared bipolar multiplicative transformation is the true generator; strong inductive bias, not general relation discovery.','Noise flips support output bits, not human label errors.','Correlated synthetic vectors are not n-gram vectors.','Seed-paired exploratory synthetic diagnostic; no architecture promotion.']},'runs':[]}
 try:
  for seed in SEEDS:
   for c,arm in enumerate(ARMS):
    i=len(o['runs'])+1;t=time.monotonic();emit('LAB_RUN',{'index':i,'total':TOTAL,'arm':arm,'seed':seed});m={};rec={'seed':seed,'arm':arm,'status':'complete'}
    tasks=[('capacity','Bağları saklıyoruz; 128 bağlantıdan hangilerini geri çözebiliyoruz?',lambda:capacity(seed,c)),('role','Aynı iki varlığın rollerini ters çeviriyoruz.',lambda:roles(seed,c)),('clean','Yeni varlıklara temiz örneklerden öğrenilen dönüşümü uyguluyoruz.',lambda:mapping(seed,c,0)),('noise','Dönüşümü bozulmuş örneklerden öğreniyoruz.',lambda:mapping(seed,c,.30))]
    for j,(key,msg,fn) in enumerate(tasks,1):
     emit('LAB_ELI5',{'text':msg});v=fn();rec[key]=v
     if key=='capacity':m[key]=metric(next(x for x in v if x['dimension']==1024 and x['load']==128))
     elif key=='role':m[key]={'correct':v['bound']['pair_correct'],'total':v['bound']['pair_total']}
     else:m[key]=metric(next(x for x in v if x['support']==4)['binding'])
     emit('LAB_PROGRESS',{'step':j,'steps':STEPS});emit('LAB_LIVE',{'run':i,'step':j,'phase':'ölçüm','metrics':m})
    rec['run_seconds']=time.monotonic()-t;rec['tests']={'final':{'groups':{'all':{'exact':sum(x['correct'] for x in m.values()),'total':sum(x['total'] for x in m.values())}}}};o['runs'].append(rec);save(output,o)
  o['state']='complete'
 except KeyboardInterrupt:o['state']='stopped';raise
 except Exception as e:o['state']='error';o['error']=repr(e);raise
 finally:o['elapsed_seconds']=time.monotonic()-start;save(output,o)
def self_test():
 # Tiny numeric identity fixture, no benchmark run.
 a=np.array([[1,-1,1,-1],[-1,1,1,1]],np.float32);t=np.array([1,1,-1,-1],np.float32);assert np.array_equal(a*(a*t),np.broadcast_to(t,a.shape));assert scores(a,a,np.array([0,1]))['correct']==2;assert scores(np.zeros((1,4)),a,np.array([0]))['correct']==0
 r=np.random.default_rng(7);b=book(r,4,32,True);assert len(np.unique(b,axis=0))==4
 print('Binding identity, tie handling, codebook uniqueness passed.')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('mode',nargs='?',default='fresh');p.add_argument('--steps',type=int,default=STEPS);p.add_argument('--output');p.add_argument('--self-test',action='store_true');a=p.parse_args()
 if a.self_test:self_test()
 elif a.steps==STEPS and a.output:run(a.output)
 else:raise SystemExit('Expected --steps 4 and --output')
