"""Orman controlled learner comparison. NumPy, CPU. No runtime data writes except report."""
import os
for var in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):os.environ[var]='1'
import argparse, hashlib, json, math, re, time
from pathlib import Path
import numpy as np
import worlds as W
SEEDS=list(range(28001,28007)); METHODS=['Ham prototip','Konumlu prototip','HDC konum bağlama','Konumlu ridge','Sıralı ağ','Durum-operatör adayı']; TOTAL=len(SEEDS)*len(METHODS); STEPS=4
D=128; H=32; R=8; HD=1024; POS=1024; TRAIN_STEPS=120; BATCH=24; TRAIN_PAIRS=64; TEST_PAIRS=32

def emit(kind,obj): print(kind+' '+json.dumps(obj,ensure_ascii=False,allow_nan=False,separators=(',',':')),flush=True)
def save(path,report):
 p=Path(path);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(report,ensure_ascii=False,allow_nan=False,indent=2),encoding='utf-8');os.replace(tmp,p)
def tokens(s):return re.findall(r"\w+|[^\w\s]",W.norm(s))
def tokenvec(s):
 a=np.zeros(D,np.float32);s='^'+s+'$'
 for f in [s]+[s[i:i+n] for n in (1,2,3,4) for i in range(len(s)-n+1)]:
  h=int.from_bytes(hashlib.blake2b(f.encode(),digest_size=8).digest(),'little');a[h%D]+=1 if h>>63==0 else -1
 return a/max(float(np.linalg.norm(a)),1e-8)
def encode(rows):
 seq=[tokens(r['text']) for r in rows]; t=max(map(len,seq));x=np.zeros((len(rows),t,D),np.float32);mask=np.zeros((len(rows),t,1),np.float32);cache={}
 for i,ss in enumerate(seq):
  for j,s in enumerate(ss):
   if s not in cache:cache[s]=tokenvec(s)
   x[i,j]=cache[s];mask[i,j]=1
 return x,mask,np.array([r['truth'] for r in rows],dtype=np.int64)
def normalize(x):return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-8)
def featurize(x,mask,kind,seed):
 if kind==0:return normalize(x.sum(axis=1))
 rng=np.random.default_rng(seed+120)
 if kind==2:
  proj=rng.choice(np.array([-1,1],np.float32),size=(D,HD));a=np.zeros((len(x),HD),np.float32)
  for t in range(x.shape[1]):
   role=rng.choice(np.array([-1,1],np.float32),size=HD);v=np.where(x[:,t]@proj>=0,1.,-1.).astype(np.float32);a+=v*role*mask[:,t]
  return normalize(a)
 # Signed position hashing preserves the same source token vector; no labels used.
 a=np.zeros((len(x),POS),np.float32)
 for t in range(x.shape[1]):
  inds=rng.integers(POS,size=D);sign=rng.choice(np.array([-1,1],np.float32),size=D)
  for j,k in enumerate(inds):a[:,k]+=x[:,t,j]*sign[j]
 return normalize(a)
def baseline(train,test,kind,seed):
 x,m,y=train;a=featurize(x,m,kind,seed);b=featurize(test[0],test[1],kind,seed)
 if kind==3:
  # Dual ridge: fixed penalty, no final tuning.
  alpha=np.linalg.solve(a@a.T+np.eye(len(a),dtype=np.float32)*0.1,2*y.astype(np.float32)-1);score=b@a.T@alpha
 else:
  p=normalize(np.stack([a[y==k].mean(0) for k in (0,1)]));score=b@(p[1]-p[0])
 return (score>0).astype(int),score,{'retained_bytes':int(a.nbytes+y.nbytes) if kind==3 else int(2*a.shape[1]*4),'feature_dim':a.shape[1]}
class Learner:
 def __init__(self,seed,op):
  rng=np.random.default_rng(seed);self.op=op
  def mat(a,b):return (rng.standard_normal((a,b))*math.sqrt(1/a)).astype(np.float32)
  self.p={'W':mat(D,H),'b':np.zeros(H,np.float32),'o':mat(H,1),'c':np.zeros(1,np.float32)}
  if op:self.p.update(U=mat(H,R),V=mat(R,H)*.15,G=mat(D,R))
  else:self.p['A']=mat(H,H)*.7
  self.m={k:np.zeros_like(v) for k,v in self.p.items()};self.v={k:np.zeros_like(v) for k,v in self.p.items()};self.it=0
 def forward(self,x,mask,cache=False):
  p=self.p;h=np.zeros((len(x),H),np.float32);hist=[]
  for t in range(x.shape[1]):
   a=x[:,t];m=mask[:,t];old=h
   if self.op:
    u=h@p['U'];g=np.tanh(a@p['G']);q=u*g;z=h+q@p['V']+a@p['W']+p['b'];scale=np.sqrt(np.mean(z*z,axis=1,keepdims=True)+1e-4);new=z/scale
    if cache:hist.append((a,m,old,new,u,g,q,scale))
   else:
    new=np.tanh(a@p['W']+h@p['A']+p['b'])
    if cache:hist.append((a,m,old,new))
   h=m*new+(1-m)*old
  return (h@p['o']+p['c']).ravel(),h,hist
 def gradients(self,x,mask,y):
  p=self.p;logits,h,hist=self.forward(x,mask,True);s=1/(1+np.exp(-np.clip(logits,-30,30)));d=((s-y)/len(y)).astype(np.float32)[:,None];g={k:np.zeros_like(v) for k,v in p.items()};g['o']=h.T@d;g['c']=d.sum(0);dh=d@p['o'].T
  for item in reversed(hist):
   a,m,old,new=item[:4];dn=dh*m;carry=dh*(1-m)
   if self.op:
    u,gate,q,scale=item[4:];dz=(dn-new*np.mean(dn*new,axis=1,keepdims=True))/scale;g['V']+=q.T@dz;dq=dz@p['V'].T;du=dq*gate;dg=dq*u*(1-gate*gate);g['U']+=old.T@du;g['G']+=a.T@dg;dh=carry+dz+du@p['U'].T
   else:
    dz=dn*(1-new*new);g['A']+=old.T@dz;dh=carry+dz@p['A'].T
   g['W']+=a.T@dz;g['b']+=dz.sum(0)
  loss=float(np.mean(np.logaddexp(0,logits)-y*logits));return loss,g
 def update(self,x,mask,y):
  loss,g=self.gradients(x,mask,y);norm=math.sqrt(sum(float((v*v).sum()) for v in g.values()));scale=min(1,2/max(norm,1e-8));self.it+=1
  for k,p in self.p.items():
   a=g[k]*scale;self.m[k]=.9*self.m[k]+.1*a;self.v[k]=.999*self.v[k]+.001*a*a;p-=.003*(self.m[k]/(1-.9**self.it))/(np.sqrt(self.v[k]/(1-.999**self.it))+1e-8)
  return loss
 def predict(self,ds):
  s,_,_=self.forward(ds[0],ds[1]);return (s>0).astype(int),s
 def size(self):return sum(v.nbytes for v in self.p.values())
def data(world,seed,ntrain=TRAIN_PAIRS,ntest=TEST_PAIRS):
 pairs={s:W.make_pairs(world,s,seed,ntrain if s=='support' else ntest) for s in ('support','dev','final')};rows={s:[r for p in v for r in p] for s,v in pairs.items()};sets=[{W.norm(r['text']) for r in rows[s]} for s in rows];assert all(not sets[i]&sets[j] for i in range(3) for j in range(i));assert all(W.oracle(world,r['text'])==r['truth'] for rs in rows.values() for r in rs);assert all(sum(r['truth'] for r in p)==1 for ps in pairs.values() for p in ps);return rows,{s:W.digest(v) for s,v in pairs.items()}
def measures(rows,pred,score):
 y=np.array([r['truth'] for r in rows]);ok=pred==y;assert len(y)%2==0;return {'correct':int(ok.sum()),'total':len(y),'pair_correct':int(ok.reshape(-1,2).all(1).sum()),'pair_total':len(y)//2,'predictions':[dict(r,prediction=int(p),score=float(s),correct=bool(o)) for r,p,s,o in zip(rows,pred,score,ok)]}
def evaluate(world,seed,kind,steps=TRAIN_STEPS,ntrain=TRAIN_PAIRS,ntest=TEST_PAIRS):
 rows,hashes=data(world,seed,ntrain,ntest);ds={s:encode(v) for s,v in rows.items()};hist=[]
 if kind<4:
  out={};meta={}
  for s in ('dev','final'):
   pred,score,meta=baseline(ds['support'],ds[s],kind,seed);out[s]=measures(rows[s],pred,score)
 else:
  model=Learner(seed,kind==5);rng=np.random.default_rng(seed+723);x,m,y=ds['support']
  for step in range(steps+1):
   if step in (0,steps//4,steps//2,steps):
    dp,sc=model.predict(ds['dev']);rr=measures(rows['dev'],dp,sc);hist.append({'step':step,'dev_pair_correct':rr['pair_correct'],'dev_pair_total':rr['pair_total']})
   if step<steps:
    idx=rng.integers(len(x),size=BATCH);loss=model.update(x[idx],m[idx],y[idx]);assert math.isfinite(loss)
  out={s:measures(rows[s],*model.predict(ds[s])) for s in ('dev','final')};meta={'retained_bytes':model.size(),'parameters':model.size()//4,'training_steps':steps,'example_exposures':steps*BATCH}
 return {'hashes':hashes,'history':hist,'resources':meta,**out}
def run(output):
 report={'version':'ogreniciler-karsilasmasi-1','experiment':'Öğrenicilerin Karşılaşması','state':'running','config':{'seeds':SEEDS,'methods':METHODS,'worlds':W.WORLDS,'train_pairs':TRAIN_PAIRS,'test_pairs_per_split':TEST_PAIRS,'steps_per_neural_world':TRAIN_STEPS,'batch':BATCH,'input':'shared signed token character hash 128; same token sequence','final_policy':'fixed new entity pools and fresh sampling, same generator, no checkpoint/hyperparameter selection; all arms predeclared','limitations':['Synthetic templates, not independent natural corpus; same template family across splits.','Position HDC encodes positions only; no learned semantic relation unbinding in this lab.','State operator is a token-conditioned low-rank residual recurrent candidate, not gold morphology or symbolic state.','Parameter, memory and compute costs differ; exposure counts are reported; no budget parity claim across method families.','6 paired seeds exploratory; no final promotion.','Each world trained separately; not cross-world transfer.']},'runs':[]};started=time.monotonic()
 try:
  for seed in SEEDS:
   for k,method in enumerate(METHODS):
    idx=len(report['runs'])+1;t=time.monotonic();emit('LAB_RUN',{'index':idx,'total':TOTAL,'arm':method,'seed':seed});emit('LAB_ELI5',{'text':method+' aynı örneklerden öğreniyor; yeni varlıklardaki karşıt çiftleri ölçüyoruz.'});metrics={};out={}
    for j,(world,label) in enumerate(W.WORLDS,1):
     res=evaluate(world,seed,k);out[world]=res;v=res['final'];metrics[world]={'correct':v['pair_correct'],'total':v['pair_total']};sample=next((r for r in v['predictions'] if not r['correct']),v['predictions'][0]);emit('LAB_PROGRESS',{'step':j,'steps':STEPS});emit('LAB_LIVE',{'run':idx,'step':j,'phase':'final','metrics':metrics,'example':{'context':sample['text'],'question':'İkili karar','expected':'Evet' if sample['truth'] else 'Hayır','actual':'Evet' if sample['prediction'] else 'Hayır','explanation':'Doğru karar.' if sample['correct'] else 'Karşıt örnekte hata.'}})
    a={'exact':sum(v['final']['correct'] for v in out.values()),'total':sum(v['final']['total'] for v in out.values()),'pair_correct':sum(v['final']['pair_correct'] for v in out.values()),'pair_total':sum(v['final']['pair_total'] for v in out.values())};report['runs'].append({'status':'complete','arm':method,'seed':seed,'run_seconds':time.monotonic()-t,'worlds':out,'tests':{'final':{'groups':{'all':a},'macro_pair_accuracy':a['pair_correct']/a['pair_total']}}});save(output,report)
  # Paired seed-level bootstrap; conditional on these synthetic banks.
  table={m:{r['seed']:r['tests']['final']['macro_pair_accuracy'] for r in report['runs'] if r['arm']==m} for m in METHODS};rng=np.random.default_rng(83721);draw=rng.integers(len(SEEDS),size=(10000,len(SEEDS)));report['paired_final_vs_raw']={}
  for m in METHODS[1:]:
   delta=np.array([100*(table[m][seed]-table[METHODS[0]][seed]) for seed in SEEDS]);ci=np.percentile(delta[draw].mean(1),[2.5,97.5]);report['paired_final_vs_raw'][m]={'mean_pp':float(delta.mean()),'ci95_pp':ci.tolist(),'wins':int((delta>0).sum()),'seed_deltas_pp':delta.tolist()}
  report['state']='complete'
 except KeyboardInterrupt:report['state']='stopped';raise
 except Exception as exc:report['state']='error';report['error']=repr(exc);raise
 finally:report['elapsed_seconds']=time.monotonic()-started;save(output,report)
def self_test():
 for world,_ in W.WORLDS:
  rows,_=data(world,SEEDS[0],8,4);assert len(rows['final'])==8
 # Random numeric fixture only: check analytical BPTT via finite difference. No task model training.
 rng=np.random.default_rng(42);x=rng.normal(0,.2,(3,4,D)).astype(np.float32);mask=np.ones((3,4,1),np.float32);mask[0,3]=0;y=np.array([0,1,1])
 for op in (False,True):
  m=Learner(5,op);loss,g=m.gradients(x,mask,y)
  for key in m.p:
   idx=np.unravel_index(np.argmax(np.abs(g[key])),g[key].shape);p=m.p[key];v=float(p[idx]);eps=.001;p[idx]=v+eps;a=m.gradients(x,mask,y)[0];p[idx]=v-eps;b=m.gradients(x,mask,y)[0];p[idx]=v;num=(a-b)/(2*eps);assert abs(num-g[key][idx])<.003+abs(num)*.03,(op,key,num,g[key][idx])
  m.update(x,mask,y);assert m.it==1
 for k in range(4):
  # Artificial numeric tensors, not benchmark fitting.
  a=(x,mask,y);pred,score,meta=baseline(a,a,k,42);assert len(pred)==3 and np.isfinite(score).all()
 print('Schema, data separation, oracle consistency, numeric gradients, and baseline fixture passed.')
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('mode',nargs='?',default='fresh');a.add_argument('--steps',type=int,default=STEPS);a.add_argument('--output');a.add_argument('--self-test',action='store_true');args=a.parse_args()
 if args.self_test:self_test()
 else:
  if args.steps!=STEPS or not args.output:raise SystemExit('Expected --steps 4 and --output.')
  run(args.output)
