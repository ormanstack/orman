"""100-cycle integration smoke. Synthetic only; no user data, Brain, or tool dispatch."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS'): os.environ.setdefault(k,'1')
import argparse, hashlib, json, math, random, time, traceback, tempfile
from pathlib import Path
import numpy as np
ID='orman-yuz-gece-smoke'; TITLE='Orman — Yüz Gece / Zincir Smoke'
ARMS=('fixed_entropy','fixed_risk','meta_transfer','meta_reset','meta_shuffled')
N=12; T=100; O=8; J=O*4; STRATEGIES=('entropy','risk','novel'); TRANS=np.array([[0,0],[1,1],[0,1],[1,0]])
def emit(k,v): print(k+' '+json.dumps(v,ensure_ascii=False),flush=True)
def digest(v): return hashlib.sha256(json.dumps(v,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def save(path,r):
 p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
 with tempfile.NamedTemporaryFile(dir=p.parent,mode='w',delete=False) as f: json.dump(r,f,ensure_ascii=False,allow_nan=False);name=f.name
 os.replace(name,p)
def rr(*parts): return random.Random(int(hashlib.sha256(':'.join(map(str,parts)).encode()).hexdigest()[:16],16))
def gold(op,s): return (0 if op==0 else 1 if op==1 else s if op==2 else 1-s)
# Hypothesis grammar shared by all arms. Features and neighboring state are observable.
def library(f):
 obj=np.repeat(np.arange(O),4);s=np.tile([0,0,1,1],O);nb=np.tile([0,1,0,1],O); masks=[('feature'+str(i),f[obj,i]) for i in range(3)]+[('neighbor',nb),('relation_xor',nb^f[obj,0])]+[('exception'+str(i),(obj==i).astype(int)) for i in range(O)]
 names=[('global',a,a) for a in range(4)];pred=[TRANS[a,s] for a in range(4)];pen=[0.]*4
 for name,mask in masks:
  for a in range(4):
   for b in range(4):
    if a==b:continue
    names.append((name,a,b));pred.append(TRANS[np.where(mask,b,a),s]);pen.append(1.3 if name.startswith('exception') else 0.8 if name=='relation_xor' else .6)
 return names,np.array(pred,dtype=np.int8),np.array(pen)
class World:
 def __init__(self,seed,era):
  self.seed=seed;self.era=era;self.features={};self.rules={};self.perm={};self.start={}
  r=rr(seed,era,'world');families=['global','feature','global'] if era==0 else ['feature','global','relation_xor','neighbor']
  r.shuffle(families)
  for dom,family in enumerate(families):
   f=np.array([[r.randrange(2) for _ in range(3)] for _ in range(O)],dtype=int)
   # Spurious correlation in first half of objects, not a perfect predictor overall.
   f[:4,1]=f[:4,0];f[4:,1]=1-f[4:,0]
   for k in range(3):
    c=dom*3+k;self.features[c]=f.copy();a=r.randrange(4);b=(a+r.randrange(1,4))%4
    self.rules[c]=(family,a,b,r.randrange(O));self.perm[c]=r.choice([.3,.7,1.]);self.start[c]=[0,8,18][k]
 def truth(self,c,j,t):
  family,a,b,o=self.rules[c]; obj,s,nb=j//4,(j%4)//2,j%2;f=self.features[c][obj]
  if family=='global':op=a
  elif family=='feature':op=b if f[0] else a
  elif family=='neighbor':op=b if nb else a
  else:op=b if (nb ^ f[0]) else a
  if self.era==0 and 25<=t<75 and c%3==0 and obj==o:op=(op+1)%4
  if self.era==0 and 50<=t<75 and c%3==1:op=(op+1)%4
  return gold(op,s)
 def direct(self,c,j,t,channel,slot):
  r=rr(self.seed,self.era,t,channel,slot,c,j);y=self.truth(c,j,t);return y^int(r.random()<.05)
 def allowed(self,c,j,t): return rr(self.seed,self.era,t,'permission',c,j).random()<self.perm[c]
 def ask(self,c,j,t,slot):
  r=rr(self.seed,self.era,t,'ask',slot,c,j);p=.45 if self.era==0 and 25<=t<50 else .2
  if self.rules[c][0] in ('neighbor','relation_xor'):p+=.15
  if r.random()<p:return None
  return self.truth(c,j,t)^int(r.random()<.04)
 def day(self,t):
  r=rr(self.seed,self.era,t,'day');rel=t if self.era==0 else t-75;cs=[c for c in self.rules if self.start[c]<=rel];out=[]
  for i in range(8):
   c=r.choice(cs);j=r.randrange(J);y=self.direct(c,j,t,'day',i);out.append((c,j,y))
  return out
class Concept:
 def __init__(self,f):
  self.names,self.p,self.pen=library(f);self.records=[];self.accepted=None;self.pending=None;self.w=0;self.l=0;self.last=-1;self.count=0;self.prob=np.full(J,.5);self.cand=0;self.posterior=np.ones(len(self.p))/len(self.p)
 def add(self,j,y,t,w=1.):self.records.append((j,y,t,w));self.count+=1
 def fit(self,t):
  if self.records:
   a=np.asarray(self.records);j=a[:,0].astype(int);y=a[:,1];weight=a[:,3]*(.94**(t-a[:,2]));sc=((self.p[:,j]==y)*weight).sum(1)-self.pen
  else:sc=-self.pen
  self.cand=int(sc.argmax());v=(sc-sc.max())*1.4;z=np.exp(v);self.posterior=z/z.sum();self.prob=self.posterior@self.p
  return len(self.p)*len(self.records)
 def confirm(self,j,y,t):
  key=(self.cand,self.accepted)
  if self.pending!=key:self.pending=key;self.w=self.l=0
  a=self.p[self.cand,j];b=None if self.accepted is None else self.p[self.accepted,j]
  if self.cand!=self.accepted:
   if b is None or a!=b:
    self.w+=int(a==y);self.l+=int(a!=y)
   if self.w>=2 and self.w-self.l>=2:self.accepted=self.cand;self.pending=None;self.w=self.l=0
  self.add(j,y,t);self.last=t
 def dump(self):return {'records':self.records,'accepted':self.accepted,'pending':self.pending,'wins':self.w,'losses':self.l,'last':self.last,'count':self.count}
 @classmethod
 def load(cls,f,d):
  m=cls(f);m.records=d['records'];m.accepted=d['accepted'];m.pending=tuple(d['pending']) if d['pending'] is not None else None;m.w=d['wins'];m.l=d['losses'];m.last=d['last'];m.count=d['count'];return m
class Meta:
 def __init__(self):self.a=np.repeat(np.eye(5)[None,:,:]*4.,3,axis=0);self.b=np.zeros((3,5));self.n=np.zeros(3,dtype=int)
 def select(self,x,seed,t):
  # Residual scores around risk strategy; external prequential reward only.
  r=rr(seed,t,'metaexplore');base=np.array([0.,.02,0.]);v=[]
  for i in range(3):
   inv=np.linalg.inv(self.a[i]);v.append(base[i]+float(self.b[i]@inv@x)+.015*math.sqrt(float(x@inv@x)))
  return r.randrange(3) if r.random()<.12 else int(np.argmax(v))
 def update(self,i,x,reward):self.a[i]+=np.outer(x,x);self.b[i]+=x*reward;self.n[i]+=1
 def dump(self):return {'a':self.a.tolist(),'b':self.b.tolist(),'n':self.n.tolist()}
 @classmethod
 def load(cls,d):
  m=cls();m.a=np.asarray(d['a'],dtype=float);m.b=np.asarray(d['b'],dtype=float);m.n=np.asarray(d['n'],dtype=int);return m
 def shuffle(self,seed):
  ix=[1,2,0] if seed%2 else [2,0,1];self.a=self.a[ix].copy();self.b=self.b[ix].copy();self.n=self.n[ix].copy()
def entropy(p):return -(p*np.log(np.clip(p,1e-9,1))+(1-p)*np.log(np.clip(1-p,1e-9,1)))
def pick(brain,t,mode,world,used,observe,slot,seed):
 # Only observable features/permissions and learned distributions used; evaluator unavailable here.
 if not brain:return None
 scores=[]
 for c,m in brain.items():
  h=entropy(m.prob);freq=math.sqrt(max(1,m.count));diff=np.ones(J) if m.accepted is None else (m.p[m.cand]!=m.p[m.accepted]).astype(float)
  if mode==0:v=h
  elif mode==1:v=h*(1+.15*freq)+(.9*diff if observe else .2*diff)
  else:v=h/(1+.08*freq)+(.5*diff if observe else 0)
  for j in range(J):
   if (c,j) in used or (observe and not world.allowed(c,j,t)):continue
   # Audit budget: one in ten nights first observation samples stale concept, equal across arms.
   priority=float(v[j]);priority+=0.001*rr(seed,t,'tie',slot,c,j).random()
   if observe and slot==0 and t%10==0:priority+=.05*max(0,t-m.last)
   scores.append((priority,c,j))
 return max(scores)[1:] if scores else None
def episode(seed,arm,progress=None):
 brain={};meta=Meta();trace=[];artifacts={};total_ops=0
 for t in range(T):
  if t in (0,75):
   if t==75:
    artifacts['night75']={'brain':{str(c):m.dump() for c,m in brain.items()},'meta':meta.dump()};brain={}
    if arm=='meta_reset':meta=Meta()
    elif arm=='meta_shuffled':meta.shuffle(seed)
    artifacts['transfer']={'brain_size':len(brain),'meta':meta.dump()}
   world=World(seed,int(t>=75))
  day=world.day(t);fit,feedback=day[:6],day[6:];ops=0
  for c,j,y in fit:
   if c not in brain:brain[c]=Concept(world.features[c])
   brain[c].add(j,y,t)
  # Simulated duplicate claims: shared lineage ID known, total effective weight .5;
  # individual source independence is NOT inferred. No claim is promotion evidence.
  if 50<=t<75:
   for c,j,y in fit[:2]:brain[c].add(j,1-y,t,.5)
  for m in brain.values():ops+=m.fit(t)
  def prob(c,j):return float(brain[c].prob[j]) if c in brain else .5
  before=sum((prob(c,j)-y)**2 for c,j,y in feedback)/len(feedback)
  x=np.array([1.,float(np.mean([entropy(m.prob).mean() for m in brain.values()])),float(np.mean([m.accepted!=m.cand for m in brain.values()])),float(np.mean([1/(1+m.count/10) for m in brain.values()])),float(np.mean([m.last< t-5 for m in brain.values()]))])
  mode=0 if arm=='fixed_entropy' else 1 if arm=='fixed_risk' else meta.select(x,seed,t)
  used=set();obs=ask=unknown=0
  for slot in range(2):
   q=pick(brain,t,mode,world,used,True,slot,seed)
   if q is None:break
   c,j=q;used.add(q);m=brain[c];m.confirm(j,world.direct(c,j,t,'observe',slot),t);ops+=m.fit(t);obs+=1
  for slot in range(3):
   q=pick(brain,t,mode,world,used,False,slot+2,seed)
   if q is None:break
   c,j=q;m=brain[c]
   # Same stopping rule across all arms, unknown is neutral evidence.
   if entropy(m.prob[j])<.40:break
   used.add(q);y=world.ask(c,j,t,slot);ask+=1
   if y is None:unknown+=1;continue
   m.add(j,y,t,.7);ops+=m.fit(t)
  after=sum((prob(c,j)-y)**2 for c,j,y in feedback)/len(feedback)
  reward=before-after-.006*ask-.002*obs
  if arm.startswith('meta'):meta.update(mode,x,reward)
  # Independent feedback only now becomes historical evidence; hidden Try never enters fit/reward.
  for c,j,y in feedback:
   if c not in brain:brain[c]=Concept(world.features[c])
   brain[c].add(j,y,t)
  # Evaluator: all active concepts, including ones learner has not seen. Read only.
  rel=t if t<75 else t-75;active=[c for c in world.rules if world.start[c]<=rel];correct=wrong=covered=0;bad_rules=total_rules=0
  for c in active:
   m=brain.get(c)
   if m is None or m.accepted is None:continue
   pred=m.p[m.accepted];truth=np.array([world.truth(c,j,t) for j in range(J)]);n=int((pred==truth).sum());correct+=n;wrong+=J-n;covered+=J;total_rules+=1;bad_rules+=int(n<J)
  total=len(active)*J;total_ops+=ops
  trace.append({'night':t+1,'correct':correct,'wrong':wrong,'total':total,'covered':covered,'bad_rules':bad_rules,'accepted_rules':total_rules,'obs':obs,'ask':ask,'unknown':unknown,'mode':STRATEGIES[mode],'reward':reward,'ops':ops,'brain_hash':digest({str(c):m.dump() for c,m in brain.items()}),'meta_hash':digest(meta.dump())})
  # Mandatory serialized carry: every night reloads the actual learned state, not gold.
  bd=json.loads(json.dumps({str(c):m.dump() for c,m in brain.items()},allow_nan=False));md=json.loads(json.dumps(meta.dump(),allow_nan=False));brain={int(c):Concept.load(world.features[int(c)],d) for c,d in bd.items()};meta=Meta.load(md);assert digest({str(c):m.dump() for c,m in brain.items()})==trace[-1]['brain_hash'] and digest(meta.dump())==trace[-1]['meta_hash']
  if progress:progress(t+1)
 artifacts['night100']={'brain':{str(c):m.dump() for c,m in brain.items()},'meta':meta.dump()};return {'trace':trace,'artifacts':artifacts,'total_ops':total_ops}
def metrics(worlds,arm,start,end):
 a=[r for w in worlds for r in w['arms'][arm]['trace'][start:end]];return {'accuracy':sum(x['correct'] for x in a)/sum(x['total'] for x in a),'wrong':sum(x['wrong'] for x in a)/sum(x['total'] for x in a),'coverage':sum(x['covered'] for x in a)/sum(x['total'] for x in a),'questions_per_night':sum(x['ask'] for x in a)/len(a),'observations_per_night':sum(x['obs'] for x in a)/len(a),'unknown':sum(x['unknown'] for x in a),'ops':sum(x['ops'] for x in a),'strategy_counts':{m:sum(x['mode']==m for x in a) for m in STRATEGIES}}
def run(out,n,quick=False):
 start=time.monotonic();root=Path(__file__).parent;r={'version':ID,'display_name':TITLE,'state':'running','runs':[],'stages':[],'config':{'lives':n,'nights':T,'arms':ARMS,'dev_only':quick,'source_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in root.iterdir() if p.suffix in ('.py','.json')},'limits':'Integration smoke: new compact learner inspired by prior experiments, not identical prior champion; supplied grammar incl XOR/neighbor, no open synthesis or actual source discovery, equal daily data/maximum queries not equal CPU; fresh independent feedback noisy; no wake-only comparison, no causal or Turkish claim.'},'worlds':[]};done=0
 try:
  assert all(gold(o,s)==TRANS[o,s] for o in range(4) for s in range(2));emit('LAB_RUN',{'index':1,'total':2,'arm':'100 gecelik bağımsız yaşamlar'});emit('LAB_ELI5',{'text':'Dünya ve strateji belleğini ayırıp gerçek gece-gece aktarımı sınıyoruz.'})
  for i in range(n):
   seed=(1999000000 if quick else 2088000000)+i;w={'seed':seed,'arms':{}}
   for a in ARMS:
    def progress(k):emit('LAB_PROGRESS',{'step':done*T+k,'steps':n*len(ARMS)*T,'overall_completed':done*T+k,'overall_planned':n*len(ARMS)*T,'overall_unit':'night cycles'})
    w['arms'][a]=episode(seed,a,progress);done+=1
   # Paired transfer twins must be identical before migration; actual serialized artifact carries only meta.
   aa=w['arms']['meta_transfer'];bb=w['arms']['meta_reset'];cc=w['arms']['meta_shuffled'];assert aa['trace'][:75]==bb['trace'][:75]==cc['trace'][:75];assert all(v['artifacts']['transfer']['brain_size']==0 for v in w['arms'].values());assert aa['artifacts']['night75']['meta']==aa['artifacts']['transfer']['meta'];assert bb['artifacts']['transfer']['meta']==Meta().dump();assert aa['artifacts']['night75']['meta']==bb['artifacts']['night75']['meta'];r['worlds'].append(w)
  r['runs'].append({'arm':'100 gecelik yaşamlar','status':'complete','exact':0,'total':0});emit('LAB_RUN',{'index':2,'total':2,'arm':'Aktarım ve bütünlük kontrolü'});r['summary']={a:{name:metrics(r['worlds'],a,l,h) for name,l,h in [('phase1',0,25),('phase2',25,50),('phase3',50,75),('transfer',75,100),('transfer_first10',75,85)]} for a in ARMS};r['paired_transfer']={b:[metrics([w],'meta_transfer',75,100)['accuracy']-metrics([w],b,75,100)['accuracy'] for w in r['worlds']] for b in ('meta_reset','meta_shuffled','fixed_entropy','fixed_risk')};r['preflight']={'status':'pass','checks':['independent gold transition','identical meta twins through night75','empty world memory at migration','same initial meta artifact','nightly serialized artifact reload','reset meta control','Try excluded from learning/reward']};r['runs'].append({'arm':'Aktarım ve bütünlük','status':'complete','exact':0,'total':0});r['state']='complete';emit('LAB_PROGRESS',{'step':1,'steps':1,'overall_completed':done*T,'overall_planned':n*len(ARMS)*T,'overall_unit':'night cycles'})
 except KeyboardInterrupt:r['state']='interrupted';raise
 except BaseException:r['state']='error';r['error']=traceback.format_exc();raise
 finally:r['elapsed_seconds']=time.monotonic()-start;save(out,r)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('mode',nargs='?',default='fresh');p.add_argument('--steps',type=int,default=N);p.add_argument('--output',required=True);p.add_argument('--quick',action='store_true');a=p.parse_args();run(a.output,1 if a.quick else a.steps,a.quick)
