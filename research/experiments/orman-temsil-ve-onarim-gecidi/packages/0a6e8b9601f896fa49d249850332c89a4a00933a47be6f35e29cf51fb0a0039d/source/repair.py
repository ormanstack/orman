"""Second 100-night diagnostic: repair timescales and multi-life residual strategy. Synthetic only."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS'): os.environ.setdefault(k,'1')
import argparse, hashlib, json, math, random, time, traceback, tempfile
from pathlib import Path
import numpy as np
ID='orman-yuz-gece-teshis'; TITLE='Orman — Yüz Gece / İkinci Zincir'
ARMS=('fixed_risk','fast_risk','dual_risk','meta_transfer','meta_reset','meta_initial','meta_shuffled')
N=64; DEV=24; T=100; O=8; J=O*4; STRATEGIES=('entropy','risk','novel'); TRANS=np.array([[0,0],[1,1],[0,1],[1,0]])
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
  r=rr(seed,era,'world');typ=seed%4;families=list((('global','global','feature'),('feature','feature','global'),('global','neighbor','feature'),('global','global','global'))[typ] if era==0 else (('relation_xor','neighbor','feature','global'),('neighbor','neighbor','feature','global'),('relation_xor','relation_xor','global','feature'),('feature','global','relation_xor','neighbor'))[typ])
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
 def __init__(self,f,kind='original'):
  self.kind=kind;self.names,self.p,self.pen=library(f);self.records=[];self.accepted=None;self.pending=None;self.w=0;self.l=0;self.last=-1;self.count=0;self.prob=np.full(J,.5);self.cand=0;self.posterior=np.ones(len(self.p))/len(self.p)
 def add(self,j,y,t,w=1.):self.records.append((j,y,t,w));self.count+=1
 def fit(self,t):
  cost=len(self.p)*len(self.records)
  if self.records:
   a=np.asarray(self.records);j=a[:,0].astype(int);y=a[:,1];age=t-a[:,2];w=a[:,3];sc=((self.p[:,j]==y)*(w*.94**age)).sum(1)-self.pen
   ref=self.accepted if self.accepted is not None else int(sc.argmax()); recent=(age<=3)&(w>=.99)
   trigger=bool(recent.sum()>=3 and ((self.p[ref,j]!=y)&recent).sum()>=2)
   cost+=len(j) # explicit trigger scan proxy, all arms
   if self.kind!='original' and (self.kind!='event' or trigger):
    fast=((self.p[:,j]==y)*(w*.72**age)).sum(1)-self.pen;cost+=len(self.p)*len(self.records)
    f=int(fast.argmax());ref=self.accepted if self.accepted is not None else int(sc.argmax());recent=(age<=3)&(w>=.99)
    gap=float((((self.p[f,j]==y).astype(float)-(self.p[ref,j]==y).astype(float))*recent).sum())
    # Candidate generation only; independent future measurements still required to promote.
    if self.kind=='fast' or (recent.sum()>=3 and gap>=2 and f!=ref):sc=fast
  else:sc=-self.pen
  self.cand=int(sc.argmax());v=(sc-sc.max())*1.4;z=np.exp(v);self.posterior=z/z.sum();self.prob=self.posterior@self.p
  return cost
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
 def load(cls,f,d,kind='original'):
  m=cls(f,kind);m.records=d['records'];m.accepted=d['accepted'];m.pending=tuple(d['pending']) if d['pending'] is not None else None;m.w=d['wins'];m.l=d['losses'];m.last=d['last'];m.count=d['count'];return m
class Meta:
 def __init__(self):self.a=np.repeat(np.eye(7)[None,:,:]*4.,3,axis=0);self.b=np.zeros((3,7));self.n=np.zeros(3,dtype=int)
 def select(self,x,seed,t,training=False):
  r=rr(seed,t,'metaexplore')
  if training:return r.randrange(3)
  if r.random()<.06:return r.randrange(3)
  means=[];unc=[]
  for i in range(3):
   v=np.linalg.solve(self.a[i],x);means.append(float(self.b[i]@v));unc.append(math.sqrt(max(0.,float(x@v))))
  # Conservative residual selection around the fixed risk policy. Not a calibrated confidence bound.
  return int(np.argmax([means[i]-means[1]-.018*(unc[i]+unc[1])-.003 if i!=1 else 0. for i in range(3)]))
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
def episode(seed,arm,progress=None,initial=None,training=False):
 kind={'fixed_risk':'original','fast_risk':'fast','event_risk':'event'}.get(arm,'dual')
 brain={};meta=Meta.load(initial) if initial is not None else Meta();trace=[];artifacts={};total_ops=0;last_unknown=.2;last_loss=.25
 for t in range(75 if training else T):
  if t in (0,75):
   if t==75:
    artifacts['night75']={'brain':{str(c):m.dump() for c,m in brain.items()},'meta':meta.dump()};brain={};last_unknown=.2;last_loss=.25
    if arm=='meta_reset':meta=Meta()
    elif arm=='meta_initial':meta=Meta.load(initial)
    elif arm=='meta_shuffled':meta.shuffle(seed)
    artifacts['transfer']={'brain_size':len(brain),'meta':meta.dump()}
   world=World(seed,int(t>=75))
  day=world.day(t);fit,feedback=day[:6],day[6:];ops=0
  for c,j,y in fit:
   if c not in brain:brain[c]=Concept(world.features[c],kind)
   brain[c].add(j,y,t)
  # Simulated duplicate claims: shared lineage ID known, total effective weight .5;
  # individual source independence is NOT inferred. No claim is promotion evidence.
  if 50<=t<75:
   for c,j,y in fit[:2]:brain[c].add(j,1-y,t,.5)
  for m in brain.values():ops+=m.fit(t)
  def prob(c,j):return float(brain[c].prob[j]) if c in brain else .5
  before=sum((prob(c,j)-y)**2 for c,j,y in feedback)/len(feedback)
  x=np.array([1.,float(np.mean([entropy(m.prob).mean() for m in brain.values()])),float(np.mean([m.accepted!=m.cand for m in brain.values()])),float(np.mean([1/(1+m.count/10) for m in brain.values()])),float(np.mean([m.last< t-5 for m in brain.values()])),last_unknown,last_loss])
  mode=1 if arm in ('fixed_risk','fast_risk','dual_risk','event_risk') else meta.select(x,seed,t,training)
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
  if ask:last_unknown=.85*last_unknown+.15*(unknown/ask)
  last_loss=.85*last_loss+.15*after
  # Independent feedback only now becomes historical evidence; hidden Try never enters fit/reward.
  for c,j,y in feedback:
   if c not in brain:brain[c]=Concept(world.features[c],kind)
   brain[c].add(j,y,t)
  # Evaluator: all active concepts, including ones learner has not seen. Read only.
  rel=t if t<75 else t-75;active=[c for c in world.rules if world.start[c]<=rel];correct=wrong=covered=0;bad_rules=total_rules=0;changed_correct=changed_total=unchanged_correct=unchanged_total=0
  for c in active:
   m=brain.get(c);truth=np.array([world.truth(c,j,t) for j in range(J)]);old=np.array([world.truth(c,j,0 if t<75 else 75) for j in range(J)]);changed=truth!=old;changed_total+=int(changed.sum());unchanged_total+=int((~changed).sum())
   if m is None or m.accepted is None:continue
   pred=m.p[m.accepted];ok=pred==truth;n=int(ok.sum());correct+=n;wrong+=J-n;covered+=J;total_rules+=1;bad_rules+=int(n<J);changed_correct+=int((ok&changed).sum());unchanged_correct+=int((ok&~changed).sum())
  total=len(active)*J;total_ops+=ops
  trace.append({'night':t+1,'correct':correct,'wrong':wrong,'total':total,'covered':covered,'bad_rules':bad_rules,'accepted_rules':total_rules,'obs':obs,'ask':ask,'unknown':unknown,'mode':STRATEGIES[mode],'reward':reward,'ops':ops,'changed_correct':changed_correct,'changed_total':changed_total,'unchanged_correct':unchanged_correct,'unchanged_total':unchanged_total,'aux':[last_unknown,last_loss],'brain_hash':digest({str(c):m.dump() for c,m in brain.items()}),'meta_hash':digest(meta.dump())})
  # Mandatory serialized carry: every night reloads the actual learned state, not gold.
  bd=json.loads(json.dumps({str(c):m.dump() for c,m in brain.items()},allow_nan=False));md=json.loads(json.dumps(meta.dump(),allow_nan=False));brain={int(c):Concept.load(world.features[int(c)],d,kind) for c,d in bd.items()};meta=Meta.load(md);last_unknown,last_loss=json.loads(json.dumps(trace[-1]['aux']));assert digest({str(c):m.dump() for c,m in brain.items()})==trace[-1]['brain_hash'] and digest(meta.dump())==trace[-1]['meta_hash']
  if progress:progress(t+1)
 artifacts['final']={'brain':{str(c):m.dump() for c,m in brain.items()},'meta':meta.dump()};return {'trace':trace,'artifacts':artifacts,'total_ops':total_ops}
def metrics(worlds,arm,start,end):
 a=[r for w in worlds for r in w['arms'][arm]['trace'][start:end]];return {'accuracy':sum(x['correct'] for x in a)/sum(x['total'] for x in a),'wrong':sum(x['wrong'] for x in a)/sum(x['total'] for x in a),'coverage':sum(x['covered'] for x in a)/sum(x['total'] for x in a),'questions_per_night':sum(x['ask'] for x in a)/len(a),'observations_per_night':sum(x['obs'] for x in a)/len(a),'unknown':sum(x['unknown'] for x in a),'ops':sum(x['ops'] for x in a),'strategy_counts':{m:sum(x['mode']==m for x in a) for m in STRATEGIES}}
PHASES={'phase1':(0,25),'phase2':(25,50),'phase3':(50,75),'transfer':(75,100),'transfer_first10':(75,85)}
def phase(ws,arm,l,h):
 d=metrics(ws,arm,l,h);q=[r for w in ws for r in w['arms'][arm]['trace'][l:h]]
 for name in ('changed','unchanged'):
  n=sum(x[name+'_total'] for x in q);d[name+'_accuracy']=sum(x[name+'_correct'] for x in q)/n if n else None
 return d
PLAN=[('fast_risk','fixed_risk','phase3','accuracy'),('dual_risk','fixed_risk','phase3','accuracy'),('dual_risk','fast_risk','phase3','accuracy'),('dual_risk','fixed_risk','phase3','changed_accuracy'),('dual_risk','fixed_risk','phase3','unchanged_accuracy'),('fast_risk','fixed_risk','phase2','accuracy'),('dual_risk','fixed_risk','phase2','accuracy')]+[('meta_transfer',b,p,'accuracy') for b in ('dual_risk','meta_reset','meta_initial','meta_shuffled') for p in ('transfer','transfer_first10')]
def comparisons(ws):
 out=[]
 for a,b,p,k in PLAN:
  l,h=PHASES[p];diff=[]
  for w in ws:
   x=phase([w],a,l,h)[k];y=phase([w],b,l,h)[k]
   if x is not None and y is not None:diff.append(x-y)
  n=len(diff);m=float(np.mean(diff)) if n else None;rad=math.sqrt(2*math.log(2*len(PLAN)/.05)/n) if n else None
  lo=max(-1.,m-rad) if n else None;hi=min(1.,m+rad) if n else None
  if n>=16:
   rng=np.random.default_rng(7781);dv=np.asarray(diff);boot=dv[rng.integers(0,n,(20000,n))].mean(1);exploratory_ci=[float(x) for x in np.quantile(boot,[.025,.975])]
  else:exploratory_ci=None
  out.append({'candidate':a,'baseline':b,'phase':p,'endpoint':k,'n':n,'mean':m,'simultaneous_ci':[lo,hi],'supported_4pp':lo is not None and lo>.04,'descriptive_bootstrap_ci':exploratory_ci,'world_differences':diff})
 return out

def run(out,n,quick=False):
 start=time.monotonic();root=Path(__file__).parent;done=0;dev=2 if quick else DEV;planned=dev*75+n*len(ARMS)*T
 r={'version':ID,'display_name':TITLE,'state':'running','runs':[],'stages':[],'worlds':[],'training':[],'config':{'lives':n,'training_lives':dev,'nights':T,'arms':ARMS,'dev_only':quick,'source_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in root.iterdir() if p.suffix in ('.py','.json')},'limits':'Diagnostic only: same evidence opportunities, not equal CPU. Supplied grammar includes neighbor/XOR; no novel synthesis, no real Brain or Turkish, no wake-only replay. Independent training lives and test seeds, shared training artifact. No Try outcomes in reward. Closed grammar may fail on feature+exception.'}}
 def progress(k):emit('LAB_PROGRESS',{'step':done+k,'steps':planned,'overall_completed':done+k,'overall_planned':planned,'overall_unit':'night cycles'})
 def checkpoint():r['elapsed_seconds']=time.monotonic()-start;save(out,r)
 try:
  assert all(gold(o,s)==TRANS[o,s] for o in range(4) for s in range(2));emit('LAB_RUN',{'index':1,'total':3,'arm':'Bağımsız yaşamlar — strateji eğitimi'});emit('LAB_ELI5',{'text':'Farklı yaşamların gerçek öğrenme kazanımlarından ortak soru stratejisi oluşturuyoruz.'})
  prior=Meta().dump();offset=910000000 if quick else 3110000000
  for i in range(dev):
   seed=offset+i;v=episode(seed,'meta_train',progress,prior,True);done+=75;prior=v['artifacts']['final']['meta'];r['training'].append({'seed':seed,'trace':v['trace'],'meta':prior,'hash':digest(prior)})
  r['trained_meta']=prior;r['trained_meta_hash']=digest(prior);r['runs'].append({'arm':'Strateji eğitimi','status':'complete','exact':0,'total':0});checkpoint()
  emit('LAB_RUN',{'index':2,'total':3,'arm':'Onarım ve göç — eşlenmiş sınavlar'});emit('LAB_ELI5',{'text':'Eski ve yeni kanıtları ayrı hızlarda tartıp, öğrenilmiş stratejiyi sıfırlanmış ikizleriyle karşılaştırıyoruz.'})
  for i in range(n):
   seed=offset+100000+i;w={'seed':seed,'arms':{}}
   for a in ARMS:
    v=episode(seed,a,progress,prior);done+=T;w['arms'][a]=v
   aa=w['arms']['meta_transfer']
   for a in ('meta_initial','meta_reset','meta_shuffled'):assert aa['trace'][:75]==w['arms'][a]['trace'][:75]
   assert all(v['artifacts']['transfer']['brain_size']==0 for v in w['arms'].values())
   assert aa['artifacts']['transfer']['meta']==aa['artifacts']['night75']['meta']
   assert w['arms']['meta_reset']['artifacts']['transfer']['meta']==Meta().dump()
   assert w['arms']['meta_initial']['artifacts']['transfer']['meta']==prior
   r['worlds'].append(w)
   if (i+1)%8==0:checkpoint()
  r['runs'].append({'arm':'Eşlenmiş sınavlar','status':'complete','exact':0,'total':0});emit('LAB_RUN',{'index':3,'total':3,'arm':'Sonuç ve bellek denetimi'});assert len({w['seed'] for w in r['worlds']}|{w['seed'] for w in r['training']})==dev+n
  r['summary']={a:{k:phase(r['worlds'],a,l,h) for k,(l,h) in PHASES.items()} for a in ARMS};r['comparisons']={'method':'Paired independent-life mean, simultaneous bounded Hoeffding 95%, conditional on shared trained prior; deliberately conservative. Descriptive ordinary bootstrap intervals unadjusted, not gates. No equivalence inference.','entries':comparisons(r['worlds'])};r['by_regime']={str(i):{a:{k:phase([w for w in r['worlds'] if w['seed']%4==i],a,l,h) for k,(l,h) in PHASES.items()} for a in ARMS} for i in range(4) if any(w['seed']%4==i for w in r['worlds'])};r['preflight']={'status':'pass','checks':['disjoint training/test seeds','nightly state reload','identical twins through night75','world state cleared on migration','initial and empty strategy controls','confirmation before adding observation','Try not used in reward']};r['runs'].append({'arm':'Sonuç','status':'complete','exact':0,'total':0});r['state']='complete';progress(0)
 except KeyboardInterrupt:r['state']='interrupted';raise
 except BaseException:r['state']='error';r['error']=traceback.format_exc();raise
 finally:checkpoint()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('mode',nargs='?',default='fresh');p.add_argument('--steps',type=int,default=N);p.add_argument('--output',required=True);p.add_argument('--quick',action='store_true');a=p.parse_args();run(a.output,2 if a.quick else a.steps,a.quick)
