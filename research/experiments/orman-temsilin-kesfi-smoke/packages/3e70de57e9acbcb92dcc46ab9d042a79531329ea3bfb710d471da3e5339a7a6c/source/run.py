"""Isolated synthetic representation discovery smoke; no live tools or personal data."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS'): os.environ.setdefault(k,'1')
import argparse, hashlib, json, time, tempfile, traceback
from pathlib import Path
import numpy as np
ID='orman-temsilin-kesfi-smoke'; TITLE='Orman — Temsilin Keşfi / Smoke'
ARMS=('closed','always_expand','residual_expand','delayed_expand'); REGIMES=('global','single_feature','and','xor','nested_override','noise','outside_grammar'); N=56; T=24
# Four atomic Boolean state transformations: set0, set1, preserve, toggle.
OPS=np.array([[0,0],[1,1],[0,1],[1,0]],dtype=np.int8)
def emit(k,v):print(k+' '+json.dumps(v,ensure_ascii=False),flush=True)
def sha(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def save(p,d):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 with tempfile.NamedTemporaryFile(mode='w',dir=p.parent,delete=False) as f:json.dump(d,f,ensure_ascii=False,allow_nan=False);name=f.name
 os.replace(name,p)
class World:
 def __init__(self,seed,regime):
  r=np.random.default_rng(seed); self.regime=regime
  # Every combination of three features occurs twice, train and held-out objects.
  self.features=np.array([[i>>2&1,i>>1&1,i&1] for i in range(8)]*2,dtype=np.int8);r.shuffle(self.features[:8]);r.shuffle(self.features[8:])
  self.obj=np.repeat(np.arange(16),4);self.state=np.tile([0,0,1,1],16);self.neighbor=np.tile([0,1,0,1],16);self.bits=np.column_stack([self.features[self.obj],self.neighbor]); a,b,c=r.choice(4,3,replace=False); i,j,k=r.choice(4,3,replace=False);f,g,h=self.bits[:,i],self.bits[:,j],self.bits[:,k]
  op=np.full(64,a)
  if regime=='single_feature':op=np.where(f,b,a)
  elif regime=='and':op=np.where(f&g,b,a)
  elif regime=='xor':op=np.where(f^g,b,a)
  elif regime=='nested_override':op=np.where(h,c,np.where(f,b,a))
  elif regime=='outside_grammar':op=r.integers(0,4,64)
  self.truth=OPS[op,self.state];self.noise=.30 if regime=='noise' else .04
  # A different draw for discovery and confirmation; no exam labels returned to learner.
  self.data=[]
  for t in range(T):
   fit=r.integers(0,32,4);conf=r.integers(0,32,3)
   def obs(js):return [(int(x),int(self.truth[x])^int(r.random()<self.noise)) for x in js]
   self.data.append((obs(fit),obs(conf)))
 def evaluate(self,p):
  return int((p[:32]==self.truth[:32]).sum()),int((p[32:]==self.truth[32:]).sum())

def grammar(bits,state):
 # Compose predicates from observable bits, not hidden rule/feature identities.
 names=[];pred=[];pen=[];seen=set()
 def add(name,p,complexity):
  key=p.tobytes()
  if key in seen:return
  seen.add(key);names.append(name);pred.append(p);pen.append(complexity)
 for a in range(4):add(('atomic',a),OPS[a,state],0.)
 for i in range(4):
  for a in range(4):
   for b in range(4):
    if a!=b:add(('if',i,a,b),OPS[np.where(bits[:,i],b,a),state],.65)
 base=len(pred)
 for i in range(4):
  for j in range(i+1,4):
   for typ in ('and','or','xor'):
    f,g=bits[:,i],bits[:,j];m=f&g if typ=='and' else f|g if typ=='or' else f^g
    for a in range(4):
     for b in range(4):
      if a!=b:add((typ,i,j,a,b),OPS[np.where(m,b,a),state],1.3)
 for i in range(4):
  for j in range(4):
   if i==j:continue
   for a in range(4):
    for b in range(4):
     for c in range(4):
      if len({a,b,c})==3:add(('override',i,j,a,b,c),OPS[np.where(bits[:,j],c,np.where(bits[:,i],b,a)),state],1.8)
 return names,np.array(pred),np.array(pen),base

def fit(pred,pen,records,t,limit):
 # All arms have same observation stream. Work is counted, not claimed to be equal CPU.
 a=np.asarray(records);j=a[:,0].astype(int);y=a[:,1];age=t-a[:,2];p=pred[:limit];ok=(p[:,j]==y);scores=(ok*(.94**age)).sum(1)-pen[:limit];best=int(scores.argmax());return best,len(j)*limit,float(1-ok[best].mean())

def episode(w,arm):
 names,p,pen,base=grammar(w.bits,w.state);records=[];accepted=None;pending=None;wins=losses=0;expanded=arm=='always_expand';first=0 if expanded else None;trace=[];ops=0;recent=[]
 for t,(train,confirm) in enumerate(w.data):
  records += [(j,y,t) for j,y in train]
  candidate,cost,err=fit(p,pen,records,t,base);ops+=cost
  # Evidence of persistent poor fit on independent earlier confirmation observations.
  residual=sum(recent[-12:])/len(recent[-12:]) if recent else 0.
  if not expanded and ((arm=='residual_expand' and len(recent)>=12 and residual>=.25 and err>=.12) or (arm=='delayed_expand' and t>=8)):
   expanded=True;first=t
  if expanded:candidate,cost,_=fit(p,pen,records,t,len(p));ops+=cost
  # Candidate chosen without current confirmation. Confirm on new independent measurements.
  pair=(candidate,accepted)
  if pair!=pending:pending=pair;wins=losses=0
  for j,y in confirm:
   recent.append(int(p[candidate,j]!=y))
   if candidate!=accepted and (accepted is None or p[candidate,j]!=p[accepted,j]):
    wins+=int(p[candidate,j]==y);losses+=int(p[candidate,j]!=y)
  if candidate!=accepted and wins>=2 and wins-losses>=2:accepted=candidate;pending=None;wins=losses=0
  records += [(j,y,t) for j,y in confirm]
  train_ok,test_ok=w.evaluate(p[accepted]) if accepted is not None else (0,0)
  trace.append({'night':t+1,'train_correct':train_ok,'test_correct':test_ok,'test_wrong':32-test_ok if accepted is not None else 0,'covered':32 if accepted is not None else 0,'expanded':expanded,'accepted':list(names[accepted]) if accepted is not None else None,'ops':ops})
  # Persist real model state rather than passing gold across rounds.
  state=json.loads(json.dumps({'records':records,'accepted':accepted,'pending':pending,'wins':wins,'losses':losses,'expanded':expanded,'first':first,'recent':recent}));records=state['records'];accepted=state['accepted'];pending=tuple(state['pending']) if state['pending'] is not None else None;wins=state['wins'];losses=state['losses'];expanded=state['expanded'];first=state['first'];recent=state['recent']
 return {'trace':trace,'first_expand':first,'base_candidates':base,'all_candidates':len(p),'artifact':state,'artifact_hash':sha(state)}

def run(out,n,quick):
 start=time.monotonic();r={'version':ID,'display_name':TITLE,'state':'running','runs':[],'stages':[],'worlds':[],'config':{'worlds':n,'rounds':T,'arms':ARMS,'regimes':REGIMES,'dev_only':quick,'source_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.iterdir() if p.suffix in ('.py','.json')}}};done=0;total=n*len(ARMS)*T
 try:
  emit('LAB_RUN',{'index':1,'total':2,'arm':'Temsil keşfi — eşlenmiş dünyalar'});emit('LAB_ELI5',{'text':'Hazır basit anlamlarla, gerektiğinde yeni bileşik anlam adayları üreten öğrenicileri karşılaştırıyoruz.'})
  for i in range(n):
   seed=(1822000000 if quick else 1822100000)+i;reg=REGIMES[i%len(REGIMES)];w=World(seed,reg);arms={}
   for a in ARMS:
    arms[a]=episode(w,a);done+=T;emit('LAB_PROGRESS',{'step':done,'steps':total,'overall_completed':done,'overall_planned':total,'overall_unit':'öğrenme turu'})
   r['worlds'].append({'seed':seed,'regime':reg,'arms':arms})
  r['runs'].append({'arm':'Temsil keşfi','status':'complete','exact':0,'total':0});emit('LAB_RUN',{'index':2,'total':2,'arm':'Sonuç ve kanıt denetimi'})
  r['summary']={}
  for reg in REGIMES:
   ws=[w for w in r['worlds'] if w['regime']==reg]
   if not ws:continue
   r['summary'][reg]={}
   for a in ARMS:
    rs=[w['arms'][a] for w in ws];last=[v['trace'][-1] for v in rs];tr=[q for v in rs for q in v['trace']];r['summary'][reg][a]={'final_accuracy':sum(x['test_correct'] for x in last)/(32*len(last)),'curve_accuracy':sum(x['test_correct'] for x in tr)/(32*len(tr)),'wrong':sum(x['test_wrong'] for x in tr)/(32*len(tr)),'coverage':sum(x['covered'] for x in tr)/(32*len(tr)),'expansion_rate':sum(v['first_expand'] is not None for v in rs)/len(rs),'accepted_composition_rate':sum(x['accepted'] is not None and x['accepted'][0] not in ('atomic','if') for x in last)/len(last),'ops':sum(x['ops'] for x in last)}
  r['runs'].append({'arm':'Sonuç','status':'complete','exact':0,'total':0});r['state']='complete';r['limitations']='Exploratory smoke. Fixed evidence streams and independent confirmation, held-out objects but not independent human language. Candidate composition grammar is supplied; no free-form synthesis. Compute counted, not equalized. No meta-learning or prior Brain integration. Out-of-grammar and high-noise controls. No confirmatory inference.'
 except KeyboardInterrupt:r['state']='interrupted';raise
 except BaseException:r['state']='error';r['error']=traceback.format_exc();raise
 finally:r['elapsed_seconds']=time.monotonic()-start;save(out,r)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('mode',nargs='?',default='fresh');p.add_argument('--steps',type=int,default=N);p.add_argument('--output',required=True);p.add_argument('--quick',action='store_true');a=p.parse_args();run(a.output,14 if a.quick else a.steps,a.quick)
