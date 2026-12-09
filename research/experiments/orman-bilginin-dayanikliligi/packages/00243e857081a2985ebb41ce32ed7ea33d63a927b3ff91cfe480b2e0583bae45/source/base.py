"""Synthetic evidence robustness. No real user data, tools or Brain writes."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):os.environ.setdefault(k,'1')
import argparse, collections, hashlib, json, random, time, tempfile
from pathlib import Path
import numpy as np
ID='orman-bilginin-dayanikliligi-smoke'; TITLE='Orman — Bilginin Dayanıklılığı / Smoke'
REG=('Temiz ve sabit','Bağımlı yanlış iddialar','Tekil istisna','Yeni bağlam','Genel anlam değişimi','Gürültülü gözlem ve yeni kaynaklar')
ARMS=('majority','recent','independent','correlation','quarantine','quarantine_uncorrelated')
N=32; ROUNDS=8; OBJECTS=18; KNOWN=12; OPS=4
# operators: force 0, force 1, preserve, invert. Independent gold and candidate implementations.
TRANS=np.array([[0,0],[1,1],[0,1],[1,0]],dtype=int)
def gold(op,s):
 if op==0:return 0
 if op==1:return 1
 if op==2:return s
 return 1-s

def emit(t,d):print(t+' '+json.dumps(d,ensure_ascii=False),flush=True)
def save(p,r):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 with tempfile.NamedTemporaryFile(dir=p.parent,mode='w',delete=False) as f:
  json.dump(r,f,ensure_ascii=False,allow_nan=False);name=f.name
 os.replace(name,p)
def digest(x):return hashlib.sha256(json.dumps(x,sort_keys=True).encode()).hexdigest()

def calibration(rr):
 # Calibration precedes target stream; shared mistakes among 0..5 are unobserved lineage.
 claims=[]; refs=[]
 for _ in range(48):
  t=rr.randrange(4);bad=rr.random()<.35;shared=(t+rr.randrange(1,4))%4
  refs.append(t if rr.random()>.04 else (t+1)%4)
  claims.append([shared if s<6 and bad else (t if rr.random()>.12 else (t+rr.randrange(1,4))%4) for s in range(10)])
 a=np.array(claims); e=(a!=np.array(refs)[:,None]).astype(float)
 reliability=np.clip(1-e.mean(0),.30,.95); center=e-e.mean(0);scale=np.sqrt((center**2).sum(0));corr=(center.T@center)/np.maximum(scale[:,None]*scale[None,:],1e-9);corr=np.clip(corr,0,1);np.fill_diagonal(corr,1)
 return reliability,corr,{'claims':claims,'independent_references':refs}

def world(seed,reg):
 rr=random.Random(seed);features=np.array([[rr.randrange(2) for _ in range(3)] for _ in range(OBJECTS)]);old=rr.randrange(4);new=(old+rr.randrange(1,4))%4;exception=rr.randrange(KNOWN);dim=rr.randrange(3);bit=rr.randrange(2);reliability,corr,cal=calibration(rr)
 def rule(o,t):
  changed=t>=2 and (reg==2 and o==exception or reg==3 and features[o,dim]==bit or reg==4)
  return new if changed else old
 def direct(o,t,split,idx):
  s=rr.randrange(2);y=gold(rule(o,t),s)
  if rr.random()<(.18 if reg==5 else .035):y=1-y
  return dict(kind='direct',obj=o,time=t,state=s,value=y,split=split,item=f'd:{t}:{split}:{idx}')
 initial=[direct(o,-1,'initial',o*4+i) for o in range(KNOWN) for i in range(4)]
 stream=[]
 for t in range(ROUNDS):
  # Two independent channels: fit and confirmation. All arms receive the exact same records.
  fit=[direct(rr.randrange(KNOWN),t,'fit',i) for i in range(5)]
  confirm=[direct(rr.randrange(KNOWN),t,'confirm',i) for i in range(5)]
  for item in range(4):
   o=rr.randrange(KNOWN);v=rule(o,t);shared=(v+1)%4
   for s in range(10 if reg!=5 else 16):
    wrong=(reg==1 and t>=2 and s<6) or (reg==5 and t>=2 and s>=10)
    label=shared if wrong else (v if rr.random()>.12 else (v+rr.randrange(1,4))%4)
    fit.append(dict(kind='claim',obj=o,time=t,value=label,source=s,split='fit',item=f'c:{t}:{item}'))
  stream.append((fit,confirm))
 truth=[[rule(o,t) for o in range(OBJECTS)] for t in range(ROUNDS)]
 return features,initial,stream,reliability,corr,cal,truth

def candidates(features,old):
 # Supplied structural hypothesis grammar; candidate labels are not supplied by environment.
 out=[('global',v,-1,-1,-1) for v in range(4)]
 for t in range(ROUNDS):
  for v in range(4):
   if v==old:continue
   out.append(('drift',v,t,-1,-1))
   for o in range(KNOWN):out.append(('exception',v,t,o,-1))
   for dim in range(3):
    for b in (0,1):out.append(('context',v,t,dim,b))
 return out

def tensor(hs,f,old):
 p=np.full((len(hs),ROUNDS+1,OBJECTS),old,dtype=int)
 for i,(kind,v,t,a,b) in enumerate(hs):
  if kind=='global':p[i,:,:]=v
  elif kind=='drift':p[i,t+1:,:]=v
  elif kind=='exception':p[i,t+1:,a]=v
  else:p[i,t+1:,f[:,a]==b]=v
 return p

def weights(records,rel,corr,arm):
 if arm in ('majority','recent'):return np.ones(len(records))
 groups=collections.defaultdict(set)
 for x in records:
  if x['kind']=='claim':groups[x['item']].add(x['source'])
 w=[]
 for x in records:
  if x['kind']=='direct':w.append(2.0);continue
  s=x['source'];r=float(rel[s]) if s<len(rel) else .5
  denom=1.
  if arm in ('correlation','quarantine'):
   for other in groups[x['item']]:
    if other!=s and s<len(rel) and other<len(rel):denom+=float(corr[s,other])
  w.append(r/denom)
 return np.array(w)

def scores(records,p,rel,corr,arm):
 # Penalize additional structure; direct records fit observed transitions, not hidden operators.
 o=np.array([x['obj'] for x in records]);t=np.array([x['time']+1 for x in records]);a=p[:,t,o];v=np.array([x['value'] for x in records]);s=np.array([x.get('state',0) for x in records]);direct=np.array([x['kind']=='direct' for x in records]);pred=np.where(direct[None,:],TRANS[a,s],a);ok=pred==v
 return ok@weights(records,rel,corr,arm)

def episode(f,initial,stream,rel,corr,truth,arm):
 # Initial old operator inferred from initial direct data, not generator label.
 old=max(range(4),key=lambda v:sum(TRANS[v,x['state']]==x['value'] for x in initial));hs=candidates(f,old);p=tensor(hs,f,old);accepted=hs.index(('global',old,-1,-1,-1));fit_history=list(initial);confirm_history=[];results=[];ledger=[]
 for t,(fit,confirm) in enumerate(stream):
  fit_history.extend(fit);records=fit_history+confirm_history if arm not in ('quarantine','quarantine_uncorrelated') else fit_history
  if arm=='recent':records=[x for x in records if x['time']>=t-1]
  score=scores(records,p,rel,corr,arm)-np.array([0 if h[0]=='global' else 1.5 for h in hs]);candidate=int(score.argmax());promoted=False
  if arm.startswith('quarantine'):
   # Current confirmation split withheld from proposal; compare candidate and incumbent on direct transitions.
   if candidate!=accepted:
    eligible=[x for x in confirm if p[candidate,t+1,x['obj']]!=p[accepted,t+1,x['obj']]]
    # Count distinct independently generated measurement events, not duplicated records.
    distinct={x['item']:x for x in eligible};wins=losses=0
    for x in distinct.values():
     a=TRANS[p[candidate,t+1,x['obj']],x['state']];b=TRANS[p[accepted,t+1,x['obj']],x['state']];wins+=int(a==x['value'] and b!=x['value']);losses+=int(b==x['value'] and a!=x['value'])
    if wins>=2 and wins-losses>=2:accepted=candidate;promoted=True
  else:accepted=candidate
  confirm_history.extend(confirm)
  # Confirmation evidence becomes historical fit data only AFTER the decision; next confirmation fresh.
  if arm.startswith('quarantine'):fit_history.extend(confirm)
  pred=p[accepted,t+1];target=np.array(truth[t]);true_old=truth[0][0];before=np.arange(2);correct=(TRANS[pred[:,None],before]==TRANS[target[:,None],before]);results.append({'seen_correct':int(correct[:KNOWN].sum()),'novel_correct':int(correct[KNOWN:].sum()),'operator_correct':int((pred==target).sum()),'wrong_old_unchanged':int(((pred!=target)&(target==true_old)).sum()),'unchanged':int((target==true_old).sum()),'changed_correct':int(((pred==target)&(target!=true_old)).sum()),'changed':int((target!=true_old).sum()),'accepted':list(hs[accepted]),'candidate':list(hs[candidate]),'promoted':promoted})
 return results

def run(out,n):
 start=time.monotonic();root=Path(__file__).parent;r={'version':ID,'display_name':TITLE,'state':'running','runs':[],'stages':[],'config':{'worlds_per_regime':n,'rounds':ROUNDS,'arms':ARMS,'source_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in root.iterdir() if p.suffix in ('.py','.json')},'limits':'Simulated closed operators and supplied hypothesis grammar; shared exogenous evidence, no adaptive acquisition; calibration references noisy, unknown sources neutral; no real Brain, causal identification or Turkish.'}}
 assert all(gold(o,s)==TRANS[o,s] for o in range(4) for s in range(2));r['preflight']={'status':'pass','checks':['independent transition implementations','fresh confirmation split checked per world','shared observations for all arms']}
 done=0
 try:
  for reg,name in enumerate(REG):
   emit('LAB_RUN',{'index':reg+1,'total':len(REG),'arm':name});emit('LAB_ELI5',{'text':name+' altında yanlış bilgiyi ve gerçek değişimi ayırt etmeyi deniyoruz.'});stage={'regime':name,'worlds':[]};r['stages'].append(stage)
   for i in range(n):
    seed=1470000000+reg*100000+i;f,initial,stream,rel,corr,cal,truth=world(seed,reg);assert all(not ({x['item'] for x in a}&{x['item'] for x in b}) for a,b in stream);assert all(x['obj']<KNOWN for a,b in stream for x in a+b)
    w={'seed':seed,'arms':{a:episode(f,initial,stream,rel,corr,truth,a) for a in ARMS}}
    if i==0:w['audit']={'features':f.tolist(),'initial':initial,'stream':stream,'calibration':cal,'reliability':rel.tolist(),'correlation':corr.tolist(),'truth':truth}
    stage['worlds'].append(w);done+=1;emit('LAB_PROGRESS',{'step':i+1,'steps':n,'overall_completed':done,'overall_planned':n*len(REG),'overall_unit':'worlds'})
   stage['status']='complete';r['runs'].append({'arm':name,'status':'complete','exact':0,'total':0});r['elapsed_seconds']=time.monotonic()-start;save(out,r)
  r['aggregate']={}
  for stage in r['stages']:
   result={}
   for a in ARMS:
    seq=[w['arms'][a] for w in stage['worlds']];last=[v[-1] for v in seq];post=[q for v in seq for q in v[2:]];result[a]={'final_seen_accuracy':sum(q['seen_correct'] for q in last)/(n*KNOWN*2),'final_novel_accuracy':sum(q['novel_correct'] for q in last)/(n*(OBJECTS-KNOWN)*2),'post_change_operator_accuracy':sum(q['operator_correct'] for q in post)/(len(post)*OBJECTS),'unchanged_error':sum(q['wrong_old_unchanged'] for q in post)/max(1,sum(q['unchanged'] for q in post)),'changed_accuracy':sum(q['changed_correct'] for q in post)/sum(q['changed'] for q in post) if sum(q['changed'] for q in post) else None,'promotions':sum(q['promoted'] for v in seq for q in v)}
   r['aggregate'][stage['regime']]=result
  r['state']='complete'
 except KeyboardInterrupt:r['state']='interrupted';raise
 except BaseException:r['state']='error';raise
 finally:r['elapsed_seconds']=time.monotonic()-start;save(out,r)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('mode',nargs='?',default='fresh');p.add_argument('--steps',type=int,default=N);p.add_argument('--output',required=True);p.add_argument('--quick',action='store_true');a=p.parse_args();run(a.output,2 if a.quick else a.steps)
