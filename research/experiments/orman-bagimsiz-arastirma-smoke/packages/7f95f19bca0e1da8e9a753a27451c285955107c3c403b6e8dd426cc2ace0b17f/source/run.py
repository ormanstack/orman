"""Offline research action selection. No network, private data, real dispatch or production Brain."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1');os.environ.setdefault('OMP_NUM_THREADS','1');os.environ.setdefault('VECLIB_MAXIMUM_THREADS','1')
import argparse,collections,hashlib,json,math,random,time,traceback
from pathlib import Path
import numpy as np
import merak as M
import baseline as B
ID='orman-bagimsiz-arastirma-smoke'; TITLE='Orman — Bağımsız Araştırma / Smoke'
REG=M.REG; N=16; DEV=16; BUDGET=8; ARMS=('ask_only','observe_only','wait_only','mixed','entropy_cost','prior_policy','learned','shuffled')
COST={'ask':2,'observe':1,'wait':1}; TYPES=tuple(COST); ACTIVE=np.arange(16); NOVEL=np.arange(16,24)
# Old model equations and operator family unchanged, but permit observations on a separate acquisition cohort.
class Learner(M.Learner):
 def __init__(self,xs,rows):
  super().__init__(xs,rows)
  self.ll=np.pad(self.ll,((0,0),(0,12),(0,0)))
  for i in range(len(self.words)):self.fit(i)
 def fit(self,i):
  logs=[];ps=[]
  for g,n in zip(self.groups,self.count):
   a=np.zeros((n,M.U));np.add.at(a,g[:self.ll.shape[1]],self.ll[i]);z=M.logsumexp(a);logs.append(float(np.sum(z-math.log(M.U))));ps.append(np.exp(a-z[:,None]))
  self.weights[i]=M.normlog(np.log(self.prior)+logs);self.posts[i]=ps

def digest(x):return hashlib.sha256(json.dumps(x,sort_keys=True).encode()).hexdigest()
def targets(xs,rows,pool,obs,feedback,test):
 # Use unqueried input states on acquisition objects; distinct hidden objects for generalization.
 return [r for r in feedback if M.STATES[r[2]]>=4],test

def evaluate(m,ts):
 a=M.evaluate(m,ts[0])[0];b=M.evaluate(m,ts[1])[0]
 return {'seen':a,'novel':b,'loss':.5*(a[4]+b[4])}

def world(seed,reg):
 xs,rows,pool,obs,fb,test,*_=M.world(seed,reg);rr=random.Random(seed+194);mode=seed%4
 words=sorted({r[1] for r in rows}); accessible=set(rr.sample(list(range(12,16)),[4,1,3,2][mode])); visible=set(rr.sample(list(range(12)),[4,2,0,6][mode]))|accessible
 qs=list(pool)+[(o,v,s) for o in range(12,16) for v in words for s in M.S[:4]]
 passive=list(qs);rr.shuffle(passive)
 # No gold table or regime label is passed to policy. The channels expose permissions, not hidden reliability.
 return xs,rows,qs,obs,targets(xs,rows,pool,obs,fb,test),visible,passive,mode

def candidates(m,remaining,visible,asked,seen,budget,prior,step):
 # outcome entropy and information from shared operator alternatives; computed on candidate inputs, never labels.
 best={}; by={}; prior_arm=M.select(prior,m.context())
 for v,i in m.wi.items():
  p=m.components(i,ACTIVE);w=m.weights[i];y=np.einsum('hou,suy->hosy',p,M.E);mix=np.einsum('h,hosy->osy',w,y);h=M.entropy(mix);cond=M.entropy(y);mi=np.maximum(0,h-np.einsum('h,hos->os',w,cond));within=np.maximum(0,cond-np.einsum('hou,su->hos',p,M.EH));transfer=mi+np.einsum('h,h,hos->os',w,m.share,within);by[v]=(h,mi,transfer)
 for a in ('ask','observe'):
  if budget<COST[a] or (a=='ask' and asked>=3):continue
  pool=[q for q in remaining if (a,q) not in seen and (a!='observe' or q[0] in visible)]
  if not pool:continue
  def score(q):
   o,v,s=q;h,mi,tr=by[v];return float(h[o,M.STATES[s]])
  q=max(pool,key=score);h=score(q);o,v,s=q;mi=float(by[v][1][o,M.STATES[s]])
  best[a]=(q,h,mi)
 if budget>=1 and remaining:best['wait']=(None,0.,0.)
 # Existing artifact only chooses a question strategy, never decides between action channels.
 if 'ask' in best and prior_arm!='entropy':
  pool=[q for q in remaining if ('ask',q) not in seen]
  if prior_arm=='random':q=random.Random(step+177).choice(pool)
  else:
   def prior_score(q):
    o,v,s=q;h,mi,tr=by[v];return float(mi[o,M.STATES[s]] if prior_arm=='model_info' else tr[o,M.STATES[s]])
   q=max(pool,key=prior_score)
  best['prior_ask']=(q,float(by[q[1]][0][q[0],M.STATES[q[2]]]),float(by[q[1]][1][q[0],M.STATES[q[2]]]))
 return best

def features(m,a,cand,visible,attempts,unknown,budget):
 q,h,mi=cand
 new_entropy=float(np.mean([M.entropy(m.predict(i,np.arange(12,16))).mean() for i in m.weights]));return np.array([1,*m.context(),new_entropy,len(visible)/16,budget/BUDGET,attempts/3,unknown/max(1,attempts),h,mi,float(q is not None and q[0]>=12),*(float(a==t) for t in TYPES)],dtype=float)

def episode(seed,reg,arm,prior,model=None,training=False):
 xs,rows,qs,obs,ts,visible,passive,mode=world(seed,reg);m=Learner(xs,rows);remaining=list(qs);seen=set();budget=BUDGET;asked=unknown=0;trace=[];samples=[];rr=random.Random(seed+77);start=evaluate(m,ts);last=start
 while budget>0 and remaining:
  c=candidates(m,remaining,visible,asked,seen,budget,prior,len(trace)); choices=[a for a in TYPES if a in c]
  if not choices:break
  if training:a=rr.choice(choices)
  elif arm in ('ask_only','prior_policy'):a='ask' if 'ask' in choices else None
  elif arm=='observe_only':a='observe' if 'observe' in choices else None
  elif arm=='wait_only':a='wait' if 'wait' in choices else None
  elif arm=='mixed':a='ask' if 'ask' in choices and len(trace)%3==2 else 'observe' if 'observe' in choices else 'wait'
  elif arm=='entropy_cost':a=max(choices,key=lambda a:(c[a][1]/COST[a],a=='observe'))
  else:a=max(choices,key=lambda a:float(features(m,a,c[a],visible,asked,unknown,budget)@model))
  if a is None:break
  cand=c['prior_ask'] if arm=='prior_policy' and a=='ask' and 'prior_ask' in c else c[a];f=features(m,a,cand,visible,asked,unknown,budget);q=cand[0]
  if a=='wait':q=next((x for x in passive if x in remaining),None)
  if q is None:break
  seen.add((a,q));budget-=COST[a];o,v,s=q;un=False
  if a=='ask':
   asked+=1;prob=([.12,.55,.85,1.][mode] if o>=12 else [.25,.45,.65,1.][mode]);un=random.Random(f'{seed}:unknown:{q}').random()<prob;unknown+=un
  evidence=None
  if not un:
   evidence=obs(o,v,s,'research:'+a);m.add(evidence);remaining.remove(q)
  # Unknown updates channel history only. Can observe a failed question later, never ask same question again.
  if training:
   new=evaluate(m,ts);samples.append((f.tolist(),(last['loss']-new['loss'])/COST[a]));last=new
  trace.append({'action':a,'q':q,'unknown':un,'evidence':evidence,'cost':COST[a]})
 assert BUDGET-budget==sum(t['cost'] for t in trace) and asked<=3;assert all(t['q'][0]<16 and (t['q'][0]<12 or M.STATES[t['q'][2]]<4) for t in trace);assert all(t['action']!='observe' or t['q'][0] in visible for t in trace);assert all(not t['unknown'] or t['evidence'] is None for t in trace)
 final=evaluate(m,ts);return {'initial':start,'final':final,'cost':BUDGET-budget,'asked':asked,'unknown':unknown,'trace':trace},samples

def fit(samples,shuffle=False):
 x=np.array([s[0] for s in samples]);y=np.array([s[1] for s in samples]);
 if shuffle:y=np.random.default_rng(711).permutation(y)
 pen=np.eye(x.shape[1])*5;pen[0,0]=.01
 return np.linalg.solve(x.T@x+pen,x.T@y)

def summarize(worlds):
 out={}
 for arm in ARMS:
  z=[w['arms'][arm] for w in worlds];r={k:float(np.mean([v[k] for v in z])) for k in ('cost','asked','unknown')};r['loss']=float(np.mean([v['final']['loss'] for v in z]));r['gain']=float(np.mean([v['initial']['loss']-v['final']['loss'] for v in z]));r['actions']=dict(collections.Counter(t['action'] for v in z for t in v['trace']))
  for cohort in ('seen','novel'):
   c,n,k,e=np.array([v['final'][cohort][:4] for v in z]).sum(0);r[cohort]={'correct':float(c/n),'wrong':float(e/n),'coverage':float(k/n),'selective_wrong':float(e/k) if k else None,'counts':[int(i) for i in (c,n,k,e)]}
  out[arm]=r
 return out

def preflight(prior):
 xs,rows,qs,obs,ts,vis,passive,mode=world(184,0);m=Learner(xs,rows);old=M.Learner(xs,rows)
 for i in m.weights:assert np.allclose(m.weights[i],old.weights[i]);assert np.allclose(m.predict(i,np.arange(24)),old.predict(i,np.arange(24)))
 assert all(q[0]<16 for q in qs);assert all(q[0]<12 or M.STATES[q[2]]<4 for q in qs);assert not set(qs)&{r[:3] for r in ts[0]+ts[1]};assert all(r[0]>=16 for r in ts[1]);assert digest(prior)==PRIOR_HASH
 ep,_=episode(187,0,'ask_only',prior);assert all(t['unknown'] and t['evidence'] is None for t in ep['trace']);assert ep['initial']==ep['final'];assert ep['asked']<=3
 return ['original posterior preserved','acquisition and exam inputs disjoint','prior artifact hash checked','all-unknown no semantic update']
PRIOR_HASH=''
def run(path,n,dev):
 global PRIOR_HASH
 root=Path(__file__).parent; p=json.loads((root/'prior_artifact.json').read_text());prior=p['artifact']['learned'];PRIOR_HASH=p['learned_sha256'];t=time.monotonic();r={'version':ID,'display_name':TITLE,'state':'running','config':{'dev_per_regime':dev,'test_per_regime':n,'budget':BUDGET,'cost':COST,'source_sha256':{f:hashlib.sha256((root/f).read_bytes()).hexdigest() for f in ('run.py','merak.py','baseline.py','prior_artifact.json')},'limits':'Synthetic fixed operators; action family and permissions supplied; one-step ridge reward not autonomous natural language. Newly observed cohort tested only on withheld states, disjoint novel objects separately. Cost units are simulated, not measured human time. Ask-only may underspend due to hard cap.'},'runs':[],'development':[],'stages':[]}
 def save():r['elapsed_seconds']=time.monotonic()-t;B.save(path,r)
 total=7*(n+dev);done=0;samples=[]
 try:
  r['preflight']={'status':'pass','checks':preflight(prior)}
  for reg in range(7):
   B.emit('LAB_RUN',{'index':reg+1,'total':15,'arm':'Öğrenme · '+REG[reg]});B.emit('LAB_ELI5',{'text':'Soru, doğrudan gözlem ve beklemenin sağladığı gerçek kazanımları öğreniyoruz.'})
   for i in range(dev):
    seed=935000000+100000*reg+i;ep,ss=episode(seed,reg,'random',prior,training=True);samples.extend(ss);r['development'].append({'seed':seed,'regime':reg,'episode':ep,'samples':ss});done+=1;B.emit('LAB_PROGRESS',{'step':i+1,'steps':dev,'overall_completed':done,'overall_planned':total,'overall_unit':'worlds'})
   r['runs'].append({'arm':'Öğrenme · '+REG[reg],'status':'complete','exact':0,'total':0});save()
  learned=fit(samples);shuffled=fit(samples,True);r['artifact']={'learned':learned.tolist(),'shuffled':shuffled.tolist(),'prior_sha256':PRIOR_HASH,'training_steps':len(samples)};r['artifact_sha256']=digest(r['artifact'])
  for reg in range(7):
   B.emit('LAB_RUN',{'index':reg+8,'total':15,'arm':'Sınav · '+REG[reg]});B.emit('LAB_ELI5',{'text':'Yeni dünyada neyi soracağını, neyi gözlemleyeceğini ve ne zaman bekleyeceğini karşılaştırıyoruz.'});s={'regime':REG[reg],'worlds':[]};r['stages'].append(s)
   for i in range(n):
    seed=945000000+100000*reg+i;arms={a:episode(seed,reg,a,prior,learned if a=='learned' else shuffled if a=='shuffled' else None)[0] for a in ARMS};s['worlds'].append({'seed':seed,'arms':arms});done+=1;B.emit('LAB_PROGRESS',{'step':i+1,'steps':n,'overall_completed':done,'overall_planned':total,'overall_unit':'worlds'})
   s['summary']=summarize(s['worlds']);s['status']='complete';r['runs'].append({'arm':'Sınav · '+REG[reg],'status':'complete','exact':0,'total':0});save()
  B.emit('LAB_RUN',{'index':15,'total':15,'arm':'Karşılaştırma'});ws=sum([s['worlds'] for s in r['stages']],[]);assert len({w['seed'] for w in ws+r['development']})==total;r['aggregate']=summarize(ws);r['comparisons']={'method':'Exploratory paired world differences only; no confirmatory claims in smoke','entries':[]}
  for a in ARMS:
   if a=='learned':continue
   for cohort in ('seen','novel'):
    d=[w['arms']['learned']['final'][cohort][0]/w['arms']['learned']['final'][cohort][1]-w['arms'][a]['final'][cohort][0]/w['arms'][a]['final'][cohort][1] for w in ws];r['comparisons']['entries'].append({'candidate':'learned','baseline':a,'cohort':cohort,'difference':float(np.mean(d)),'world_differences':d})
  r['runs'].append({'arm':'Karşılaştırma','status':'complete','exact':0,'total':0});r['state']='complete'
 except KeyboardInterrupt:r['state']='interrupted';raise
 except BaseException:r['state']='error';r['error']=traceback.format_exc();raise
 finally:save()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('mode',nargs='?',default='fresh');p.add_argument('--steps',type=int,default=N);p.add_argument('--dev',type=int,default=DEV);p.add_argument('--output',required=True);p.add_argument('--quick',action='store_true');a=p.parse_args();run(a.output,1 if a.quick else a.steps,1 if a.quick else a.dev)
