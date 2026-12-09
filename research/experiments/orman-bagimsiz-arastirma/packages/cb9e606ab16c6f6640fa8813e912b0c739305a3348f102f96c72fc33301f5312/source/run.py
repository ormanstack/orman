"""Independent research: channel diversity, held-out policy training, paired audit. Synthetic only."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):os.environ.setdefault(key,'1')
import argparse, collections, hashlib, json, math, random, time, traceback
from pathlib import Path
import numpy as np
import smoke as S
import merak as M
import baseline as B
ID='orman-bagimsiz-arastirma'; TITLE='Orman — Bağımsız Araştırma'; N=256; DEV=64; VAL=24; BUDGET=8
CHANNELS=('ask','observe','wait'); PROFILES=('Gözlem kolay','İnsan bilgisi değerli','Pasif veri akışı','Kısıtlı izin ve belirsiz cevap','Değişken kanal')
# Each profile is crossed with every semantic regime. The agent sees permissions and costs, not the profile or probabilities.
ARMS=('ask_only','observe_only','wait_only','mixed','entropy_cost','adaptive','frozen','learned','shuffled','fixed_best')
STATIC=ARMS[:7]; TOTAL=22

def world(seed,reg,profile):
 xs,rows,pool,obs,fb,test,*_=M.world(seed,reg);rr=random.Random(f'{seed}:channel');words=sorted({r[1] for r in rows});
 # channel opportunity is generated independently of the semantic labels.
 visible_n,vis_new,askp,waitp,cost,passive_new=[(9,4,(.32,.2),.35,(2,1,1),.25),(1,0,(.96,.96),.25,(1,3,1),.25),(rr.randrange(0,2),0,(.12,.08),.98,(2,3,1),.95),(4,1,(.75,.35),.55,(2,2,1),.55),(rr.randrange(0,10),rr.randrange(0,5),(rr.uniform(.15,.95),rr.uniform(.15,.95)),rr.uniform(.15,.95),(rr.choice((1,2,3)),rr.choice((1,2,3)),rr.choice((1,2))),rr.uniform(.1,.9))][profile]
 visible=set(rr.sample(range(12),visible_n))|set(rr.sample(range(12,16),vis_new))
 qs=list(pool)+[(o,v,s) for o in range(12,16) for v in words for s in M.S[:4]]
 ts=S.targets(xs,rows,pool,obs,fb,test)
 assert not set(qs)&{r[:3] for r in ts[0]+ts[1]}
 # Passive records are sampled from candidate inputs only; never selected using true answers.
 passive=sorted(qs,key=lambda q:rr.random()**(1/(passive_new if q[0]>=12 else 1-passive_new)),reverse=True)
 return xs,rows,qs,obs,ts,visible,passive,askp,waitp,dict(zip(CHANNELS,cost))

def candidate_map(m,remaining,visible,seen,asked,budget,cost,counts):
 by={}
 for v,i in m.wi.items():
  p=m.components(i,S.ACTIVE);w=m.weights[i];y=np.einsum('hou,suy->hosy',p,M.E);mix=np.einsum('h,hosy->osy',w,y);h=M.entropy(mix);cond=M.entropy(y);mi=np.maximum(0,h-np.einsum('h,hos->os',w,cond));by[v]=(h,mi)
 def info(q):
  o,v,s=q;h,mi=by[v];return float(h[o,M.STATES[s]]),float(mi[o,M.STATES[s]])
 out={}
 for a in CHANNELS:
  if budget<cost[a] or (a=='ask' and asked>=3):continue
  pool=[q for q in remaining if (a,q) not in seen and (a!='observe' or q[0] in visible)]
  if not pool:continue
  if a=='wait':
   sample=pool[::max(1,len(pool)//32)];h,mi=np.mean([info(q) for q in sample],axis=0);out[a]=(None,float(h),float(mi));continue
  def value(q):
   h,_=info(q);k=(a,int(q[0]>=12));n,y=counts[k];return h*((y+1)/(n+2) if a=='ask' else 1)
  q=max(pool,key=value);out[a]=(q,*info(q))
 return out

def feature(m,a,c,visible,asked,unknown,budget,cost,counts,frozen):
 q,h,mi=c; n,y=counts[(a,int(q is not None and q[0]>=12))]; rate=(y+1)/(n+2) if a!='observe' else 1.
 old=S.features(m,a,(None,0.,0.) if a=='wait' else c,visible,asked,unknown,budget)
 base=np.array([1,h,mi,rate,n/8,cost[a]/3,h*rate/cost[a],len(visible)/16,len(visible&set(range(12,16)))/4,budget/8,asked/3,unknown/max(asked,1),float(q is not None and q[0]>=12),*m.context(),float(old@frozen)],float)
 # Channel interactions permit different gains for the same observable signal.
 return np.r_[base,np.concatenate([base*float(a==t) for t in CHANNELS])]

def episode(seed,reg,profile,arm,frozen,model=None,training=False,keep=False):
 xs,rows,qs,obs,ts,visible,passive,askp,waitp,cost=world(seed,reg,profile);m=S.Learner(xs,rows);remaining=list(qs);seen=set();budget=BUDGET;asked=unknown=0;counts=collections.defaultdict(lambda:[0,0]);trace=[];samples=[];rr=random.Random(f'{seed}:random-action');start=S.evaluate(m,ts);last=start;actions=collections.Counter();answers=collections.Counter()
 while budget>0 and remaining:
  c=candidate_map(m,remaining,visible,seen,asked,budget,cost,counts);choices=list(c)
  if not choices:break
  ff={a:feature(m,a,c[a],visible,asked,unknown,budget,cost,counts,frozen) for a in choices}
  if training:a=rr.choice(choices)
  elif arm.endswith('_only'):a=arm[:-5] if arm[:-5] in c else None
  elif arm=='mixed':a=next((x for x in CHANNELS[len(trace)%3:]+CHANNELS[:len(trace)%3] if x in c),None)
  elif arm=='entropy_cost':a=max(choices,key=lambda a:c[a][1]/cost[a] if a!='wait' else 0)
  elif arm=='adaptive':a=max(choices,key=lambda a:ff[a][6])
  elif arm=='frozen':a=max(choices,key=lambda a:ff[a][20])
  else:a=max(choices,key=lambda a:float(ff[a]@model))
  if a is None:break
  q=c[a][0];budget-=cost[a];actions[a]+=1;un=False; evidence=None
  if a=='wait':q=next((x for x in passive if x in remaining),None)
  assert q is not None and q in remaining and q[0]<16 and (q[0]<12 or M.STATES[q[2]]<4)
  if a=='observe':assert q[0] in visible
  k=(a,int(q[0]>=12) if a!='wait' else 0);counts[k][0]+=1
  if a=='ask':
   asked+=1;un=random.Random(f'{seed}:answer:{q}').random()>=askp[int(q[0]>=12)];unknown+=un
  elif a=='wait':un=random.Random(f'{seed}:arrival:{len(trace)}').random()>=waitp
  if a!='wait':seen.add((a,q))
  if not un:
   evidence=obs(*q,'research:'+a);m.add(evidence);remaining.remove(q);counts[k][1]+=1;answers[a]+=1
  if training:
   new=S.evaluate(m,ts);samples.append((ff[a].tolist(),(last['loss']-new['loss'])/cost[a]));last=new
  trace.append({'action':a,'q':q,'no_evidence':un,'evidence':evidence,'cost':cost[a]})
 assert BUDGET-budget==sum(t['cost'] for t in trace) and asked<=3 and all(not t['no_evidence'] or t['evidence'] is None for t in trace)
 final=S.evaluate(m,ts);out={'initial':start,'final':final,'cost':BUDGET-budget,'asked':asked,'unknown':unknown,'actions':dict(actions),'answers':dict(answers)}
 if keep:out['trace']=trace
 return out,samples

def fit(samples,shuffle=False):
 x=np.asarray([f for f,_ in samples]);y=np.asarray([v for _,v in samples]);
 if shuffle:y=np.random.default_rng(98271).permutation(y)
 pen=np.eye(x.shape[1])*4;pen[0,0]=.01
 return np.linalg.solve(x.T@x+pen,x.T@y)

def summary(ws,arms):
 out={}
 for a in arms:
  z=[w['arms'][a] for w in ws];r={k:float(np.mean([v[k] for v in z])) for k in ('cost','asked','unknown')};r['gain']=float(np.mean([v['initial']['loss']-v['final']['loss'] for v in z]));r['loss']=float(np.mean([v['final']['loss'] for v in z]));r['gain_per_cost']=float(sum(v['initial']['loss']-v['final']['loss'] for v in z)/max(1,sum(v['cost'] for v in z)))
  for field in ('actions','answers'):
   c=collections.Counter()
   for v in z:c.update(v[field])
   r[field]=dict(c)
  for cohort in ('seen','novel'):
   c,n,k,e=np.array([v['final'][cohort][:4] for v in z]).sum(0);r[cohort]={'correct':float(c/n),'wrong':float(e/n),'coverage':float(k/n),'selective_wrong':float(e/k) if k else None,'counts':[int(i) for i in (c,n,k,e)]}
  out[a]=r
 return out

def comparisons(ws):
 # Preregister two paired bounded endpoints. Simultaneous Hoeffding; no IID assumption within world.
 groups=[('all',ws)]+[(p,[w for w in ws if w['profile']==i]) for i,p in enumerate(PROFILES)]
 plan=[(g,z,b,c) for g,z in groups for b in ARMS if b!='learned' for c in ('seen','novel')];out=[]
 for g,z,b,c in plan:
  diff=[w['arms']['learned']['final'][c][0]/w['arms']['learned']['final'][c][1]-w['arms'][b]['final'][c][0]/w['arms'][b]['final'][c][1] for w in z];mean=float(np.mean(diff));rad=math.sqrt(2*math.log(2*len(plan)/.05)/len(diff));lo=max(-1,mean-rad);hi=min(1,mean+rad);out.append({'group':g,'baseline':b,'cohort':c,'n':len(diff),'mean':mean,'ci':[lo,hi],'supported_3pp':lo>.03,'world_differences':diff})
 return {'method':'95% familywise simultaneous Hoeffding, paired independent worlds; difference in [-1,1]; practical lower bound >3pp','entries':out}

def run(path,n,dev,val):
 root=Path(__file__).parent;prior=json.loads((root/'smoke_artifact.json').read_text());assert S.digest(prior['artifact'])==prior['artifact_sha256'];frozen=np.array(prior['artifact']['learned']);assert len(frozen)==19
 start=time.monotonic();r={'version':ID,'display_name':TITLE,'state':'running','runs':[],'development':[],'selection':[],'stages':[],'config':{'test_per_cell':n,'dev_per_cell':dev,'selection_per_cell':val,'budget':BUDGET,'question_cap':3,'profiles':PROFILES,'semantic_regimes':M.REG,'source_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in root.iterdir() if p.suffix in ('.py','.json')},'limits':'Simulated known operator family, supplied permissions and costs. Channel outcome probabilities hidden. Learning reward uses independent development worlds only; no real tools or people. Equal cost ceiling, not actual cost or CPU. Wait may yield no data; no-evidence never semantic label.'},'preflight':{'status':'pass','checks':['prior artifact SHA256','per-episode disjoint exam queries, budget, permissions, unknown neutral']}}
 def save():r['elapsed_seconds']=time.monotonic()-start;B.save(path,r)
 total=35*(n+dev+val);done=0;stage=0;samples=[]
 def begin(label):
  nonlocal stage;stage+=1;B.emit('LAB_RUN',{'index':stage,'total':TOTAL,'arm':label});B.emit('LAB_ELI5',{'text':label})
 def progress(i,steps):
  nonlocal done;done+=1;B.emit('LAB_PROGRESS',{'step':i,'steps':steps,'overall_completed':done,'overall_planned':total,'overall_unit':'worlds'})
 try:
  for reg in range(7):
   label='Öğrenme · '+M.REG[reg];begin(label)
   for p in range(5):
    for i in range(dev):
     seed=1150000000+1000000*reg+10000*p+i;ep,ss=episode(seed,reg,p,'random',frozen,training=True,keep=i==0);samples.extend(ss);r['development'].append({'seed':seed,'regime':reg,'profile':p,'episode':ep,'samples':ss});progress(p*dev+i+1,5*dev)
   r['runs'].append({'arm':label,'status':'complete','exact':0,'total':0});save()
  learned=fit(samples);shuffled=fit(samples,True);r['artifact']={'learned':learned.tolist(),'shuffled':shuffled.tolist(),'prior_sha256':prior['artifact_sha256'],'training_steps':len(samples)};r['artifact_sha256']=S.digest(r['artifact'])
  for reg in range(7):
   label='Yöntem seçimi · '+M.REG[reg];begin(label)
   for p in range(5):
    for i in range(val):
     seed=1250000000+1000000*reg+10000*p+i;arms={a:episode(seed,reg,p,a,frozen)[0] for a in STATIC};r['selection'].append({'seed':seed,'regime':reg,'profile':p,'arms':arms});progress(p*val+i+1,5*val)
   r['runs'].append({'arm':label,'status':'complete','exact':0,'total':0});save()
  sel=summary(r['selection'],STATIC);best=min(STATIC,key=lambda a:sel[a]['loss']);r['fixed_best']=best;r['selection_summary']=sel;r['profile_selection']={name:summary([w for w in r['selection'] if w['profile']==p],STATIC) for p,name in enumerate(PROFILES)}
  for reg in range(7):
   label='Bağımsız sınav · '+M.REG[reg];begin(label);s={'regime':M.REG[reg],'worlds':[]};r['stages'].append(s)
   for p in range(5):
    for i in range(n):
     seed=1350000000+1000000*reg+10000*p+i;arms={a:episode(seed,reg,p,a,frozen,learned if a=='learned' else shuffled if a=='shuffled' else None,keep=i==0)[0] for a in ARMS if a!='fixed_best'};arms['fixed_best']=arms[best];s['worlds'].append({'seed':seed,'regime':reg,'profile':p,'arms':arms});progress(p*n+i+1,5*n)
   s['summary']=summary(s['worlds'],ARMS);s['status']='complete';r['runs'].append({'arm':label,'status':'complete','exact':0,'total':0});save()
  begin('Karşılaştırma');ws=[w for s in r['stages'] for w in s['worlds']];assert len({w['seed'] for w in ws+r['development']+r['selection']})==total
  r['aggregate']=summary(ws,ARMS);r['profile_results']={name:summary([w for w in ws if w['profile']==p],ARMS) for p,name in enumerate(PROFILES)};r['comparisons']=comparisons(ws);r['runs'].append({'arm':'Karşılaştırma','status':'complete','exact':0,'total':0});r['state']='complete';B.emit('LAB_PROGRESS',{'step':1,'steps':1,'overall_completed':done,'overall_planned':total,'overall_unit':'worlds'})
 except KeyboardInterrupt:r['state']='interrupted';raise
 except BaseException:r['state']='error';r['error']=traceback.format_exc();raise
 finally:save()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('mode',nargs='?',default='fresh');p.add_argument('--steps',type=int,default=N);p.add_argument('--dev',type=int,default=DEV);p.add_argument('--val',type=int,default=VAL);p.add_argument('--output',required=True);p.add_argument('--quick',action='store_true');a=p.parse_args();run(a.output,1 if a.quick else a.steps,1 if a.quick else a.dev,1 if a.quick else a.val)
