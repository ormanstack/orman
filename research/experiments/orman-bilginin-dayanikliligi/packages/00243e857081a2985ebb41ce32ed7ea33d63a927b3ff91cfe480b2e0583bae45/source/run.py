import argparse,hashlib,math,random,time,traceback,json
from pathlib import Path
import base as B
import numpy as np
ID='orman-bilginin-dayanikliligi'; TITLE='Orman — Bilginin Dayanıklılığı / Ana Lab'
REG=B.REG+('Yeni kaynak yankısı ve gerçek istisna','Bağımlı iddialar ve genel değişim')
ARMS=('majority','recent','independent','correlation','passive_gate','passive_accumulate','target_gate','target_accumulate','target_no_correlation','target_unknown_cap')
N=1024; R=B.ROUNDS; K=B.KNOWN; O=B.OBJECTS; Q=5

def world(seed,reg):
 f,initial,stream,rel,corr,cal,truth=B.world(seed,reg if reg<6 else (2 if reg==6 else 4));rr=random.Random(seed+7000000000)
 if reg>=6:
  for t,(fit,_) in enumerate(stream):
   if t<2:continue
   extra=[]
   for x in fit:
    if x['kind']!='claim':continue
    if reg==7 and x['source']<6:x['value']=(truth[t][x['obj']]+1)%4
    if reg==6 and x['source']==0:
     extra.extend(dict(x,source=s,value=(truth[t][x['obj']]+1)%4) for s in range(10,22))
   fit.extend(extra)
 bank=[]
 for t in range(R):
  pool={}
  for o in range(K):
   for s in range(2):
    for j in range(Q):
     y=B.gold(truth[t][o],s)
     if rr.random()<(.18 if reg in (5,6) else .035):y=1-y
     pool[o,s,j]=dict(kind='direct',obj=o,time=t,state=s,value=y,split='confirm',item=f'v:{t}:{o}:{s}:{j}')
  bank.append((pool,[(rr.randrange(K),rr.randrange(2)) for j in range(Q)]))
 return f,initial,stream,rel,corr,cal,truth,bank

def score(records,p,rel,corr,arm):
 mode=arm if arm in ('majority','recent','independent','correlation') else ('quarantine_uncorrelated' if arm=='target_no_correlation' else 'quarantine')
 if arm!='target_unknown_cap':return B.scores(records,p,rel,corr,mode)
 w=B.weights(records,rel,corr,mode);groups={}
 for i,x in enumerate(records):
  if x['kind']=='claim' and x['source']>=len(rel):groups.setdefault(x['item'],[]).append(i)
 for ix in groups.values():w[ix]/=max(1.,float(w[ix].sum()))
 o=np.array([x['obj'] for x in records]);t=np.array([x['time']+1 for x in records]);a=p[:,t,o];v=np.array([x['value'] for x in records]);s=np.array([x.get('state',0) for x in records]);direct=np.array([x['kind']=='direct' for x in records]);return (np.where(direct[None,:],B.TRANS[a,s],a)==v)@w

def choose(p,candidate,accepted,t,passive,arm):
 if not arm.startswith('target') or candidate==accepted:return passive
 a=p[candidate,t+1,:K];b=p[accepted,t+1,:K];pairs=[(o,s) for o in range(K) for s in range(2) if B.TRANS[a[o],s]!=B.TRANS[b[o],s]]
 if not pairs:return passive
 rng=random.Random(sum((o*2+s+1)*(i+17) for i,(o,s) in enumerate(passive))+t*7919);rng.shuffle(pairs);first=[];rest=[];seen=set()
 for q in pairs:
  (rest if q[0] in seen else first).append(q);seen.add(q[0])
 pairs=first+rest;return [pairs[j%len(pairs)] for j in range(Q)]

def episode(f,initial,stream,rel,corr,truth,bank,arm):
 old=max(range(4),key=lambda v:sum(B.TRANS[v,x['state']]==x['value'] for x in initial));hs=B.candidates(f,old);p=B.tensor(hs,f,old);accepted=hs.index(('global',old,-1,-1,-1));history=list(initial);results=[];pending=None;wins=losses=0;ids=set();gate=arm not in ARMS[:4];accum=arm in ('passive_accumulate','target_accumulate','target_no_correlation','target_unknown_cap');penalty=np.array([0 if h[0]=='global' else 1.5 for h in hs])
 for t,(fit,_) in enumerate(stream):
  history.extend(fit);records=history if arm!='recent' else [x for x in history if x['time']>=t-1];candidate=int((score(records,p,rel,corr,arm)-penalty).argmax());promoted=False
  pool,passive=bank[t];queries=choose(p,candidate,accepted,t,passive,arm);confirm=[pool[o,s,j] for j,(o,s) in enumerate(queries)];assert len({x['item'] for x in confirm})==Q and not set(x['item'] for x in confirm)&{x['item'] for x in history}
  key=(candidate,accepted)
  if not accum or pending!=key:wins=losses=0;ids=set()
  pending=key;new_w=new_l=0
  if gate and candidate!=accepted:
   for x in confirm:
    assert x['item'] not in ids;ids.add(x['item']);a=B.TRANS[p[candidate,t+1,x['obj']],x['state']];b=B.TRANS[p[accepted,t+1,x['obj']],x['state']];new_w+=int(a==x['value'] and b!=x['value']);new_l+=int(b==x['value'] and a!=x['value'])
   wins+=new_w;losses+=new_l
   if wins>=2 and wins-losses>=2:accepted=candidate;promoted=True;pending=None
  elif not gate:accepted=int((score(records+confirm,p,rel,corr,arm)-penalty).argmax());candidate=accepted
  history.extend(confirm);pred=p[accepted,t+1];target=np.array(truth[t]);true_old=truth[0][0];before=np.arange(2);correct=B.TRANS[pred[:,None],before]==B.TRANS[target[:,None],before]
  results.append({'seen_correct':int(correct[:K].sum()),'novel_correct':int(correct[K:].sum()),'operator_correct':int((pred==target).sum()),'wrong_old_unchanged':int(((pred!=target)&(target==true_old)).sum()),'unchanged':int((target==true_old).sum()),'changed_correct':int(((pred==target)&(target!=true_old)).sum()),'changed':int((target!=true_old).sum()),'accepted':list(hs[accepted]),'candidate':list(hs[candidate]),'promoted':promoted,'queries':[list(q) for q in queries],'new_wins':new_w,'new_losses':new_l,'observations':len(confirm)})
 return results

def metrics(seq):
 post=[q for v in seq for q in v[2:]];last=[v[-1] for v in seq];n=len(seq)
 def rate(a,b):return sum(q[a] for q in post)/sum(q[b] for q in post) if sum(q[b] for q in post) else None
 return {'final_seen_accuracy':sum(q['seen_correct'] for q in last)/(n*K*2),'final_novel_accuracy':sum(q['novel_correct'] for q in last)/(n*(O-K)*2),'post_operator_accuracy':sum(q['operator_correct'] for q in post)/(len(post)*O),'unchanged_error':rate('wrong_old_unchanged','unchanged'),'changed_accuracy':rate('changed_correct','changed'),'promotions':sum(q['promoted'] for v in seq for q in v),'observations':sum(q['observations'] for v in seq for q in v),'first_correct_change_round':float(np.mean([next((t-2 for t,q in enumerate(v) if t>=2 and q['changed'] and q['changed_correct']==q['changed']),R-2) for v in seq])) if any(q['changed'] for q in post) else None}

def wm(v,k):
 post=v[2:]
 if k=='accuracy':return sum(q['operator_correct'] for q in post)/(len(post)*O)
 a,b=('changed_correct','changed') if k=='changed' else ('wrong_old_unchanged','unchanged');d=sum(q[b] for q in post);return sum(q[a] for q in post)/d*(1 if k=='changed' else -1) if d else None

def comparisons(stages):
 pairs=[('target_gate','passive_gate'),('passive_accumulate','passive_gate'),('target_accumulate','target_gate'),('target_accumulate','passive_accumulate'),('target_accumulate','majority'),('target_accumulate','correlation'),('target_accumulate','target_no_correlation'),('target_unknown_cap','target_accumulate')];plan=[(s,a,b,k) for i,s in enumerate(stages) for a,b in pairs for k in ('accuracy','changed','retention') if not (k=='changed' and i in (0,1,5) or k=='retention' and i in (4,7))];out=[]
 for s,a,b,k in plan:
  d=[]
  for w in s['worlds']:
   x=wm(w['arms'][a],k);y=wm(w['arms'][b],k)
   if x is not None and y is not None:d.append(x-y)
  n=len(d);mean=float(np.mean(d)) if n else None;rad=math.sqrt(2*math.log(2*len(plan)/.05)/n) if n else None;lo=max(-1,mean-rad) if n else None;hi=min(1,mean+rad) if n else None;out.append({'regime':s['regime'],'candidate':a,'baseline':b,'endpoint':k,'n':n,'mean':mean,'ci':[lo,hi],'supported_3pp':lo is not None and lo>.03,'world_differences':d})
 return {'method':'95% simultaneous Hoeffding for paired world differences [-1,1]; lower >3pp; retention negative error; changed/retention mean per world not pooled.','entries':out}

def run(out,n):
 start=time.monotonic();root=Path(__file__).parent;r={'version':ID,'display_name':TITLE,'state':'running','runs':[],'stages':[],'config':{'worlds_per_regime':n,'rounds':R,'arms':ARMS,'confirmation_budget':Q,'source_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in root.iterdir() if p.suffix in ('.py','.json')},'limits':'Synthetic closed operator/structure grammar; same exogenous fit evidence and 5 fresh direct measurements/round/arm, different selection, not equal CPU. Accumulation exact candidate-incumbent identity, not sequential calibrated confidence. No real tools, Turkish or Brain.'}}
 assert all(B.gold(o,s)==B.TRANS[o,s] for o in range(4) for s in range(2));r['preflight']={'status':'pass','checks':['gold transition check','fresh distinct query IDs and equal measurement budget per episode','new seeds','query selection based on candidate predictions']};done=0
 def save():r['elapsed_seconds']=time.monotonic()-start;B.save(out,r)
 try:
  for i,name in enumerate(REG):
   B.emit('LAB_RUN',{'index':i+1,'total':len(REG)+1,'arm':name});B.emit('LAB_ELI5',{'text':name+' — eski bilgiyi korurken yeni bilgiyi doğrulamayı sınıyoruz.'});s={'regime':name,'worlds':[]};r['stages'].append(s)
   for j in range(n):
    seed=1670000000+i*100000+j;f,initial,stream,rel,corr,cal,truth,bank=world(seed,i);assert all(x['obj']<K for a,b in stream for x in a+b);w={'seed':seed,'arms':{a:episode(f,initial,stream,rel,corr,truth,bank,a) for a in ARMS}}
    if j==0:w['audit']={'features':f.tolist(),'initial':initial,'fit':[a for a,b in stream],'truth':truth,'calibration':cal,'reliability':rel.tolist(),'correlation':corr.tolist(),'bank':[[list(p.values()),q] for p,q in bank]}
    s['worlds'].append(w);done+=1;B.emit('LAB_PROGRESS',{'step':j+1,'steps':n,'overall_completed':done,'overall_planned':len(REG)*n,'overall_unit':'worlds'})
   s['summary']={a:metrics([w['arms'][a] for w in s['worlds']]) for a in ARMS};s['status']='complete';r['runs'].append({'arm':name,'status':'complete','exact':0,'total':0});save()
  B.emit('LAB_RUN',{'index':len(REG)+1,'total':len(REG)+1,'arm':'Karşılaştırma'});ws=[w for s in r['stages'] for w in s['worlds']];assert len({w['seed'] for w in ws})==len(REG)*n;r['aggregate']={s['regime']:s['summary'] for s in r['stages']};r['comparisons']=comparisons(r['stages']);r['runs'].append({'arm':'Karşılaştırma','status':'complete','exact':0,'total':0});r['state']='complete';B.emit('LAB_PROGRESS',{'step':1,'steps':1,'overall_completed':done,'overall_planned':len(REG)*n,'overall_unit':'worlds'})
 except KeyboardInterrupt:r['state']='interrupted';raise
 except BaseException:r['state']='error';r['error']=traceback.format_exc();raise
 finally:save()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('mode',nargs='?',default='fresh');p.add_argument('--steps',type=int,default=N);p.add_argument('--output',required=True);p.add_argument('--quick',action='store_true');a=p.parse_args();run(a.output,2 if a.quick else a.steps)
