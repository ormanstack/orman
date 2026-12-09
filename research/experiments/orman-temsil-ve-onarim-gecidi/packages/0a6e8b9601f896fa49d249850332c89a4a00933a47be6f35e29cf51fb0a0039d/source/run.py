"""Two independent pre-gates; no exam labels enter training or selection."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):os.environ.setdefault(k,'1')
import argparse,json,hashlib,time,math,traceback
from pathlib import Path
import numpy as np
import repair
ID='orman-temsil-ve-onarim-gecidi'; TITLE='Orman — Temsil ve Onarım Geçidi'; N=112; LIVES=16
REG=('global','single','and','xor','nested','noise','outside')
ARMS=('base','expanded','gated'); RARMS=('fixed_risk','dual_risk','event_risk')
OPS=np.array([[0,0],[1,1],[0,1],[1,0]])
BITS=np.array([[(i>>k)&1 for k in range(5)] for i in range(32)],dtype=np.int8)
# Row = observable five-bit combination and prior binary state. Each split is disjoint by combination.
X=np.repeat(BITS,2,axis=0); S=np.tile([0,1],32)
PAIRS=np.array([(a,b) for a in range(4) for b in range(4) if a!=b])
def world(seed,reg):
 r=np.random.default_rng(seed); ids=r.permutation(32); groups=[np.sort(np.ravel(np.column_stack([2*q,2*q+1]))) for q in (ids[:16],ids[16:24],ids[24:])]; a,b=r.choice(4,2,replace=False); i,j,k=r.choice(5,3,replace=False); f,g,h=X[:,i],X[:,j],X[:,k]; mask=np.zeros(64,dtype=int)
 if reg=='single':mask=f
 if reg=='and':mask=f&g
 if reg=='xor':mask=f^g
 if reg=='nested':mask=h|(f&g)
 if reg=='outside':mask=X.sum(1)%2 # requires more than three leaf occurrences
 truth=OPS[np.where(mask,b,a),S]; noise=.30 if reg=='noise' else .04
 # Independent replication within each observable cell, and future independent validation observations.
 def obs(rows,reps):
  q=np.repeat(rows,reps);return q,truth[q]^(r.random(len(q))<noise)
 return groups,truth,obs(groups[0],4),obs(groups[1],3),noise

def best(mask,j,y,pen):
 preds=OPS[np.where(mask[None,:],PAIRS[:,1,None],PAIRS[:,0,None]),S[None,:]]
 err=(preds[:,j]!=y).sum(1);idx=int(err.argmin());return float(err[idx]+pen),preds[idx],len(j)*len(PAIRS),tuple(int(x) for x in PAIRS[idx])

def search(j,y,expand):
 # Start with atoms only; generate additional masks lazily after residual trigger.
 atoms=[(str(i),X[:,i],1) for i in range(5)]; pool=atoms[:]; seen={v.tobytes() for _,v,_ in pool}; cost=0
 base=[(float((OPS[a,S][j]!=y).sum()),OPS[a,S],('atom',a),0) for a in range(4)];cost+=4*len(j)
 scores=[]
 def add(e,m,n):
  nonlocal cost
  loss,p,c,pair=best(m,j,y,.8*n);cost+=c;scores.append((loss,p,(e,pair),n));return loss
 for e,m,n in atoms:add(e,m,n)
 base=min(base+scores,key=lambda x:x[0]);
 if not expand:return base,base,cost,len(scores)
 # Beam prioritizes low residual, max three leaves; never enumerates a full grammar at startup.
 beam=atoms
 for depth in (2,3):
  ranked=[]
  for e,m,n in beam:
   for f,v,_ in atoms:
    for sym,fn in (('&',np.bitwise_and),('|',np.bitwise_or),('^',np.bitwise_xor)):
     z=fn(m,v);key=z.tobytes()
     if key in seen:continue
     seen.add(key); expr='('+e+sym+f+')';loss=add(expr,z,depth);ranked.append((loss,expr,z,depth))
  beam=[(e,m,n) for _,e,m,n in sorted(ranked,key=lambda x:(x[0],x[1]))[:12]]
  if not beam:break
 return base,min([base]+scores,key=lambda x:x[0]),cost,len(scores)

def rep(seed,reg):
 groups,truth,(j,y),(v,z),noise=world(seed,reg); assert not (set(groups[0]//2)&set(groups[1]//2) or set(groups[0]//2)&set(groups[2]//2) or set(groups[1]//2)&set(groups[2]//2))
 # Estimate observation noise from repeats; not supplied the generator's noise rate.
 yy=y.reshape(-1,4);minor=np.minimum(yy.sum(1),4-yy.sum(1));noise_hat=float(minor.sum()/len(y)); base,_,cost0,_=search(j,y,False); residual=float((base[1][j]!=y).mean()); trigger=residual-noise_hat>=.08 and noise_hat<=.23
 out={}
 for arm in ARMS:
  expand=arm=='expanded' or (arm=='gated' and trigger); b,c,cost,n=search(j,y,expand); # fit again independently per arm, count all fitting costs
  # Fixed candidate generated on training split only. Validation uses unseen combos; no exam feedback.
  eps=max(.04,min(.45,noise_hat)); delta=float(((b[1][v]!=z).astype(int)-(c[1][v]!=z).astype(int)).sum()*math.log((1-eps)/eps));
  accept=c[3]>1 and (arm=='expanded' or (delta>2.0+c[3] and trigger)); selected=c if accept else b
  # Non-fitting deterministic structured laws and stochastic controls are separate. Diagnose cautiously.
  diag='expanded' if accept else 'unresolved' if trigger else 'noise_or_insufficient' if residual>.12 else 'base'
  out[arm]={'correct':int((selected[1][groups[2]]==truth[groups[2]]).sum()),'total':len(groups[2]),'accepted_composite':bool(accept),'candidate':str(c[2]),'selected':str(selected[2]),'validation_log_gain':delta,'work':cost+2*len(v)+len(y),'candidate_masks':n,'diagnosis':diag}
 return {'seed':seed,'regime':reg,'splits':[q.tolist() for q in groups],'noise_estimate':noise_hat,'residual':residual,'trigger':bool(trigger),'arms':out}

def run(out,n,quick):
 start=time.monotonic();lives=2 if quick else LIVES;total=n*3+lives*3*100; done=0
 r={'version':ID,'display_name':TITLE,'state':'running','runs':[],'stages':[],'worlds':[],'repair_lives':[],'config':{'worlds':n,'repair_lives':lives,'regimes':REG,'arms':ARMS,'repair_arms':RARMS,'dev_only':quick,'source_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.iterdir() if p.suffix in ('.py','.json')}}}
 def progress(k=0):repair.emit('LAB_PROGRESS',{'step':done+k,'steps':total,'overall_completed':done+k,'overall_planned':total,'overall_unit':'yöntem-dünya veya öğrenme gecesi'})
 try:
  repair.emit('LAB_RUN',{'index':1,'total':3,'arm':'Temsil — yeni özellik birleşimleri'});repair.emit('LAB_ELI5',{'text':'Yeni anlam adayları, oluşurken görmedikleri özellik birleşimlerinde doğrulanıyor.'})
  for i in range(n):
   r['worlds'].append(rep((1823000000 if quick else 1823100000)+i,REG[i%len(REG)]));done+=3;progress()
  r['runs'].append({'arm':'Temsil','status':'complete','exact':0,'total':0});repair.emit('LAB_RUN',{'index':2,'total':3,'arm':'Onarım — yalnız gerektiğinde hızlı izleyici'});repair.emit('LAB_ELI5',{'text':'Hızlı onarımı yalnız yakın gözlemlerde çelişki varsa başlatıyoruz.'})
  for i in range(lives):
   seed=(4140000000 if quick else 4141000000)+i;w={'seed':seed,'arms':{}}
   for a in RARMS:
    w['arms'][a]=repair.episode(seed,a,progress);done+=100
   r['repair_lives'].append(w)
  r['runs'].append({'arm':'Onarım','status':'complete','exact':0,'total':0});repair.emit('LAB_RUN',{'index':3,'total':3,'arm':'Rapor ve ön-geçit değerlendirmesi'})
  r['summary']={}
  for reg in REG:
   ws=[w for w in r['worlds'] if w['regime']==reg];
   if not ws:continue
   r['summary'][reg]={a:{'accuracy':sum(w['arms'][a]['correct'] for w in ws)/sum(w['arms'][a]['total'] for w in ws),'composition_rate':sum(w['arms'][a]['accepted_composite'] for w in ws)/len(ws),'work':sum(w['arms'][a]['work'] for w in ws),'n':len(ws)} for a in ARMS}
  r['repair_summary']={a:{k:repair.phase(r['repair_lives'],a,l,h) for k,(l,h) in repair.PHASES.items()} for a in RARMS};r['repair_total_ops']={a:sum(w['arms'][a]['total_ops'] for w in r['repair_lives']) for a in RARMS}
  noise=r['summary'].get('noise',{}).get('gated',{}).get('composition_rate'); comps=[r['summary'][k] for k in ('and','xor','nested') if k in r['summary']]; gain=float(np.mean([x['gated']['accuracy']-x['base']['accuracy'] for x in comps])) if comps else None; e=r['repair_summary']['event_risk']['phase3'];d=r['repair_summary']['dual_risk']['phase3'];b=r['repair_summary']['fixed_risk']['phase3'];ops=r['repair_total_ops'];r['exploratory_gates']={'representation':{'noise_false_rate':noise,'composite_accuracy_gain':gain,'point_target':noise is not None and noise<.05 and gain is not None and gain>.05},'repair':{'changed_accuracy_difference':e['changed_accuracy']-d['changed_accuracy'],'old_accuracy_difference':e['unchanged_accuracy']-d['unchanged_accuracy'],'extra_work_vs_original':ops['event_risk']/ops['fixed_risk']-1,'point_target':e['changed_accuracy']>=d['changed_accuracy']-.02 and e['unchanged_accuracy']>=d['unchanged_accuracy']-.01 and ops['event_risk']/ops['fixed_risk']<1.10},'note':'Point targets only; small independent samples, no confirmatory claim. Work proxy, not CPU parity.'}
  r['limitations']='Independent gates, not chained artifacts. Fixed primitives/beam and simple noise estimate. Validation is one future block, not sequential refitting MDL. Outside grammar is five-bit parity with three-leaf bound. No library abstraction or natural Turkish. Repair uses original simulator and fixed risk; query choices may diverge. Work counted, not enforced equal. No claim of causal noise identification.';r['state']='complete';r['runs'].append({'arm':'Sonuç','status':'complete','exact':0,'total':0})
 except KeyboardInterrupt:r['state']='interrupted';raise
 except BaseException:r['state']='error';r['error']=traceback.format_exc();raise
 finally:r['elapsed_seconds']=time.monotonic()-start;repair.save(out,r)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('mode',nargs='?',default='fresh');p.add_argument('--steps',type=int,default=N);p.add_argument('--output',required=True);p.add_argument('--quick',action='store_true');a=p.parse_args();run(a.output,14 if a.quick else a.steps,a.quick)
