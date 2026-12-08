"""Orman Grow-Lab transaction smoke, CPU NumPy, isolated synthetic binary tasks."""
import argparse, copy, hashlib, json, os, time, traceback
from pathlib import Path
import numpy as np
SEEDS=(11,23,37,53,71)
ARMS={'good':'Doğru Ders','repeat':'Eski Ders','noop':'Boş İşlem','random':'Rastgele Etiket','damage':'Bozucu Ders'}
STEPS=120; PRE=300; BATCH=64; N=512; TASKS=('Eski A','Eski B','Yeni C')

def bank(seed,split,task,n):
    rng=np.random.default_rng(np.random.SeedSequence([seed,split,task])); x=rng.normal(size=(n,8)); z=np.eye(3)[np.full(n,task)];
    # Explicit task identifier, known ground truth. Different axes, same input shape.
    v=(x[:,0]+.7*x[:,1],x[:,2]-.8*x[:,3],x[:,4]+.8*x[:,5])[task]
    return np.concatenate([x,z],axis=1), (v>0).astype(np.int64)

def initial(seed):
    r=np.random.default_rng(seed); p=[r.normal(0,.25,(11,32)),np.zeros(32),r.normal(0,.25,(32,3)),np.zeros(3)];return {'p':p,'v':[np.zeros_like(a) for a in p],'step':0}
def digest(s):
    h=hashlib.sha256(str(s['step']).encode());
    for a in s['p']+s['v']:h.update(a.tobytes())
    return h.hexdigest()
def fork(s):return copy.deepcopy(s)
def forward(s,x):
    w,b,u,c=s['p'];h=np.tanh(x@w+b);logits=h@u+c;task=x[:,8:].argmax(1);return h,logits[np.arange(len(x)),task],task

def update(s,x,y):
    h,z,t=forward(s,x);prob=1/(1+np.exp(-np.clip(z,-40,40)));d=(prob-y)/len(y);dz=np.zeros((len(y),3));dz[np.arange(len(y)),t]=d;w,b,u,c=s['p'];dh=(dz@u.T)*(1-h*h);gr=[x.T@dh,dh.sum(0),h.T@dz,dz.sum(0)]
    for i,g in enumerate(gr):s['v'][i]=.9*s['v'][i]+g;s['p'][i]-=.035*s['v'][i]
    s['step']+=1;loss=float(np.mean(np.logaddexp(0,z)-y*z));assert np.isfinite(loss);return loss

def scores(s,seed,split):
    out=[]
    for t in range(3):
        x,y=bank(seed,split,t,N);_,z,_=forward(s,x);out.append((z>0)==y)
    return out

def compact(a):return {str(t):{'correct':int(v.sum()),'total':len(v)} for t,v in enumerate(a)}
def gate(before,after):
    ds=[b.astype(float)-a.astype(float) for a,b in zip(before,after)];delta=[float(d.mean()) for d in ds]
    # Paired normal approximation, descriptive conservative screening, not a formal guarantee.
    lower=float(delta[2]-1.96*ds[2].std(ddof=1)/np.sqrt(len(ds[2])))
    ok=lower>.02 and min(delta[:2])>=-.03
    return {'accepted':bool(ok),'delta':delta,'target_lower_approx':lower,'reasons':([] if lower>.02 else ['Hedef kazancı yetersiz'])+([] if min(delta[:2])>=-.03 else ['Eski yetenek geriledi'])}

def train_batch(seed,step,arm,base=False):
    rng=np.random.default_rng(np.random.SeedSequence([seed,step,99 if base else 100]));parts=[]
    # Matched example stream between good/random/damage; only labels change.
    tasks=[0,1] if base or arm=='repeat' else [0,1,2];counts=[32,32] if len(tasks)==2 else [16,16,32]
    for t,n in zip(tasks,counts):
        x,y=bank(seed,1000+step+(100000 if base else 0),t,n)
        if arm=='random' and t==2:y=rng.integers(0,2,n)
        if arm=='damage' and t<2:y=1-y
        parts.append((x,y))
    return np.concatenate([p[0] for p in parts]),np.concatenate([p[1] for p in parts])

def save(p,obj):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False,indent=2));os.replace(tmp,p)
def emit(k,**v):print(k+' '+json.dumps(v,ensure_ascii=False,allow_nan=False),flush=True)
def live(s,seed,idx,step):
    a=scores(s,seed,2);x,y=bank(seed,2,2,N);_,z,_=forward(s,x);p=(z>0).astype(int);j=int(np.flatnonzero(p!=y)[0]) if (p!=y).any() else 0
    emit('LAB_LIVE',run=idx,step=step,phase='development',metrics={k:{'correct':int(a[t].sum()),'total':N} for t,k in enumerate(('old_a','old_b','target'))},example={'context':'Sentetik görev C; değerler '+', '.join(f'{v:.3f}' for v in x[j,:8]),'question':'C sınıfı 0 mı, 1 mi?','expected':str(y[j]),'actual':str(p[j]),'explanation':'Bağımsız geliştirme örneği; doğal Türkçe sınavı değil.'})
def run(output):
    start=time.monotonic();total=len(SEEDS)*len(ARMS);r={'state':'running','display_name':'Güven Operasyonu · Grow Smoke','version':'grow-trust-1','config':{'seeds':SEEDS,'planned_runs':total,'steps':STEPS,'base_steps_per_seed':PRE,'batch':BATCH,'eval_per_task':N,'gate':'paired target lower approx > .02; each old task observed delta >= -.03','split_ids':{'development':2,'gate':3,'audit':4,'train':'1000+step / 101000+step'},'limitations':'CPU NumPy MLP; explicit task IDs, synthetic binary classification; fixed independent forks, not a continual autonomous Grow loop. Gate tested once per fork; gate split shared within seed; audit evaluated only after all decisions fixed, not used for acceptance. Approximate paired bound, no multiple comparison guarantee. No-op consumes zero gradient updates. No real Collect or persistent model changed.'},'runs':[],'baselines':[]};save(output,r);idx=0;pending=[]
    try:
        for seed in SEEDS:
            parent=initial(seed)
            for step in range(PRE):update(parent,*train_batch(seed,step,'repeat',True))
            ph=digest(parent);r['baselines'].append({'seed':seed,'hash':ph,'development':compact(scores(parent,seed,2)),'examples':PRE*BATCH});save(output,r)
            for arm,label in ARMS.items():
                idx+=1;emit('LAB_RUN',index=idx,total=total,arm=label,seed=seed);child=fork(parent);assert digest(child)==ph;live(child,seed,idx,0);loss=None
                for step in range(1,STEPS+1):
                    if arm!='noop':loss=update(child,*train_batch(seed,step-1,arm))
                    if step in (1,30,60,90,120):
                        v={'step':step,'steps':STEPS};
                        if loss is not None:v['loss']=loss
                        emit('LAB_PROGRESS',**v)
                    if step in (60,120):live(child,seed,idx,step)
                assert digest(parent)==ph
                b=scores(parent,seed,3);a=scores(child,seed,3);decision=gate(b,a);chosen=fork(child if decision['accepted'] else parent);assert digest(chosen)==(digest(child) if decision['accepted'] else ph)
                rec={'status':'complete','arm':label,'method_id':arm,'seed':seed,'parameters':sum(p.size for p in child['p']),'initial_hash':ph,'final_hash':digest(child),'committed_hash':digest(chosen),'parent_unchanged':digest(parent)==ph,'decision':decision,'gate_before':compact(b),'gate_after':compact(a),'budget':{'actual_examples':0 if arm=='noop' else STEPS*BATCH},'final':{'groups':{TASKS[t]:{'exact':int(v.sum()),'total':len(v)} for t,v in enumerate(a)}}};r['runs'].append(rec);pending.append((rec,seed,parent,child,chosen));save(output,r);emit('LAB_ELI5',text=f'{label}: '+('Kabul edildi.' if decision['accepted'] else 'Reddedildi; önceki model korundu.'));emit('LAB_SAVED')
        # No gate decision can be changed by the audit. This audit is post hoc for research only.
        for rec,seed,parent,child,chosen in pending:
            b=scores(parent,seed,4);a=scores(child,seed,4);c=scores(chosen,seed,4);rec['audit']={'before':compact(b),'candidate':compact(a),'committed':compact(c),'same_gate_rule_diagnostic':gate(b,a),'paired_counts':[{ 'improved':int((~x&y).sum()),'regressed':int((x&~y).sum())} for x,y in zip(b,a)]}
        r.update(state='complete',completed_runs=total,failed_runs=0,seconds=time.monotonic()-start,actual_examples_completed=sum(x['budget']['actual_examples'] for x in r['runs'])+sum(x['examples'] for x in r['baselines']));save(output,r);emit('LAB_SAVED')
    except Exception as e:
        r.update(state='error',error=str(e),traceback=traceback.format_exc(),completed_runs=len(r['runs']),seconds=time.monotonic()-start);save(output,r);emit('LAB_SAVED');raise
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('model',nargs='?',default='fresh');p.add_argument('--steps',type=int,default=STEPS);p.add_argument('--output',required=True);a=p.parse_args();assert a.steps==STEPS;run(a.output)
