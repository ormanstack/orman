"""Grow-Lab: synthetic curriculum selection, CPU NumPy, isolated forks."""
import argparse, copy, hashlib, json, os, time, traceback
from pathlib import Path
import numpy as np
SEEDS=(11,23,37,53,71)
ARMS={'random':'Rastgele','equal':'Eşit','weak':'Eksik Odaklı','progress':'Meraklı','balanced':'Dengeli Merak'}
TASKS=('Eski A','Eski B','Yeni Doğrusal','Yeni Çarpım','Yeni Karma','Rastgele Etiket','Gizli Bilgi')
K=len(TASKS); OLD=(0,1); LEARN=(2,3,4); UNOBS=(5,6)
ROUNDS=40; STEPS=20; BATCH=64; PRE=200; N=512; H=32

def rng(*args):return np.random.default_rng(np.random.SeedSequence(list(args)))
def bank(seed,split,round_,task,n):
    r=rng(seed,split,round_,task); x=r.normal(size=(n,8)); latent=r.normal(size=n)
    vals=(x[:,0]+.7*x[:,1],x[:,2]-.8*x[:,3],x[:,4]+.8*x[:,5],x[:,0]*x[:,3],x[:,2]+.7*x[:,6]*x[:,7],r.normal(size=n),latent)
    return np.concatenate((x,np.eye(K)[np.full(n,task)]),axis=1),(vals[task]>0).astype(int)
def initial(seed):
    r=rng(seed,88);p=[r.normal(0,.22,(8+K,H)),np.zeros(H),r.normal(0,.22,(H,K)),np.zeros(K)]
    return {'p':p,'v':[np.zeros_like(a) for a in p],'step':0}
def digest(s):
    h=hashlib.sha256(str(s['step']).encode())
    for a in s['p']+s['v']:h.update(a.tobytes())
    return h.hexdigest()
def forward(s,x):
    w,b,u,c=s['p'];h=np.tanh(x@w+b);t=x[:,8:].argmax(1);return h,(h@u+c)[np.arange(len(x)),t],t
def update(s,x,y):
    h,z,t=forward(s,x);pr=1/(1+np.exp(-np.clip(z,-40,40)));d=(pr-y)/len(y);dz=np.zeros((len(y),K));dz[np.arange(len(y)),t]=d;w,b,u,c=s['p'];dh=(dz@u.T)*(1-h*h);gs=[x.T@dh,dh.sum(0),h.T@dz,dz.sum(0)]
    for i,g in enumerate(gs):s['v'][i]=.9*s['v'][i]+g;s['p'][i]-=.035*s['v'][i]
    s['step']+=1;loss=float(np.mean(np.logaddexp(0,z)-y*z));assert np.isfinite(loss);return loss
def batch(seed,round_,step,target,base=False):
    # All arms have same batch size and replay policy. No evaluation samples used for training.
    if base: tasks=[0,1];counts=[32,32]
    elif target in OLD: tasks=[target,1-target];counts=[48,16]
    else: tasks=[target,0,1];counts=[48,8,8]
    parts=[bank(seed,10 if base else 11,round_*1000+step,t,n) for t,n in zip(tasks,counts)]
    return np.concatenate([p[0] for p in parts]),np.concatenate([p[1] for p in parts])
def evals(s,seed,split,round_=0):
    return np.array([(forward(s,x)[1]>0)==y for x,y in (bank(seed,split,round_,t,N) for t in range(K))])
def acc(a):return a.mean(axis=1)
def compact(a):return {TASKS[t]:{'exact':int(v.sum()),'total':len(v)} for t,v in enumerate(a)}
def choose(arm,seed,round_,dev,ema,visits):
    r=rng(seed,77,round_); order=rng(seed,78).permutation(K)
    if arm=='random':return int(r.integers(K)), 'rastgele'
    if arm=='equal':return int(order[round_%K]), 'eşit sıra'
    if arm=='weak':return int(r.choice(np.flatnonzero(dev==dev.min()))),'en düşük başarı'
    unseen=[int(t) for t in order if visits[t]==0]
    if unseen:return unseen[0],'ilk keşif'
    u=r.random()
    if u<.2:return int(r.integers(K)),'keşif'
    if arm=='balanced' and u<.4:return int(OLD[np.argmin(dev[list(OLD)])]),'hatırlama'
    # Observed candidate development gains, not oracle task types or audit scores.
    score=np.maximum(ema,0)*(1-dev)+.015/np.sqrt(visits+1)
    return int(r.choice(np.flatnonzero(score==score.max()))),'öğrenme ilerlemesi'
def gate(before,after,base,target):
    b,a=acc(before),acc(after);delta=a-b;d=after[target].astype(float)-before[target].astype(float)
    lower=float(d.mean()-1.96*d.std(ddof=1)/np.sqrt(N));base_acc=acc(base)
    ok=lower>.005 and min(delta[list(OLD)])>=-.04 and min((a-base_acc)[list(OLD)])>=-.06
    return {'accepted':bool(ok),'target_delta':float(delta[target]),'target_lower_approx':lower,'old_delta':delta[list(OLD)].tolist(),'old_from_initial':(a-base_acc)[list(OLD)].tolist()}
def save(p,obj):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False,indent=2));os.replace(tmp,p)
def emit(k,**v):print(k+' '+json.dumps(v,ensure_ascii=False,allow_nan=False),flush=True)
def live(s,seed,idx,step,target):
    a=evals(s,seed,2);x,y=bank(seed,2,0,target,N);p=(forward(s,x)[1]>0).astype(int);j=int(np.flatnonzero(p!=y)[0]) if (p!=y).any() else 0
    emit('LAB_LIVE',run=idx,step=step,phase='development',metrics={'learn':{'correct':int(a[list(LEARN)].sum()),'total':N*len(LEARN)},'old':{'correct':int(a[list(OLD)].sum()),'total':N*len(OLD)},'chosen':{'correct':int(a[target].sum()),'total':N}},example={'context':TASKS[target]+': '+', '.join(f'{v:.2f}' for v in x[j,:8]),'question':'Sınıf 0 mı, 1 mi?','expected':str(y[j]),'actual':str(p[j]),'explanation':'Geliştirme örneği, sentetik görev; gerçek Türkçe değil.'})
def run(output):
    start=time.monotonic();total=len(SEEDS)*len(ARMS);r={'state':'running','display_name':'Merak Operasyonu · Grow Smoke','version':'grow-curiosity-1','config':{'seeds':SEEDS,'planned_runs':total,'steps':ROUNDS*STEPS,'rounds':ROUNDS,'steps_per_round':STEPS,'batch':BATCH,'base_steps_per_seed':PRE,'eval_per_task':N,'tasks':TASKS,'arms':ARMS,'split_ids':{'development':2,'gate':3,'audit':4,'base_train':10,'train':11},'limitations':'CPU NumPy synthetic binary tasks with explicit task IDs; noise and hidden-label tasks statistically unlearnable from visible inputs, but individual finite samples may improve by chance. Every arm uses same replay, gate and update budget. Balanced policy additionally revisits old tasks. Progress uses fixed dev candidate accuracy gain EMA, not actual accepted gain or learned diagnosis. Gate is fresh per round and shared across arms, approximate paired bound without multiplicity correction; only old tasks protected, audit once after all choices. No provenance gate, no natural language, no autonomous lesson generation, no permanent model update.'},'runs':[],'baselines':[]};save(output,r);pending=[];idx=0
    try:
        for seed in SEEDS:
            base=initial(seed)
            for j in range(PRE):update(base,*batch(seed,0,j,0,True))
            bh=digest(base);r['baselines'].append({'seed':seed,'hash':bh,'development':compact(evals(base,seed,2)),'examples':PRE*BATCH})
            for arm,label in ARMS.items():
                idx+=1;emit('LAB_RUN',index=idx,total=total,arm=label,seed=seed);s=copy.deepcopy(base);ema=np.zeros(K);visits=np.zeros(K,dtype=int);history=[];dev=acc(evals(s,seed,2));live(s,seed,idx,0,0)
                for rr in range(ROUNDS):
                    target,reason=choose(arm,seed,rr,dev,ema,visits);ph=digest(s);child=copy.deepcopy(s)
                    for j in range(STEPS):loss=update(child,*batch(seed,rr,j,target))
                    assert digest(s)==ph and digest(base)==bh
                    cand_dev=acc(evals(child,seed,2));gain=float(cand_dev[target]-dev[target]);ema[target]=gain if visits[target]==0 else .6*ema[target]+.4*gain;visits[target]+=1
                    decision=gate(evals(s,seed,3,rr),evals(child,seed,3,rr),evals(base,seed,3,rr),target)
                    ch=digest(child)
                    if decision['accepted']:s=child;dev=cand_dev
                    assert digest(s)==(ch if decision['accepted'] else ph)
                    history.append({'round':rr+1,'task':target,'task_name':TASKS[target],'reason':reason,'candidate_dev_gain':gain,'ema':ema.tolist(),'decision':decision,'parent_hash':ph,'candidate_hash':ch,'committed_hash':digest(s),'development':dev.tolist(),'actual_examples':STEPS*BATCH})
                    emit('LAB_PROGRESS',step=(rr+1)*STEPS,steps=ROUNDS*STEPS,loss=loss)
                    if rr%5==4 or rr==0:live(s,seed,idx,(rr+1)*STEPS,target);emit('LAB_ELI5',text=f'{TASKS[target]}: '+('öğrenme kabul edildi' if decision['accepted'] else 'önceki model korundu')+f'; yeni konular geliştirme başarısı %{100*dev[list(LEARN)].mean():.1f}.')
                rec={'status':'complete','arm':label,'method_id':arm,'seed':seed,'parameters':sum(p.size for p in s['p']),'initial_hash':bh,'final_hash':digest(s),'visits':visits.tolist(),'accepted':sum(x['decision']['accepted'] for x in history),'history':history,'budget':{'actual_examples':ROUNDS*STEPS*BATCH},'final':{'groups':compact(evals(s,seed,2))}};r['runs'].append(rec);pending.append((rec,seed,base,s));save(output,r);emit('LAB_SAVED')
        for rec,seed,base,s in pending:
            b=evals(base,seed,4);a=evals(s,seed,4);rec['audit']={'before':compact(b),'after':compact(a),'learnable_mean':float(acc(a)[list(LEARN)].mean()),'old_mean':float(acc(a)[list(OLD)].mean()),'old_delta_mean':float((acc(a)-acc(b))[list(OLD)].mean()),'unobservable_visits':sum(rec['visits'][t] for t in UNOBS),'unobservable_accepts':sum(x['decision']['accepted'] and x['task'] in UNOBS for x in rec['history'])};rec['final']['groups']=compact(a)
        r.update(state='complete',completed_runs=total,failed_runs=0,seconds=time.monotonic()-start,actual_examples_completed=sum(x['budget']['actual_examples'] for x in r['runs'])+sum(x['examples'] for x in r['baselines']));save(output,r);emit('LAB_SAVED')
    except Exception as e:
        r.update(state='error',error=str(e),traceback=traceback.format_exc(),completed_runs=len(r['runs']),seconds=time.monotonic()-start);save(output,r);emit('LAB_SAVED');raise
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('model',nargs='?',default='fresh');p.add_argument('--steps',type=int,default=ROUNDS*STEPS);p.add_argument('--output',required=True);a=p.parse_args();assert a.steps==ROUNDS*STEPS;run(a.output)
