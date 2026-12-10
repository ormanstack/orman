"""Read-only execution/transfer quarantine prototype; no new root or patch admission.
Only observed training rows, hypothesis matrix and old state enter the detector.
"""
import numpy as np
import lifetime_policy as r2
import brake_execution as bx
import root_repair as rr
import model_inference as mi
import r2_run as env

P_LOW=.01
P_ALT=.90
MIN_CONFLICT=4

def diagnosis(s,rows):
    p,_=r2.predict_brain(s); root=int(s['root']); votes=r2.consensus(rows)
    raw=rr.eq.infer(rows,rr.U,'two')['root']; raw_root=float(raw[root]); alt=max(float(raw[h]) for h in rr.eq.REPS if h!=root)
    # Same R2 likelihood and class-uniform prior. Replace active class predictions by its complete
    # patched function; sum mass of identical functions rather than penalizing equivalent labels.
    m=r2.CMAT.copy(); m[rr.eq.MEMBERS[root]]=p
    pp=mi.infer(rows,rr.U,'two',matrix=m)['root']; full=float(pp[np.all(m==p,axis=1)].sum())
    conflicts=sorted(int(i) for i,y in votes.items() if y!=p[i]); forms=sorted({int(r2.F[i]) for i in conflicts})
    return dict(raw_root=raw_root,alternative=alt,full_mass=full,conflicts=conflicts,forms=forms,consensus=len(votes),rows=len(rows))

def apply(s,d,arm,age):
    n=r2.snapshot(s)
    if arm=='control':return n
    bad=d['full_mass']<P_LOW and len(d['conflicts'])>=MIN_CONFLICT
    suspect=d['raw_root']<P_LOW and d['alternative']>=P_ALT
    if not (bad or suspect):return n
    q=n.setdefault('repair_quarantine',{'transfer_blocked':False,'forms':[],'full':False})
    before=r2.snapshot(q); q['transfer_blocked']=True
    if bad:
        q['forms']=sorted(set(q['forms'])|set(d['forms']))
        if arm=='full':q['full']=True
    if q!=before:
        n['version']+=1;n['journal'].append(dict(night=age,op='repair_quarantine_smoke',full_mass=d['full_mass'],raw_root=d['raw_root'],alternative=d['alternative'],conflicts=d['conflicts'],forms=q['forms'],full=q['full']))
    return n

def predict(s):
    p,ok,_=bx.predict(s,True,True); q=s.get('repair_quarantine',{})
    if q.get('full'):ok[:]=False
    else:ok &= ~np.isin(r2.F,q.get('forms',[]))
    return p,ok

def prior_for(states,k,arm,seed):
    # Isolated transfer adapter: unchanged R2 prior function on eligible states only.
    clean={j:s for j,s in states.items() if not s.get('repair_quarantine',{}).get('transfer_blocked',False)}
    return env.prior_for(clean,k,arm,seed)
