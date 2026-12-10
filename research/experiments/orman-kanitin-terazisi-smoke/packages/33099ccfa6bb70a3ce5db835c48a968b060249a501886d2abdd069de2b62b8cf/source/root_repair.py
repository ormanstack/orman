"""Root requalification diagnostic, not integrated R2. No oracle/exam arguments.
No validation-driven candidate switching, and changed predictions remain quarantined.
"""
import collections
import numpy as np
import lifetime_policy as r2
import equivalence as eq
import smoke_policy as sp
import brake_execution as bx
U=eq.full_prior(np.ones((4,3))/12,'balanced')

def observed(s,train):
    cutoff=s.get('freeze_since') or s['root_since']
    rr=s['history']+s.get('coverage_evidence',[])+s.get('freeze_evidence',[])+s.get('counter',[])
    return r2.unique_latest(sorted([q for q in rr if q[0] in train and q[3]//1000>=cutoff],key=lambda q:q[3]))

def prior_validation_cells(s,val):
    cells={q[0] for q in s['history'] if q[0] in val}
    def walk(x):
        if isinstance(x,dict):
            if 'cell' in x and ('answers' in x or 'expected' in x) and x['cell'] in val:cells.add(x['cell'])
            for y in x.values():walk(y)
        elif isinstance(x,list):
            for y in x:walk(y)
    walk(s['journal']);walk(s.get('root_archive',[]));walk(s.get('patches',[]));cells.update(int(i) for i in s.get('anchors',{}) if int(i) in val)
    return cells

def acquire(s,train,keys,query,age,budget):
    rows=observed(s,train);p,_=r2.predict_brain(s);used=set();log=[]
    # Acquire paired observations at previously unresolved cells, distinguish competing roots.
    # One inference per pair. Score from candidate predictions, no labels from unavailable cells.
    while len(log)+2<=budget:
        v=r2.consensus(rows);a=eq.infer(rows,U,'two');post=a['root'];old=s['root'];order=sorted(map(int,eq.REPS),key=lambda h:(-post[h],h));best=next(h for h in order if h!=old)
        rivals=[h for h in order if h!=best][:3];seen=collections.defaultdict(set)
        for i,y,z,e in rows:seen[i].add(z)
        opts=[]
        for i in sorted(train):
            zz=[z for z in [(i+age+k)%r2.NS for k in range(r2.NS)] if (i,z) in keys and (i,z) not in used]
            if len(zz)<2 or i in v:continue
            discriminates=float(sum(post[h] for h in rivals if r2.CMAT[h,i]!=r2.CMAT[best,i]))
            diff=bool(r2.CMAT[best,i]!=p[i]);score=2.0*diff+discriminates+.25*float(a['acq'][i,zz[0]])+.15*(len(seen[i])==1)
            # Prefer unqueried sources, then deterministic source order.
            zz.sort(key=lambda z:z in seen[i]);opts.append((score,-i,i,zz[:2]))
        if not opts:break
        _,_,i,zz=max(opts)
        for z in zz:
            y=int(query(i,z));used.add((i,z));log.append([i,y,z,age*1000+i*r2.NS+z])
        rows=r2.unique_latest(rows+log[-2:])
    return rows,log

def propose(s,rows,mode):
    old=s['root'];p,_=r2.predict_brain(s);v=r2.consensus(rows);a=eq.infer(rows,U,'two');h=int(a['root'].argmax());forms=[f for f in range(4) if sum(r2.F[i]==f and y==r2.CMAT[h,i] for i,y in v.items())>=2 and a['dirty'][f]<=.15]
    # Current-model contradictions are not merely disagreements with the unpatched base.
    conflicts=[i for i,y in v.items() if y==r2.CMAT[h,i] and y!=p[i] and int(r2.F[i]) in forms]
    cf=sorted({int(r2.F[i]) for i in conflicts});d=dict(candidate=h,posterior=float(a['root'][h]),forms=forms,conflicts=conflicts,conflict_forms=cf,consensus=len(v))
    if h==old or a['root'][h]<.90 or len(forms)<2 or len(conflicts)<4:return None,d,'insufficient_evidence'
    if len(cf)<2:
        # New, deliberately separate one-form requalification hypothesis. Not R2 drift rule.
        # Only if the competing roots differ in exactly that form. Otherwise require more observations.
        df=sorted({int(r2.F[i]) for i in range(96) if r2.CMAT[h,i]!=r2.CMAT[old,i]})
        if mode!='repair' or df!=cf:return None,d,'cross_form_gate'
    return h,d,'proposed'

def attempt(s,train,val,keys,query,age,mode,train_budget=32,val_budget=8,acquired=None):
    before=r2.snapshot(s); assert not set(train)&set(val)
    if mode=='control':return before,dict(reason='unchanged',ordinary=0,validation=0)
    rows,log=acquire(s,train,keys,query,age,train_budget) if acquired is None else acquired
    h,d,reason=propose(s,rows,mode);d.update(ordinary=len(log),validation=0,train_log=log)
    def done(reason,state=before):
        assert s==before
        return state,dict(d,reason=reason)
    if h is None:return done(reason)
    old=s['root'];p,_=r2.predict_brain(s);burn=prior_validation_cells(s,val)
    pool=[i for i in sorted(set(val)-burn) if int(r2.F[i]) in d['conflict_forms'] and r2.CMAT[h,i]!=p[i] and sum((i,z) in keys for z in range(r2.NS))>=2]
    # The two fresh validation cells must separate candidate from the current *complete* model.
    pairs=[(i,j) for i in pool for j in pool if i<j and (len(d['conflict_forms'])==1 or r2.F[i]!=r2.F[j])]
    if not pairs or val_budget<4:return done('no_fresh_discriminating_pair')
    i,j=max(pairs,key=lambda ij:(int(np.sum(r2.FEATURE[ij[0]]!=r2.FEATURE[ij[1]])),-ij[0],-ij[1]))
    plan=[dict(cell=i,source_order=[z for z in [(i+age+k)%r2.NS for k in range(r2.NS)] if (i,z) in keys],expected=int(r2.CMAT[h,i])) for i in (i,j)]
    status,checks,cost=sp.validate(plan,query,True,val_budget);d.update(validation=cost,checks=checks,plan=plan,status=status)
    if status!='pass':return done('validation_'+status)
    # Preserve matching already-executable permissions; no new extrapolated permissions.
    # All old patches/anchors are archived, not copied to the new root. New execution is quarantined
    # wherever old output differs or the old output was not allowed. Only exact current evidence
    # gets new permission. This prototype evaluates root repair, not full coverage restoration.
    new=r2.snapshot(s);oldp,oldok,_=bx.predict(s,True,True);v=r2.consensus(rows)
    new['root_archive'].append(dict(night=age,root=old,patches=new['patches'],anchors=new['anchors'],base_forms=new['base_forms'],root_class=new.get('root_class'),guards=new['guards'],reason='root_requalification_smoke'))
    verified=sorted({int(r2.F[q['cell']]) for q in checks}|{f for f in s['base_forms'] if f in d['forms'] and np.array_equal(r2.CMAT[h,r2.F==f],r2.CMAT[old,r2.F==f])})
    if len(verified)<2:return done('insufficient_verified_forms')
    new['root']=h;new['root_class']=eq.metadata(h,U);new['root_since']=age;new['root_status']='VERIFIED_ROOT';new['base_forms']=verified;new['patches']=[];new['pending']=[];new['anchors']={};new['counter']=[];new['freeze_since']=None;new['freeze_cells']=[];new['freeze_evidence']=[];new['anchor_memory']={};new['anchor_root']=h;new['teacher']=[];new['history']=[];new['coverage_evidence']=[]
    base=r2.CMAT[h];permitted=oldok&(oldp==base)&np.isin(r2.F,new['base_forms']);
    for i,y in v.items():
        if y!=base[i]:permitted[i]=False
        elif int(r2.F[i]) in new['base_forms']:permitted[i]=True
    for q in checks:permitted[q['cell']]=True
    new['guards']=permitted.tolist();new['guard_since']=[age if x else 0 for x in permitted];new['contested']=[False]*96;new['version']+=1
    new['journal'].append(dict(night=age,op='root_requalification_smoke',old=old,root=h,checks=checks,forms=new['base_forms']))
    return done('requalified',new)
