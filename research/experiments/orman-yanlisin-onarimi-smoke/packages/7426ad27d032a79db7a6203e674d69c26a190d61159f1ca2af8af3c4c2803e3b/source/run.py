"""Orman Lab API 1. Targeted root requalification; independent snapshot slices."""
import argparse,collections,hashlib,json,time,traceback
from pathlib import Path
import numpy as np
import life_core as core
import lifetime_policy as r2
import r2_run as env
import brake_execution as bx
import root_repair as rr
ID='orman-yanlisin-onarimi-smoke';ARMS=('control','cross','repair')

def one(f,n,arm,acquired=None):
    c=dict(f['spec']);c['base']=np.array(c['base']);s=f['state'];age=n-c['intro']+1;truth,available,_=env.truth_env(c,n);assert not set(c['exam'])&set(c['train']+c['val'])
    new,d=rr.attempt(s,c['train'],c['val'],set(available),lambda i,z:available[i,z][1],age,arm,acquired=acquired)
    target=core.drift_target(c['base']) if c['reg']=='drift' and age>=11 else c['base']
    p,o,_=bx.predict(new,True,True);p0,o0,_=bx.predict(s,True,True);ix=np.array(c['exam']);good=o&(p==truth);oldgood=o0&(p0==truth);changed=new['root']!=s['root']
    return dict(world=f['world'],concept=f['concept'],kind=f['kind'],night=n,arm=arm,old_root=s['root'],new_root=new['root'],correct_root=bool(np.array_equal(core.CMAT[new['root']],target)),changed=changed,correct=int(np.sum(good[ix])),wrong=int(np.sum((o&(p!=truth))[ix])),total=len(ix),old_correct_lost=int(np.sum((oldgood&~good)[ix])),serialization_ok=(r2.snapshot(new)==new),**d)

def diagnostic(f):
    c=dict(f['spec']);c['base']=np.array(c['base']);s=f['state'];truth,_,_=env.truth_env(c,100);old,_=r2.predict_brain(s);base=core.CMAT[s['root']];target=c['base'];diff=base!=target;rows=rr.observed(s,c['train']);a=rr.eq.infer(rows,rr.U,'two');v=r2.consensus(rows)
    return dict(world=f['world'],concept=f['concept'],root=s['root'],target_equivalent=[int(h) for h in rr.eq.REPS if np.array_equal(core.CMAT[h],target)],root_diff_forms=sorted(set(map(int,core.F[diff]))),root_diff_cells=int(diff.sum()),wrong_complete_model_on_differing_region=int(np.sum(diff&(old!=truth))),wrong_complete_model_all_cells=int(np.sum(old!=truth)),observed_conflicts=sum(y!=old[i] for i,y in v.items()),posterior_top=[dict(root=int(h),p=float(a['root'][h])) for h in np.argsort(-a['root'])[:3]],observed_rows=len(rows),current_patches=len(s['patches']))

def unit(f):
    # Deterministic constructed transition test, separate from the selected R2 failures.
    tr=f['spec']['train'];va=f['spec']['val'];age=100;target=int(rr.eq.REPS[-1]);old=int(rr.eq.REPS[0]);truth=core.CMAT[target];s=r2.new_state();s.update(root=old,root_since=1,root_class=rr.eq.metadata(old,rr.U),root_status='VERIFIED_ROOT',base_forms=[0,1,2,3],guards=[True]*96,guard_since=[1]*96)
    rows=[[i,int(truth[i]),z,age*1000+i*core.NS+z] for i in tr for z in range(core.NS)];keys={(i,z) for i in tr+va for z in range(core.NS)};tests=[]
    for name,query,expected,k,b in [('positive',lambda i,z:int(truth[i]),'requalified',keys,8),('contradiction',lambda i,z:(int(truth[i])+1)%8,'validation_falsified',keys,8),('no_access',lambda i,z:int(truth[i]),'no_fresh_discriminating_pair',{q for q in keys if q[0] in tr},8),('no_budget',lambda i,z:int(truth[i]),'no_fresh_discriminating_pair',keys,0)]:
        before=r2.snapshot(s);n,d=rr.attempt(s,tr,va,k,query,age,'repair',val_budget=b,acquired=(rows,[]));ok=d['reason']==expected and s==before and (n['root']==target and len(n['root_archive'])==1 if name=='positive' else n==before);tests.append(dict(name=name,passed=bool(ok),reason=d['reason']));assert ok,(name,d)
    return tests

def main(out,quick=False):
    t=time.monotonic();fs=json.loads(Path(__file__).with_name('root_fixtures.json').read_text()); cases=[(f,n) for f in fs for n in (range(100,106) if f['kind']=='wrong' else (100,))];cases=([(f,100) for f in fs if f['kind']=='wrong']+[(next(f for f in fs if f['kind']=='control'),100)]) if quick else cases;total=len(cases)*len(ARMS);report=dict(version=ID,state='running',config=dict(quick=quick,arms=ARMS,wrong_snapshots=sum(f['kind']=='wrong' for f in fs),control_snapshots=sum(f['kind']=='control' for f in fs),train_budget=32,val_budget=8,source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.iterdir() if p.suffix in ('.py','.json')}),cases=[],runs=[])
    try:
        core.emit('LAB_RUN',dict(index=1,total=3,arm='Kök ayrıştırma'));core.emit('LAB_ELI5',dict(text='Önce yanlış kök ile doğru istisnanın birbirini taklit edip etmediğini araştırıyoruz. Kanıt yetmezse yeni kök yazmıyoruz.'))
        report['unit']=unit(fs[0]);report['diagnostics']=[diagnostic(f) for f in fs if f['kind']=='wrong'];core.emit('LAB_RUN',dict(index=2,total=3,arm='Kökü yeniden doğrulama'));done=0
        for f,n in cases:
            c=dict(f['spec']);c['base']=np.array(c['base']);_,available,_=env.truth_env(c,n);age=n-c['intro']+1
            acquired=rr.acquire(f['state'],c['train'],set(available),lambda i,z:available[i,z][1],age,32)
            for a in ARMS:
                report['cases'].append(one(f,n,a,acquired));done+=1;core.emit('LAB_PROGRESS',dict(step=done,steps=total,overall_completed=done,overall_planned=total,overall_unit='durum sınaması'))
        core.emit('LAB_RUN',dict(index=3,total=3,arm='Rapor'));summary={}
        for a in ARMS:
            summary[a]={}
            for k in ('wrong','control'):
                q=[x for x in report['cases'] if x['arm']==a and x['kind']==k];summary[a][k]=dict(cases=len(q),correct_roots=sum(x['correct_root'] for x in q),changed=sum(x['changed'] for x in q),false_changes=sum(x['changed'] and not x['correct_root'] for x in q),reasons=dict(collections.Counter(x['reason'] for x in q)),**{key:sum(x[key] for x in q) for key in ('ordinary','validation','correct','wrong','total','old_correct_lost','serialization_ok')})
        report['summary']=dict(arms=summary,unit_pass=sum(x['passed'] for x in report['unit']),unit_total=len(report['unit']),eligible_for_gate_decision=False,limitations='Selected final R2 snapshots; 6 independent time slices per failure, one per control. Both experimental arms replay the same acquired training reports and uniform prior, not original R2 night_step; control spends no queries. Requalification branch weakens cross-form rule only if declared root difference confined to one form; never generalize changed permissions. No ongoing learning, fresh world generalization, or full patch recovery. Oracle only in separate diagnostics/scoring.')
        report['runs']=[dict(arm=a,status='complete',exact=0,total=0) for a in ('Kök ayrıştırma','Kökü yeniden doğrulama','Rapor')];report['state']='complete'
    except BaseException:report['state']='error';report['error']=traceback.format_exc();raise
    finally:report['elapsed_seconds']=time.monotonic()-t;core.jwrite(Path(out),report)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',nargs='?',default='fresh');p.add_argument('--steps',type=int,default=129);p.add_argument('--output',required=True);p.add_argument('--quick',action='store_true');a=p.parse_args();main(a.output,a.quick)
