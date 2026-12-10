"""Orman Lab API 1. Snapshot state-transition test, not full night_step."""
import argparse,collections,copy,hashlib,json,time,traceback
from pathlib import Path
import numpy as np
import life_core as core
import lifetime_policy as r2
import r2_run as env
import brake_execution as bx
import release_policy as rp
ID='orman-askidan-kurtulus-smoke';ARMS=('frozen','shadow','atomic'); NIGHTS=range(100,112)

def one(f,night,arm):
    c=copy.deepcopy(f['spec']);c['base']=np.array(c['base']);s=f['state'];age=night-c['intro']+1
    assert not set(c['exam'])&set(c['train']+c['val'])
    truth,available,_=env.truth_env(c,night)
    # Source events returned only through query; oracle used after transition.
    new,diag=rp.attempt(s,c['train'],c['val'],set(available),lambda i,z:available[i,z][1],night,age,arm)
    p,o,_=bx.predict(new,True,True);p0,o0,_=bx.predict(s,True,True);ix=np.array(c['exam']);patch=np.zeros(96,bool)
    for q in new['patches']:patch[r2.region(q)]=True
    return dict(world=f['world'],concept=f['concept'],night=night,arm=arm,**diag,committed=new!=s,frozen=new['freeze_since'] is not None,correct=int(np.sum((o&(p==truth))[ix])),wrong=int(np.sum((o&(p!=truth))[ix])),total=len(ix),old_correct_lost=int(np.sum((o0&(p0==truth)&~(o&(p==truth)))[ix])),patch_bad_cells=int(np.sum(patch&(p!=truth))),serialization_ok=(r2.snapshot(new)==new),base_unchanged=(new['root']==s['root'] and new['guards']==s['guards'] and new['base_forms']==s['base_forms']))

def unit(f):
    c=copy.deepcopy(f['spec']);c['base']=np.array(c['base']);s=f['state'];night=100;age=night-c['intro']+1;truth,available,_=env.truth_env(c,night);keys=set(available)
    tests=[]
    def test(name,ss=s,k=keys,query=None,budget=16,arm='atomic',expect=None):
        before=r2.snapshot(ss);new,d=rp.attempt(ss,c['train'],c['val'],k,query or (lambda i,z:available[i,z][1]),night,age,arm,budget)
        ok=(d['reason']==expect and ss==before and (new==before if expect!='released' else new['freeze_since'] is None) and d['cost']<=budget)
        tests.append(dict(name=name,passed=ok,reason=d['reason'],cost=d['cost']));assert ok,(name,d)
    test('no_access',k={q for q in keys if q[0] in c['train']},expect='blocked_access')
    test('no_budget',budget=0,expect='budget')
    test('contradictory_validation',query=lambda i,z:(int(truth[i])+1)%8,expect='validation_not_complete')
    test('three_distinct_sources',query=lambda i,z:(int(truth[i])+z+1)%8,expect='validation_not_complete')
    test('shadow_isolation',arm='shadow',expect='shadow_only')
    ss=r2.snapshot(s);ss['freeze_cells'].append(next(i for i in c['train'] if i not in r2.consensus(ss['freeze_evidence'])))
    test('unresolved_original_trigger',ss=ss,expect='unresolved_trigger')
    ss=r2.snapshot(s);ss['anchors'][str(c['val'][0])]=(int(r2.CMAT[s['root'],c['val'][0]])+1)%8
    test('old_anchor_conflict',ss=ss,expect='old_patch_anchor_conflict')
    # Counterexample: exact consistent evidence for a different root; root must not release.
    ss=r2.snapshot(s);root=s['root'];alt=max(range(len(r2.CMAT)),key=lambda h:int(np.sum(r2.CMAT[h]!=r2.CMAT[root])))
    ss['freeze_evidence']=[[i,int(r2.CMAT[alt,i]),z,age*1000+i*r2.NS+z] for i in c['train'] for z in range(r2.NS)]
    test('root_change_evidence',ss=ss,expect='root_not_supported')
    return tests

def main(out):
    t=time.monotonic();fixtures=json.loads(Path(__file__).with_name('fixtures.json').read_text()); report=dict(version=ID,state='running',config=dict(arms=ARMS,nights=list(NIGHTS),scope='two selected final R2 snapshots, independent counterfactual state transitions, not full night_step',source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.iterdir() if p.suffix in ('.py','.json')}),cases=[],runs=[])
    try:
        core.emit('LAB_RUN',dict(index=1,total=3,arm='Durum geçişi güvenliği'));core.emit('LAB_ELI5',dict(text='Orman askıdayken doğruladığı adayları ayrı tutar. Tüm koşullar sağlanınca tek işlemle eski kökü ve istisnaları etkinleştirir.'))
        report['unit']=unit(fixtures[0]);core.emit('LAB_RUN',dict(index=2,total=3,arm='Askıdan çıkış'));done=0;total=len(fixtures)*len(NIGHTS)*len(ARMS)
        for f in fixtures:
            for n in NIGHTS:
                for a in ARMS:
                    report['cases'].append(one(f,n,a));done+=1;core.emit('LAB_PROGRESS',dict(step=done,steps=total,overall_completed=done,overall_planned=total,overall_unit='durum geçişi'))
        core.emit('LAB_RUN',dict(index=3,total=3,arm='Rapor'))
        summary={}
        for a in ARMS:
            rr=[q for q in report['cases'] if q['arm']==a];summary[a]=dict(transactions=len(rr),released=sum(q['committed'] and not q['frozen'] for q in rr),reasons=dict(collections.Counter(q['reason'] for q in rr)),**{k:sum(q[k] for q in rr) for k in ('correct','wrong','total','old_correct_lost','patch_bad_cells','cost','serialization_ok','base_unchanged')})
        report['summary']=dict(arms=summary,unit_pass=sum(q['passed'] for q in report['unit']),unit_total=len(report['unit']),eligible_for_gate_decision=False,limitations='Two selected final snapshots, 12 independent counterfactual slices each. Not independent worlds or full night_step. No ongoing state or retry policy, no root repair, no general safety estimate. Frozen comparator spends no validation; shadow and atomic share identical policy and budgets. Actual synthetic copied state commit, not user Brain. Oracle exam only after decision. No following-night re-freeze test.')
        report['runs']=[dict(arm=x,status='complete',exact=0,total=0) for x in ('Durum geçişi güvenliği','Askıdan çıkış','Rapor')];report['state']='complete'
    except BaseException:report['state']='error';report['error']=traceback.format_exc();raise
    finally:report['elapsed_seconds']=time.monotonic()-t;core.jwrite(Path(out),report)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',nargs='?',default='fresh');p.add_argument('--steps',type=int,default=72);p.add_argument('--output',required=True);a=p.parse_args();main(a.output)
