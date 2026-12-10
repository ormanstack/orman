"""Orman Lab API 1; bounded diagnostic, not production integration or gate decision."""
import argparse,json,time,traceback,hashlib,collections,copy
from pathlib import Path
import numpy as np
import life_core as core
import lifetime_policy as r2
import r2_run as env
import anchor_policy as ap
import smoke_policy as sp
ID='orman-kanitin-eksik-parcasi-smoke'
ARMS=('normal_generate','exploratory_two','exploratory_arbiter')
N=12

def one(f,arm,night):
    c=copy.deepcopy(f['spec']);c['base']=np.array(c['base']);s=f['state'];root=s['root'];age=night-c['intro']+1
    rows=[r for r in s['freeze_evidence'] if r[0] in c['train']]
    assert set(c['train']).isdisjoint(c['val']) and set(c['exam']).isdisjoint(c['train']+c['val'])
    bf,alt=ap.evidence(s,rows);cs,amb=sp.candidates(rows,root,arm!='normal_generate')
    truth,available,_=env.truth_env(c,night);keys=set(available);events=[];used=set();out=[]
    # Plan every family before any validation labels are read. No candidate follows a failed candidate.
    plans=[];reserved=set()
    for cand in cs:
        plan=sp.plan(cand,c['val'],keys,age,reserved) if bf<1 else None
        if plan:reserved.update(q['cell'] for q in plan)
        plans.append((cand,plan))
    def query(i,z):
        assert i in c['val'] and i not in c['exam'] and (i,z) not in used
        used.add((i,z));events.append([i,z]);return available[i,z][1]
    for cand,plan in plans:
        status,checks,n=sp.validate(plan,query,arm=='exploratory_arbiter',16-len(events));ix=r2.region(cand)
        # Gold enters evaluator only after planning/validation.
        correct=bool(np.all((r2.CMAT[root,ix]^cand['delta'])==truth[ix]))
        out.append(dict(candidate=cand,plan=plan,status=status,checks=checks,cost=n,oracle_correct=correct))
    votes=r2.consensus(rows);bad={i for i,y in votes.items() if y!=r2.CMAT[root,i]};passed=[x['candidate'] for x in out if x['status']=='pass'];covered=set(i for p in passed for i in r2.region(p))
    stable=[int(i) for i,y in votes.items() if i not in covered and y==r2.CMAT[root,i] and float(alt@(r2.CMAT[:,i]!=y))>=.25]
    # Only diagnostic release eligibility; no state mutation or unfreeze performed.
    eligible=bool(bf<1 and bad and bad<=covered and stable and all(x['status']=='pass' for x in out))
    return dict(world=f['world'],concept=f['concept'],night=night,age=age,arm=arm,bf=bf,ambiguous=amb,records=out,cost=len(events),release_candidate=eligible,stable_discriminating=stable,unexplained=sorted(bad-covered),brain_unchanged=True)

def unit():
    p=[dict(cell=1,source_order=[0,1,2],expected=7),dict(cell=2,source_order=[0,1,2],expected=7)]
    tests=[]
    for name,answers,arb,budget,expected,cost in [('unanimous',[[7,7,6],[7,7,6]],False,4,'pass',4),('disagree_no_arbiter',[[6,7,7],[7,7,6]],False,4,'inconclusive',4),('arbiter_agrees',[[6,7,7],[7,7,6]],True,5,'pass',5),('arbiter_refutes',[[6,7,6],[7,7,6]],True,5,'falsified',5),('three_values',[[6,7,5],[7,7,6]],True,5,'inconclusive',5),('budget',[[6,7,7],[7,7,6]],True,4,'inconclusive',4),('wrong_one_cell',[[6,6,7],[7,7,6]],True,6,'falsified',4)]:
        seen=[]
        def query(i,z):seen.append((i,z));return answers[i-1][z]
        status,checks,n=sp.validate(p,query,arb,budget)
        ok=status==expected and n==cost and len(seen)==len(set(seen)) and n<=budget
        tests.append(dict(name=name,passed=ok,status=status,cost=n,checks=checks));assert ok,name
    return tests

def main(out):
    t=time.monotonic();fixtures=json.loads(Path(__file__).with_name('fixtures.json').read_text());report=dict(version=ID,state='running',config=dict(scope='two selected R2 final snapshots, fixed training evidence, independent one-visit counterfactual transactions; no full night_step, no Brain writes',nights=list(range(100,112)),arms=ARMS,validation_cap=16,source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.iterdir() if p.suffix in ('.py','.json')}),cases=[],runs=[])
    try:
        core.emit('LAB_RUN',dict(index=1,total=3,arm='Doğrulama güvenliği'));core.emit('LAB_ELI5',dict(text='Orman aynı adayı değiştirmeden, kaynaklar çeliştiğinde üçüncü kaynağın ne işe yaradığını sınar.'))
        report['unit']=unit();core.emit('LAB_RUN',dict(index=2,total=3,arm='Eksik kanıt ve gölge adaylar'))
        before=json.dumps(fixtures,sort_keys=True);done=0;total=len(fixtures)*12*len(ARMS)
        for f in fixtures:
            for night in range(100,112):
                for arm in ARMS:
                    report['cases'].append(one(f,arm,night));done+=1;core.emit('LAB_PROGRESS',dict(step=done,steps=total,overall_completed=done,overall_planned=total,overall_unit='tanı kesiti'))
        assert before==json.dumps(fixtures,sort_keys=True)
        core.emit('LAB_RUN',dict(index=3,total=3,arm='Rapor'))
        summary={}
        for arm in ARMS:
            cs=[x for x in report['cases'] if x['arm']==arm];rr=[r for x in cs for r in x['records']];summary[arm]=dict(transactions=len(cs),candidates=len(rr),correct_pass=sum(r['status']=='pass' and r['oracle_correct'] for r in rr),wrong_pass=sum(r['status']=='pass' and not r['oracle_correct'] for r in rr),inconclusive=sum(r['status']=='inconclusive' for r in rr),falsified=sum(r['status']=='falsified' for r in rr),blocked=sum(r['status']=='blocked' for r in rr),validation_cost=sum(x['cost'] for x in cs),release_candidates=sum(x['release_candidate'] for x in cs))
        report['summary']=dict(arms=summary,unit_pass=sum(x['passed'] for x in report['unit']),unit_total=len(report['unit']),eligible_for_gate_decision=False,limitations='Selected failures, repeated counterfactual observations of frozen snapshots, not independent worlds. No new training, no root repair, no actual release, no general false admission estimate. Costs counted, not matched. Normal_generate restricted to unique full L=1 groups for diagnostic comparison; not full R2 baseline. Validation data isolated per transaction, not a persistent multi-night policy.')
        report['state']='complete';report['runs']=[dict(arm=x,status='complete',exact=0,total=0) for x in ('Doğrulama güvenliği','Eksik kanıt ve gölge adaylar','Rapor')]
    except BaseException:report['state']='error';report['error']=traceback.format_exc();raise
    finally:report['elapsed_seconds']=time.monotonic()-t;core.jwrite(Path(out),report)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',nargs='?',default='fresh');p.add_argument('--steps',type=int,default=72);p.add_argument('--output',required=True);a=p.parse_args();main(a.output)
