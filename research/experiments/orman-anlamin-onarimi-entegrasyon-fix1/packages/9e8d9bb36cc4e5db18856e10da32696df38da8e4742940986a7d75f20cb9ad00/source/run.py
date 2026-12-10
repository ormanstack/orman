"""Paired selected-world continuation, real R2 visit cycle. No scientific run in packaging."""
import argparse,collections,hashlib,json,time,traceback
from pathlib import Path
import numpy as np
import life_core as core
import lifetime_policy as r2
import r2_run as env
import integration_policy as ip
import quarantine_policy as qp
import brake_execution as bx
ID='orman-anlamin-onarimi-entegrasyon-fix1'; ARMS=ip.ARMS; NIGHTS=12

def predict(s,arm):
    if arm in ('scoped','combined'):return qp.predict(s)
    p,o,_=bx.predict(s,True,True);return p,o

def prior(states,k,arm,seed):
    return qp.prior_for(states,k,'full',seed) if arm in ('scoped','combined') else env.prior_for(states,k,'full',seed)

def schedule(n,focus):
    # Prioritize original open episodes, selected before outcomes, then original common schedule.
    # Rotate if more than 2 foci; do not react to arm outcomes.
    rot=focus[(n-101)%len(focus):]+focus[:(n-101)%len(focus)] if focus else []
    return list(dict.fromkeys(rot[:2]+env.scheduled(n)))[:3]

def score(s,truth,target,ix,arm,prev):
    p,o=predict(s,arm);good=o&(p==truth);bad=o&(p!=truth);patch=np.zeros(96,bool)
    for c in s['patches']:patch[r2.region(c)]=True
    stable=np.zeros(96,bool) if prev is None else prev[1]&(prev[0]==prev[2])&(prev[2]==truth)
    def count(v):return int(v[ix].sum())
    d=dict(correct=count(good),wrong=count(bad),abstain=len(ix)-count(o),total=len(ix),patch_wrong=count(bad&patch),patch_use=count(o&patch),old_loss=count(stable&~good),old_total=count(stable),all_wrong=int(bad.sum()),all_correct=int(good.sum()),root_wrong=int(s['root'] is not None and not np.array_equal(r2.CMAT[s['root']],target)),wrong_root_answers=count(bad&~patch) if s['root'] is not None and not np.array_equal(r2.CMAT[s['root']],target) else 0,freeze=int(s.get('freeze_since') is not None),transfer_blocked=int(s.get('repair_quarantine',{}).get('transfer_blocked',False)),scoped_forms=s.get('repair_quarantine',{}).get('forms',[]))
    return d,(p,o,truth.copy())

def main(out,quick=False):
    start=time.monotonic();path=Path(__file__).parent;fs=json.loads((path/'integration_fixtures.json').read_text());nights=2 if quick else NIGHTS
    if quick:fs=fs[:1]
    report=dict(version=ID,state='running',config=dict(worlds=[w['world'] for w in fs],nights=nights,start_night=101,arms=ARMS,quick=quick,selected_continuation=True,source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in path.iterdir() if p.suffix in ('.py','.json')},ordinary_validation_teacher_caps='R2: 16 or 24 train / 16 validation / 6 teacher per concept visit; shadow uses only spare validation entitlement. Realized costs may differ.'),worlds=[])
    done=0;total=len(fs)*nights
    try:
        core.emit('LAB_RUN',dict(index=1,total=2,arm='Gerçek öğrenme döngüsü'));core.emit('LAB_ELI5',dict(text='R2 son durumlarından başlayıp gerçek gece döngüsünü sürdürüyoruz. Gölge doğrulama ve bölgesel karantina ayrı ayrı ve birlikte sınanıyor.'))
        for w in fs:
            cs=[dict(c,base=np.array(c['base'])) for c in w['concepts']];initial={int(k):v for k,v in w['states'].items()};assert len(initial)==16
            focus=sorted(k for k,s in initial.items() if s.get('freeze_since') is not None)
            if w['world'] in (12,13) and 12 not in focus:focus.append(12)
            states={a:{k:r2.snapshot(v) for k,v in initial.items()} for a in ARMS};prev={a:{} for a in ARMS};visits=collections.Counter();rec=[];start_freeze=focus.copy()
            for k,c in enumerate(cs):
                truth,_,_=env.truth_env(c,100);target=core.drift_target(c['base']) if c['reg']=='drift' and 100-c['intro']+1>=11 else c['base'];ix=np.array(c['exam'])
                for a in ARMS:_,prev[a][k]=score(states[a][k],truth,target,ix,a,None)
            for n in range(101,101+nights):
                active=schedule(n,focus);frozen={a:dict(states[a]) for a in ARMS};nightrows=[]
                for k,c in enumerate(cs):
                    age=n-c['intro']+1;truth,available,teacher=env.truth_env(c,n);target=core.drift_target(c['base']) if c['reg']=='drift' and age>=11 else c['base'];ix=np.array(c['exam']);ar={}
                    assert not set(c['train'])&set(c['val']) and not set(c['exam'])&set(c['train']+c['val'])
                    for a in ARMS:
                        s=states[a][k];before=s;events=[];detail={};ids=[];serial=True
                        if k in active:
                            p,ids=prior(frozen[a],k,a,w['seed']);s,events,detail=ip.visit(s,p,available,teacher,c['train'],c['val'],age,env.budget_for(k,n,active),a)
                            assert all(e['cell'] not in c['exam'] for e in events)
                            p0,o0=predict(s,a);ss=r2.snapshot(s);p1,o1=predict(ss,a);serial=bool(ss==s and np.array_equal(p0,p1) and np.array_equal(o0,o1));assert serial;s=ss;states[a][k]=s
                        d,prev[a][k]=score(s,truth,target,ix,a,prev[a][k]);ops=s['journal'][len(before['journal']):] if k in active else []
                        admitted=[q['candidate'] for q in ops if q['op'] in ('admit','unsafe_admit')]+[c for q in ops if q['op']=='atomic_shadow_release' for c in q['patches']]
                        wrong_admit=sum(bool(np.any((r2.CMAT[x['root'],r2.region(x)]^x['delta'])!=truth[r2.region(x)])) for x in admitted)
                        d.update(active=k in active,ordinary=sum(e['type']=='ordinary' and e['cell'] in c['train'] for e in events),validation=sum(e['type']=='ordinary' and e['cell'] in c['val'] for e in events),teacher=sum(e['type']=='teacher' for e in events),shadow_cost=sum(e.get('shadow',False) for e in events),cost=len(events),serialization_ok=serial,patch_admit=len(admitted),patch_admit_wrong=wrong_admit,root_change=sum(q['op']=='root_reverified' for q in ops),release_reason=detail.get('release',{}).get('reason','not_visited'),release=int(any(q['op']=='atomic_shadow_release' for q in ops)),freeze_enter=int(before.get('freeze_since') is None and s.get('freeze_since') is not None),freeze_exit=int(before.get('freeze_since') is not None and s.get('freeze_since') is None),transfer_ids=ids,details=detail,events=events)
                        ar[a]=d
                    nightrows.append(dict(concept=k,arms=ar))
                    if k in active:visits[k]+=1
                rec.append(dict(night=n,active=active,concepts=nightrows));done+=1;core.emit('LAB_PROGRESS',dict(step=done,steps=total,overall_completed=done,overall_planned=total,overall_unit='dünya/gece'))
            report['worlds'].append(dict(world=w['world'],focus=focus,visits=dict(visits),nights=rec,final={a:{k:dict(root=s['root'],freeze=s.get('freeze_since'),quarantine=s.get('repair_quarantine',{}),shadow_ledger=s.get('shadow_ledger',{}),patches=len(s['patches'])) for k,s in states[a].items()} for a in ARMS},initial_open=[k for k,s in initial.items() if s.get('freeze_since') is not None]))
            core.jwrite(Path(out),report)
        core.emit('LAB_RUN',dict(index=2,total=2,arm='Rapor'));metrics=('correct','wrong','abstain','total','patch_wrong','patch_use','old_loss','old_total','wrong_root_answers','ordinary','validation','teacher','shadow_cost','cost','patch_admit','patch_admit_wrong','root_change','release','freeze_enter','freeze_exit');summary={}
        for a in ARMS:
            allrows=[c['arms'][a] for w in report['worlds'] for n in w['nights'] for c in n['concepts']];summary[a]={m:sum(x[m] for x in allrows) for m in metrics};summary[a].update(serialization_fail=sum(not x['serialization_ok'] for x in allrows),initial_open=sum(len(w['initial_open']) for w in report['worlds']),initial_open_remaining=sum(w['final'][a][k]['freeze'] is not None for w in report['worlds'] for k in w['initial_open']),release_reasons=dict(collections.Counter(x['release_reason'] for x in allrows if x['active'])),world_correct={str(w['world']):sum(c['arms'][a]['correct'] for n in w['nights'] for c in n['concepts']) for w in report['worlds']})
        report['summary']=dict(arms=summary,eligible_for_gate_decision=False,limitations='Selected R2 final snapshots and targeted common visit schedule; not independent fresh lives or original 100-night gate. Four arms share caps, not equal realized cost. Shadow only after ordinary R2 gate, consumes spare validation slots, blocks all historical validation cells for shadow and permanently reserves shadow queried cells within root epoch. Existing normal R2 validation is not redesigned. Quarantine is monotonic within root epoch and resets only on new independently admitted root. No new root learning policy. No claims of guaranteed safety; compare correct, wrong, abstention, old loss, costs and remaining freezes.')
        report['runs']=[dict(arm=x,status='complete',exact=0,total=0) for x in ('Gerçek öğrenme döngüsü','Rapor')];report['state']='complete'
    except BaseException:report['state']='error';report['error']=traceback.format_exc();raise
    finally:report['elapsed_seconds']=time.monotonic()-start;core.jwrite(Path(out),report)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',nargs='?',default='fresh');p.add_argument('--steps',type=int,default=144);p.add_argument('--output',required=True);p.add_argument('--quick',action='store_true');a=p.parse_args();main(a.output,a.quick)
