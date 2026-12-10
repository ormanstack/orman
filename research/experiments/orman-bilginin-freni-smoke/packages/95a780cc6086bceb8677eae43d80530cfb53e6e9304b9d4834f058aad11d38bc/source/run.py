"""Mac replay smoke: identical recorded observations across 3 arms; no environment queries."""
import argparse,collections,hashlib,json,time,traceback
from pathlib import Path
import numpy as np
import life_core as core
import lifetime_policy as r2
import r2_run as env
import root_repair as rr
import quarantine_policy as qp
ID='orman-bilginin-freni-smoke';ARMS=('control','scoped','full')

def unit(fs):
    s=r2.snapshot(next(f['state'] for f in fs if f['kind']=='control' and f['state'].get('freeze_since') is None));age=100
    p,o=qp.predict(s); before=r2.snapshot(s); forms=sorted(set(map(int,r2.F[o])));f=forms[0];d=dict(full_mass=.001,raw_root=.001,alternative=.70,conflicts=[int(i) for i in np.flatnonzero(r2.F==f)[:4]],forms=[f]);sc=qp.apply(s,d,'scoped',age);fu=qp.apply(s,d,'full',age);_,so=qp.predict(sc);_,fo=qp.predict(fu)
    k=1;_,oldids=qp.prior_for({0:s},k,'full',0);_,newids=qp.prior_for({0:sc},k,'full',0)
    suspect=qp.apply(s,dict(d,full_mass=.5,alternative=.95),'scoped',age);_,sp=qp.predict(suspect)
    tests={'input_unchanged':s==before,'scoped_no_new_permission':bool(np.all(~so|o)),'scoped_only_selected_form':bool(np.array_equal(so,o&~(r2.F==f))),'full_blocks_all':not bool(fo.any()),'transfer_excluded':0 in oldids and 0 not in newids,'no_admission_or_patch_change':all(n['root']==s['root'] and n['patches']==s['patches'] for n in (sc,fu,suspect)),'three_conflicts_do_not_suspend':qp.apply(s,dict(d,conflicts=d['conflicts'][:3]),'scoped',age)==s,'exact_threshold_not_suspend':qp.apply(s,dict(d,full_mass=.01),'scoped',age)==s,'suspect_only_transfer':bool(np.array_equal(o,sp)) and suspect['repair_quarantine']['transfer_blocked'],'serialization':r2.snapshot(sc)==sc,'monotone_scope':qp.apply(sc,dict(d,full_mass=.8,raw_root=.8),'scoped',age)==sc}
    return [dict(name=k,passed=bool(v)) for k,v in tests.items()]

def main(out,quick=False):
    t=time.monotonic();dir=Path(__file__).parent;fs=json.loads((dir/'root_fixtures.json').read_text());logs=json.loads((dir/'mac_replay.json').read_text()); index={(x['world'],x['concept'],x['night']):x['train_log'] for x in logs}; report=dict(version=ID,state='running',cases=[],runs=[],config=dict(quick=quick,arms=ARMS,thresholds=dict(full_mass=qp.P_LOW,raw_root=qp.P_LOW,alternative=qp.P_ALT,conflicts=qp.MIN_CONFLICT),source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in dir.iterdir() if p.suffix in ('.py','.json')}))
    if quick:fs=[f for f in fs if f['kind']=='wrong']+[next(f for f in fs if f['kind']=='control' and f['state'].get('freeze_since') is None)]
    total=sum(6 if f['kind']=='wrong' else 1 for f in fs)*3;done=0
    try:
        core.emit('LAB_RUN',dict(index=1,total=3,arm='Güvenlik kontrolleri'));core.emit('LAB_ELI5',dict(text='Yeni anlamı kabul etmiyoruz; eski anlamın artık güvenilmez olup olmadığını sınayıp yürütmeyi ve aktarımı ayrı değerlendiriyoruz.'))
        report['unit']=unit(fs);assert all(x['passed'] for x in report['unit']),report['unit']
        core.emit('LAB_RUN',dict(index=2,total=3,arm='Mac gözlemlerinin yeniden oynatılması'))
        for f in fs:
            c=dict(f['spec']);c['base']=np.array(c['base']);s=f['state'];train=set(c['train']);val=set(c['val']);exam=set(c['exam']);assert not train&val and not train&exam and not val&exam
            rows=rr.observed(s,train);states={a:r2.snapshot(s) for a in ARMS};num=0
            for night in (range(100,106) if f['kind']=='wrong' else (100,)):
                age=night-c['intro']+1;log=index[f['world'],f['concept'],night];assert all(q[0] in train for q in log);num+=len(log);rows=r2.unique_latest(sorted(rows+log,key=lambda q:q[3]));d=qp.diagnosis(s,rows)
                # The evaluator, not detector, sees truth and exam coordinates.
                truth,_,_=env.truth_env(c,night);ix=np.array(c['exam']);p0,o0=qp.predict(s);basegood=o0&(p0==truth)
                for a in ARMS:
                    prev=states[a];n=qp.apply(prev,d,a,age);states[a]=n;p,o=qp.predict(n);q=n.get('repair_quarantine',{});good=o&(p==truth);bad=o&(p!=truth);assert n['root']==s['root'] and n['patches']==s['patches'] and np.all(~o|o0)
                    _,ids=qp.prior_for({0:n},1,'full',0)
                    report['cases'].append(dict(world=f['world'],concept=f['concept'],kind=f['kind'],night=night,arm=a,ordinary_replayed=num,new_queries=0,**d,quarantine=q,transfer_eligible=0 in ids,correct=int(good[ix].sum()),wrong=int(bad[ix].sum()),total=len(ix),old_correct_lost=int((basegood&~good)[ix].sum()),all_domain_wrong=int(bad.sum()),all_domain_old_correct_lost=int((basegood&~good).sum()),serialization_ok=r2.snapshot(n)==n));done+=1;core.emit('LAB_PROGRESS',dict(step=done,steps=total,overall_completed=done,overall_planned=total,overall_unit='durum sınaması'))
        core.emit('LAB_RUN',dict(index=3,total=3,arm='Rapor'));summary={}
        for a in ARMS:
            summary[a]={}
            for k in ('wrong','control'):
                q=[x for x in report['cases'] if x['arm']==a and x['kind']==k];last=list({(x['world'],x['concept']):x for x in q}.values());summary[a][k]=dict(cases=len(q),final_cases=len(last),final_transfer_blocked=sum(x['quarantine'].get('transfer_blocked',False) for x in last),final_suspended=sum(bool(x['quarantine'].get('forms')) for x in last),final_full_suspension=sum(x['quarantine'].get('full',False) for x in last),**{key:sum(x[key] for x in q) for key in ('correct','wrong','total','old_correct_lost','all_domain_wrong','all_domain_old_correct_lost','serialization_ok')})
        report['summary']=dict(arms=summary,unit_pass=sum(x['passed'] for x in report['unit']),unit_total=len(report['unit']),eligible_for_gate_decision=False,limitations='Fixed replay of earlier Mac smoke logs, accumulated across independent time slices of selected R2 final snapshots; not original R2 night_step or new queries. Full model posterior uses same likelihood with active class replaced by patched predictions and aggregates identical functions. Thresholds are hypotheses, not calibrated guarantees. Scoped/full quarantine adapters do not re-enable permissions or admit new roots; no integration, new worlds, or future transfer outcome test. Score truth and exam only after diagnosis; complete domain score is diagnostic, not independent holdout.')
        report['runs']=[dict(arm=a,status='complete',exact=0,total=0) for a in ('Güvenlik kontrolleri','Mac gözlemleri','Rapor')];report['state']='complete'
    except BaseException:report['state']='error';report['error']=traceback.format_exc();raise
    finally:report['elapsed_seconds']=time.monotonic()-t;core.jwrite(Path(out),report)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',nargs='?',default='fresh');p.add_argument('--steps',type=int,default=129);p.add_argument('--output',required=True);p.add_argument('--quick',action='store_true');a=p.parse_args();main(a.output,a.quick)
