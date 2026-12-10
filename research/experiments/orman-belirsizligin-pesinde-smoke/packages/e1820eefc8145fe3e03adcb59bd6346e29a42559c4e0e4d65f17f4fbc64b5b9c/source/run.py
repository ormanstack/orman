"""Small matched live continuation. This Lab never modifies the application Brain."""
import argparse, collections, hashlib, json, time, traceback
from pathlib import Path
import numpy as np
import life_core as core
import lifetime_policy as lp
import r2_run as env
import uncertainty_policy as up
import anchor_policy as ap
import equivalence as eq
ID='orman-belirsizligin-pesinde-smoke'

def unit_checks():
    s=lp.new_state();s['root']=int(eq.REPS[0]);s['base_forms']=[0,1,2,3];s['freeze_since']=1
    i=next(i for i in range(96) if np.any(lp.CMAT[eq.REPS,i]!=lp.CMAT[s['root'],i]))
    a=up.plan(s,[],[(i,0),(i,1)],[i],'tri_all',7);assert set(a[0])=={(i,0),(i,1)} and a[1] is None
    a=up.plan(s,[],[(i,0)],[i],'tri_teacher',7);assert a[1]==i and not a[0]
    a=up.plan(s,[],[(i,0)],[i],'tri_random',7);assert not a[0] and a[1] is None
    d=up.assess(s,{},[],'tri_teacher',[(i,int(lp.CMAT[s['root'],i]))]);assert not d['safe'] and d['teacher_used']
    d=up.assess(s,{},[],'legacy_bf');assert d['safe']==ap.assess(s,{},[],'anchor_bf')['safe']
    # None is omitted at caller; absent teacher produces the same posterior as ordinary evidence.
    assert np.allclose(up.evidence(s,[])[0]['root'],eq.infer([],ap.U,'two')['root'])
    return 6

def summary(records):
    out={}
    for arm in up.ARMS:
        rr=[r for r in records if r['arm']==arm];gate=[r for r in rr if r['assessment'] is not None]; planned=[r for r in rr if r['plan'] and r['plan'].get('before',{}).get('region') in ('uncertain','counter')]
        out[arm]=dict(visits=len(rr),gate_opportunities=len(gate),correct_gate_pass=sum(r['root_correct_before'] and r['assessment']['safe'] for r in gate),wrong_gate_pass=sum(not r['root_correct_before'] and r['assessment']['safe'] for r in gate),correct_gate_block=sum(r['root_correct_before'] and not r['assessment']['safe'] for r in gate),wrong_gate_block=sum(not r['root_correct_before'] and not r['assessment']['safe'] for r in gate),uncertain_reserve_opportunities=len(planned),targeted_pairs=sum(r['plan'].get('reason')=='pair' for r in planned),teacher_arbiter=sum(r['arbiter_teacher'] for r in rr),teacher_unknown=sum(r['arbiter_unknown'] for r in rr),teacher_wrong=sum(r['arbiter_wrong'] for r in rr),initial_uncertain=sum(r['plan']['before']['region']=='uncertain' for r in planned),resolved_confidence=sum(r['plan']['before']['region']=='uncertain' and r['assessment'] is not None and r['assessment']['region'] in ('green','counter') for r in planned),actual_releases=sum(r['released'] for r in rr),correct_root_releases=sum(r['released'] and r['root_correct_after'] for r in rr),wrong_root_releases=sum(r['released'] and not r['root_correct_after'] for r in rr),frozen_visits=sum(r['frozen_after'] for r in rr),root_changes=sum(r['root_changed'] for r in rr))
        for k in ('correct','wrong','abstain','old_loss','old_total','ordinary','validation','teacher','arbiter_observations','unused_train_slots'):
            out[arm][k]=sum(r[k] for r in rr)
        out[arm]['final_frozen']=sum(r['frozen_after'] for r in rr if r['night']==max(x['night'] for x in rr)) if rr else 0
    paired={}
    for a,b in [('tri_top','tri_random'),('tri_all','tri_random'),('tri_all','tri_top'),('tri_teacher','tri_all'),('tri_all','strict_90'),('tri_all','legacy_bf')]:
        aa={(r['world'],r['concept'],r['night']):r for r in records if r['arm']==a};bb={(r['world'],r['concept'],r['night']):r for r in records if r['arm']==b}; keys=aa.keys()&bb.keys()
        common=[j for j in keys if aa[j]['assessment'] is not None and bb[j]['assessment'] is not None and aa[j]['root_before']==bb[j]['root_before']]
        paired[a+'_vs_'+b]=dict(paired_visits=len(keys),common_gate_same_root=len(common),gate_safe_changes=[dict(world=j[0],concept=j[1],night=j[2],a_safe=aa[j]['assessment']['safe'],b_safe=bb[j]['assessment']['safe'],root_correct=aa[j]['root_correct_before']) for j in sorted(common) if aa[j]['assessment']['safe']!=bb[j]['assessment']['safe']],deltas={k:sum(aa[j][k]-bb[j][k] for j in keys) for k in ('correct','wrong','abstain','old_loss','ordinary','validation','teacher','unused_train_slots')},correct_visit_wins=sum(aa[j]['correct']>bb[j]['correct'] for j in keys),correct_visit_losses=sum(aa[j]['correct']<bb[j]['correct'] for j in keys))
    return dict(arms=out,paired=paired,eligible_for_gate_decision=False,statistical_inference='descriptive only; purposive correlated visits, two previously wrong roots',limits='Warm-start continuation, not independent worlds; fixed uniform prior for all arms; experimental scope is R2 anchor policy in actual night_step, not separate shadow release/quarantine. Teacher posterior gate-only, assumed 20% uniform corruption, not calibrated; simulated teachers only. Second visit stress removes all but one ordinary source per train cell (validation unchanged). Targeted and random reserve two slots, teacher fallback exchanges one slot; actual costs reported. Existing direct resolution and root revision gates unchanged. Green and counter are exploratory confidence labels, not Wald SPRT. Known patches excluded in arbiter selection; unknown exceptions may confound. A safe predicate is not actual permission. No production threshold chosen.')

def main(out,quick=False):
    p=Path(__file__).parent;start=time.monotonic();plan=json.loads((p/'case_plan.json').read_text()); fs={w['world']:w for w in json.loads((p/'integration_fixtures.json').read_text())};cases=plan['cases'];nights=plan['visits'];
    if quick:cases=cases[:1];nights=nights[:1]
    total=len(cases)*len(nights)*len(up.ARMS);rep=dict(version=ID,state='running',config=dict(plan=plan,quick=quick,arms=up.ARMS,source_sha256={x.name:hashlib.sha256(x.read_bytes()).hexdigest() for x in sorted(p.iterdir()) if x.suffix in ('.py','.json')}),records=[],runs=[])
    try:
        rep['unit_checks']=unit_checks();step=0
        core.emit('LAB_RUN',dict(index=1,total=1,arm='Belirsizlik karşısında yeni kanıt'))
        core.emit('LAB_ELI5',dict(text='Aynı geçmiş bilgilerden başlıyoruz. Orman emin olmadığında iki normal veya hedefli tanık ya da gerektiğinde bir öğretmen sorusu kullanıyor. Doğruyu korumayı, yanlış geçişleri ve harcanan kaynakları karşılaştırıyoruz.'))
        for case in cases:
            w=fs[case['world']];k=case['concept'];c=dict(w['concepts'][k]);c['base']=np.array(c['base']);ts=set(c['train']);vs=set(c['val']);assert not(ts&vs or ts&set(c['exam']) or vs&set(c['exam']))
            old=lp.snapshot(w['states'][str(k)]);states={a:lp.snapshot(old) for a in up.ARMS};base_truth,_,_=env.truth_env(c,100);_,initial_prev=env.evaluate(old,base_truth,c,100,'full',100-c['intro']+1,None);prev={a:initial_prev for a in up.ARMS}
            for night in nights:
                age=night-c['intro']+1;truth,access,teacher=env.truth_env(c,night)
                if night==plan['teacher_stress_visit']:
                    # Shared, outcome-blind scarce environment: one accessible source per training cell.
                    keys=set(access);keep={min((q for q in keys if q[0]==i),key=lambda q:((q[1]-i-night)%core.NS,q[1])) for i in ts if any(q[0]==i for q in keys)};access={q:v for q,v in access.items() if q[0] in vs or q in keep}
                target=core.drift_target(c['base']) if c['reg']=='drift' and age>=11 else c['base']
                for arm in up.ARMS:
                    before=states[arm];frozen=before.get('freeze_since') is not None;root=before['root'];
                    # Only access and teacher map passed; no truth/exam or regime passed to learner.
                    new,events=lp.night_step(before,env.U,access,teacher,c['train'],c['val'],'combined',age,soft_freeze=True,coverage=True,queue_focus=True,anchor_mode='anchor_bf',ordinary_budget=plan['ordinary_rights'],gate_focus=True,arbiter=arm,arbiter_seed=20261210+w['world']*10000+k*100+night)
                    new=lp.snapshot(new);states[arm]=new;assert new==lp.snapshot(new)
                    ds=new['diagnostic'];assess=next((x for x in ds if x.get('stage')=='anchor_assessment'),None);pl=next((x for x in ds if x.get('stage')=='arbiter_plan'),None)
                    obs=[e for e in events if e['type']=='ordinary'];tt=[e for e in events if e['type']=='teacher'];at=[e for e in tt if e.get('purpose')=='anchor_arbiter'];o=sum(e['cell'] in ts for e in obs);v=sum(e['cell'] in vs for e in obs)
                    assert o+len(at)<=plan['ordinary_rights'] and v<=16 and len(tt)<=6 and len(at)<=1 and all(e['cell'] in ts for e in tt)
                    assert len({(e['cell'],e['source']) for e in obs})==len(obs) and all(e['cell'] in ts|vs for e in obs)
                    # Only score after decisions. The existing execution layer and untouched exam split are used.
                    m,prev[arm]=env.evaluate(new,truth,c,night,'full',age,prev[arm]);r=dict(world=w['world'],concept=k,night=night,arm=arm,root_before=root,root_correct_before=bool(root is not None and np.array_equal(lp.CMAT[root],target)),root_correct_after=m['root_correct'],root_changed=root!=new['root'],frozen_before=frozen,frozen_after=new.get('freeze_since') is not None,released=frozen and new.get('freeze_since') is None,assessment=assess,plan=pl,ordinary=o,validation=v,teacher=len(tt),arbiter_teacher=len(at),arbiter_unknown=sum(e['answer'] is None for e in at),arbiter_wrong=sum(e['answer'] is not None and e['answer']!=truth[e['cell']] for e in at),arbiter_observations=sum(x.get('stage')=='arbiter_observe' for x in ds),unused_train_slots=plan['ordinary_rights']-o-len(at),events=events,correct=m['correct'],wrong=m['wrong'],abstain=m['total']-m['correct']-m['wrong'],old_loss=m['old_loss'],old_total=m['old_total'])
                    rep['records'].append(r);step+=1;core.emit('LAB_PROGRESS',dict(step=step,steps=total,overall_completed=step,overall_planned=total,overall_unit='eşleştirilmiş ziyaret'))
        rep['summary']=summary(rep['records']);rep['runs']=[dict(arm=a,status='complete',exact=rep['summary']['arms'][a]['correct'],total=sum(r['correct']+r['wrong']+r['abstain'] for r in rep['records'] if r['arm']==a)) for a in up.ARMS];rep['state']='complete'
    except BaseException:
        rep['state']='error';rep['error']=traceback.format_exc();raise
    finally:
        rep['elapsed_seconds']=time.monotonic()-start;core.jwrite(Path(out),rep)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',nargs='?',default='fresh');p.add_argument('--steps',type=int,default=216);p.add_argument('--output',required=True);p.add_argument('--quick',action='store_true');a=p.parse_args();main(a.output,a.quick)
