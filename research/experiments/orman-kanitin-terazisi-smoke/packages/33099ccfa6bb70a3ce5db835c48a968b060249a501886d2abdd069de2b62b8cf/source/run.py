"""Read-only diagnostic on selected Mac R2 night-100 states, not a learning trial."""
import argparse, collections, hashlib, json, time, traceback
from pathlib import Path
import numpy as np
import anchor_policy as ap
import equivalence as eq
import lifetime_policy as lp
import life_core as core
import r2_run as env
ID='orman-kanitin-terazisi-smoke'
ARMS=('current_bf','strongest_rival','majority','posterior_90')

def decisions(p, rival, n):
    bf=(1-p)/max(p,1e-300)/(n-1)
    return dict(current_bf=bf<1, strongest_rival=p>rival, majority=p>.5, posterior_90=p>=.9)

def main(out,quick=False):
    path=Path(__file__).parent; start=time.monotonic(); fs=json.loads((path/'integration_fixtures.json').read_text()); report=dict(version=ID,state='running',config=dict(quick=quick,worlds=[w['world'] for w in fs],source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(path.iterdir()) if p.suffix in ('.py','.json')},arms=ARMS,read_only=True),cases=[],runs=[])
    try:
        assert decisions(.03,.96,34)==dict(current_bf=True,strongest_rival=False,majority=False,posterior_90=False)
        assert not any(decisions(1/34,1/34,34).values())
        assert all(decisions(.95,.04,34).values())
        core.emit('LAB_RUN',dict(index=1,total=1,arm='Kanıt kapısı karşılaştırması'))
        core.emit('LAB_ELI5',dict(text='Aynı eski kanıtlara dört farklı güven kapısıyla bakıyoruz. Doğru ve yanlış kökleri ayırma gücünü ölçüyoruz; Brain değişmiyor.'))
        jobs=[]
        for w in fs:
            for k,s in sorted(w['states'].items(),key=lambda kv:int(kv[0])):
                if s['root'] is None:continue
                c=w['concepts'][int(k)]; train=set(c['train']); hist=[r for r in s['history'] if r[0] in train]
                if hist:
                    latest=max(r[3]//1000 for r in hist)
                    jobs.append((w,int(k),s,c,'latest_retained_visit',[r for r in hist if r[3]//1000==latest]))
                if s.get('freeze_since') is not None:
                    jobs.append((w,int(k),s,c,'pooled_freeze',[r for r in s.get('freeze_evidence',[]) if r[0] in train and r[3]//1000>=s['freeze_since']]))
        if quick:jobs=jobs[:1]
        for j,(w,k,s,c,window,rows) in enumerate(jobs,1):
            before=lp.snapshot(s); clean=[r for r in ap.cv.unique_latest(rows) if r[0] not in ap.patched(s)]
            assert not set(c['train'])&set(c['exam']) and all(r[0] in c['train'] for r in clean)
            a=eq.infer(clean,ap.U,'two'); root=int(s['root']); p=float(a['root'][root]); rival=max(float(a['root'][i]) for i in eq.REPS if int(i)!=root)
            bf=(1-p)/max(p,1e-300)/(len(eq.GROUPS)-1); old,alt=ap.evidence(s,rows); assert np.isclose(bf,old,rtol=1e-9,atol=1e-12)
            d=decisions(p,rival,len(eq.GROUPS));assert d['current_bf']==(old<1)
            # Truth and exam are used only after all gate decisions have been made.
            cc=dict(c,base=np.array(c['base'])); truth,_,_=env.truth_env(cc,100); target=core.drift_target(cc['base']) if c['reg']=='drift' and 100-c['intro']+1>=11 else cc['base']; pred,ok=lp.predict_brain(s); ix=np.asarray(c['exam']);
            rec=dict(world=w['world'],concept=k,window=window,regime=c['reg'],frozen=s.get('freeze_since') is not None,root=root,observations=len(clean),posterior=p,strongest_rival=rival,bf=bf,decisions=d,root_correct=bool(np.array_equal(lp.CMAT[root],target)),patched_all_domain_mismatches=int(np.sum(pred!=truth)),exam_correct=int(np.sum(ok[ix]&(pred[ix]==truth[ix]))),exam_wrong=int(np.sum(ok[ix]&(pred[ix]!=truth[ix]))),exam_abstain=int(np.sum(~ok[ix])),state_unchanged=s==before)
            assert rec['state_unchanged']; report['cases'].append(rec)
            core.emit('LAB_PROGRESS',dict(step=j,steps=len(jobs),overall_completed=j,overall_planned=len(jobs),overall_unit='kanıt kaydı'))
        summary={}
        for win in sorted({r['window'] for r in report['cases']}):
            rr=[r for r in report['cases'] if r['window']==win]; summary[win]={}
            for arm in ARMS:
                summary[win][arm]=dict(cases=len(rr),correct_root_pass=sum(r['root_correct'] and r['decisions'][arm] for r in rr),correct_root_block=sum(r['root_correct'] and not r['decisions'][arm] for r in rr),wrong_root_pass=sum(not r['root_correct'] and r['decisions'][arm] for r in rr),wrong_root_block=sum(not r['root_correct'] and not r['decisions'][arm] for r in rr),all_domain_exact_pass=sum(r['patched_all_domain_mismatches']==0 and r['decisions'][arm] for r in rr),all_domain_exact_block=sum(r['patched_all_domain_mismatches']==0 and not r['decisions'][arm] for r in rr))
        report['summary']=dict(windows=summary,eligible_for_gate_decision=False,unit_checks=3,state_changes=0,new_queries=0,limitations='Selected R2 final snapshots, latest retained training visit reconstructed from deduplicated history, not exact historical gate inputs. Current final root and patch scopes used retrospectively. Pooled freeze cases overlap latest-visit cases. Gate evidence predicate only, not full anchor/release eligibility. Structural root truth distinct from patched behavior; no causal impact or new learning measured. Uniform prior kept fixed. No threshold selection from this report alone.')
        report['runs']=[dict(arm='Kanıt kapısı karşılaştırması',status='complete',exact=0,total=0)]; report['state']='complete'
    except BaseException:
        report['state']='error';report['error']=traceback.format_exc();raise
    finally:
        report['elapsed_seconds']=time.monotonic()-start;core.jwrite(Path(out),report)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',nargs='?',default='fresh');p.add_argument('--steps',type=int,default=196);p.add_argument('--output',required=True);p.add_argument('--quick',action='store_true');a=p.parse_args();main(a.output,a.quick)
