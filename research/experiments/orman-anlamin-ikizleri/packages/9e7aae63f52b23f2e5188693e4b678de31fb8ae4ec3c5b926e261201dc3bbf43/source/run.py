"""Targeted paired diagnostic; no production writes, no exam or gold used by learner."""
import argparse, json, hashlib, time, tempfile, traceback
from pathlib import Path
import numpy as np
import r3_reference as ref
import variant as v
import class_variant as cv
import equivalence as eq
ID='orman-anlamin-ikizleri'; ARMS={'r3':'identity','class_sum':'sum','class_balanced':'balanced'}
N=26; SPAN=6

def write(p,d):ref.jwrite(Path(p),d)

def main(out,steps,quick):
 start=time.monotonic(); spec=json.loads(Path(__file__).with_name('cases.json').read_text()); cases=spec['cases'][:steps]
 if quick:cases=[dict(seed=6959999900,regime='delayed',group='development')]
 span=2 if quick else SPAN
 planned=sum((10 if c['regime']=='drift' else 0)+span for c in cases);done=0
 d=dict(version=ID,state='running',config=dict(dev_only=quick,arms=ARMS,span=span,class_members=eq.GROUPS,domain_sha256=eq.DOMAIN_HASH,source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.iterdir() if p.suffix in ('.py','.json')}),worlds=[],runs=[])
 def progress():
  nonlocal done
  done+=1;ref.emit('LAB_PROGRESS',dict(step=done,steps=planned,overall_completed=done,overall_planned=planned,overall_unit='dünya/gece'))
 try:
  ref.emit('LAB_RUN',dict(index=1,total=2,arm='Eşlenmiş kısa teşhis'));ref.emit('LAB_ELI5',dict(text='Orman aynı davranan kökleri üç yöntemle karşılaştırıyor. Önsel düzeltmesi ayrı ölçülüyor.'))
  with tempfile.TemporaryDirectory(prefix='orman-cikmaz-') as td:
   for j,c in enumerate(cases):
    seed,g=c['seed'],c['regime'];prior,base,patch,forms,train,val,exam=ref.sim(seed,g);state=ref.new_state();prev=None;prefix=[]
    # Common pre-change checkpoint. The experiment forks policies at night 11; policy sees no drift label.
    first=11 if g=='drift' else 1
    for night in range(1,first):
     truth,avail,teacher=ref.environment(seed,g,night,base,patch,forms,train,val);state,ev=ref.night_step(state,prior,avail,teacher,train,val,'combined',night);m,prev=ref.score(state,truth,base,exam,prev);prefix.append(dict(night=night,root=state['root'],wrong=m['wrong'],correct=m['correct']));progress()
    priors={a:(prior if a=='r3' else eq.full_prior(prior,mode)) for a,mode in ARMS.items()};states={a:(ref.snapshot(state) if a=='r3' else eq.migrate(ref.snapshot(state),priors[a])) for a in ARMS};previous={a:prev for a in ARMS};records=[]
    original=ref.predict_brain(state)
    for a in ARMS:
     migrated=ref.predict_brain(states[a]);assert all(np.array_equal(x,y) for x,y in zip(original,migrated))
    for night in range(first,first+span):
     truth,avail,teacher=ref.environment(seed,g,night,base,patch,forms,train,val);rec={}
     for arm,mode in ARMS.items():
      before=states[arm];s,events=(v if arm=='r3' else cv).night_step(before,priors[arm],avail,teacher,train,val,'combined',night);
      if arm!='r3' and s['root'] is not None:
       assert s['root_class']==eq.metadata(s['root'],priors[arm])
      p,o=ref.predict_brain(s);path=Path(td)/f'{j}-{arm}.json';write(path,s);s=json.loads(path.read_text());p1,o1=ref.predict_brain(s);assert np.array_equal(p,p1) and np.array_equal(o,o1)
      if arm!='r3' and s['root'] is not None:assert s['root_class']==eq.metadata(s['root'],priors[arm])
      m,previous[arm]=ref.score(s,truth,base,exam,previous[arm]);root=s['root']; target=ref.drift_target(base) if g=='drift' and night>=11 else base
      root_ok=root is not None and bool(np.array_equal(ref.CMAT[root],target));ix=np.array(exam);wrong=o[ix]&(p[ix]!=truth[ix]);wrong_root=root is not None and not root_ok
      m.update(root=root,root_correct=root_ok,wrong_root_predictions=int(wrong.sum()) if wrong_root else 0,wrong_exception_predictions=int((wrong&(truth[ix]!=target[ix])).sum()) if not wrong_root else 0,wrong_other_predictions=int((wrong&(truth[ix]==target[ix])).sum()) if not wrong_root else 0,verified_forms=s['base_forms'],granted_cells=sum(s['guards']),root_revisions=len(s.get('root_archive',[])),events=events,diagnostic=s.get('diagnostic',[]),journal=s['journal'][len(before['journal']):],replay=True)
      rec[arm]=m;states[arm]=s
     records.append(dict(night=night,truth=truth.tolist(),arms=rec));progress()
    d['worlds'].append(dict(seed=seed,regime=g,group=c['group'],train=train,validation=val,exam=exam,base=base.tolist(),prefix=prefix,night_records=records,final_brain=states));write(out,d)
  ref.emit('LAB_RUN',dict(index=2,total=2,arm='Rapor'));summary(d,spec);d['state']='complete';d['runs']=[dict(arm='Eşlenmiş kısa teşhis',status='complete',exact=0,total=0),dict(arm='Rapor',status='complete',exact=0,total=0)]
 except BaseException:
  d['state']='error';d['error']=traceback.format_exc();raise
 finally:
  d['elapsed_seconds']=time.monotonic()-start;write(out,d)

def summary(d,spec):
 groups={};audit=[]
 for w in d['worlds']:
  refrows=spec['baseline_expectations'].get(str(w['seed']),{})
  for n in w['night_records']:
   old=refrows.get(str(n['night']));m=n['arms']['r3']
   if old is not None:audit.append(dict(seed=w['seed'],night=n['night'],matches=all(m[k]==old[k] for k in ('root','correct','wrong','prediction','accept'))))
  for a in ARMS:
   rr=[n['arms'][a] for n in w['night_records']];last=rr[-1];g=groups.setdefault(w['group'],{}).setdefault(a,dict(worlds=0,correct_root_final=0,correct_root_any=0,correct=0,wrong=0,total=0,wrong_root_predictions=0,wrong_exception_predictions=0,wrong_other_predictions=0,old_loss=0,old_total=0,root_gate_failures={},first_correct_root_nights=[],per_world=[]))
   g['worlds']+=1;g['correct_root_final']+=int(last['root_correct']);g['correct_root_any']+=int(any(m['root_correct'] for m in rr));first=next((n['night'] for n in w['night_records'] if n['arms'][a]['root_correct']),None);g['first_correct_root_nights'].append(first)
   for k in ('correct','wrong','total','wrong_root_predictions','wrong_exception_predictions','wrong_other_predictions','old_loss','old_total'):g[k]+=sum(m[k] for m in rr)
   for m in rr:
    for q in m['diagnostic']:
     if q.get('stage')=='root_gate':
      reason='posterior' if q['posterior']<.9 else 'support_forms' if len(q['forms'])<2 else 'validation_attempt';g['root_gate_failures'][reason]=g['root_gate_failures'].get(reason,0)+1
     if q.get('stage')=='validation' and len(q['passed'])<2:g['root_gate_failures']['validation_failed']=g['root_gate_failures'].get('validation_failed',0)+1
   g['per_world'].append(dict(seed=w['seed'],regime=w['regime'],first_correct_root_night=first,final_root=last['root'],final_root_correct=last['root_correct'],correct=sum(m['correct'] for m in rr),wrong=sum(m['wrong'] for m in rr)))
 d['summary']=groups;d['baseline_replay']=dict(checked=len(audit),matched=sum(q['matches'] for q in audit),details=audit)
 d['limitations']='Selected and replay worlds diagnose only; five unseen worlds are a small external check. Exact equivalence uses predictions of the hypothesis family on the declared 96-cell schema, not labels. No claim of equivalence in expanded context. Conditional member weights retained. Shared R3 drift prefix, migrated without changing execution outputs. Class-balanced prior removes both explicit uniform mixture components; source transfer is still a structural prior, not proven unbiased. Existing cell marginal threshold and independent validation unchanged. No memory-window or active selection change, no exception repair, no production writes. No readiness or significance claim.'

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('mode',nargs='?',default='fresh');p.add_argument('--steps',type=int,default=N);p.add_argument('--output',required=True);p.add_argument('--quick',action='store_true');a=p.parse_args();main(a.output,a.steps,a.quick)
