"""Paired 2x2 transition and coverage diagnostic. Gold and exam confined to scoring."""
import argparse,json,hashlib,time,tempfile,traceback
from pathlib import Path
import numpy as np
import r3_reference as ref
import class_variant as cv
import brake_variant as bv
import brake_execution as bx
import equivalence as eq
ID='orman-anlamin-degisimi'; ARMS={'control':(True,True,None),'anchor':(True,True,'anchor'),'anchor_bf':(True,True,'anchor_bf')};N=11;SPAN=6
def duration(c):return 12 if c['regime']=='delayed' else SPAN

def write(p,d):ref.jwrite(Path(p),d)

def evaluate(s,truth,base,exam,previous,flags,drift,night):
 p,o,raw=bx.predict(s,True,flags[0]);ix=np.asarray(exam);target=ref.drift_target(base) if drift and night>=11 else base
 good=o&(p==truth);bad=o&(p!=truth);normal=truth==target;root=s['root'];root_ok=root is not None and np.array_equal(ref.CMAT[root],target)
 lag=np.zeros(96,bool);mis=np.zeros(96,bool);exc=np.zeros(96,bool)
 if root is not None:
  if drift and night>=11 and np.array_equal(ref.CMAT[root],base):lag=bad.copy()
  elif not root_ok:mis=bad.copy()
  else:exc=bad&~normal
 other=bad&~(lag|mis|exc)
 patch=np.zeros(96,bool)
 for c in s['patches']:patch[cv.region(c)]=True
 stable=np.zeros(96,bool) if previous is None else previous[1]&(previous[0]==previous[2])&(previous[2]==truth)
 def count(x):return int(x[ix].sum())
 m=dict(correct=count(good),wrong=count(bad),total=len(ix),normal_correct=count(good&normal),normal_total=count(normal),exception_correct=count(good&~normal),exception_total=count(~normal),lag_error=count(lag),misidentification_error=count(mis),unlearned_exception_error=count(exc),other_error=count(other),patch_wrong=count(bad&patch),patch_coverage=count(o&patch),old_loss=count(stable&~good),old_total=count(stable),blocked=count(raw&~o),blocked_correct=count(raw&~o&(p==truth)),blocked_wrong=count(raw&~o&(p!=truth)),prediction=p.tolist(),accept=o.tolist(),root=root,root_correct=bool(root_ok),freeze_since=s.get('freeze_since'),root_revisions=len(s.get('root_archive',[])),verified_forms=s['base_forms'],granted_cells=sum(s['guards']))
 assert m['wrong']==sum(m[k] for k in ('lag_error','misidentification_error','unlearned_exception_error','other_error'))
 return m,(p,o,truth.copy())

def main(out,steps,quick):
 start=time.monotonic();spec=json.loads(Path(__file__).with_name('cases.json').read_text());cases=spec['cases'][:steps];span=SPAN
 if quick:cases=[dict(seed=6959999900,regime='delayed',group='development')];span=2
 planned=sum((10 if c['regime']=='drift' else 0)+(span if quick else duration(c)) for c in cases);done=0
 d=dict(version=ID,state='running',config=dict(dev_only=quick,arms=ARMS,span=span,delayed_span=12,class_members=eq.GROUPS,domain_sha256=eq.DOMAIN_HASH,source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.iterdir() if p.suffix in ('.py','.json')}),worlds=[],runs=[])
 def progress():
  nonlocal done
  done+=1;ref.emit('LAB_PROGRESS',dict(step=done,steps=planned,overall_completed=done,overall_planned=planned,overall_unit='dünya/gece'))
 try:
  ref.emit('LAB_RUN',dict(index=1,total=2,arm='Üç kollu çapa sınaması'));ref.emit('LAB_ELI5',dict(text='Orman yerel istisna ile genel anlam değişimini ayırmayı araştırıyor.'))
  with tempfile.TemporaryDirectory(prefix='orman-fren-') as td:
   for j,c in enumerate(cases):
    seed,g=c['seed'],c['regime'];prior,base,patch,forms,train,val,exam=ref.sim(seed,g);state=ref.new_state();prev=None;prefix=[];first=11 if g=='drift' else 1
    for night in range(1,first):
     truth,avail,teacher=ref.environment(seed,g,night,base,patch,forms,train,val);state,ev=ref.night_step(state,prior,avail,teacher,train,val,'combined',night);m,prev=ref.score(state,truth,base,exam,prev);prefix.append(dict(night=night,root=state['root'],wrong=m['wrong'],correct=m['correct']));progress()
    prior=eq.full_prior(prior,'balanced');states={a:eq.migrate(ref.snapshot(state),prior) for a in ARMS};previous={a:prev for a in ARMS};records=[]
    for night in range(first,first+(span if quick else duration(c))):
     truth,avail,teacher=ref.environment(seed,g,night,base,patch,forms,train,val);rec={}
     for arm,flags in ARMS.items():
      before=states[arm];s,events=bv.night_step(before,prior,avail,teacher,train,val,'combined',night,soft_freeze=True,coverage=flags[0],exception_focus=False,queue_focus=flags[1],anchor_mode=flags[2]);p,o,_=bx.predict(s,True,flags[0])
      path=Path(td)/f'{j}-{arm}.json';write(path,s);s=json.loads(path.read_text());p1,o1,_=bx.predict(s,True,flags[0]);assert np.array_equal(p,p1) and np.array_equal(o,o1)
      if s['root'] is not None:assert s['root_class']==eq.metadata(s['root'],prior)
      m,previous[arm]=evaluate(s,truth,base,exam,previous[arm],flags,g=='drift',night);m.update(events=events,diagnostic=s.get('diagnostic',[]),journal=s['journal'][len(before['journal']):],replay=True);rec[arm]=m;states[arm]=s
     records.append(dict(night=night,truth=truth.tolist(),arms=rec));progress()
    d['worlds'].append(dict(seed=seed,regime=g,group=c['group'],train=train,validation=val,exam=exam,base=base.tolist(),prefix=prefix,night_records=records,final_brain=states));write(out,d)
  ref.emit('LAB_RUN',dict(index=2,total=2,arm='Rapor'));summary(d,spec);d['state']='complete';d['runs']=[dict(arm='Üç kollu çapa sınaması',status='complete',exact=0,total=0),dict(arm='Rapor',status='complete',exact=0,total=0)]
 except BaseException:
  d['state']='error';d['error']=traceback.format_exc();raise
 finally:d['elapsed_seconds']=time.monotonic()-start;write(out,d)

def summary(d,spec):
 groups={};audit=[];fields=('correct','wrong','total','normal_correct','normal_total','exception_correct','exception_total','lag_error','misidentification_error','unlearned_exception_error','other_error','patch_wrong','patch_coverage','old_loss','old_total','blocked','blocked_correct','blocked_wrong')
 for w in d['worlds']:
  for n in w['night_records']:
   old=spec['transition_expectations'].get(str(w['seed']),{}).get(str(n['night']));m=n['arms']['control']
   if old is not None:audit.append(dict(seed=w['seed'],night=n['night'],matches=all(m[k]==old[k] for k in ('root','correct','wrong','prediction','accept'))))
  for a in ARMS:
   rr=[n['arms'][a] for n in w['night_records']];last=rr[-1];g=groups.setdefault(w['group'],{}).setdefault(a,dict(worlds=0,correct_root_final=0,freeze_nights=0,freeze_events=0,release_events=0,late_normal_correct=0,late_normal_total=0,per_world=[],**{k:0 for k in fields}))
   g['worlds']+=1;g['correct_root_final']+=int(last['root_correct']);g['freeze_nights']+=sum(m['freeze_since'] is not None for m in rr);g['freeze_events']+=sum(q['op']=='soft_freeze' for m in rr for q in m['journal']);g['release_events']+=sum(q['op']=='soft_release' for m in rr for q in m['journal']);g['late_normal_correct']+=last['normal_correct'];g['late_normal_total']+=last['normal_total']
   for k in fields:g[k]+=sum(m[k] for m in rr)
   g['per_world'].append(dict(seed=w['seed'],regime=w['regime'],final_root=last['root'],final_root_correct=last['root_correct'],**{k:sum(m[k] for m in rr) for k in fields}))
 d['summary']=groups;d['baseline_replay']=dict(checked=len(audit),matched=sum(q['matches'] for q in audit),details=audit)
 # Paired summaries and phase-level safety. Gold used only for evaluation.
 d['anchor_summary']={}
 for a in ARMS:
  st=dict(static_freeze_nights=0,static_freeze_events=0,drift_lag=0,wrong_root=0,static_normal_final_correct=0,static_normal_final_total=0,drift_final_correct_roots=0,drift_worlds=0,probes=0,assessments=0,bypasses=0,releases=0,correct=0,wrong=0,paired={})
  for w in d['worlds']:
   static=w['regime']!='drift';rr=w['night_records'];last=rr[-1]['arms'][a]
   if static:
    st['static_normal_final_correct']+=last['normal_correct'];st['static_normal_final_total']+=last['normal_total']
   else:
    st['drift_worlds']+=1;st['drift_final_correct_roots']+=int(last['root_correct'])
   for n in rr:
    m=n['arms'][a];b=n['arms']['control'];st['correct']+=m['correct'];st['wrong']+=m['wrong'];st['drift_lag']+=m['lag_error'];st['wrong_root']+=m['misidentification_error']
    if static:st['static_freeze_nights']+=int(m['freeze_since'] is not None);st['static_freeze_events']+=sum(j['op']=='soft_freeze' for j in m['journal'])
    st['releases']+=sum(j['op']=='soft_release' for j in m['journal'])
    for j in m['diagnostic']:
     st['probes']+=j.get('stage')=='anchor_probe';st['assessments']+=j.get('stage')=='anchor_assessment';st['bypasses']+=j.get('stage')=='anchor_assessment' and j.get('safe',False)
    for i in w['exam']:
     def outcome(m):return 'abstain' if not m['accept'][i] else 'correct' if m['prediction'][i]==n['truth'][i] else 'wrong'
     k=outcome(b)+'_to_'+outcome(m);st['paired'][k]=st['paired'].get(k,0)+1
  st['passes_zero_drift_and_root_errors']=st['drift_lag']==0 and st['wrong_root']==0
  st['passes_all_drift_roots']=st['drift_final_correct_roots']==st['drift_worlds']
  st['static_normal_final_rate']=st['static_normal_final_correct']/max(1,st['static_normal_final_total'])
  d['anchor_summary'][a]=st
 d['limitations']='Targeted selected cases; anchor-only and anchor+likelihood ratio compared against unchanged combined queue/shield. No extra observations. One stable anchor is not proof; missing probe preserves old freeze. Equal prior odds for old class versus averaged alternatives; patch-covered cells excluded symmetrically. No gold or exam enters learner. Repeated nights not independent.'

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('mode',nargs='?',default='fresh');p.add_argument('--steps',type=int,default=N);p.add_argument('--output',required=True);p.add_argument('--quick',action='store_true');a=p.parse_args();main(a.output,a.steps,a.quick)
