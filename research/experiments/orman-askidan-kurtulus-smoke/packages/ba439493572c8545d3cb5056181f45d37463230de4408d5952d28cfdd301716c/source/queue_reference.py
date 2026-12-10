"""Paired 2x2 transition and coverage diagnostic. Gold and exam confined to scoring."""
import argparse,json,hashlib,time,tempfile,traceback
from pathlib import Path
import numpy as np
import r3_reference as ref
import class_variant as cv
import brake_variant as bv
import brake_execution as bx
import equivalence as eq
ID='orman-ogrenmenin-tamamlanmasi'; ARMS={'control':(False,False),'shield':(True,False),'queue':(False,True),'combined':(True,True)};N=26;SPAN=6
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
  ref.emit('LAB_RUN',dict(index=1,total=2,arm='Dört kollu istisna sınaması'));ref.emit('LAB_ELI5',dict(text='Orman istisnaları bağımsız kanıtla doğrulayıp yeni durumlarda doğru kullanmayı araştırıyor.'))
  with tempfile.TemporaryDirectory(prefix='orman-fren-') as td:
   for j,c in enumerate(cases):
    seed,g=c['seed'],c['regime'];prior,base,patch,forms,train,val,exam=ref.sim(seed,g);state=ref.new_state();prev=None;prefix=[];first=11 if g=='drift' else 1
    for night in range(1,first):
     truth,avail,teacher=ref.environment(seed,g,night,base,patch,forms,train,val);state,ev=ref.night_step(state,prior,avail,teacher,train,val,'combined',night);m,prev=ref.score(state,truth,base,exam,prev);prefix.append(dict(night=night,root=state['root'],wrong=m['wrong'],correct=m['correct']));progress()
    prior=eq.full_prior(prior,'balanced');states={a:eq.migrate(ref.snapshot(state),prior) for a in ARMS};previous={a:prev for a in ARMS};records=[]
    for night in range(first,first+(span if quick else duration(c))):
     truth,avail,teacher=ref.environment(seed,g,night,base,patch,forms,train,val);rec={}
     for arm,flags in ARMS.items():
      before=states[arm];s,events=bv.night_step(before,prior,avail,teacher,train,val,'combined',night,soft_freeze=True,coverage=flags[0],exception_focus=False,queue_focus=flags[1]);p,o,_=bx.predict(s,True,flags[0])
      path=Path(td)/f'{j}-{arm}.json';write(path,s);s=json.loads(path.read_text());p1,o1,_=bx.predict(s,True,flags[0]);assert np.array_equal(p,p1) and np.array_equal(o,o1)
      if s['root'] is not None:assert s['root_class']==eq.metadata(s['root'],prior)
      m,previous[arm]=evaluate(s,truth,base,exam,previous[arm],flags,g=='drift',night);m.update(events=events,diagnostic=s.get('diagnostic',[]),journal=s['journal'][len(before['journal']):],replay=True);rec[arm]=m;states[arm]=s
     records.append(dict(night=night,truth=truth.tolist(),arms=rec));progress()
    d['worlds'].append(dict(seed=seed,regime=g,group=c['group'],train=train,validation=val,exam=exam,base=base.tolist(),prefix=prefix,night_records=records,final_brain=states));write(out,d)
  ref.emit('LAB_RUN',dict(index=2,total=2,arm='Rapor'));summary(d,spec);d['state']='complete';d['runs']=[dict(arm='Dört kollu istisna sınaması',status='complete',exact=0,total=0),dict(arm='Rapor',status='complete',exact=0,total=0)]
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
 # Descriptive paired differences; repeated nights are not independent units.
 contrasts={}
 for group,arms in groups.items():
  contrasts[group]={}
  for a,b in [('shield','control'),('queue','control'),('combined','control'),('combined','shield'),('combined','queue')]:
   x,y=arms[a],arms[b];den=x['late_normal_total'];assert den==y['late_normal_total'];contrasts[group][a+'_minus_'+b]=dict(**{k:x[k]-y[k] for k in fields},late_normal_pp=100*(x['late_normal_correct']-y['late_normal_correct'])/den if den else None)
 d['contrasts']=contrasts
 # Pair every exam outcome; count exact transitions and control denominators.
 def outcome(m,i,t):return 'abstain' if not m['accept'][i] else 'correct' if m['prediction'][i]==t else 'wrong'
 pairs={};static={'control':dict(correct=0,blocked=0)};late={a:[0,0] for a in ARMS};trans={a:0 for a in ARMS}
 for a in ARMS:
  pairs[a]={};static[a]=dict(correct=0,blocked=0)
  for w in d['worlds']:
   isstatic=w['regime']!='drift'; group=pairs[a].setdefault(w['group'],{})
   for n in w['night_records']:
    b=n['arms']['control'];m=n['arms'][a]
    for i in w['exam']:
     t=n['truth'][i];u=outcome(b,i,t);v=outcome(m,i,t);key=u+'_to_'+v;group[key]=group.get(key,0)+1
     if u=='wrong' and b['root_correct'] and isstatic and t!=w['base'][i]:
      key='control_exception_wrong_to_'+v;group[key]=group.get(key,0)+1
     if isstatic and u=='correct':
      static[a]['correct']+=1;static[a]['blocked']+=int(v=='abstain')
    if isstatic and n is w['night_records'][-1]:late[a][0]+=m['normal_correct'];late[a][1]+=m['normal_total']
    trans[a]+=m['lag_error']+m['misidentification_error']
 d['paired_outcomes']=pairs
 d['gates']={a:dict(late_normal=late[a][0]/max(1,late[a][1]),blocked_static_correct=static[a]['blocked']/max(1,static[a]['correct']),passes_late_normal=late[a][0]/max(1,late[a][1])>=.98,passes_blocked=static[a]['blocked']/max(1,static[a]['correct'])<=.02,transition_and_root_errors=trans[a]) for a in ARMS}
 # Phase-specific paired transitions and admission statistics. Gold is scoring-only.
 phases={};queue_stats={}
 for a in ARMS:
  queue_stats[a]=dict(admitted_by_complexity={},candidate=0,reject=0,blocked_access=0,blocked_budget=0,broader_pending=0,inconclusive=0,cross_watch=0,pending_final=0)
  for w in d['worlds']:
   qs=queue_stats[a];qs['pending_final']+=len(w['final_brain'][a]['pending'])
   for n in w['night_records']:
    b=n['arms']['control'];m=n['arms'][a]
    for j in m['journal']:
     if j['op']=='admit':
      l=str(j['candidate']['complexity']);qs['admitted_by_complexity'][l]=qs['admitted_by_complexity'].get(l,0)+1
     if j['op'] in ('candidate','reject'):qs[j['op']]+=1
    for j in m['diagnostic']:
     if j.get('stage') in ('blocked_access','blocked_budget','broader_pending','inconclusive','cross_watch'):qs[j['stage']]+=1
    if w['regime']!='delayed':continue
    t=n['night'];phase='before_gap' if t<4 else 'blocked' if t<=8 else 'first_three_reopened' if t<=11 else 'after_reopened'
    pp=phases.setdefault(a,{}).setdefault(phase,dict(correct=0,wrong=0,exception_correct=0,exception_total=0,admissions=0,control_wrong_to_correct=0,control_wrong_to_abstain=0,control_wrong_to_wrong=0))
    for k in ('correct','wrong','exception_correct','exception_total'):pp[k]+=m[k]
    pp['admissions']+=sum(j['op']=='admit' for j in m['journal'])
    for i in w['exam']:
     y=n['truth'][i]
     if b['root_correct'] and y!=w['base'][i] and outcome(b,i,y)=='wrong':pp['control_wrong_to_'+outcome(m,i,y)]+=1
 d['phase_metrics']=phases;d['queue_stats']=queue_stats
 for a in ARMS:
  g=d['gates'][a];pp=phases.get(a,{});cc=phases.get('control',{});reopen=pp.get('first_three_reopened',{});base_reopen=cc.get('first_three_reopened',{});g['blocked_admissions']=pp.get('blocked',{}).get('admissions',0);g['reopen_exception_correct']=reopen.get('exception_correct',0);g['reopen_exception_gain']=g['reopen_exception_correct']-base_reopen.get('exception_correct',0);g['pending_final']=queue_stats[a]['pending_final'];g['pending_delta']=g['pending_final']-queue_stats['control']['pending_final'];g['passes_transition']=g['transition_and_root_errors']==0;g['passes_blocked_admissions']=g['blocked_admissions']==0;g['passes_reopen_gain']=g['reopen_exception_gain']>0;g['passes_queue_size']=g['pending_delta']<=0

 # Track old blocked-window error cell identities after reopening (not a same-night counterfactual).
 d['blocked_cell_recovery']={}
 for a in ARMS:
  counts={}
  for w in d['worlds']:
   if w['regime']!='delayed':continue
   bad={i for n in w['night_records'] if 4<=n['night']<=6 for i in w['exam'] if n['arms']['control']['root_correct'] and n['truth'][i]!=w['base'][i] and outcome(n['arms']['control'],i,n['truth'][i])=='wrong'}
   for n in w['night_records']:
    if not 9<=n['night']<=11:continue
    c=counts.setdefault(str(n['night']),dict(correct=0,wrong=0,abstain=0,total=0))
    for i in bad:c[outcome(n['arms'][a],i,n['truth'][i])]+=1;c['total']+=1
  d['blocked_cell_recovery'][a]=counts
 d['limitations']='Selected 26 worlds, delayed 12 nights, others 6. Queue bundles cross-form watch, actionable-first generation, broad-first ordering and inconclusive deferral; no separate component attribution. Existing source budgets, access and independent admission remain. Repeated nights not independent; no production Brain writes.'

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('mode',nargs='?',default='fresh');p.add_argument('--steps',type=int,default=N);p.add_argument('--output',required=True);p.add_argument('--quick',action='store_true');a=p.parse_args();main(a.output,a.steps,a.quick)
