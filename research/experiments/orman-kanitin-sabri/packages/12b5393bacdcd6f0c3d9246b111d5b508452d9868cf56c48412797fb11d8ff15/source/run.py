"""Short matched 2x2 lifetime diagnostic; no live Orman data."""
import argparse, collections, hashlib, json, time, tempfile, traceback
from pathlib import Path
import numpy as np
import yuz_reference as ref
import life_core as base
import lifetime_policy as changed
import equivalence as eq
ID='orman-kanitin-sabri'
N=8; NIGHTS=32
ARMS=('control','memory','gate','combined','passive')
# Compress introductions, not concept-local event ages; same schedule in every arm.
ref.REGS=ref.REGS[:12];ref.INTRO=tuple(1+2*k for k in range(12));ref.KINDS=tuple(dict.fromkeys(ref.REGS))
REGS=ref.REGS; INTRO=ref.INTRO
FIELDS=ref.FIELDS+('ordinary_rights','confirmed_train','single_train','expired_train','completion_queries','pair_start_queries','gate_nights','root_gate_checks','root_gate_posterior_ready','root_gate_support_ready')

def write(p,d):base.jwrite(Path(p),d)
def rowstats(s,c,age,before,events,active):
 train=set(c['train']);rr=base.unique_latest([r for r in s['history'] if r[0] in train]);vv=base.consensus(rr);ss=collections.Counter(r[0] for r in rr)
 old={(r[0],r[2]) for r in before['history'] if r[0] in train};now={(r[0],r[2]) for r in rr};diagn=s.get('diagnostic',[]) if active else []
 gate=[d for d in diagn if d.get('stage')=='root_gate'];choice=[d for d in diagn if d.get('stage')=='gate_choice']
 return dict(confirmed_train=len(vv),single_train=sum(v==1 for v in ss.values()),expired_train=len(old-now) if active else 0,completion_queries=sum(d['reason']=='complete' for d in choice),pair_start_queries=sum(d['reason']=='start_pair' for d in choice),gate_nights=int(bool(gate)),root_gate_checks=len(gate),root_gate_posterior_ready=sum(d['posterior']>=.90 for d in gate),root_gate_support_ready=sum(len(d['forms'])>=2 for d in gate),gate_details=gate if active else [])

def summary(worlds):
 arms={};metrics={a:[] for a in ARMS}
 for a in ARMS:
  total=collections.Counter();by=collections.defaultdict(collections.Counter)
  for w in worlds:
   agg=collections.Counter();late=collections.Counter();first={};cost=collections.Counter();last={};freeze_max=0;late_reached=set();late_roots=set();normal_static=collections.Counter();late_gate=collections.Counter()
   for n in w['nights']:
    for rec in n['concepts']:
     k=rec['id'];m=rec['arms'][a];age=n['night']-INTRO[k]+1;g=REGS[k]
     for f in FIELDS:
      agg[f]+=m.get(f,0);by[g][f]+=m.get(f,0)
      if k>=6:late[f]+=m.get(f,0)
      if g!='drift':normal_static[f]+=m.get(f,0)
     cost[k]+=m['ordinary']+m['validation']+m['teacher'];freeze_max=max(freeze_max,m['freeze_age']);last[k]=m
     if k>=6 and m['root_correct']:late_roots.add(k)
     if m['correct']/m['total']>=.85 and k not in first:first[k]=[age,cost[k]]
     if k>=6 and k in first:late_reached.add(k)
     if k>=6 and m['active'] and m['root'] is None:
      late_gate['visits']+=1;late_gate['confirmed_sum']+=m['confirmed_train'];late_gate['single_sum']+=m['single_train']
   total.update(agg)
   last_late=[m for k,m in last.items() if k>=6];last_static=[m for k,m in last.items() if REGS[k]!='drift']
   metrics[a].append(dict(correct=agg['correct'],wrong=agg['wrong'],late_correct=late['correct'],late_wrong=late['wrong'],late_total=late['total'],late_roots_ever=len(late_roots),late_roots_final=sum(m['root_correct'] for m in last_late),late_reached=len(late_reached),late_gate=dict(late_gate),late_expired=late['expired_train'],late_completion_queries=late['completion_queries'],late_cost=late['ordinary']+late['validation']+late['teacher'],ordinary=agg['ordinary'],ordinary_rights=agg['ordinary_rights'],validation=agg['validation'],teacher=agg['teacher'],first_85=first,max_freeze=freeze_max,final_freeze=sum(m['freeze'] for m in last.values()),final_bad=sum(m['brain_bad_entries'] for m in last.values()),normal_correct_final=sum(m['normal_correct'] for m in last_static),normal_total_final=sum(m['normal_total'] for m in last_static),static_old_loss=normal_static['old_loss'],static_old_total=normal_static['old_total']))
  arms[a]=dict(overall=dict(total),regimes={k:dict(v) for k,v in by.items()},life_metrics=metrics[a])
 tests={}
 for metric in ('correct','late_correct','late_roots_final','late_reached'):
  for b in ('control','memory','gate','passive'):
   tests[f'combined_vs_{b}_{metric}']=ref.sign_test([x[metric] for x in metrics['combined']],[x[metric] for x in metrics[b]])
  # Factorial contrasts with independent life as analysis unit. Descriptive, no tuning on exam.
  c,a,b,ab=[np.array([x[metric] for x in metrics[k]]) for k in ('control','memory','gate','combined')]
  for name,v in [('memory',((a-c)+(ab-b))/2),('gate',((b-c)+(ab-a))/2),('interaction',ab-a-b+c)]:
   tests[f'{name}_contrast_{metric}']={'per_life':v.tolist(),'mean':float(v.mean()),'sign_test':ref.sign_test(v,np.zeros_like(v))}
 for a in ARMS:
  o=arms[a]['overall'];ms=metrics[a]
  arms[a]['checks']=dict(no_gap_write=o['gap_admit']==0,replay=o['replay_fail']==0,patch_wrong=o['patch_wrong'],root_error=o['root_error'],lag_error=o['lag_error'],active_bad_entries=o['active_bad_entries'],max_freeze=max(x['max_freeze'] for x in ms),final_bad=sum(x['final_bad'] for x in ms),final_normal_accuracy=sum(x['normal_correct_final'] for x in ms)/max(1,sum(x['normal_total_final'] for x in ms)))
 return dict(arms=arms,paired_tests=tests,diagnostic_only=True,eligible_for_gate_decision=False)

def main(out,n,nights,quick):
 t=time.monotonic();root=Path(__file__).parent;report=dict(version=ID,state='running',config=dict(lives=n,nights=nights,arms=ARMS,intro=INTRO,regimes=REGS,dev_only=quick,source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in root.iterdir() if p.suffix in ('.py','.json')},design='2x2 calendar/epoch memory × gate-completion acquisition; passive reference; identical concept schedule',ordinary_base_cap=48,validation_cap=48,teacher_cap=18),worlds=[],runs=[])
 done=0;planned=n*nights
 try:
  base.emit('LAB_RUN',dict(index=1,total=2,arm='Kanıt birikimi ve doğrulama'));base.emit('LAB_ELI5',dict(text='Aynı yaşamda kanıtları saklamak ile bağımsız doğrulamayı tamamlamanın etkisini ayrı ayrı ölçüyoruz.'))
  with tempfile.TemporaryDirectory(prefix='orman-evidence-') as td:
   for j in range(n):
    seed=(10007930000 if not quick else 10007990000)+j*1009;cs=ref.env_spec(seed);states={a:{} for a in ARMS};last={a:{} for a in ARMS};previous={a:{} for a in ARMS};records=[]
    for night in range(1,nights+1):
     act=ref.scheduled(night);ids=ref.available_concepts(night);frozen={a:dict(states[a]) for a in ARMS};nr=[]
     for k in ids:
      c=cs[k];age=night-c['intro']+1;truth,available,teacher=ref.truth_env(c,night);ar={};match_teacher=0
      for a in ARMS:
       s=states[a].get(k,base.new_state());before=s;prior,transfer_ids=ref.prior_for(frozen[a],k,'full',seed);events=[];replay=True;admit=0;rights=0
       if k in act:
        rights=ref.budget_for(k,night,act)+(match_teacher if a=='passive' else 0)
        kw=dict(soft_freeze=True,coverage=True,queue_focus=True,anchor_mode='anchor_bf',passive=a=='passive',ordinary_budget=rights)
        mod=base if a in ('control','passive') else changed
        if mod is changed:kw.update(evidence_memory=a in ('memory','combined'),gate_focus=a in ('gate','combined'))
        prev_journal=len(s['journal']);s,events=mod.night_step(s,prior,available,teacher,c['train'],c['val'],'sleep' if a=='passive' else 'combined',age,**kw)
        p,o=ref.prediction(s,a,age,age);path=Path(td)/f'{a}-{k}.json';write(path,s);s=json.loads(path.read_text());p2,o2=ref.prediction(s,a,age,age);replay=bool(np.array_equal(p,p2) and np.array_equal(o,o2));assert replay
        last[a][k]=age;states[a][k]=s;admit=sum(q['op']=='admit' for q in s['journal'][prev_journal:])
       elif k in states[a]:
        p,o=ref.prediction(s,a,age,last[a][k]);s=json.loads((Path(td)/f'{a}-{k}.json').read_text());p2,o2=ref.prediction(s,a,age,last[a][k]);replay=bool(np.array_equal(p,p2) and np.array_equal(o,o2));assert replay;states[a][k]=s
       m,previous[a][k]=ref.evaluate(s,truth,c,night,a,last[a].get(k,-100),previous[a].get(k));m.update(ordinary=sum(e['type']=='ordinary' and e['cell'] in c['train'] for e in events),validation=sum(e['type']=='ordinary' and e['cell'] in c['val'] for e in events),teacher=sum(e['type']=='teacher' for e in events),teacher_unknown=sum(e['type']=='teacher' and e['answer'] is None for e in events),teacher_wrong=sum(e['type']=='teacher' and e['answer'] is not None and e['answer']!=truth[e['cell']] for e in events),replay_fail=int(not replay),replay_checked=int(k in states[a]),gap_admit=admit if c['reg']=='delayed' and 4<=age<=ref.gap_end(k) else 0,transfer_ids=transfer_ids,prior=prior.tolist() if k in act else None,active=k in act,ordinary_rights=rights,events=events);m.update(rowstats(s,c,age,before,events,k in act))
       if a=='control':match_teacher=m['teacher']
       ar[a]=m
      nr.append(dict(id=k,arms=ar))
     records.append(dict(night=night,active=sorted(act),concepts=nr));done+=1;base.emit('LAB_PROGRESS',dict(step=done,steps=planned,overall_completed=done,overall_planned=planned,overall_unit='yaşam/gece'))
    report['worlds'].append(dict(seed=seed,concepts=[{**c,'base':c['base'].tolist()} for c in cs],nights=records,final_brain=states));write(out,report)
  base.emit('LAB_RUN',dict(index=2,total=2,arm='Rapor'));report['summary']=summary(report['worlds']);report['state']='complete';report['runs']=[dict(arm='Kanıt birikimi ve doğrulama',status='complete',exact=0,total=0),dict(arm='Rapor',status='complete',exact=0,total=0)]
 except BaseException:
  report['state']='error';report['error']=traceback.format_exc();raise
 finally:report['elapsed_seconds']=time.monotonic()-t;write(out,report)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('mode',nargs='?',default='fresh');p.add_argument('--steps',type=int,default=N);p.add_argument('--nights',type=int,default=NIGHTS);p.add_argument('--output',required=True);p.add_argument('--quick',action='store_true');a=p.parse_args();main(a.output,1 if a.quick else a.steps,14 if a.quick else a.nights,a.quick)
