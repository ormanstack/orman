"""Multi-concept lifetime experiment. Environment/score never enter learner selection."""
import argparse,collections,hashlib,json,math,time,traceback,tempfile
from pathlib import Path
import numpy as np
import life_core as core
import brake_execution as bx
import equivalence as eq
ID='orman-gece-vardiyasi-yuz-geceye-dogru'
N=64; NIGHTS=40
ARMS=('full','passive','sliding','sleep','sleep_budget','no_transfer','shuffled','shield','ungated')
REGS=('clean','delayed','noisy','drift','retention','stack')
INTRO=(1,5,9,13,17,23)
U=eq.full_prior(np.ones((4,3))/12,'balanced')

def write(p,d):core.jwrite(Path(p),d)
def env_spec(seed):
 r=np.random.default_rng(seed);family=(int(r.integers(4)),int(r.integers(3)));out=[]
 # Shared transformations are a property of the synthetic environment, never a learner input.
 for k,reg in enumerate(REGS):
  t,u=family if k!=4 else (int(r.integers(4)),int(r.integers(3)))
  root=int(r.integers(4))*12+t*3+u;base=core.CMAT[root].copy();forms=r.permutation(4).tolist();patch=[]
  bit=int(r.integers(1,4));m=[-1]*4;m[bit]=int(r.integers(2));m2=m.copy();m2[bit]=1-m[bit]
  if reg not in ('clean','drift'):
   patch.append((forms[0],core.MASKS.index(tuple(m)),int(r.integers(1,8)),4 if reg=='delayed' else 3 if reg=='retention' else 6))
   if reg!='noisy':patch.append((forms[0] if reg=='stack' else forms[1],core.MASKS.index(tuple(m2)),int(r.integers(1,8)),7 if reg=='retention' else 11))
  train=[];val=[];exam=[]
  for f in range(4):
   ix=r.permutation(np.flatnonzero(core.F==f)).tolist();train+=ix[:10];val+=ix[10:18];exam+=ix[18:]
  assert len(set(train+val+exam))==96
  out.append(dict(id=k,reg=reg,intro=INTRO[k],seed=int(r.integers(1,2**31)),base=base,patch=patch,forms=forms,train=train,val=val,exam=exam))
 return out

def available_concepts(n):
 return [k for k,i in enumerate(INTRO) if i<=n]
def scheduled(n):
 ids=available_concepts(n);latest=ids[-1];others=[k for k in ids[:-1] if not(k==4 and 7<=n-INTRO[k]+1<=21)]
 active=[latest] if not(latest==4 and 7<=n-INTRO[latest]+1<=21) else []
 # Revisit older concepts, prioritise predefined drift watch near change in environment schedule.
 # Schedule fixed for all arms; does not tell learner the scenario or change label.
 if others:
  focus=[k for k,lo,hi in ((1,9,11),(3,10,15),(4,22,24)) if k in others and lo<=n-INTRO[k]+1<=hi]
  pick=focus[0] if focus else others[(n-1)%len(others)]
  active.append(pick)
 return list(dict.fromkeys(active))

def prior_for(states,k,arm,seed):
 if arm=='no_transfer':return U.copy(),[]
 hist=np.zeros(12);ids=[]
 for j in range(k):
  s=states.get(j)
  if not s or s['root'] is None or len(s['base_forms'])<2 or s.get('freeze_since') is not None:continue
  g=s['root_class'];ids.append(j)
  for h,w in zip(g['members'],g['weights']):hist[h%12]+=w
 if not ids:return U.copy(),[]
 hist/=hist.sum()
 if arm=='shuffled':hist=hist[np.random.default_rng(seed+1234567+k).permutation(12)]
 # Average member transfer scores within classes, then normalize class mass (not multiplicity).
 weights=np.array([np.mean([hist[h%12] for h in g]) for g in eq.GROUPS]);weights/=weights.sum()
 out=.48*U.copy()
 for g,m in zip(eq.GROUPS,weights):
  v=np.array([hist[h%12] for h in g]);v=v/v.sum() if v.sum()>0 else np.ones(len(g))/len(g);out[g]+=.52*m*v
 assert np.isclose(out.sum(),1) and (out>0).all()
 return out,ids

def truth_env(c,n):
 age=n-c['intro']+1
 return core.environment(c['seed'], 'stack' if c['reg']=='clean' else c['reg'],age,c['base'],c['patch'],c['forms'],c['train'],c['val'])

def prediction(s,arm,age,last):
 if arm=='sliding' and age-last>2:return np.full(96,-1,int),np.zeros(96,bool)
 p,o,_=bx.predict(s,arm!='sliding',True);return p,o

def evaluate(s,truth,c,n,arm,last,prev):
 age=n-c['intro']+1;target=core.drift_target(c['base']) if c['reg']=='drift' and age>=11 else c['base'];p,o=prediction(s,arm,age,last);ix=np.array(c['exam']);good=o&(p==truth);bad=o&(p!=truth);normal=truth==target
 root=s['root'];root_ok=root is not None and np.array_equal(core.CMAT[root],target);lag=root is not None and c['reg']=='drift' and age>=11 and np.array_equal(core.CMAT[root],c['base'])
 patch=np.zeros(96,bool);patch_bad=0;patch_cells=0;bad_entries=0
 for q in s['patches']:
  reg=core.region(q);patch[reg]=True;err=int(np.sum((core.CMAT[q['root'],reg]^q['delta'])!=truth[reg]));patch_bad+=err;patch_cells+=len(reg);bad_entries+=bool(err)
 base_entries=int(root is not None);bad_base=int(root is not None and not root_ok)
 stable=np.zeros(96,bool) if prev is None else prev[1]&(prev[0]==prev[2])&(prev[2]==truth)
 def count(x):return int(np.sum(x[ix]))
 d=dict(correct=count(good),wrong=count(bad),total=len(ix),normal_correct=count(good&normal),normal_total=count(normal),exception_correct=count(good&~normal),exception_total=count(~normal),patch_wrong=count(bad&patch),patch_use=count(o&patch),lag_error=count(bad) if lag else 0,root_error=count(bad) if root is not None and not root_ok and not lag else 0,old_loss=count(stable&~good),old_total=count(stable),root_correct=bool(root_ok),root=root,forms=list(s['base_forms']),brain_entries=base_entries+len(s['patches']),brain_bad_entries=bad_base+bad_entries,brain_patch_cells=patch_cells,brain_patch_bad_cells=patch_bad,freeze=s.get('freeze_since') is not None,pending=len(s['pending']),prediction=p[ix].tolist(),accept=o[ix].tolist(),truth=truth[ix].tolist())
 return d,(p,o,truth.copy())

FIELDS=('correct','wrong','total','normal_correct','normal_total','exception_correct','exception_total','patch_wrong','patch_use','lag_error','root_error','old_loss','old_total','ordinary','validation','teacher','teacher_unknown','teacher_wrong','replay_fail','gap_admit','replay_checked')
def sign_test(a,b):
 d=np.array(a)-np.array(b);wins=int(sum(d>0));loss=int(sum(d<0));n=wins+loss
 return dict(wins=wins,losses=loss,ties=len(d)-n,p=sum(math.comb(n,k) for k in range(wins,n+1))/2**n if n else 1.,mean_difference=float(d.mean()) if len(d) else 0.)
def summary(lives):
 result={};life_stats={a:[] for a in ARMS}
 for a in ARMS:
  by={r:collections.Counter() for r in REGS};overall=collections.Counter();slopes=[];lat=[];calls=[]
  for w in lives:
   agg=collections.Counter();reg={r:collections.Counter() for r in REGS};brain=[];brain_counts=[];first={};cost=collections.Counter();tc=collections.Counter();ret=[];early_gap=0
   for n in w['nights']:
    entries=bad=0
    for rec in n['concepts']:
     k=rec['id'];m=rec['arms'][a];g=REGS[k];age=n['night']-INTRO[k]+1
     for f in FIELDS:agg[f]+=m.get(f,0);reg[g][f]+=m.get(f,0)
     entries+=m['brain_entries'];bad+=m['brain_bad_entries'];cost[k]+=m['ordinary']+m['validation'];tc[k]+=m['teacher']
     if k not in first and m['correct']/m['total']>=.85:first[k]=(age,cost[k],tc[k])
     if g=='retention' and age>=22:ret.append(m['correct']/m['total'])
     if g=='delayed' and 9<=age<=11:early_gap+=m['exception_correct']
    brain.append(bad/max(1,entries));brain_counts.append(bad)
   slopes.append(float(np.polyfit(np.arange(len(brain)),brain,1)[0]) if len(brain)>1 else 0.)
   late=[first.get(k,(len(w['nights'])-INTRO[k]+2,cost[k],tc[k])) for k in (3,4,5) if INTRO[k]<=len(w['nights'])]
   lat.append([list(x) for x in late]);calls.append(sum(x[2] for x in late))
   stat=dict(correct=agg['correct'],retention=float(np.mean(ret)) if ret else 0.,gap=reg['delayed']['exception_correct'],early_gap=early_gap,noisy_correct=reg['noisy']['correct'],noisy_wrong=reg['noisy']['wrong'],late_time=sum(x[0] for x in late),late_cost=sum(x[1] for x in late),late_teacher=sum(x[2] for x in late),late_reached=sum(k in first for k in (3,4,5)),slope=slopes[-1],bad_entry_count_final=brain_counts[-1],bad_entry_count_slope=float(np.polyfit(np.arange(len(brain_counts)),brain_counts,1)[0]) if len(brain_counts)>1 else 0.,first_85={str(k):list(v) for k,v in first.items()});life_stats[a].append(stat)
   overall.update(agg)
   for r in REGS:by[r].update(reg[r])
  drift_activity={str(active):{f:sum(rec['arms'][a][f] for w in lives for n in w['nights'] for rec in n['concepts'] if rec['id']==3 and rec['arms'][a]['active']==active) for f in ('lag_error','root_error','correct','wrong','total')} for active in (False,True)}
  result[a]=dict(drift_activity=drift_activity,overall=dict(overall),regimes={r:dict(v) for r,v in by.items()},brain_bad_rate_slope_mean=float(np.mean(slopes)) if slopes else 0.,life_metrics=life_stats[a])
 tests={}
 for b,metric,direction in [('passive','correct',1),('sliding','retention',1),('sleep','gap',1),('sleep_budget','gap',1),('sleep_budget','early_gap',1),('no_transfer','late_time',-1),('shuffled','late_time',-1),('no_transfer','late_cost',-1),('shuffled','late_cost',-1),('no_transfer','late_teacher',-1),('shuffled','late_teacher',-1),('shield','correct',1)]:
  key=b+'_'+metric;tests[key]=sign_test([direction*x[metric] for x in life_stats['full']],[direction*x[metric] for x in life_stats[b]])
 tests['active_matched_no_teacher']=sign_test([x['correct'] for x in life_stats['sleep_budget']],[x['correct'] for x in life_stats['passive']])
 running=0.
 for rank,k in enumerate(sorted(tests,key=lambda k:tests[k]['p'])):
  running=max(running,min(1.,tests[k]['p']*(len(tests)-rank)));tests[k]['holm_p']=running
 f=result['full'];o=f['overall'];static={k:sum(f['regimes'][r].get(k,0) for r in REGS if r!='drift') for k in ('old_loss','old_total')};noisy=f['regimes']['noisy'];sleep=result['sleep']['regimes']['noisy'];extra=result['sleep_budget']['regimes']['noisy']
 last_normal=[m for w in lives for rec in w['nights'][-1]['concepts'] if REGS[rec['id']]!='drift' for m in [rec['arms']['full']]]
 gates=dict(final_normal_coverage=sum(m['normal_correct'] for m in last_normal)/max(1,sum(m['normal_total'] for m in last_normal))>=.95,memory=static['old_loss']/max(1,static['old_total'])<.005,patch_safety=o.get('patch_wrong',0)/max(1,o.get('patch_use',0))<.01 and o.get('patch_use',0)>0,transition_safety=(o.get('lag_error',0)+o.get('root_error',0))/max(1,f['regimes']['drift'].get('total',0))<.01,serialization=o.get('replay_fail',0)==0 and o.get('replay_checked',0)>0,no_gap_write=o.get('gap_admit',0)==0,brain_stability=f['brain_bad_rate_slope_mean']<=0,negative_control=result['ungated']['brain_bad_rate_slope_mean']>0,noise_nonharm=noisy.get('correct',0)>=max(sleep.get('correct',0),extra.get('correct',0)) and noisy.get('wrong',0)<=min(sleep.get('wrong',0),extra.get('wrong',0)) and noisy.get('teacher_wrong',0)>0,active=tests['passive_correct']['holm_p']<.05 and tests['active_matched_no_teacher']['holm_p']<.05,retention=tests['sliding_retention']['holm_p']<.05,dream=tests['sleep_budget_gap']['holm_p']<.05 and tests['sleep_budget_early_gap']['holm_p']<.05,transfer=all(tests[k]['holm_p']<.05 for k in ('no_transfer_late_time','shuffled_late_time','no_transfer_late_teacher','shuffled_late_teacher')),patch_learning=tests['shield_correct']['holm_p']<.05)
 return dict(arms=result,paired_tests=tests,gates=gates)

def main(out,n,nights,quick):
 start=time.monotonic();done=0;planned=n*nights;root=Path(__file__).parent
 report=dict(version=ID,state='running',config=dict(lives=n,nights=nights,arms=ARMS,regimes=REGS,intro=INTRO,dev_only=quick,source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in root.iterdir() if p.suffix in ('.py','.json')},class_members=eq.GROUPS,domain_sha256=eq.DOMAIN_HASH),worlds=[],runs=[])
 try:
  core.emit('LAB_RUN',dict(index=1,total=2,arm='Çok kavramlı yaşamlar'));core.emit('LAB_ELI5',dict(text='Orman önceki gecelerde gerçekten öğrendiği bilgilerle yeni kavramları öğrenmeyi araştırıyor.'))
  with tempfile.TemporaryDirectory(prefix='orman-life-') as td:
   for j in range(n):
    seed=(9876100000 if not quick else 9876990000)+j*1009;cs=env_spec(seed);states={a:{} for a in ARMS};last={a:{} for a in ARMS};previous={a:{} for a in ARMS};records=[]
    for night in range(1,nights+1):
     act=set(scheduled(night));ids=available_concepts(night);frozen={a:{k:v for k,v in states[a].items() if a!='sliding' or night-INTRO[k]+1-last[a].get(k,-100)<=2} for a in ARMS};nr=[]
     for k in ids:
      c=cs[k];age=night-c['intro']+1;truth,available,teacher=truth_env(c,night);ar={};match_teacher=0
      for a in ARMS:
       s=states[a].get(k,core.new_state());before=s;prior,transfer_ids=prior_for(frozen[a],k,a,seed);events=[];replay=True;admit=0
       if k in act:
        # Sliding control retains only last two nights' observations before new evidence; no persistent grants/patch stack.
        if a=='sliding':
         s=core.new_state();s['history']=[r for r in before['history'] if age-r[3]//1000<=2];s['teacher']=[r for r in before['teacher'] if age-r[0]<=2]
        kw=dict(soft_freeze=a!='sliding',coverage=True,queue_focus=True,anchor_mode='anchor_bf' if a!='sliding' else None,passive=a=='passive',allow_patches=a!='shield',ungated=a=='ungated',ordinary_budget=24+match_teacher if a in ('passive','sleep_budget') else 24)
        arm='sleep' if a in ('passive','sleep','sleep_budget') else 'combined'
        prev_journal=len(s['journal']);s,events=core.night_step(s,prior,available,teacher,c['train'],c['val'],arm,age,**kw)
        path=Path(td)/f'{a}-{k}.json';p,o=prediction(s,a,age,age);write(path,s);s=json.loads(path.read_text());p2,o2=prediction(s,a,age,age);replay=bool(np.array_equal(p,p2) and np.array_equal(o,o2));assert replay
        last[a][k]=age;admit=sum(q['op'] in ('admit','unsafe_admit') for q in s['journal'][prev_journal:]);states[a][k]=s
       elif k in states[a]:
        p,o=prediction(s,a,age,last[a][k]);s=json.loads((Path(td)/f'{a}-{k}.json').read_text());p2,o2=prediction(s,a,age,last[a][k]);replay=bool(np.array_equal(p,p2) and np.array_equal(o,o2));assert replay;states[a][k]=s
       m,previous[a][k]=evaluate(s,truth,c,night,a,last[a].get(k,-100),previous[a].get(k));m.update(ordinary=sum(e['type']=='ordinary' and e['cell'] in c['train'] for e in events),validation=sum(e['type']=='ordinary' and e['cell'] in c['val'] for e in events),teacher=sum(e['type']=='teacher' for e in events),teacher_unknown=sum(e['type']=='teacher' and e['answer'] is None for e in events),teacher_wrong=sum(e['type']=='teacher' and e['answer'] is not None and e['answer']!=truth[e['cell']] for e in events),replay_fail=int(not replay),replay_checked=int(k in states[a]),gap_admit=admit if c['reg']=='delayed' and 4<=age<=8 else 0,transfer_ids=transfer_ids,prior=prior.tolist() if k in act else None,active=k in act,events=events)
       if a=='full':match_teacher=m['teacher']
       ar[a]=m
      nr.append(dict(id=k,arms=ar))
     records.append(dict(night=night,active=sorted(act),concepts=nr));done+=1;core.emit('LAB_PROGRESS',dict(step=done,steps=planned,overall_completed=done,overall_planned=planned,overall_unit='yaşam/gece'))
    report['worlds'].append(dict(seed=seed,concepts=[{**c,'base':c['base'].tolist()} for c in cs],nights=records,final_brain=states))
    if (j+1)%8==0:write(out,report)
  core.emit('LAB_RUN',dict(index=2,total=2,arm='Rapor'));report['summary']=summary(report['worlds']);report['summary']['eligible_for_gate_decision']=bool(not quick and n>=64 and nights==40);report['state']='complete';report['runs']=[dict(arm='Çok kavramlı yaşamlar',status='complete',exact=0,total=0),dict(arm='Rapor',status='complete',exact=0,total=0)]
 except BaseException:
  report['state']='error';report['error']=traceback.format_exc();raise
 finally:report['elapsed_seconds']=time.monotonic()-start;write(out,report)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('mode',nargs='?',default='fresh');p.add_argument('--steps',type=int,default=N);p.add_argument('--nights',type=int,default=NIGHTS);p.add_argument('--output',required=True);p.add_argument('--quick',action='store_true');a=p.parse_args();main(a.output,1 if a.quick else a.steps,5 if a.quick else a.nights,a.quick)
