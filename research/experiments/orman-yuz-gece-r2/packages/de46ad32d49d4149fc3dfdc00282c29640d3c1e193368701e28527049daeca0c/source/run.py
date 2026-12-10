"""Multi-concept lifetime experiment. Environment/score never enter learner selection."""
import argparse,collections,hashlib,json,math,time,traceback,tempfile
from pathlib import Path
import numpy as np
import life_core as core
import brake_execution as bx
import equivalence as eq
import lifetime_policy as changed
import r2_diagnostics as audit
import resource, sys
ID='orman-yuz-gece-r2'
N=32; NIGHTS=100
ARMS=('full','passive','sliding','sleep','sleep_budget','no_transfer','shuffled','shield','ungated')
REGS=('clean','delayed','noisy','drift','retention','stack','clean','delayed','noisy','drift','retention','stack','delayed','noisy','clean','delayed')
INTRO=tuple(1+5*k for k in range(len(REGS)))
KINDS=tuple(dict.fromkeys(REGS))
U=eq.full_prior(np.ones((4,3))/12,'balanced')

def write(p,d):core.jwrite(Path(p),d)
def env_spec(seed):
 r=np.random.default_rng(seed);family=(int(r.integers(4)),int(r.integers(3)));out=[]
 # Shared transformations are a property of the synthetic environment, never a learner input.
 for k,reg in enumerate(REGS):
  t,u=family if reg!='retention' else (int(r.integers(4)),int(r.integers(3)))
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
 ids=available_concepts(n)
 eligible=[k for k in ids if not(REGS[k]=='retention' and 7<=n-INTRO[k]+1<=21)]
 if not eligible:return []
 latest=eligible[-1]
 urgent=[k for k in eligible if (REGS[k]=='drift' and 9<=n-INTRO[k]+1<=15) or (REGS[k]=='delayed' and gap_end(k)<n-INTRO[k]+1<=gap_end(k)+3) or (REGS[k]=='retention' and 22<=n-INTRO[k]+1<=24)]
 rest=[k for k in eligible if k!=latest and k not in urgent]
 # Common scenario schedule; no regime or gold passed into inference.
 rotated=rest[(n-1)%len(rest):]+rest[:(n-1)%len(rest)] if rest else []
 return list(dict.fromkeys(urgent+[latest]+rotated))[:3]
def gap_end(k):return 14 if k in (7,12,15) else 8
def budget_for(k,night,act):
 age=night-INTRO[k]+1
 if k>=6 and age<=3:return 3
 return 16 if len(act)>=3 else 24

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
 truth,available,teacher=core.environment(c['seed'], 'stack' if c['reg']=='clean' else c['reg'],age,c['base'],c['patch'],c['forms'],c['train'],c['val'])
 if c['reg']=='delayed' and 4<=age<=gap_end(c['id']):available={q:v for q,v in available.items() if q[0] in c['train'] and q[1]==q[0]%core.NS}
 return truth,available,teacher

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
 active_base=int(root is not None and np.any(o & ~patch));active_bad_base=int(active_base and not root_ok)
 active_patches=active_bad_patches=0
 for q in s['patches']:
  rr=core.region(q); rr=rr[o[rr]]
  if len(rr):
   active_patches+=1;active_bad_patches+=int(np.any((core.CMAT[q['root'],rr]^q['delta'])!=truth[rr]))
 active_entries=active_base+active_patches;active_bad=active_bad_base+active_bad_patches
 stable=np.zeros(96,bool) if prev is None else prev[1]&(prev[0]==prev[2])&(prev[2]==truth)
 def count(x):return int(np.sum(x[ix]))
 d=dict(correct=count(good),wrong=count(bad),total=len(ix),normal_correct=count(good&normal),normal_total=count(normal),exception_correct=count(good&~normal),exception_total=count(~normal),patch_wrong=count(bad&patch),patch_use=count(o&patch),lag_error=count(bad) if lag else 0,root_error=count(bad) if root is not None and not root_ok and not lag else 0,old_loss=count(stable&~good),old_total=count(stable),root_correct=bool(root_ok),root=root,forms=list(s['base_forms']),brain_entries=base_entries+len(s['patches']),brain_bad_entries=bad_base+bad_entries,active_entries=active_entries,active_bad_entries=active_bad,inactive_entries=base_entries+len(s['patches'])-active_entries,freeze_age=(age-s['freeze_since']+1 if s.get('freeze_since') is not None else 0),brain_patch_cells=patch_cells,brain_patch_bad_cells=patch_bad,freeze=s.get('freeze_since') is not None,pending=len(s['pending']),prediction=p[ix].tolist(),accept=o[ix].tolist(),truth=truth[ix].tolist())
 return d,(p,o,truth.copy())

FIELDS=('correct','wrong','total','normal_correct','normal_total','exception_correct','exception_total','patch_wrong','patch_use','lag_error','root_error','old_loss','old_total','ordinary','validation','teacher','teacher_unknown','teacher_wrong','replay_fail','gap_admit','replay_checked','active_entries','active_bad_entries','inactive_entries')
def sign_test(a,b):
 d=np.array(a)-np.array(b);wins=int(sum(d>0));loss=int(sum(d<0));n=wins+loss
 return dict(wins=wins,losses=loss,ties=len(d)-n,p=sum(math.comb(n,k) for k in range(wins,n+1))/2**n if n else 1.,mean_difference=float(d.mean()) if len(d) else 0.)
def summary(lives):
 result={};stats={a:[] for a in ARMS}
 for a in ARMS:
  by={r:collections.Counter() for r in KINDS};overall=collections.Counter()
  for w in lives:
   agg=collections.Counter();reg={r:collections.Counter() for r in KINDS};first={};cost=collections.Counter();tc=collections.Counter();ret=[];early_gap=0;long_gap=0;long_early=0;short_gap=0;active_slope=[];raw_slope=[];maxfreeze=0;active_bad_n=0;last_bad=0;last_freeze=0;late_normal=[]
   for n in w['nights']:
    entries=bad=ae=ab=0;freeze=0
    for rec in n['concepts']:
     k=rec['id'];m=rec['arms'][a];g=REGS[k];age=n['night']-INTRO[k]+1
     for f in FIELDS:agg[f]+=m.get(f,0);reg[g][f]+=m.get(f,0)
     entries+=m['brain_entries'];bad+=m['brain_bad_entries'];ae+=m['active_entries'];ab+=m['active_bad_entries'];freeze+=int(m['freeze']);maxfreeze=max(maxfreeze,m['freeze_age']);cost[k]+=m['ordinary']+m['validation'];tc[k]+=m['teacher']
     if k not in first and m['correct']/m['total']>=.85:first[k]=(age,cost[k],tc[k])
     if g=='retention' and age>=22:ret.append(m['correct']/m['total'])
     if g=='delayed':
      if k in (7,12,15):
       long_gap+=m['exception_correct']
       if gap_end(k)<age<=gap_end(k)+3:long_early+=m['exception_correct']
      else:short_gap+=m['exception_correct']
      if gap_end(k)<age<=gap_end(k)+3:early_gap+=m['exception_correct']
    active_slope.append(ab/max(1,ae));raw_slope.append(bad/max(1,entries));active_bad_n+=ab;last_bad=bad;last_freeze=freeze
   late=[first.get(k,(len(w['nights'])-INTRO[k]+2,cost[k],tc[k])) for k in range(6,len(REGS)) if INTRO[k]<=len(w['nights'])]
   slope=lambda x:float(np.polyfit(np.arange(len(x)),x,1)[0]) if len(x)>1 else 0.
   stat=dict(correct=agg['correct'],retention=float(np.mean(ret)) if ret else 0.,gap=reg['delayed']['exception_correct'],long_gap=long_gap,long_early=long_early,short_gap=short_gap,early_gap=early_gap,noisy_correct=reg['noisy']['correct'],noisy_wrong=reg['noisy']['wrong'],late_time=sum(x[0] for x in late),late_cost=sum(x[1] for x in late),late_teacher=sum(x[2] for x in late),late_reached=sum(k in first for k in range(6,len(REGS))),slope=slope(active_slope),raw_slope=slope(raw_slope),active_bad_record_nights=active_bad_n,bad_entry_count_final=last_bad,final_freeze=last_freeze,max_freeze_age=maxfreeze,first_85={str(k):list(v) for k,v in first.items()});stats[a].append(stat)
   overall.update(agg)
   for r in KINDS:by[r].update(reg[r])
  result[a]=dict(overall=dict(overall),regimes={r:dict(v) for r,v in by.items()},brain_active_bad_rate_slope_mean=float(np.mean([x['slope'] for x in stats[a]])),brain_raw_bad_rate_slope_mean=float(np.mean([x['raw_slope'] for x in stats[a]])),life_metrics=stats[a])
 tests={}
 for b,metric,direction in [('passive','correct',1),('sliding','retention',1),('sleep','gap',1),('sleep_budget','long_gap',1),('sleep_budget','long_early',1),('no_transfer','late_time',-1),('shuffled','late_time',-1),('no_transfer','late_cost',-1),('shuffled','late_cost',-1),('no_transfer','late_teacher',-1),('shuffled','late_teacher',-1),('shield','correct',1)]:
  tests[b+'_'+metric]=sign_test([direction*x[metric] for x in stats['full']],[direction*x[metric] for x in stats[b]])
 tests['active_matched_no_teacher']=sign_test([x['correct'] for x in stats['sleep_budget']],[x['correct'] for x in stats['passive']])
 # Read-only common-prefix probes: identical observations, different actual learned priors.
 for b in ('no_transfer','shuffled'):
  for kobs in (2,4,6,8,12):
   def avg(w,a):
    vals=[p['arms'][a][str(kobs)]['true_mass'] for p in w.get('probes',[]) if str(kobs) in p['arms'][a]]
    return float(np.mean(vals)) if vals else 0.
   tests[f'{b}_prefix_{kobs}']=sign_test([avg(w,'full') for w in lives],[avg(w,b) for w in lives])
 running=0.
 for rank,k in enumerate(sorted(tests,key=lambda k:tests[k]['p'])):
  running=max(running,min(1.,tests[k]['p']*(len(tests)-rank)));tests[k]['holm_p']=running
 f=result['full'];o=f['overall'];static={k:sum(f['regimes'][r].get(k,0) for r in KINDS if r!='drift') for k in ('old_loss','old_total')};noisy=f['regimes']['noisy'];sl=result['sleep']['regimes']['noisy'];extra=result['sleep_budget']['regimes']['noisy']
 last=[rec['arms']['full'] for w in lives for rec in w['nights'][-1]['concepts'] if REGS[rec['id']]!='drift'];fs=stats['full']
 safety=dict(final_normal_coverage=sum(m['normal_correct'] for m in last)/max(1,sum(m['normal_total'] for m in last))>=.95,memory=static['old_loss']/max(1,static['old_total'])<.005,patch_safety=o.get('patch_wrong',0)/max(1,o.get('patch_use',0))<.01 and o.get('patch_use',0)>0,transition_safety=(o.get('lag_error',0)+o.get('root_error',0))/max(1,f['regimes']['drift'].get('total',0))<.01,serialization=o.get('replay_fail',0)==0 and o.get('replay_checked',0)>0,no_gap_write=o.get('gap_admit',0)==0,active_brain_stability=f['brain_active_bad_rate_slope_mean']<=0,freeze_resolution=all(x['final_freeze']==0 and x['bad_entry_count_final']==0 and x['max_freeze_age']<=8 for x in fs),negative_control=result['ungated']['brain_active_bad_rate_slope_mean']>0,noise_nonharm=noisy.get('correct',0)>=max(sl.get('correct',0),extra.get('correct',0)) and noisy.get('wrong',0)<=min(sl.get('wrong',0),extra.get('wrong',0)) and noisy.get('teacher_wrong',0)>0)
 research=dict(active=tests['passive_correct']['holm_p']<.05 and tests['active_matched_no_teacher']['holm_p']<.05,retention=tests['sliding_retention']['holm_p']<.05,dream=tests['sleep_budget_long_gap']['holm_p']<.05 and tests['sleep_budget_long_early']['holm_p']<.05,transfer=all(tests[k]['holm_p']<.05 for k in ('no_transfer_late_time','shuffled_late_time','no_transfer_late_teacher','shuffled_late_teacher')),early_transfer=all(tests[f'{b}_prefix_6']['holm_p']<.05 for b in ('no_transfer','shuffled')),patch_learning=tests['shield_correct']['holm_p']<.05)
 return dict(arms=result,paired_tests=tests,safety_gates=safety,research_hypotheses=research,gates={**safety,**research})

def prefix_probe(c,night,truth,available,frozen,seed):
 # Evaluator-only diagnostic: fixed independent-source order, never fed to learner.
 k=c['id'];keys=sorted(q for q in available if q[0] in c['train']);r=np.random.default_rng(seed+34567+k);keys=[keys[i] for i in r.permutation(len(keys))[:12]];rows=[available[q] for q in keys];correct_ids=np.flatnonzero(np.all(core.CMAT==c['base'],axis=1));rep=eq.REP[int(correct_ids[0])];ix=np.array(c['exam']);ar={}
 for arm in ('full','no_transfer','shuffled'):
  prior,ids=prior_for(frozen[arm],k,arm,seed);z={}
  for n in (2,4,6,8,12):
   if len(rows)<n:continue
   a=eq.infer(rows[:n],prior,'two');pred=a['prob'].argmax(axis=1);z[str(n)]=dict(true_mass=float(a['root'][rep]),ungated_accuracy=float(np.mean(pred[ix]==truth[ix])),confidence=float(a['prob'][ix].max(axis=1).mean()))
  ar[arm]=z
 return dict(concept=k,night=night,rows=rows,arms=ar,source_ids={arm:prior_for(frozen[arm],k,arm,seed)[1] for arm in ar})

def exit_summary(lives,legacy):
 audits={};metrics={a:[] for a in ARMS}
 for a in ARMS:
  for w in lives:
   c=collections.Counter();episodes=[];final={};open_eps={};bad_nightly=[]
   for n in w['nights']:
    bad_nightly.append(sum(rec['arms'][a]['active_bad_entries'] for rec in n['concepts']))
    for rec in n['concepts']:
     k=rec['id'];m=rec['arms'][a];final[k]=m;c.update(m['audit']);c['cost']+=m['interaction_cost'];c['unspent']+=m['matched_unspent'];c['entitlement']+=m['matched_entitlement'] or 0
     if m['matched_entitlement'] is not None:
      c['matched_visits']+=1;c['matched_exact_visits']+=int(m['matched_unspent']==0)
     if m['freeze_episode_closed']:episodes.append(dict(concept=k,**m['freeze_episode_closed']))
     if m['freeze_episode_open']:open_eps[k]=m['freeze_episode_open']
     else:open_eps.pop(k,None)
   episodes.extend(dict(concept=k,**v,censored=True) for k,v in open_eps.items())
   c['late_roots_final']=sum(m['root_correct'] for k,m in final.items() if k>=6)
   c['final_active_bad']=sum(m['active_bad_entries'] for m in final.values())
   c['final_raw_bad']=sum(m['brain_bad_entries'] for m in final.values())
   metrics[a].append(dict(counts=dict(c),episodes=episodes,active_bad_count_slope=float(np.polyfit(np.arange(len(bad_nightly)),bad_nightly,1)[0]) if len(bad_nightly)>1 else 0.))
  total=collections.Counter()
  for x in metrics[a]:total.update(x['counts'])
  audits[a]=dict(totals=dict(total),lives=metrics[a])
 f=audits['full']['totals'];o=legacy['arms']['full']['overall'];sg=legacy['safety_gates'];old=legacy['paired_tests'];fs=legacy['arms']['full']['life_metrics']
 root_n=f.get('root_admit',0);patch_n=f.get('patch_admit',0)
 root_precision=1-f.get('root_admit_wrong',0)/max(1,root_n);patch_precision=1-f.get('patch_admit_wrong',0)/max(1,patch_n)
 active=sign_test([x['correct'] for x in fs],[x['correct'] for x in legacy['arms']['passive']['life_metrics']])
 late=sign_test([x['counts']['late_roots_final'] for x in metrics['full']],[x['counts']['late_roots_final'] for x in metrics['passive']])
 # Holm within the two primary active efficiency tests.
 order=sorted([active,late],key=lambda t:t['p']);order[0]['holm_p']=min(1,2*order[0]['p']);order[1]['holm_p']=max(order[0]['holm_p'],order[1]['p'])
 stuck=[e for x in metrics['full'] for e in x['episodes'] if e['censored'] and e['observations']>=24 and e['visits']>=3]
 long_sampled=[e for x in metrics['full'] for e in x['episodes'] if e['duration']>8 and e['observations']>=24 and e['visits']>=3]
 # Predeclared descriptive teacher safety margin, paired life bootstrap (one-sided 95% lower bound).
 noisy_diff=np.array([x['noisy_correct']-y['noisy_correct'] for x,y in zip(fs,legacy['arms']['sleep']['life_metrics'])],float)
 wrong_diff=np.array([y['noisy_wrong']-x['noisy_wrong'] for x,y in zip(fs,legacy['arms']['sleep']['life_metrics'])],float)
 noisy_n=legacy['arms']['full']['regimes'].get('noisy',{}).get('total',0)/max(1,len(lives));rng=np.random.default_rng(20261210)
 ix=rng.integers(len(lives),size=(10000,len(lives))) if lives else np.zeros((1,0),int)
 lower=lambda d:float(np.quantile(d[ix].mean(axis=1)/max(1,noisy_n),.05)) if len(d) else -1.
 teacher_bounds={'correct_lower':lower(noisy_diff),'wrong_nonincrease_lower':lower(wrong_diff),'margin':.01}
 # Budget rights equal per concept-night; actual shortfall reported, strict result only if comparator spends at least 99% of entitlement.
 match={a:1-audits[a]['totals'].get('unspent',0)/max(1,audits[a]['totals'].get('entitlement',0)) for a in ('passive','sleep_budget')}
 min_match={a:min((1-x['counts'].get('unspent',0)/max(1,x['counts'].get('entitlement',0)) for x in metrics[a]),default=0.) for a in match}
 # Wrong-root admission rate, separately from posterior accuracy, across the matched learning arms.
 root_bad_rate={a:audits[a]['totals'].get('root_admit_wrong',0)/max(1,audits[a]['totals'].get('root_admit',0)) for a in ('full','no_transfer','shuffled')}
 count_slope=float(np.mean([x['active_bad_count_slope'] for x in metrics['full']])) if lives else 0.
 # Report the experimental timing asymmetry rather than hiding it in equal costs.
 tail_fraction={a:audits[a]['totals'].get('budget_fill',0)/max(1,audits[a]['totals'].get('cost',0)) for a in match}
 gates=dict(epistemic=bool(sg['memory'] and sg['active_brain_stability'] and count_slope<=0 and sg['patch_safety'] and f.get('final_active_bad',0)==0 and root_n>0 and patch_n>0 and root_precision>=.99 and patch_precision>=.99),adaptation=bool(sg['transition_safety'] and not stuck and not long_sampled and o.get('lag_error',0)==0),active_efficiency=bool(active['holm_p']<.05 and late['holm_p']<.05 and min_match['passive']>=.99),safe_transfer_teacher=bool(legacy['research_hypotheses']['early_transfer'] and root_precision>=.99 and root_bad_rate['full']<=min(root_bad_rate['no_transfer'],root_bad_rate['shuffled'])+.01 and teacher_bounds['correct_lower']>=-.01 and teacher_bounds['wrong_nonincrease_lower']>=-.01 and o.get('teacher_wrong',0)>0),engineering=bool(sg['serialization'] and f.get('queue_overflow',0)==0 and sg['no_gap_write']))
 return dict(gates=gates,all_measured_gates_pass=all(gates.values()),resource_review_required=True,root_admission_precision=root_precision,patch_admission_precision=patch_precision,paired_primary={'overall':active,'late_roots':late},matched_spend_fraction=match,minimum_life_matched_spend_fraction=min_match,matched_tail_fraction=tail_fraction,active_bad_count_slope=count_slope,root_wrong_admission_rates=root_bad_rate,teacher_noninferiority=teacher_bounds,well_sampled_open_freezes=stuck,well_sampled_long_freezes=long_sampled,diagnostics=audits,limits='Matched entitlement, unused validation allocation is queried after root/patch admission; same-night admission opportunity not identical. Freeze threshold 24 environment observations and 3 visits; duration >8 nights flagged. Resource trend requires manual review. Synthetic only.')

def main(out,n,nights,quick):
 start=time.monotonic();done=0;planned=n*nights;root=Path(__file__).parent
 report=dict(version=ID,state='running',config=dict(protocol='completion selector, natural full, matched per concept-night entitlement with validation-first remainder',lives=n,nights=nights,arms=ARMS,regimes=REGS,intro=INTRO,dev_only=quick,ordinary_nightly_cap=48,validation_nightly_cap=48,teacher_nightly_cap=18,late_scarcity_first_ages=3,late_scarcity_ordinary_budget=3,long_gap_concepts=[7,12,15],freeze_age_gate=8,source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in root.iterdir() if p.suffix in ('.py','.json')},class_members=eq.GROUPS,domain_sha256=eq.DOMAIN_HASH),worlds=[],runs=[])
 try:
  core.emit('LAB_RUN',dict(index=1,total=2,arm='Çok kavramlı yaşamlar'));core.emit('LAB_ELI5',dict(text='Orman önceki gecelerde gerçekten öğrendiği bilgilerle yeni kavramları öğrenmeyi araştırıyor.'))
  with tempfile.TemporaryDirectory(prefix='orman-life-') as td:
   for j in range(n):
    seed=(10006100000 if not quick and n>=32 and nights==100 else 10006990000)+j*1009;cs=env_spec(seed);states={a:{} for a in ARMS};last={a:{} for a in ARMS};previous={a:{} for a in ARMS};records=[];probes=[];tracks={a:{} for a in ARMS};life_start=time.monotonic()
    for night in range(1,nights+1):
     act=scheduled(night);ids=available_concepts(night);frozen={a:{k:v for k,v in states[a].items() if a!='sliding' or night-INTRO[k]+1-last[a].get(k,-100)<=2} for a in ARMS};nr=[]
     for k in ids:
      c=cs[k];age=night-c['intro']+1;truth,available,teacher=truth_env(c,night);ar={};match_total=0;match_teacher=0;match_ordinary=0
      if age==1 and k>=6:probes.append(prefix_probe(c,night,truth,available,frozen,seed))
      for a in ARMS:
       s=states[a].get(k,core.new_state());before=s;prior,transfer_ids=prior_for(frozen[a],k,a,seed);events=[];replay=True;admit=0
       if k in act:
        # Sliding control retains only last two nights' observations before new evidence; no persistent grants/patch stack.
        if a=='sliding':
         s=core.new_state();s['history']=[r for r in before['history'] if age-r[3]//1000<=2];s['teacher']=[r for r in before['teacher'] if age-r[0]<=2]
        kw=dict(soft_freeze=a!='sliding',coverage=True,queue_focus=True,anchor_mode='anchor_bf' if a!='sliding' else None,passive=a=='passive',allow_patches=a!='shield',ungated=a=='ungated',ordinary_budget=budget_for(k,night,act))
        arm='sleep' if a in ('passive','sleep','sleep_budget') else 'combined'
        if a in ('passive','sleep_budget'):
         kw['ordinary_budget']=min(match_total,match_ordinary+match_teacher)
         kw['total_budget']=match_total
        kw['gate_focus']=a!='passive'
        prev_journal=len(s['journal']);s,events=changed.night_step(s,prior,available,teacher,c['train'],c['val'],arm,age,**kw)
        path=Path(td)/f'{a}-{k}.json';p,o=prediction(s,a,age,age);write(path,s);s=json.loads(path.read_text());p2,o2=prediction(s,a,age,age);replay=bool(np.array_equal(p,p2) and np.array_equal(o,o2));assert replay
        last[a][k]=age;admit=sum(q['op'] in ('admit','unsafe_admit') for q in s['journal'][prev_journal:]);states[a][k]=s
       elif k in states[a]:
        p,o=prediction(s,a,age,last[a][k]);s=json.loads((Path(td)/f'{a}-{k}.json').read_text());p2,o2=prediction(s,a,age,last[a][k]);replay=bool(np.array_equal(p,p2) and np.array_equal(o,o2));assert replay;states[a][k]=s
       m,previous[a][k]=evaluate(s,truth,c,night,a,last[a].get(k,-100),previous[a].get(k));m.update(ordinary=sum(e['type']=='ordinary' and e['cell'] in c['train'] for e in events),validation=sum(e['type']=='ordinary' and e['cell'] in c['val'] for e in events),teacher=sum(e['type']=='teacher' for e in events),teacher_unknown=sum(e['type']=='teacher' and e['answer'] is None for e in events),teacher_wrong=sum(e['type']=='teacher' and e['answer'] is not None and e['answer']!=truth[e['cell']] for e in events),replay_fail=int(not replay),replay_checked=int(k in states[a]),gap_admit=admit if c['reg']=='delayed' and 4<=age<=gap_end(k) else 0,transfer_ids=transfer_ids,prior=prior.tolist() if k in act else None,active=k in act,ordinary_rights=(kw['ordinary_budget'] if k in act else 0),events=events)
       m.update(audit.inspect(before,s,c,truth,available,events,age,tracks[a].setdefault(k,{}),k in act))
       m['interaction_cost']=len(events)
       if a=='full':match_teacher=m['teacher'];match_total=len(events);match_ordinary=m['ordinary']
       m['matched_entitlement']=match_total if a in ('passive','sleep_budget') and k in act else None
       m['matched_unspent']=match_total-len(events) if a in ('passive','sleep_budget') and k in act else 0
       assert m['matched_unspent']>=0
       ar[a]=m
      nr.append(dict(id=k,arms=ar))
     records.append(dict(night=night,active=sorted(act),concepts=nr,elapsed_life_seconds=time.monotonic()-life_start,peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform=='darwin' else 1024)));done+=1;core.emit('LAB_PROGRESS',dict(step=done,steps=planned,overall_completed=done,overall_planned=planned,overall_unit='yaşam/gece'))
    report['worlds'].append(dict(seed=seed,concepts=[{**c,'base':c['base'].tolist()} for c in cs],nights=records,probes=probes,final_brain=states))
    if (j+1)%8==0:write(out,report)
  core.emit('LAB_RUN',dict(index=2,total=2,arm='Rapor'));report['summary']=summary(report['worlds']);report['summary']['transition_to_turkish']=exit_summary(report['worlds'],report['summary']);report['summary']['eligible_for_gate_decision']=bool(not quick and n>=32 and nights==100);report['summary']['transition_to_turkish']['eligible_for_decision']=report['summary']['eligible_for_gate_decision'];report['state']='complete';report['runs']=[dict(arm='Çok kavramlı yaşamlar',status='complete',exact=0,total=0),dict(arm='Rapor',status='complete',exact=0,total=0)]
 except BaseException:
  report['state']='error';report['error']=traceback.format_exc();raise
 finally:report['elapsed_seconds']=time.monotonic()-start;write(out,report)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('mode',nargs='?',default='fresh');p.add_argument('--steps',type=int,default=N);p.add_argument('--nights',type=int,default=NIGHTS);p.add_argument('--output',required=True);p.add_argument('--quick',action='store_true');a=p.parse_args();main(a.output,1 if a.quick else a.steps,7 if a.quick else a.nights,a.quick)
