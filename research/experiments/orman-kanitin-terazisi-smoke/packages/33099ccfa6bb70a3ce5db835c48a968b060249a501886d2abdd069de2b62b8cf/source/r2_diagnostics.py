"""Evaluator-only audit. Never passed to learner. Gold used solely to label true exception witnesses."""
import collections, numpy as np
import life_core as core
import brake_execution as bx

def inspect(before,s,c,truth,available,events,age,track,active):
 target=core.drift_target(c['base']) if c['reg']=='drift' and age>=11 else c['base']
 w=track.setdefault('witness',{});counts=collections.Counter();ops=s['journal'][len(before['journal']):] if active else []
 candidates={int(i) for q in s['pending']+s['patches'] for i in q['support']}
 candidates.update(int(i) for q in ops if q.get('op')=='candidate' for i in q['candidate']['support'])
 # Count distinct cell episodes, not repeated source votes. Observe calendar expiry even on skipped nights.
 for i,t in list(w.items()):
  if i in candidates:counts['candidate_formed']+=1;del w[i];continue
  if age-t['last']>=3:
   if not t['root_at_arrival']:reason='kayip_kok_belirsiz'
   elif not t['access']:reason='kayip_erisim_engeli'
   elif not t['revisit']:reason='kayip_seyrek_ziyaret'
   else:reason='kayip_diger'
   counts[reason]+=1;del w[i];continue
  t['access'] |= sum((i,z) in available for z in range(core.NS))>=2
  t['revisit'] |= active and age>t['last']
 for e in events:
  i=e['cell'];y=e['answer']
  if y is None or y!=truth[i] or truth[i]==target[i] or i in candidates:continue
  if i not in w:w[i]=dict(last=age,root_at_arrival=before['root'] is not None,access=sum((i,z) in available for z in range(core.NS))>=2,revisit=False)
  else:w[i]['last']=age
  counts['true_witness_reports']+=1
 # Admission precision at time of admission (gold never used to decide).
 for q in ops:
  if q['op'] in ('root','root_reverified'):
   counts['root_admit']+=1;counts['root_admit_wrong']+=not np.array_equal(core.CMAT[q['root']],target)
  if q['op'] in ('admit','unsafe_admit'):
   x=q['candidate'];rr=core.region(x);counts['patch_admit']+=1;counts['patch_admit_wrong']+=bool(np.any((core.CMAT[x['root'],rr]^x['delta'])!=truth[rr]))
 counts['queue_overflow']=sum(q.get('overflow',0) for q in s.get('diagnostic',[]) if active and q.get('stage')=='queue_limit')
 counts['budget_fill']=sum(q.get('count',0) for q in s.get('diagnostic',[]) if active and q.get('stage')=='budget_fill')
 # Episode stats including censored open episodes. Track visits and observations separately.
 fs=track.get('freeze');frozen=s.get('freeze_since') is not None;started=any(q['op']=='soft_freeze' for q in ops)
 if fs is None and (frozen or started):fs=dict(start=age,visits=0,observations=0);track['freeze']=fs
 closed=None
 if fs is not None:
  fs['visits']+=int(active);fs['observations']+=sum(e['type']=='ordinary' for e in events)
  if not frozen:closed={**fs,'end':age,'duration':age-fs['start']+1,'censored':False};track['freeze']=None
  else:fs['duration']=age-fs['start']+1
 return dict(audit=dict(counts),freeze_episode_closed=closed,freeze_episode_open=dict(track['freeze']) if track.get('freeze') else None)
