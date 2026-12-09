import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import argparse, json, time, resource, platform, traceback, hashlib
from pathlib import Path
import numpy as np
import smoke_core as core
from run_helpers import emit,save
from previous import means,paired,digest
import newlabs as nl
import deep
ROOT=Path(__file__).resolve().parent
CFG=json.loads((ROOT/'full_config.json').read_text()); LOCAL=json.loads((ROOT/'local_smoke.json').read_text());ID=CFG['id'];NAME=CFG['name'];STEPS=CFG['steps'];BASE=112000000
core.BASE=BASE;core.SMOKE=False
NAMES=core.STAGES+['Müdahalenin sınırları','Ben, sen, o — perspektif','Israr ve gerçek — kanıtın kökeni','Uyku: öğrenilmiş ilişkiyle çıkarım','Unutmanın zekâsı — uzun yaşam','Yöntem yasalarının evrimi','Yöntem keşfinin aktarımı']
EXTRA=[deep.causal_stress,deep.perspective,deep.source_truth,deep.relation_sleep,deep.lifetime_stress]
PAIRS=core.PAIRS+[[('adaptive','ask'),('adaptive','act'),('adaptive','mix'),('adaptive','random')],[('selected','absolute'),('selected','relative')],[('provenance','repeat'),('provenance','speaker'),('provenance','global')],[('offline','online'),('offline','direct')],[('selective','fifo'),('selective','all'),('selective','reset')],[('evolved','random'),('evolved','hand')],[('guided','unguided'),('guided','hand')]]
# Original 24 smoke worlds skipped, as well as 12,852 previous partial worlds.
def row(stage,i,ctx):
 if stage<15:return core.row_at(stage,i+24,ctx)
 return EXTRA[stage-15](BASE+(stage+1)*100000+i)
def summary(stage,rows,quick=False):
 if not rows:return {'n':0,'means':{},'comparisons':[]}
 if stage<15:
  # Core summary also tracks prior worlds; mark repeated Turkish resplits descriptive.
  if quick:core.SMOKE=True
  try:s=core.safe_summary(stage,rows)
  finally:core.SMOKE=False
  if stage==11:
   for c in s['comparisons']:c['decision']='DESCRIPTIVE_REPEATED_ROOTS'
  if stage==9:
   for c in s['comparisons']:c['decision']='DESCRIPTIVE_MIXED_METRIC'
 else:s={'n':len(rows),'means':means(rows),'comparisons':[paired(rows,a,b) for a,b in PAIRS[stage]] if not quick else []}
 if stage>=20:
  s['by_budget']={str(b):{'n':len(rr),'means':means(rr)} for b in sorted({r['planned_candidates'] for r in rows}) if (rr:=[r for r in rows if r['planned_candidates']==b])}
  s['limitations']='Independent search replicate is inference unit, not the test world or expression. Small replicate counts are exploratory. Search uses supplied posterior features. Time-limited partial searches retain equal candidate counts between arms.'
 if stage!=0:
  key='regime' if 'regime' in rows[0] else 'kind' if 'kind' in rows[0] else 'condition' if 'condition' in rows[0] else None
  if key:s['by_regime']={str(k):{'n':len(rr),'means':means(rr)} for k in sorted({r[key] for r in rows}) if (rr:=[r for r in rows if r[key]==k])}
 # Selected metrics beyond scores, and explicit coverage/cost diagnostics.
 for k in ('coverage','wrong_assertion','c2_used','truth_changed','false_assert','false_positive','unsafe_answer','unnecessary_ask','offline_ops','unrestricted_ops','query_ops','derived_size','archive_size','cached_entries'):
  vals=[r[k] for r in rows if k in r and isinstance(r[k],(int,float,bool))]
  if vals:s[k+'_mean']=float(np.mean(vals))
 if stage==9:
  s['positive_alignment']=float(np.mean([r['scores']['structure'] for r in rows if r['regime']<2])) if any(r['regime']<2 for r in rows) else None
  s['negative_rejection']=float(np.mean([not r['accepted'] for r in rows if r['regime']==2])) if any(r['regime']==2 for r in rows) else None
 if stage==19:
  for k in ('early','late','ops'):
   s[k]={a:float(np.mean([r[k][a] for r in rows])) for a in rows[0][k]}
  s['retention_final']={a:float(np.mean([r['retention'][a][-1] for r in rows])) for a in rows[0]['retention']}
 if stage==17:s['brier']={a:float(np.mean([r['brier'][a] for r in rows])) for a in rows[0]['brier']}
 if stage==15:s['channels']={a:{k:float(np.mean([r['channels'][a][k] for r in rows])) for k in rows[0]['channels'][a]} for a in rows[0]['channels']}
 return s

def holm(out):
 pairs=[c for s in out['stages'] for c in s.get('summary',{}).get('comparisons',[]) if c.get('n',0)>=24 and c.get('decision') in ('ACCEPT','REJECT','INCONCLUSIVE') and 'p' in c]
 prev=0
 for i,c in enumerate(sorted(pairs,key=lambda c:c['p'])):
  prev=max(prev,min(1,(len(pairs)-i)*c['p']));c['p_holm']=prev
  if c['decision']=='ACCEPT' and prev>.05:c['decision']='INCONCLUSIVE_MULTIPLE_TESTS'
 return len(pairs)

def compact(stage,r,i):
 # Retain all paired scores and diagnostics, sample only verbose traces.
 if i>=8:
  for k in ('detail','arms','trace','curve','train','test','proxy','truth','learned_suffixes'):r.pop(k,None)
 return r

def execute(path,quick=False):
 start=time.monotonic();deadline=start+CFG['max_hours']*3600;ctx={};out=dict(version=ID,display_name=NAME,experiment=NAME,state='running',config={**CFG,'platform':platform.platform(),'numpy':np.__version__,'stages':NAMES,'quick':quick,'local_smoke_sha256':LOCAL['sha256']},prior={k:v for k,v in core.PRIOR.items() if k!='previous_rows'},local_smoke=LOCAL,runs=[],stages=[],artifacts={},preflight={})
 def checkpoint():
  out['elapsed_seconds']=time.monotonic()-start;out['peak_rss_native_units']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss;save(path,out)
 def finite(r):assert r and all(np.isfinite(v) for v in r['scores'].values()),str(r)[:300]
 try:
  # Local smoke for newly added code, distinct seeds from any formal test. Abort before overnight if failed.
  emit('LAB_ELI5',dict(text='Yeni deneyler için yerel çalışma denetimi yapılıyor.'))
  for i,fn in enumerate(EXTRA):
   tt=time.monotonic();r=fn(700000+i*100+3);finite(r);out['preflight'][NAMES[15+i]]={'seconds':time.monotonic()-tt,'ok':True}
  r=deep.source_search(777777,8,4);finite(r);r=deep.source_search(777778,8,4,target=True,guide=[1,1,1,1,1]);finite(r);out['preflight']['search']={'ok':True};checkpoint()
  for stage,label in enumerate(NAMES):
   if time.monotonic()>=deadline:out['state']='budget_exhausted';break
   t=time.monotonic();rows=[];s=dict(stage=stage,label=label,status='running',worlds=rows,batch_seconds=[]);out['stages'].append(s);emit('LAB_RUN',dict(index=stage+1,total=len(NAMES),arm=label,seed=BASE+(stage+1)*100000));emit('LAB_ELI5',dict(text=label+' araştırılıyor.'));checkpoint()
   if stage==5:
    tt=time.monotonic();expr,info=nl.evolve(BASE+990000,32 if quick else CFG['evolution_candidates'],8 if quick else CFG['evolution_dev']);ctx['expression']=expr;out['artifacts']['expression']={'value':info,'sha256':digest(info)};s['training_seconds']=time.monotonic()-tt;checkpoint()
   if stage<20:
    n=min(4,CFG['worlds'][stage]) if quick else CFG['worlds'][stage];steps=min(n,STEPS);idx=0
    for step in range(1,steps+1):
     bt=time.monotonic();end=n*step//steps
     while idx<end and time.monotonic()<deadline:
      rr=row(stage,idx,ctx);finite(rr);rows.append(compact(stage,rr,idx));idx+=1
     s['batch_seconds'].append(time.monotonic()-bt);emit('LAB_PROGRESS',dict(step=step,steps=steps));
     if step%max(1,steps//8)==0:checkpoint()
     if time.monotonic()>=deadline:break
    completed=idx==n
   else:
    # Long compute comes from actual candidate evaluations on training worlds, not sleep or arbitrary repetition.
    planned=([8,12] if quick else CFG['source_budgets']) if stage==20 else ([8,12] if quick else CFG['target_budgets']);budget_end=min(deadline,t+(CFG['source_hours'] if stage==20 else CFG['target_hours'])*3600);total=sum(planned);done=0;guide=ctx.get('guide',[1]*5);s['planned_candidates']=planned;s['guide']=guide if stage==21 else None
    for i,count in enumerate(planned):
     if time.monotonic()>=budget_end:break
     bt=time.monotonic();last=[-1,0.0];last_save=[time.monotonic()]
     def tick(j,m):
      step=min(STEPS,int((done+j)/total*STEPS));now=time.monotonic()
      if step!=last[0] or now-last[1]>10:
       emit('LAB_PROGRESS',dict(step=step,steps=STEPS,candidates_completed=done+j,candidates_planned=total));last[:]=[step,now]
      if now-last_save[0]>60:
       s['in_progress_search']={'replicate':i+1,'candidate_pairs_finished':j,'planned_for_replicate':m,'note':'Progress only; completed replicate rows are the durable results.'};checkpoint();last_save[0]=now
     rr=deep.source_search(BASE+(stage+1)*100000+i,count,4 if quick else CFG['search_dev'],target=stage==21,guide=guide if stage==21 else None,tick=tick,stop=lambda:time.monotonic()>=budget_end)
     if rr is None:break
     finite(rr);s.pop('in_progress_search',None);rr['planned_candidates']=count;rows.append(rr);done+=rr['candidates'];s['batch_seconds'].append(time.monotonic()-bt);s['summary']=summary(stage,rows,quick);checkpoint()
     if rr['candidates']<count:break
    completed=done==total;s['completed_candidates_per_arm']=done;s['planned_total_per_arm']=total
    if stage==20:
     credit=np.sum([np.array(r['credit'])-1 for r in rows],axis=0)+1 if rows else np.ones((5,2));guide=((credit[:,0]/credit[:,1])+.05).tolist();ctx['guide']=guide;out['artifacts']['mutation_guide']={'value':guide,'sha256':digest(guide),'source_train_credit':credit.tolist(),'source_replicates':len(rows),'test_scores_used':False};checkpoint()
   s.update(status='complete' if completed else 'budget_limited',summary=summary(stage,rows,quick),elapsed_seconds=time.monotonic()-t,n_worlds=len(rows));out['runs'].append(dict(arm=label,seed=BASE+(stage+1)*100000,status=s['status'],tests={'final':{'groups':{'all':{'exact':sum(c.get('decision')=='ACCEPT' for c in s['summary']['comparisons']),'total':max(1,len(s['summary']['comparisons']))}}}}));checkpoint()
  else:out['state']='complete' if all(s['status']=='complete' for s in out['stages']) else 'complete_with_budget_limits'
 except KeyboardInterrupt:out['state']='interrupted';out['error']='KeyboardInterrupt';raise
 except BaseException as e:out['state']='error';out['error']=repr(e);out['traceback']=traceback.format_exc();raise
 finally:
  for s in out['stages']:
   if s['status']=='running':s['status']='interrupted';s['n_worlds']=len(s['worlds']);s['summary']=summary(s['stage'],s['worlds'],quick)
  out['holm_comparisons']=holm(out);checkpoint()
 return out
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('mode',nargs='?',default='fresh');p.add_argument('--steps',type=int,default=STEPS);p.add_argument('--output',required=True);p.add_argument('--quick',action='store_true');a=p.parse_args();assert a.steps==STEPS;execute(a.output,a.quick)
