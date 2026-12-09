import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import json, time, argparse, resource, platform, hashlib, traceback
from pathlib import Path
import numpy as np
from run_helpers import emit,save
from previous import qworld,paired,means,digest
from concepts import chain
from bridge import bridge
from native import world,run
import newlabs as nl
ROOT=Path(__file__).resolve().parent
CFG=json.loads((ROOT/'config.json').read_text());PRIOR=json.loads((ROOT/'prior.json').read_text());STEPS=CFG['steps'];SMOKE=CFG['smoke'];ID=CFG['id'];NAME=CFG['name']
STAGES=['Kavram merdiveni: devam','Yüzeyden bağımsız aktarım','Bağımsız dünya sınavı','Olumsuz kontroller','Türkçe kullanım köprüsü','Yöntem evrimi','Soru mu, deney mi?','Ayna kırıcı: temsil sınırları','Örnekten kurala','Analoji motoru','Uyku ve birikimli keşif','Türkçenin iskeleti','İlişkilerin birleşimi','Bilginin bedeli ve şüpheci asistan','Yüz oturumluk yaşam']
BASE=81000000
PAIRS=[ [('partial','hard'),('partial','random_partial'),('library','flat'),('library','shuffled'),('shadow','reset'),('recomputed','local')], [('transfer','random'),('transfer','shuffled'),('candidate','transfer')], [('transfer','random'),('transfer','shuffled'),('candidate','transfer')], [('transfer','random'),('transfer','shuffled')], [('transfer','random')], [('discovered','hand_score'),('discovered','random_tree')], [('adaptive','ask'),('adaptive','act'),('adaptive','fixed_mix'),('adaptive','passive'),('synthesized','adaptive')], [('adaptive','raw'),('adaptive','knn')], [('adaptive','rule'),('adaptive','prototype')], [('structure','identity'),('structure','random')], [('offline','direct'),('offline','two_step'),('offline','unrestricted')], [('suffix','char_knn'),('suffix','whole_word')], [('learned','blind'),('learned','abstain')], [('learned','always_answer'),('learned','always_ask')], [('reuse','reset')]]
def row_at(stage,idx,ctx):
 seed=BASE+(stage+1)*100000+idx;cond=idx%12;pol=PRIOR['policy'];candidate=PRIOR['candidate'];detail=idx<2
 if stage==0:
  seed=PRIOR['next_seed']+idx;cond=(seed-29000000)%12;r=chain(seed,pol,cond,detail);rp=chain(seed,'random',cond,False,partial_only=True);return dict(seed=seed,condition=cond,scores={**{x:r['partial'][x]['acc'] for x in ('partial','zero','hard')},'random_partial':rp['partial']['acc'],**r['library']['scores'],**r['repair']['scores']},coverage=r['partial']['partial']['coverage'],wrong_assertion=r['partial']['partial']['wrong_assertion'],c2_used=r['library']['c2_used'],truth_changed=r['repair']['truth_changed'],detail=r if detail else None)
 if stage in (1,2,3):
  dom=('interval','order')[idx%2];cond=(idx//2)%12
  if stage==2:dom=('graph','interval','order')[idx%3];cond=3+4*((idx//3)%3)
  arms=[('transfer',pol,'learned'),('candidate',candidate,'learned'),('shuffled','boundary','learned'),('random','random','learned'),('predictive','predictive','learned'),('ensemble','ensemble','learned')]
  if stage==3:arms.append(('oracle','oracle','oracle'))
  out=qworld(seed,dom,cond,arms,detail)
  if stage==3:
   w=world(seed,dom,cond);rng=np.random.default_rng(seed+999);wp=dict(w);wp['answers']=w['answers'][:,rng.permutation(w['answers'].shape[1])];p=run(wp,'predictive','fixed',False);out['scores']['permuted_answers']=p['area'];out['scores']['no_data']=p['acc'][0]
  return out
 if stage==4:return bridge(seed,pol,detail)
 if stage==5:return nl.evolution_eval(seed,ctx['expression'])
 if stage==6:
  a=nl.causal_world(seed,detail=detail);b=nl.causal_world(seed,ctx['expression'],False);a['scores']['synthesized']=b['scores']['adaptive'];a['synthesized_interventions']=b['interventions'];return a
 if stage==7:return nl.representation(seed)
 if stage==8:return nl.prototype(seed)
 if stage==9:return nl.analogy(seed)
 if stage==10:return nl.sleep_life(seed)
 if stage==11:return nl.morph(seed)
 if stage==12:return nl.relationship(seed)
 if stage==13:return nl.decision(seed)
 if stage==14:return nl.lifetime(seed)
 raise ValueError(stage)
def safe_summary(stage,rows):
 s={'n':len(rows),'means':means(rows),'comparisons':[]}
 if not rows:return s
 if stage!=4:s['comparisons']=[paired(rows,a,b) for a,b in PAIRS[stage]] if not SMOKE else [{'a':a,'b':b,'n':len(rows),'decision':'SMOKE_ONLY'} for a,b in PAIRS[stage]]
 if stage==0:
  s.update(coverage=float(np.mean([r['coverage'] for r in rows])),wrong_assertion=float(np.mean([r['wrong_assertion'] for r in rows])),c2_used=float(np.mean([r['c2_used'] for r in rows])))
  old=[dict(scores={**r['scores'],**r['library']['scores'],**r['repair']['scores']}) for r in PRIOR['previous_rows']];s['prior_n']=len(old);s['prior_means']=means(old);s['combined_means']=means(old+rows);s['combined_status']='Descriptive; interrupted stage and new independent continuation kept separate.'
 if stage in (1,2,3):s['by_domain']={d:means([r for r in rows if r['domain']==d]) for d in set(r['domain'] for r in rows)}
 if stage==4:s['wug_accuracy']={k:float(np.mean([r['wug'][k] for r in rows])) for k in rows[0]['wug']};s['limitation']='Same authored 30 cases; descriptive resplits.'
 return s

def execute(path):
 start=time.monotonic();ctx={};out=dict(version=ID,display_name=NAME,experiment=NAME,state='running',config={**CFG,'platform':platform.platform(),'numpy':np.__version__,'stages':STAGES},prior={k:v for k,v in PRIOR.items() if k!='previous_rows'},runs=[],stages=[],artifacts={})
 try:
  for stage,label in enumerate(STAGES):
   t=time.monotonic();rows=[];s=dict(stage=stage,label=label,status='running',worlds=rows,batch_seconds=[]);out['stages'].append(s);emit('LAB_RUN',dict(index=stage+1,total=len(STAGES),arm=label,seed=BASE+(stage+1)*100000));emit('LAB_ELI5',dict(text=label+' araştırılıyor.'))
   if stage==5:
    tt=time.monotonic();expr,info=nl.evolve(BASE+990000,CFG['evolution_candidates'],CFG['evolution_dev']);ctx['expression']=expr;out['artifacts']['expression']={'value':info,'sha256':digest(info)};s['training_seconds']=time.monotonic()-tt
   n=CFG['worlds'][stage];idx=0
   for step in range(1,STEPS+1):
    bt=time.monotonic();end=(n*step)//STEPS
    while idx<end:
     r=row_at(stage,idx,ctx);assert all(np.isfinite(v) for v in r['scores'].values());rows.append(r);idx+=1
    s['batch_seconds'].append(time.monotonic()-bt);emit('LAB_PROGRESS',dict(step=step,steps=STEPS));
    if step%max(1,STEPS//4)==0:save(path,out)
   s.update(status='complete',summary=safe_summary(stage,rows),elapsed_seconds=time.monotonic()-t,n_worlds=len(rows));out['runs'].append(dict(arm=label,seed=BASE+(stage+1)*100000,status='complete',tests={'final':{'groups':{'all':{'exact':sum(c['decision']=='ACCEPT' for c in s['summary']['comparisons']),'total':max(1,len(s['summary']['comparisons']))}}}}));save(path,out)
  out['state']='complete'
 except KeyboardInterrupt:out['state']='interrupted';out['error']='KeyboardInterrupt';raise
 except BaseException as e:out['state']='error';out['error']=repr(e);out['traceback']=traceback.format_exc();raise
 finally:
  out['elapsed_seconds']=time.monotonic()-start;out['peak_rss_native_units']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss;save(path,out)
 return out
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('mode',nargs='?',default='fresh');p.add_argument('--steps',type=int,default=STEPS);p.add_argument('--output',required=True);a=p.parse_args();assert a.steps==STEPS;execute(a.output)
