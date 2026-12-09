import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import argparse, time, hashlib,json,copy,tempfile,platform,resource
import numpy as np
from native import world,run,POL
from concepts import chain
from bridge import bridge
from run_helpers import emit,save
NAME='Gece Vardiyası: Öğrenmeyi Öğrenmek II';ID='gece-ogrenmeyi-ogrenmek-2';STEPS=64;TOTAL=6
STAGES=['Bilimsel kapı ve merak','Kısmi anlam, kavram merdiveni ve onarım','Yüzeyden bağımsız aktarım','Bağımsız dünya sınavı','Olumsuz kontroller','Türkçe kullanım köprüsü']
MINS=[85,205,45,40,20,10];CAP=[512,768,1024,1024,256,4]
SEED=27000000

def digest(obj):return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()).hexdigest()
def artifact(obj):return {'value':copy.deepcopy(obj),'sha256':digest(obj)}
def means(rows):
 keys=sorted({k for r in rows for k in r.get('scores',{})});return {k:float(np.mean([r['scores'][k] for r in rows if k in r['scores']])) for k in keys}
def paired(rows,a,b,e=.03):
 ds=[r['scores'][a]-r['scores'][b] for r in rows if a in r['scores'] and b in r['scores']];n=len(ds)
 if not n:return dict(a=a,b=b,n=0,decision='INCONCLUSIVE')
 d=np.array(ds);rng=np.random.default_rng(1522);avg=float(d.mean());boot=[];ge=0
 for _ in range(8):
  for __ in range(32):
   idx=rng.integers(n,size=(8,n));boot.extend(d[idx].mean(1));sign=rng.choice([-1,1],size=(8,n));ge+=int((np.abs((d*sign).mean(1))>=abs(avg)-1e-12).sum())
 lo,hi=np.quantile(boot,[.025,.975]);return dict(a=a,b=b,n=n,difference=avg,median=float(np.median(d)),ci95=[float(lo),float(hi)],p=(ge+1)/2049,min_effect=e,decision='INCONCLUSIVE' if n<24 else 'ACCEPT' if avg>=e and lo>0 else 'REJECT' if hi<e else 'INCONCLUSIVE')

def qworld(seed,domain,condition,arms,detail=False):
 w=world(seed,domain,condition);rr={name:run(w,p,mode,detail) for name,p,mode in arms};out=dict(seed=seed,domain=domain,condition=condition,scores={k:v['area'] for k,v in rr.items()},curves={k:{z:v[z] for z in ('acc','loss','first90','calibration')} for k,v in rr.items()},decoys=w['decoys'],rule_count=w['rule_count'])
 if not detail:out['curves']={k:{z:v[z] for z in ('acc','first90')} for k,v in rr.items()}
 if detail:out.update(arms=rr,train=w['train'],proxy=w['proxy'],test=w['test'],truth=w['truth'].tolist())
 return out

def source_train(smoke=False):
 # Dev only: fixed world count and seed; no final outcomes used. A matched static policy and conditional branch search.
 programs=[(s,t,a,b) for s,t in [('entropy',.65),('surprise',.30)] for a in ('eig','predictive','boundary','surprise') for b in ('eig','predictive','boundary','surprise') if a!=b]
 fixed=list(POL)+[('blend',2,1,1,1),('blend',1,2,1,1),('blend',1,1,2,1),('blend',1,1,1,2)];allp=fixed+programs;n=8 if smoke else 48;rows=[];gate=[]
 for i in range(n):
  z=qworld(SEED+i,'strings',i%12,[('random','random','oracle'),('oracle','oracle','oracle')]);gate.append(z)
 eligible=[c for c in range(12) if (v:=means([r for r in gate if r['condition']==c])) and v['oracle']-v['random']>=.03]
 for i in range(n):
  c=(eligible or list(range(12)))[i%len(eligible or list(range(12)))];rows.append(qworld(SEED+10000+i,'strings',c,[(f'p{j}',p,'learned') for j,p in enumerate(allp)]))
 m=means(rows);single=max(range(len(fixed)),key=lambda j:m[f'p{j}']);dynamic=max(range(len(fixed),len(allp)),key=lambda j:m[f'p{j}']);return dict(eligible=eligible,gate=gate,train=rows,static=allp[single],candidate=allp[dynamic],policies=allp,source_worlds=[r['seed'] for r in rows])

def execute(path,smoke=False,quick=False):
 start=time.monotonic();out=dict(version=ID,display_name=NAME,experiment=NAME,state='running',config=dict(stages=STAGES,target_minutes=MINS,max_worlds_per_step=CAP,steps=STEPS,total=TOTAL,seed_namespace=SEED,smoke=smoke,quick=quick,numpy=np.__version__,platform=platform.platform(),decision_unit='paired world; Turkish repeated resplits descriptive only'),runs=[],stages=[],artifacts={});ctx={};steps=4 if smoke else 8 if quick else STEPS
 try:
  for stage in range(TOTAL):
   t=time.monotonic();rows=[];s=dict(stage=stage,label=STAGES[stage],worlds=rows,status='running');out['stages'].append(s);emit('LAB_RUN',dict(index=stage+1,total=TOTAL,arm=STAGES[stage],seed=SEED+1000000*(stage+1)));emit('LAB_ELI5',dict(text=STAGES[stage]+' araştırılıyor.'))
   if stage==0:
    ctx.update(source_train(smoke));out['artifacts']['source_policy']=artifact(ctx);ctx['policy']=ctx['candidate'];ctx['static_policy']=ctx['static']
   per=1 if smoke else 2 if quick else 4;idx=0
   for step in range(1,steps+1):
    bt=time.monotonic()
    for _ in range(per):
     seed=SEED+(stage+1)*1000000+idx;cond=idx%12;detail=idx<4;policy=ctx['policy'];static=ctx['static_policy'];shuf=tuple([policy[0],*reversed(policy[1:])]) if isinstance(policy,(list,tuple)) and policy[0]=='blend' else (policy[0],policy[1],policy[3],policy[2]) if isinstance(policy,(list,tuple)) else {'eig':'boundary','boundary':'surprise','surprise':'predictive','predictive':'eig','ensemble':'random','random':'ensemble'}[policy]
     if stage==0:
      cond=(ctx['eligible'] or list(range(12)))[idx%len(ctx['eligible'] or list(range(12)))];arms=[(x,x,'learned') for x in POL]+[('dynamic',policy,'learned'),('best_static',static,'learned'),('random_fixed','random','fixed'),('random_oracle','random','oracle'),('predictive_fixed','predictive','fixed'),('predictive_oracle','predictive','oracle')];r=qworld(seed,'strings',cond,arms,detail)
     elif stage==1:
      # The same world carries actual partial masks and C2/C3 programs through all three linked subexperiments.
      r=chain(seed,policy,cond,detail);r['random_partial']=chain(seed,'random',cond,False,partial_only=True);r['scores']={'partial':r['partial']['partial']['acc'],'zero':r['partial']['zero']['acc'],'hard':r['partial']['hard']['acc'],'random_partial':r['random_partial']['partial']['acc']}
     elif stage in (2,3,4):
      dom=('interval','order')[idx%2];cond=(idx//2)%12
      if stage==3:dom=('graph','interval','order')[idx%3];cond=3+4*((idx//3)%3) # withheld misspecified combinations; fresh seeds
      arms=[('transfer',policy,'learned'),('best_static',static,'learned'),('shuffled',shuf,'learned'),('random','random','learned'),('predictive','predictive','learned'),('ensemble','ensemble','learned')]
      if stage==4:
       # diagnostic separate condition sweep, 0/50/80% distractors; teacher shift and missing rules crossed.
       arms += [('oracle','oracle','oracle')]
      r=qworld(seed,dom,cond,arms,detail)
      if stage==4:
       w=world(seed,dom,cond);rng=np.random.default_rng(seed+999);wp=dict(w);wp['answers']=w['answers'][:,rng.permutation(w['answers'].shape[1])];p=run(wp,'predictive','fixed',False);r['scores']['permuted_answers']=p['area'];r['scores']['no_data']=p['acc'][0];r['canary_final']=p['acc'][-1]
     else:r=bridge(seed,policy,detail)
     rows.append(r);idx+=1
    if step==1 and not (smoke or quick):
     rate=max((time.monotonic()-bt)/per,.0001);per=max(4,min(CAP[stage],round(MINS[stage]*60/(STEPS*rate)/4)*4));s['seconds_per_world']=rate;s['worlds_per_step']=per
    emit('LAB_PROGRESS',dict(step=int(step*STEPS/steps),steps=STEPS));
    if step%8==0:save(path,out)
   summary=dict(n=len(rows),means=means(rows),comparisons=[])
   if stage==0:
    summary['comparisons']=[paired(rows,'dynamic','best_static'),paired(rows,'dynamic','ensemble'),paired(rows,'dynamic','random'),paired(rows,'random','random_fixed'),paired(rows,'predictive','predictive_fixed')];gate=bool(ctx['eligible']) and all(c['decision']=='ACCEPT' for c in summary['comparisons'][:3]);ctx['policy']=ctx['candidate'] if gate else ctx['static'];summary.update(gate=gate,eligible=ctx['eligible'],selected_policy=ctx['policy'],fallback=not gate);out['artifacts']['validated_policy']=artifact({'policy':ctx['policy'],'candidate':ctx['candidate'],'static':ctx['static'],'gate':gate,'validation_worlds':[r['seed'] for r in rows]})
   elif stage==1:
    summary['comparisons']=[paired(rows,'partial','zero'),paired(rows,'partial','hard'),paired(rows,'partial','random_partial')]
    for key in ('library','repair'):
     sub=[dict(scores=r[key]['scores']) for r in rows];pairs=[('library','flat'),('library','shuffled'),('library','prior')] if key=='library' else [('shadow','reset'),('recomputed','local'),('shadow','frozen')];cs=[paired(sub,a,b) for a,b in pairs];summary[key]=dict(means=means(sub),comparisons=cs);summary['comparisons']+=cs
    summary['c2']=means([dict(scores=r['library']['c2_scores']) for r in rows]);summary['macro_used_fraction']=float(np.mean([r['library']['c2_used'] for r in rows]));summary['unknown_metrics']={k:{m:float(np.mean([r['partial'][k][m] for r in rows])) for m in ('acc','coverage','wrong_assertion')} for k in ('partial','zero','hard')};summary['side_effect_distinction_fraction']=float(np.mean([r['partial']['side_effect_distinguished'] for r in rows]));summary['artifact_note']='Per-world learned masks and programs carried inside chain, not transferred to native interval/order worlds. Repair is recomputation/shadow choice, not a full learned repair policy.'
   elif stage in (2,3,4):
    summary['comparisons']=[paired(rows,'transfer',x) for x in ('best_static','shuffled','random','predictive','ensemble')];summary['by_domain']={d:means([r for r in rows if r['domain']==d]) for d in sorted({r['domain'] for r in rows})};summary['by_condition']={str(c):means([r for r in rows if r['condition']==c]) for c in sorted({r['condition'] for r in rows})};summary['policy_hash']=out['artifacts']['validated_policy']['sha256']
    if stage==4:summary['canary_mean_final']=float(np.mean([r['canary_final'] for r in rows]));summary['canary_limit']='Answer permutations can preserve label prevalence; no forced chance claim.'
    if stage==2:
     passes=all(paired([r for r in rows if r['domain']==d],'transfer',b)['decision']=='ACCEPT' for d in ('interval','order') for b in ('shuffled','predictive'));summary['transfer_gate']=passes;ctx['transfer_gate']=passes
   else:summary['wug_accuracy']={k:float(np.mean([r['wug'][k] for r in rows])) for k in rows[0]['wug']};summary['limitation']='Repeated partitions of same authored 30 judgments. No inferential confidence interval; not real corpus.'
   s.update(summary=summary,status='complete',elapsed_seconds=time.monotonic()-t,n_worlds=len(rows));out['runs'].append(dict(arm=STAGES[stage],seed=SEED+(stage+1)*1000000,status='complete',tests={'final':{'groups':{'all':{'exact':sum(x['decision']=='ACCEPT' for x in summary['comparisons']),'total':max(1,len(summary['comparisons']))}}}}));save(path,out)
  cs=[c for s in out['stages'] for c in s['summary']['comparisons'] if 'p' in c];last=0
  for i,c in enumerate(sorted(cs,key=lambda c:c['p'])):last=max(last,min(1,(len(cs)-i)*c['p']));c['p_holm']=last;c['corrected_support']=c['decision']=='ACCEPT' and last<.05
  out['state']='complete';out['summary']=dict(worlds=sum(s['n_worlds'] for s in out['stages']),stage_summaries=[s['summary'] for s in out['stages']],validated_policy=out['artifacts']['validated_policy'],transfer_gate=ctx.get('transfer_gate',False))
 except BaseException as e:out['state']='error';out['error']=repr(e);raise
 finally:out['elapsed_seconds']=time.monotonic()-start;out['peak_rss_native_units']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss;save(path,out)
 return out

def selftest():
 with tempfile.TemporaryDirectory() as d:
  o=execute(d+'/smoke.json',smoke=True);assert o['state']=='complete';assert len(o['stages'])==TOTAL
  assert all(v['sha256']==digest(v['value']) for v in o['artifacts'].values())
  for s in o['stages']:
   for r in s['worlds']:
    if 'train' in r and 'proxy' in r:assert not set(map(str,r['train']))&set(map(str,r['test'])) and not set(map(str,r['proxy']))&set(map(str,r['test']))
    if 'arms' in r and 'truth' in r and s['stage']!=5:
     for a in r['arms'].values():assert len(set(q[0] for q in a['trace']))==len(a['trace']) and all(abs(np.mean((np.asarray(p)>=.5)==r['truth'])-v)<1e-8 for p,v in zip(a['probabilities'],a['acc']))
    if s['stage']==1:
     assert not set(r['train2'])&set(r['test']) and not set(r['train3'])&set(r['test']);assert np.all(np.asarray(r['queried'])[np.asarray(r['audit'])]==-1);assert np.array_equal(np.asarray(r['queried'])[np.asarray(r['raw'])>=0],np.asarray(r['raw'])[np.asarray(r['raw'])>=0])
  print('SMOKE PASS',sum(s['n_worlds'] for s in o['stages']),'worlds + source gate/training',round(o['elapsed_seconds'],2),'sec')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('mode',nargs='?',default='fresh');p.add_argument('--steps',type=int,default=64);p.add_argument('--output');p.add_argument('--self-test',action='store_true');p.add_argument('--quick',action='store_true');a=p.parse_args()
 if a.self_test:selftest()
 elif a.output and a.steps==64:execute(a.output,quick=a.quick)
 else:raise SystemExit('Expected --steps 64 --output path')
