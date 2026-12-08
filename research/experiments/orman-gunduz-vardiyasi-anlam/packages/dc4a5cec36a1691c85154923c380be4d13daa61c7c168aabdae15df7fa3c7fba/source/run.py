import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import argparse,itertools,time,json
import numpy as np
from run_helpers import emit,save
import ground
SEEDS=list(range(56001,56065)); SCENARIOS=['clean-stable','noisy-stable','noisy-change','outside-change']; TOTAL=len(SEEDS)*len(SCENARIOS); STEPS=6
OPS=ground.RULES.copy(); POW=np.array([1,4,16,64]); STATES=((np.arange(256)[:,None]//POW)%4).astype(np.int16)
# Split vocabulary groups known; which group is the device is not. Distinct aliases in each group.
WORDS=['zef','nup','miv','töş','ral','pük','gev','sün']; DEVICES=['avize','kitaplık','akvaryum','televizyon'];
PERS=np.array(list(itertools.permutations(range(4))),dtype=np.int16); OPRS=np.array(list(itertools.permutations(range(6),4)),dtype=np.int16)
D=np.tile(np.repeat(PERS,len(OPRS),axis=0),(2,1)); O=np.tile(OPRS,(len(PERS)*2,1)); R=np.repeat(np.arange(2),len(PERS)*len(OPRS)); H=len(R); U=np.full(H,1/H)
CHECKS=[0,2,4,8,16,24]; REVCHECKS=[0,2,4,8,16]
LIMITS=['Controlled artificial vocabulary in Turkish command shells, with explicit two-token command boundaries and vocabulary group membership, no natural language understanding claim. Alias mappings are randomly chosen per seed; before/after physical states are observed, not role or operation labels. Four of six predefined operators, unique mapping prior; outside-family includes an indistinguishable-at-training-state operator.','Independent state-grounding subexperiment is a separate RNG world with explicit device and verb slots. Chain uses inferred lexical hypothesis posterior, never truth labels, for composition and revision. Composition grammar (execute in presented order) is given, not learned. Revision uses supplied context boundary; no autonomous change detection claim.','Training observations only use initial levels 0–2 and 12/16 token pairs. All final single-command probes use four held-out pairs or an initial level 3; development probes use separately sampled held-out pair/state tuples. Source error channel is supplied (uniform replacement of entire state); no reliability learning claim. Active and passive use same candidate shortlist budget and observation count; active compute larger. Oracle-role only restricts orientation, not alias labels.','Primary contrasts: active versus passive at 8 observations on held-out pairs, forward versus reversed composition on order-sensitive cases, adaptive versus fresh at 8 new observations in changed worlds. Cluster by 64 seeds across conditions, compare paired differences and intervals. No final feedback or hyperparameter tuning; independent natural corpus absent.','Grounding knowledge, composition, and contextual revision are measured separately. Revision baseline frozen old posterior, fresh, and fixed strong prior and fixed-weight mixture share new observations; adaptive mixture is Bayesian updating of a 50:50 old/fresh prior, not a separate learned gate. Prior structure and operation vocabulary are supplied, not discovered.']
def norm(p):
 s=p.sum();assert s>0 and np.isfinite(s);return p/s

def hp(pair,states):
 a,b=pair; s=np.asarray(states);di=np.where(R==0,D[:,a],D[:,b]);oi=np.where(R==0,O[:,b],O[:,a]);return di,oi

def predict(pair,state):
 di,oi=hp(pair,state);v=STATES[state,di];return (state+(OPS[oi,v]-v)*POW[di]).astype(np.int16)
def compose(pair1,pair2,state):
 x=predict(pair1,state);di,oi=hp(pair2,x);v=STATES[x,di];return (x+(OPS[oi,v]-v)*POW[di]).astype(np.int16)
def actual(pair,state,mapping):
 r,d,o=mapping;a,b=pair;di=d[a if r==0 else b];oi=o[b if r==0 else a];v=STATES[state,di];return int(state+(oi[v]-v)*POW[di])
def dist(pred,p):return np.bincount(pred,weights=p,minlength=256)
def score(pred,p,noise):
 q=(1-noise)*dist(pred,p)+noise/256;return -float(np.sum(q*np.log(np.maximum(q,1e-300))))
def update(p,pred,y,noise):
 return norm(p*np.where(pred==y,1-noise+noise/256,noise/256+1e-12))
def out(preds,p):
 ps=np.array([dist(x,p) for x in preds]);return ps.argmax(1),ps.max(1)
def metrics(pred,truth,confidence=None):
 x=np.asarray(pred);y=np.asarray(truth);ok=x==y;m=dict(correct=int(ok.sum()),total=len(y),predictions=x.tolist())
 if confidence is not None:
  c=np.round(np.asarray(confidence),8);sel=c>=.8;m.update(confidence=c.tolist(),selected_correct=int((ok&sel).sum()),selected_total=int(sel.sum()))
 return m
def evalset(preds,p,truth):
 y,c=out(preds,p);return metrics(y,truth,c)
def ratio(m):return {k:m[k] for k in ('correct','total')}
def cmd(pair):return f'{WORDS[pair[0]]} {WORDS[4+pair[1]]}'
def make(seed,scenario):
 rng=np.random.default_rng(seed);r=int(rng.integers(2));d=rng.permutation(4);o=OPS[rng.choice(6,4,replace=False)].copy();
 if scenario=='outside-change':
  # Matches supplied increment on all allowed initial levels, differs at level 3.
  o[0]=[1,2,3,0];o[1:]=OPS[rng.choice([0,1,3,4,5],3,replace=False)]
 old=(r,d,o);nd=d.copy();no=o.copy()
 if scenario.endswith('change'):
  no[[0,1]]=no[[1,0]];nd[[1,2]]=nd[[2,1]]
 new=(r,nd,no);noise=0 if scenario=='clean-stable' else .18
 hold=rng.permutation(4);pairs=list(itertools.product(range(4),repeat=2));train=[p for p in pairs if p[1]!=hold[p[0]]];held=[p for p in pairs if p[1]==hold[p[0]]];low=np.flatnonzero((STATES<3).all(1));high=np.flatnonzero((STATES==3).any(1));
 pool=[(p,int(s)) for p in train for s in rng.choice(low,20,replace=False)]; pool_preds=np.array([predict(p,s) for p,s in pool]);
 # Final and dev disjoint in pair/state. Novel pair in low states, novel initial state in train pairs.
 tests=[];dev=[]
 for p in held:
  ss=rng.permutation(low);dev.extend((p,int(s)) for s in ss[:8]);tests.extend((p,int(s)) for s in ss[8:32])
 for p in train:tests.extend((p,int(s)) for s in rng.choice(high,6,replace=False))
 assert not set(pool)&set(tests+dev) and not set(tests)&set(dev)
 oldtruth=np.array([actual(p,s,old) for p,s in tests]);newtruth=np.array([actual(p,s,new) for p,s in tests]);devtruth=np.array([actual(p,s,old) for p,s in dev]);testpred=np.array([predict(p,s) for p,s in tests]);devpred=np.array([predict(p,s) for p,s in dev]);
 # All policies see same per-candidate potential source response (not resampled on selection).
 def responses(m):
  truth=np.array([actual(p,s,m) for p,s in pool]);return np.where(rng.random(len(pool))<noise,rng.integers(256,size=len(pool)),truth)
 responses_old=responses(old);responses_new=responses(new);shortlists=np.array([rng.permutation(len(pool)) for _ in range(24)]);rev_order=rng.permutation(len(pool))[:16];
 sequences=[]
 for _ in range(96):
  i,j=rng.choice(len(pairs),2,replace=False);sequences.append((pairs[i],pairs[j],int(rng.integers(256))))
 ct=np.array([actual(b,actual(a,s,old),old) for a,b,s in sequences]);rt=np.array([actual(a,actual(b,s,old),old) for a,b,s in sequences]);cp=np.array([compose(a,b,s) for a,b,s in sequences]);rp=np.array([compose(b,a,s) for a,b,s in sequences]);
 return locals()
def runworld(seed,scenario,index,live=True):
 x=make(seed,scenario);noise=x['noise'];r=dict(seed=seed,scenario=scenario,status='complete',noise=noise,old_mapping=[x['old'][0],x['old'][1].tolist(),x['old'][2].tolist()],new_mapping=[x['new'][0],x['new'][1].tolist(),x['new'][2].tolist()],pool=x['pool'],observed=x['responses_old'].tolist(),revision_observed=x['responses_new'].tolist(),tests_input=x['tests'],dev_input=x['dev'],truth=x['oldtruth'].tolist(),new_truth=x['newtruth'].tolist(),dev_truth=x['devtruth'].tolist(),sequences=x['sequences'],composition_truth=x['ct'].tolist(),reverse_truth=x['rt'].tolist(),policies={},revision={})
 def progress(step,metrics=None):
  if live:
   emit('LAB_PROGRESS',dict(step=step,steps=STEPS))
   if metrics:emit('LAB_LIVE',dict(run=index,step=step,phase='development',metrics=metrics))
 # Independent smaller explicit-slot experiment with different RNG.
 g=ground.world(seed+100000+SCENARIOS.index(scenario)*1000,{'clean-stable':'clean','noisy-stable':'noisy','noisy-change':'noisy','outside-change':'outside-family'}[scenario],index,False);ground.validate(g);r['independent_grounding']=g;progress(1)
 posts={};qhist={}
 for step,arm in enumerate(['passive','active','role-oracle'],2):
  p=U.copy() if arm!='role-oracle' else norm((R==x['old'][0]).astype(float));used=[];rows=[]
  for n in range(25):
   if n in CHECKS:
    m=evalset(x['testpred'],p,x['oldtruth']);dv=evalset(x['devpred'],p,x['devtruth']);rows.append(dict(budget=n,final=m,dev=dv,role_mass=float(p[R==x['old'][0]].sum()),held_pair=metrics(m['predictions'][:96],x['oldtruth'][:96]),held_state=metrics(m['predictions'][96:],x['oldtruth'][96:])))
   if n==24:break
   if arm=='role-oracle':q=qhist['passive'][n]
   else:
    cand=[int(i) for i in x['shortlists'][n] if int(i) not in used][:24]
    q=cand[0] if arm=='passive' else max(cand,key=lambda i:score(x['pool_preds'][i],p,noise))
   used.append(q);p=update(p,x['pool_preds'][q],x['responses_old'][q],noise)
  posts[arm]=p;qhist[arm]=used;r['policies'][arm]=dict(rows=rows,queries=used);progress(step,{'atomic':ratio(rows[-1]['dev'])})
 # Compositional evaluation of the same posterior; no final observations written back.
 r['composition']={};sens=x['ct']!=x['rt'];r['order_sensitive']=sens.tolist()
 for arm,p in posts.items():
  f,c=out(x['cp'],p);b,bc=out(x['rp'],p)
  r['composition'][arm]=dict(forward=metrics(f,x['ct'],c),reverse_control=metrics(b,x['ct'],bc),sensitive_forward=metrics(f[sens],x['ct'][sens]),sensitive_reverse=metrics(b[sens],x['ct'][sens]))
 # Pure memorization control, learns whole pair/state observation, no novel combinations.
 memo={x['pool'][q]:int(x['responses_old'][q]) for q in qhist['passive']};y=[memo.get((a,s),s) for a,s in x['tests']];r['memorizer']=metrics(y,x['oldtruth']);progress(5)
 # Identical new evidence, old posterior retained as separate context.
 old=posts['active'];priors={'frozen':old.copy(),'fresh':U.copy(),'strong-transfer':.95*old+.05*U,'fixed-mixture':.5*old+.5*U,'adaptive':.5*old+.5*U};r['revision_queries']=x['rev_order'].tolist()
 for arm,p in priors.items():
  rows=[];po=old.copy();pu=U.copy();w=.5
  for n in range(17):
   if n in REVCHECKS:
    rows.append(dict(budget=n,new=evalset(x['testpred'],p,x['newtruth']),old_if_overwritten=evalset(x['testpred'],p,x['oldtruth']),old_snapshot=evalset(x['testpred'],old,x['oldtruth']),old_prior_weight=float(w) if arm=='adaptive' else None))
   if n==16:break
   q=x['rev_order'][n];pred=x['pool_preds'][q];y=x['responses_new'][q]
   if arm in ('adaptive','fixed-mixture'):
    likelihood=np.where(pred==y,1-noise+noise/256,noise/256+1e-12);a=float(po@likelihood);b=float(pu@likelihood);w=w*a/(w*a+(1-w)*b) if arm=='adaptive' else .5;po=norm(po*likelihood);pu=norm(pu*likelihood);p=w*po+(1-w)*pu
   elif arm!='frozen':p=update(p,pred,y,noise)
  r['revision'][arm]=rows
 m=r['policies']['active']['rows'][-1]['final'];c=r['composition']['active']['forward'];a=r['revision']['adaptive'][-1];r['tests']=dict(final=dict(groups=dict(all=dict(exact=m['correct'],total=m['total']))));progress(6)
 if live:emit('LAB_LIVE',dict(run=index,step=STEPS,phase='final',metrics={'atomic':ratio(m),'compose':ratio(c),'revision':ratio(a['new']),'retain':ratio(a['old_snapshot'])}))
 return r

def validate(r):
 assert r['policies']['passive']['queries']==r['policies']['role-oracle']['queries'];assert len(set(r['revision_queries']))==16
 for p in r['policies'].values():
  assert len(set(p['queries']))==24
  for row in p['rows']:
   for k,t in [('final',r['truth']),('dev',r['dev_truth'])]:
    m=row[k];assert m==metrics(m['predictions'],t,m['confidence'])
 for p in r['composition'].values():
  for k in ['forward','reverse_control']:
   m=p[k];assert m==metrics(m['predictions'],r['composition_truth'],m['confidence'])
  t=np.asarray(r['composition_truth'])[r['order_sensitive']]
  for k in ['sensitive_forward','sensitive_reverse']:
   m=p[k];assert m==metrics(m['predictions'],t)
 for rows in r['revision'].values():
  for row in rows:
   for k,t in [('new',r['new_truth']),('old_snapshot',r['truth']),('old_if_overwritten',r['truth'])]:
    m=row[k];assert m==metrics(m['predictions'],t,m['confidence'])
 assert not { (tuple(p),s) for p,s in r['pool']} & {(tuple(p),s) for p,s in r['tests_input']+r['dev_input']};json.dumps(r,allow_nan=False)
def run(path,seeds=SEEDS,scenarios=SCENARIOS):
 t=time.monotonic();total=len(seeds)*len(scenarios);r=dict(version='gunduz-vardiyasi-1',experiment='Gündüz Vardiyası · Anlamın Dayanağı',state='running',config=dict(seeds=seeds,scenarios=scenarios,ops=OPS.tolist(),words=WORDS,devices=DEVICES,checkpoints=CHECKS,revision_checkpoints=REVCHECKS,hypotheses=H,limitations=LIMITS),runs=[])
 try:
  for i,(seed,scenario) in enumerate(itertools.product(seeds,scenarios),1):
   emit('LAB_RUN',dict(index=i,total=total,arm=scenario,seed=seed));w=runworld(seed,scenario,i);validate(w);r['runs'].append(w)
   if i==1 or i%8==0:save(path,r)
  r['state']='complete'
 except KeyboardInterrupt:r['state']='stopped';raise
 except Exception as e:r['state']='error';r['error']=repr(e);raise
 finally:r['elapsed_seconds']=time.monotonic()-t;save(path,r)
def self_test():
 for scenario in SCENARIOS:validate(runworld(101,scenario,1,False))
 print('Smoke passed: 4 worlds, 4 independent grounding worlds, 12 lexical policies, 12 composition comparisons, 20 revision policies; held-out splits and prediction counts verified.')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('mode',nargs='?',default='fresh');p.add_argument('--steps',type=int,default=STEPS);p.add_argument('--output');p.add_argument('--self-test',action='store_true');a=p.parse_args()
 if a.self_test:self_test()
 elif a.output and a.steps==STEPS:run(a.output)
 else:raise SystemExit('Expected --output and --steps 6')
