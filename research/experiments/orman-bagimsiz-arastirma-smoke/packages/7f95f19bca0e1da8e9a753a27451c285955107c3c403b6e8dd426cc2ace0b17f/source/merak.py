"""Merakın Zekâsı: finite generative model, independent residual, acquisition transfer.
All worlds synthetic. No network, private records, real tools or production Brain.
"""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1');os.environ.setdefault('OMP_NUM_THREADS','1');os.environ.setdefault('VECLIB_MAXIMUM_THREADS','1')
import argparse, collections as C, hashlib, itertools, json, math, random, statistics, time, traceback
from pathlib import Path
import numpy as np
import baseline as B
ID='orman-merakin-zekasi'; TITLE='Orman — Merakın Zekâsı'; N=1024; DEV=256
REG=B.REGIMES+('İki özellikli ilişki','Küresel kural ve istisnalar')
POL=('random','entropy','model_info','transfer'); INIT=('old_global','old_signature','old_uniform','old_relevance','pooled_global','pooled_single','pooled_full')
ARMS=('old_entropy',)+POL+('learned','shuffled','fixed_best')
OPS=B.OPS; S=B.STATES; U=len(OPS); STATES={s:i for i,s in enumerate(S)}; OUTS=list(itertools.product((0,1),repeat=4)); OI={o:i for i,o in enumerate(OUTS)}
# Known candidate family; likelihood model is fixed before evaluation, not fitted on tests.
E=np.zeros((len(S),U,len(OUTS)))
for si,s in enumerate(S):
 for k in range(U):
  for j,o in enumerate(OPS):E[si,k,OI[B.candidate(o,s)]]+=.88 if j==k else .12/(U-1)
LOGE=np.log(np.maximum(E,1e-12)); EH=-np.sum(E*np.log(np.maximum(E,1e-12)),axis=-1)
CLEAN=np.array([[OI[B.candidate(o,s)] for o in OPS] for s in S]); CLEAN_E=np.eye(len(OUTS))[CLEAN]
AXES=[()]+[(k,) for k in range(5)]+list(itertools.combinations(range(5),2))
# The residual component models an unrelated operator for each object. Unknown objects get uniform prior.
PARTS=AXES+[None]; PRIOR=np.array([.25]+[.35/5]*5+[.20/10]*10+[.20]); PRIOR_SINGLE=np.array([.35]+[.45/5]*5+[.20]); TH=(.5,.65,.8,.9,.95)

def logsumexp(x,axis=-1):
 m=np.max(x,axis=axis,keepdims=True);return np.squeeze(m,axis)+np.log(np.sum(np.exp(x-m),axis=axis))
def normlog(x):return np.exp(x-logsumexp(x))
def entropy(p):return -np.sum(p*np.log(np.maximum(p,1e-12)),axis=-1)

def world(seed,reg):
 if reg<5:return B.make_world(seed,reg)
 rng=random.Random(seed);words=tuple(f'v{v}' for v in rng.sample(range(100000),4));axis,decoy=rng.sample(range(5),2)
 xs={o:tuple(rng.randrange(2) for _ in range(5)) for o in range(24)};truth={};rules={v:rng.sample(OPS,2) for v in words}
 for o,x in xs.items():
  for v in words:
   truth[o,v]=rules[v][x[axis]^x[decoy]] if reg==5 else (rng.choice([p for p in OPS if p!=rules[v][0]]) if rng.random()<.22 else rules[v][0])
 def obs(o,v,s,tag):
  rr=random.Random(f'{seed}:{tag}:{o}:{v}:{s}');op=truth[o,v]
  if rr.random()<.12:op=rr.choice([p for p in OPS if p!=op])
  return o,v,s,B.gold(op,s)
 rows=[obs(o,v,(1,1,0) if rng.random()<.8 else rng.choice(S),f'initial:{j}') for o in range(12) for v in words for j in range(2)]
 used={r[:3] for r in rows};pool=[(o,v,s) for o in range(12) for v in words for s in S if (o,v,s) not in used]
 def tests(ids):return [(o,v,s,B.gold(truth[o,v],s)) for o in ids for v in words for s in S]
 return xs,rows,pool,obs,tests(range(12,16)),tests(range(16,24)),axis,decoy

class Learner:
 def __init__(self,xs,rows,kind='full'):
  self.x=np.array([xs[i] for i in range(24)]);self.words=sorted({r[1] for r in rows});self.wi={w:i for i,w in enumerate(self.words)};self.kind=kind
  self.parts=PARTS if kind=='full' else [()]+([(k,) for k in range(5)]+[None] if kind=='single' else [])
  self.prior=PRIOR if kind=='full' else PRIOR_SINGLE if kind=='single' else np.ones(1)
  self.groups=[];self.count=[];self.share=[]
  for a in self.parts:
   g=np.arange(24) if a is None else np.zeros(24,dtype=int) if not a else sum(self.x[:,k]*(2**j) for j,k in enumerate(a))
   self.groups.append(g);self.count.append(24 if a is None else 2**len(a));self.share.append(0 if a is None else 1/(2**len(a)))
  self.share=np.array(self.share);self.ll=np.zeros((len(self.words),12,U));self.weights={};self.posts={}
  for r in rows:self.add(r,False)
  for i in range(len(self.words)):self.fit(i)
 def add(self,r,fit=True):
  o,v,s,y=r;i=self.wi[v];self.ll[i,o]+=LOGE[STATES[s],:,OI[y]]
  if fit:self.fit(i)
 def fit(self,i):
  logs=[];ps=[]
  for g,n in zip(self.groups,self.count):
   a=np.zeros((n,U));np.add.at(a,g[:12],self.ll[i]);z=logsumexp(a);logs.append(float(np.sum(z-math.log(U))));ps.append(np.exp(a-z[:,None]))
  self.weights[i]=normlog(np.log(self.prior)+logs);self.posts[i]=ps
 def components(self,i,ids):return np.stack([p[g[ids]] for p,g in zip(self.posts[i],self.groups)]) # H,O,U
 def predict(self,i,ids):return np.einsum('h,hou->ou',self.weights[i],self.components(i,ids))
 def acquisition(self,i,policy):
  p=self.components(i,np.arange(12));w=self.weights[i];y=np.einsum('hou,suy->hosy',p,E);mix=np.einsum('h,hosy->osy',w,y);h=entropy(mix);cond=entropy(y)
  model_info=np.maximum(0,h-np.einsum('h,hos->os',w,cond));within=np.maximum(0,cond-np.einsum('hou,su->hos',p,EH))
  if policy=='entropy':return h
  if policy=='model_info':return model_info
  # Surrogate: information about shared partition + operators weighted by fraction of feature space sharing each group. Independent residual contributes zero shared operator information.
  return model_info+np.einsum('h,h,hos->os',w,self.share,within)
 def context(self):
  w=np.array(list(self.weights.values()));p=np.array([self.predict(i,np.arange(12)) for i in range(len(self.words))]);
  return [float(w[:,0].mean()),float(w[:,1:6].sum(axis=1).mean()),float(w[:,6:-1].sum(axis=1).mean()),float(w[:,-1].mean()),float(entropy(w).mean()),float(entropy(p).mean()),float(np.mean(np.max(w,axis=1)))]

def evaluate(m,tests):
 c=[];conf=[];loss=[]
 cache={(o,v):m.predict(m.wi[v],np.array([o]))[0] for o,v in set((r[0],r[1]) for r in tests)}
 for o,v,s,y in tests:
  d=cache[o,v]@CLEAN_E[STATES[s]];j=int(np.argmax(d));c.append(j==OI[y]);conf.append(float(d[j]));loss.append(-math.log(max(1e-12,float(d[OI[y]]))))
 c=np.array(c,dtype=bool);conf=np.array(conf);curve=[]
 for t in TH:
  take=conf>=t;curve.append([int((take&c).sum()),len(c),int(take.sum()),int((take&~c).sum())])
 return curve[2]+[float(np.mean(loss))],curve,int(c.sum())

def trial(xs,rows,pool,obs,tests,seed,policy):
 m=Learner(xs,rows);pool=list(pool);rr=random.Random(seed+22);trace=[];n=0
 for j in range(6):
  if policy=='random':q=rr.choice(pool)
  else:
   sc={v:m.acquisition(i,policy) for v,i in m.wi.items()};q=max(pool,key=lambda q:sc[q[1]][q[0],STATES[q[2]]])
  pool.remove(q);o,v,s=q;unknown=random.Random(f'{seed}:unknown:{q}').random()<.3;answer=None
  if not unknown:answer=obs(o,v,s,'question');m.add(answer);n+=1
  trace.append([o,v,list(s),unknown,None if answer is None else list(answer[3])])
 return evaluate(m,tests),trace,n

def task(seed,reg,training):
 xs,rows,pool,obs,feedback,test,axis,decoy=world(seed,reg);target=feedback if training else test
 old=B.Model(rows,xs);initial={'old_'+k:B.evaluate(old,target,k) for k in B.A_ARMS}
 g=Learner(xs,rows,'global');single=Learner(xs,rows,'single');m=Learner(xs,rows)
 initial.update({'pooled_global':evaluate(g,target)[0],'pooled_single':evaluate(single,target)[0],'pooled_full':evaluate(m,target)[0]})
 old_final,old_q,old_n=B.trajectory(xs,rows,pool,obs,feedback,test,'entropy',seed,old);scores={'old_entropy':B.evaluate(old_final,target)};curves={};forced={};traces={'old_entropy':old_q};answers={'old_entropy':old_n-len(rows)}
 for p in POL:
  (score,curve,f),q,n=trial(xs,rows,pool,obs,target,seed,p);scores[p]=score;curves[p]=curve;forced[p]=f;traces[p]=q;answers[p]=n
 d={'seed':seed,'regime':reg,'context':m.context(),'initial':initial,'policies':scores,'curves':curves,'forced':forced,'questions':traces,'answers':answers,'weights':{v:m.weights[i].tolist() for v,i in m.wi.items()},'axis':axis,'decoy':decoy}
 if training:d['reward']=[initial['pooled_full'][4]-scores[p][4] for p in POL]
 return d

def fit(tasks,shuffle=False):
 x=np.array([t['context'] for t in tasks]);y=np.array([t['reward'] for t in tasks]);rr=np.random.default_rng(17233)
 if shuffle:y=np.stack([rr.permutation(a) for a in y])
 mu=x.mean(axis=0);sd=np.maximum(x.std(axis=0),1e-6);z=np.column_stack((np.ones(len(x)),(x-mu)/sd));pen=np.eye(z.shape[1])*16;pen[0,0]=0;beta=np.linalg.solve(z.T@z+pen,z.T@y)
 return {'mu':mu.tolist(),'sd':sd.tolist(),'beta':beta.tolist(),'mean':y.mean(axis=0).tolist(),'training_worlds':len(x)}
def select(m,context):return POL[int(np.argmax(np.r_[1,(np.array(context)-m['mu'])/m['sd']]@np.array(m['beta'])))]
def summary(worlds,field,arms):return B.summary(worlds,field,arms)
def stats(worlds):
 out={'initial':summary(worlds,'initial',INIT),'questions':summary(worlds,'policies',ARMS),'selected_counts':dict(C.Counter(w['selected']['learned'] for w in worlds)),'answers':{p:statistics.mean(w['answers'][p] for w in worlds) for p in ARMS},'risk_coverage':{},'forced_accuracy':{}}
 for p in ARMS[1:]:
  out['risk_coverage'][p]=[]
  for j,t in enumerate(TH):
   c,n,k,e=[sum(w['curves'][p][j][i] for w in worlds) for i in range(4)];out['risk_coverage'][p].append({'threshold':t,'correct':c/n,'wrong':e/n,'coverage':k/n,'selective_wrong':e/k if k else None,'counts':[c,n,k,e]})
  out['forced_accuracy'][p]=sum(w['forced'][p] for w in worlds)/sum(w['policies'][p][1] for w in worlds)
 return out

# Predeclared contrasts: paired world-level differences, descriptive stratified bootstrap and conservative simultaneous bounded Hoeffding intervals. No test-tuned thresholds.
CONTRASTS=[('initial','pooled_full','old_relevance'),('initial','pooled_full','pooled_global'),('initial','pooled_full','pooled_single'),('policies','entropy','old_entropy'),('policies','transfer','entropy'),('policies','model_info','entropy'),('policies','learned','fixed_best'),('policies','learned','shuffled')]
def comparisons(groups):
 rng=np.random.default_rng(398104);out=[];count=len(CONTRASTS)*3*(len(groups)+1);alpha=.05/count;draws=4096
 step=0
 for f,a,b in CONTRASTS:
  for metric in ('correct','wrong','log_loss'):
   def values(ws):
    aa=np.array([w[f][a] for w in ws]);bb=np.array([w[f][b] for w in ws]);return aa[:,4]-bb[:,4] if metric=='log_loss' else aa[:,0 if metric=='correct' else 3]/aa[:,1]-bb[:,0 if metric=='correct' else 3]/bb[:,1]
   arrays=[values(ws) for ws in groups];boot=[]
   for x in arrays:
    # Chunk to bound RAM. Each world is the resampling unit.
    means=np.concatenate([x[rng.integers(0,len(x),size=(min(256,draws-i),len(x)))].mean(axis=1) for i in range(0,draws,256)]);boot.append(means)
   for label,x,d in [(REG[i],arrays[i],boot[i]) for i in range(len(groups))]+[('Tümü',np.concatenate(arrays),np.average(np.array(boot),axis=0,weights=[len(x) for x in arrays]))]:
    lo,hi=np.quantile(d,[.025,.975]);mean=float(x.mean());bound=-math.log(1e-12) if metric=='log_loss' else 1.;half=2*bound*math.sqrt(math.log(2/alpha)/(2*len(x)));cl=max(-bound,mean-half);ch=min(bound,mean+half);out.append({'field':f,'candidate':a,'baseline':b,'metric':metric,'regime':label,'n':len(x),'difference':mean,'descriptive_bootstrap_ci95':[float(lo),float(hi)],'simultaneous_hoeffding_ci':[cl,ch],'world_differences':x.tolist(),'interpretation':'descriptive' if len(x)<100 else 'candidate_better' if (cl>0 if metric=='correct' else ch<0) else 'candidate_worse' if (ch<0 if metric=='correct' else cl>0) else 'inconclusive'})
   step+=1;B.emit('LAB_PROGRESS',{'step':step,'steps':len(CONTRASTS)*3,'diagnostic':True})
 return {'method':'paired world-level differences; 4096 descriptive bootstrap draws (stratified aggregate); simultaneous Bonferroni Hoeffding intervals over bounded differences, conditional on fixed development artifact; equal-size regimes; no causal or natural-language claim','family_size':count,'entries':out}

def check():
 B.check();assert np.allclose(E.sum(axis=-1),1);assert np.allclose(PRIOR.sum(),1);assert np.allclose(PRIOR_SINGLE.sum(),1)
 xs,rows,pool,ob,fb,te,*_=world(311,5);m=Learner(xs,rows)
 assert set(r[0] for r in rows).isdisjoint(r[0] for r in fb+te);assert set(r[0] for r in fb).isdisjoint(r[0] for r in te)
 for i in m.weights:
  assert np.isclose(m.weights[i].sum(),1);assert np.allclose(m.predict(i,np.arange(24)).sum(axis=1),1);assert np.all(np.isfinite(m.acquisition(i,'transfer')))
 # Independently verify a single group likelihood against enumeration of candidates.
 g=Learner(xs,rows,'global');i=0;raw=np.ones(U)
 for o,v,s,y in rows:
  if v==g.words[i]:raw*=np.maximum(E[STATES[s],:,OI[y]],1e-12)
 assert np.allclose(raw/raw.sum(),g.predict(i,np.array([23]))[0]);assert np.allclose(m.posts[0][-1][23],np.ones(U)/U)
 # A question with no observation cannot update the posterior; no synthetic truth enters model.
 return {'status':'pass','checks':['baseline preflight','normalized likelihoods and priors','object-disjoint partitions','enumerated global posterior','unobserved residual prior','finite acquisition scores']}

def run(path,n,dev,quick=False):
 start=time.monotonic();root=Path(__file__).parent;r={'version':ID,'display_name':TITLE,'state':'running','config':{'development_per_regime':dev,'test_per_regime':n,'worlds':7*(dev+n),'question_budget':6,'threshold':.8,'sources':{p:hashlib.sha256((root/p).read_bytes()).hexdigest() for p in ('run.py','baseline.py')},'limits':'Fixed finite operator family and explicit 5 feature dimensions; Bayesian partition alternatives, not causal discovery. Noise likelihood informed by simulator design; old relevance baseline uses original differing likelihood, so old-vs-new comparison changes likelihood and representation together. Comparisons among pooled models use same likelihood. Synthetic answers (30% unknown), queries limited to training objects. Pooled hypothesis sharing and residual; no real natural-language, humans or tool dispatch. Development explores all arms and uses feedback-object labels; report records compute and question costs separately. New structural regimes are represented by supplied partition family, not unseen primitive laws.'},'runs':[],'development':[],'stages':[]}
 def save():r['elapsed_seconds']=time.monotonic()-start;B.save(path,r)
 planned=7*(dev+n);done=0
 try:
  r['preflight']=check()
  for reg in range(7):
   B.emit('LAB_RUN',{'index':reg+1,'total':15,'arm':'Öğrenme · '+REG[reg]});B.emit('LAB_ELI5',{'text':'Farklı soru yöntemlerini ayrı doğrulama nesnelerindeki hata azalmasıyla değerlendiriyoruz.'});t=time.monotonic()
   for i in range(dev):
    r['development'].append(task(915000000+reg*100000+i,reg,True));done+=1;B.emit('LAB_PROGRESS',{'step':i+1,'steps':dev,'overall_completed':done,'overall_planned':planned,'overall_unit':'worlds'})
   r['runs'].append({'arm':'Öğrenme · '+REG[reg],'status':'complete','exact':0,'total':0,'elapsed_seconds':time.monotonic()-t});save()
  learned=fit(r['development']);shuffled=fit(r['development'],True);fixed=POL[int(np.argmax(learned['mean']))];r['artifact']={'learned':learned,'shuffled':shuffled,'fixed_best':fixed};r['artifact_sha256']=hashlib.sha256(json.dumps(r['artifact'],sort_keys=True).encode()).hexdigest()
  for reg in range(7):
   B.emit('LAB_RUN',{'index':reg+8,'total':15,'arm':'Bağımsız sınav · '+REG[reg]});B.emit('LAB_ELI5',{'text':'Öğrenilen strateji ve sabit yöntemleri yeni nesnelerde, aynı gözlem ve soru bütçesinde sınayacağız.'});stage={'regime':REG[reg],'status':'running','worlds':[]};r['stages'].append(stage);t=time.monotonic()
   for i in range(n):
    d=task(925000000+reg*100000+i,reg,False);d['selected']={'learned':select(learned,d['context']),'shuffled':select(shuffled,d['context']),'fixed_best':fixed}
    for k,p in d['selected'].items():
     for field in ('policies','curves','forced','answers'):d[field][k]=d[field][p]
    stage['worlds'].append(d);done+=1;B.emit('LAB_PROGRESS',{'step':i+1,'steps':n,'overall_completed':done,'overall_planned':planned,'overall_unit':'worlds'})
   stage['summary']=stats(stage['worlds']);stage['status']='complete';r['runs'].append({'arm':'Bağımsız sınav · '+REG[reg],'status':'complete','exact':0,'total':0,'elapsed_seconds':time.monotonic()-t,'summary':stage['summary']});save()
  groups=[s['worlds'] for s in r['stages']];allw=sum(groups,[]);assert len({w['seed'] for w in allw+r['development']})==planned;r['aggregate']=stats(allw);B.emit('LAB_RUN',{'index':15,'total':15,'arm':'Sonuçların karşılaştırmalı denetimi'});B.emit('LAB_ELI5',{'text':'Eşli dünya skorları, güven aralıkları ve risk-kapsama sonuçları hesaplanıyor.'});r['comparisons']=comparisons(groups) if not quick else {'status':'quick only, no intervals'};r['runs'].append({'arm':'Sonuçların karşılaştırmalı denetimi','status':'complete','exact':0,'total':0});r['state']='complete'
 except KeyboardInterrupt:r['state']='interrupted';raise
 except BaseException:r['state']='error';r['error']=traceback.format_exc();raise
 finally:save()
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('mode',nargs='?',default='fresh');a.add_argument('--steps',type=int,default=N);a.add_argument('--output',required=True);a.add_argument('--quick',action='store_true');a.add_argument('--dev',type=int,default=DEV);v=a.parse_args();run(v.output,1 if v.quick else v.steps,1 if v.quick else v.dev,v.quick)
