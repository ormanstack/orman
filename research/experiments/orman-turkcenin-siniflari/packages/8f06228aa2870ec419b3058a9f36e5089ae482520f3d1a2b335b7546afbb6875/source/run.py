"""Induce cue classes from auxiliary Turkish suffix observations, no live-specific UI."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import argparse,collections,itertools,json,math,time,tempfile
import numpy as np
from world import ROOTS,V,BACK,HARD,OPS,COMBOS,TASKS,lastv,truth,nonce
from run_helpers import emit,save
SEEDS=range(87000,87096);SCENARIOS=['regular','noisy','held-vowel','held-final'];ARMS=['raw','induced','shuffled','oracle'];CHECK=[2,4,8,16];TOTAL=len(SEEDS)*len(SCENARIOS);STEPS=len(CHECK)

def world(seed,s):
 r=np.random.default_rng(seed);pool=list(r.permutation(ROOTS));novel=nonce(r,64,set(ROOTS));held=None
 if s=='held-vowel':held=str(r.choice(list(V)))
 if s=='held-final':held=str(r.choice(list('tkşçpdsnzrlm')))
 def allowed(w):return lastv(w)!=held if s=='held-vowel' else w[-1]!=held if s=='held-final' else True
 support=[w for w in pool if allowed(w)][:40];assert len(support)==40
 real=[w for w in pool if w not in support][:40];test=[]
 for kind,ws in [('real',real),('nonce',novel)]:
  for w in ws:
   for op in ['ABL','PL+ABL','PL+LOC']:
    test.append(dict(stem=w,kind=kind,op=op,truth=truth(w,op,{}),held=not allowed(w)))
 rows={}
 for op in OPS:
  rows[op]=[]
  for w in r.permutation(support):
   y=truth(w,op,{})
   if s=='noisy' and r.random()<.15:
    if op=='PL' or r.random()<.5:y=y.translate(str.maketrans('ae','ea'))
    else:y=('t' if y[0]=='d' else 'd')+y[1:]
   rows[op].append([str(w),y])
 return rows,test,held

def induce(rows,seed):
 # Cue and output-component extraction supplied; class memberships learned from PL/LOC only.
 vc=collections.defaultdict(collections.Counter);fc=collections.defaultdict(collections.Counter)
 for op in ['PL','LOC']:
  for w,y in rows[op]:
   vc[lastv(w)][lastv(y)]+=1
   if op=='LOC':fc[w[-1]][y[0]]+=1
 def labels(c):return {k:max(sorted(v),key=v.get) for k,v in c.items() if len(v)==1 or v.most_common(2)[0][1]>v.most_common(2)[1][1]}
 a,b=labels(vc),labels(fc);r=np.random.default_rng(seed+991)
 def shuffle(d):return dict(zip(sorted(d),r.permutation([d[k] for k in sorted(d)]).tolist()))
 return (a,b),(shuffle(a),shuffle(b))

def features(w,mode,maps):
 x=lastv(w);f=w[-1];d={'none':'','vowel':x,'last':f,'tail':w[-2:],'vowel+last':x+'|'+f}
 if mode!='raw':
  if mode=='oracle':a=str(x in BACK);b=str(f in HARD)
  else:a=maps[0].get(x,'?'+x);b=maps[1].get(f,'?'+f)
  d.update({'group-v':a,'group-f':b,'group-vf':a+'|'+b})
 return d

class Model:
 def __init__(self,rows,mode,maps):
  self.mode=mode;self.maps=maps;self.labels=sorted(set(y for _,y in rows));self.parts=[];logs=[];L=len(self.labels);a=1/L
  for key in features(rows[0][0],mode,maps):
   cells=collections.defaultdict(collections.Counter)
   for w,y in rows:cells[features(w,mode,maps)[key]][y]+=1
   ll=sum(-math.lgamma(sum(c.values())+1)+sum(math.lgamma(c[y]+a)-math.lgamma(a) for y in self.labels) for c in cells.values())
   logs.append(ll);self.parts.append((key,cells))
  self.weights=np.exp(np.array(logs)-max(logs));self.weights/=self.weights.sum()
 def predict(self,w):
  d=features(w,self.mode,self.maps);p=dict.fromkeys(self.labels,0.);a=1/len(p)
  for weight,(key,cells) in zip(self.weights,self.parts):
   c=cells.get(d[key],{});n=sum(c.values())
   for y in p:p[y]+=float(weight)*(c.get(y,0)+a)/(n+1)
  return p

def compose(ms,w,op):
 p={'':1.}
 for q in op.split('+'):
  out=collections.defaultdict(float)
  for pref,m in p.items():
   for y,v in ms[q].predict(w+pref).items():out[pref+y]+=m*v
  p=out
 return max(sorted(p),key=p.get),max(p.values())

def metrics(test,pred,conf):
 groups={};ok=np.array([x==t['truth'] for x,t in zip(pred,test)]);sel=np.array(conf)>=.9
 for g,mask in [('all',[True]*len(test)),('nonce',[t['kind']=='nonce' for t in test]),('nonce-combo',[t['kind']=='nonce' and '+' in t['op'] for t in test]),('nonce-abl',[t['kind']=='nonce' and t['op']=='ABL' for t in test]),('held',[t['held'] for t in test]),('known',[not t['held'] for t in test])]:
  mask=np.array(mask,dtype=bool);groups[g]=dict(correct=int(sum(ok&mask)),total=int(sum(mask)),selected=int(sum(sel&mask)),selected_correct=int(sum(sel&ok&mask)))
 return groups

def one(seed,s,index=1,progress=False):
 data,test,held=world(seed,s);maps,shuffle=induce(data,seed);out=dict(seed=seed,scenario=s,arm=s,status='complete',held=held,support=data,test=test,induced=maps,shuffled=shuffle,arms={a:[] for a in ARMS})
 if progress:emit('LAB_RUN',dict(index=index,total=TOTAL,arm=s,seed=seed))
 for i,k in enumerate(CHECK,1):
  for arm in ARMS:
   mm=shuffle if arm=='shuffled' else maps;ms={op:Model(data[op][:k if op=='ABL' else 40],arm,mm) for op in OPS};pred=[];conf=[]
   for t in test:
    y,p=compose(ms,t['stem'],t['op']);pred.append(y);conf.append(p)
   out['arms'][arm].append(dict(budget=k,groups=metrics(test,pred,conf),predictions=pred,confidence=conf))
  if progress:emit('LAB_PROGRESS',dict(step=i,steps=STEPS))
 m=out['arms']['induced'][-1]['groups']['all'];out['tests']=dict(final=dict(groups=dict(all=dict(exact=m['correct'],total=m['total']))));return out

def summarize(runs):
 out=[];rng=np.random.default_rng(104);primary=[]
 for s in SCENARIOS:
  rs=[r for r in runs if r['scenario']==s]
  if not rs:continue
  for i,k in enumerate(CHECK):
   for g in ['nonce-abl','nonce-combo','held','known']:
    for a in ARMS:
     ms=[r['arms'][a][i]['groups'][g] for r in rs];c=sum(m['correct'] for m in ms);n=sum(m['total'] for m in ms);out.append(dict(scenario=s,budget=k,group=g,arm=a,correct=c,total=n,accuracy=c/n if n else None))
  for baseline in ['raw','shuffled','oracle']:
   i=2;g='nonce-abl';diff=[]
   for r in rs:
    a=r['arms']['induced'][i]['groups'][g];b=r['arms'][baseline][i]['groups'][g];diff.append(a['correct']/a['total']-b['correct']/b['total'])
   v=np.array(diff);ix=rng.integers(0,len(v),(10000,len(v)));lo,hi=np.quantile(v[ix].mean(1),[.025,.975]);primary.append(dict(scenario=s,budget=8,group=g,comparison='induced-minus-'+baseline,n_seeds=len(v),difference=float(v.mean()),ci95=[float(lo),float(hi)],interpretation='üstünlük sinyali' if lo>0 else 'geride kalma sinyali' if hi<0 else 'fark gösterilemedi'))
 return dict(aggregates=out,paired_seed_bootstrap=primary,conclusion='Ana ölçüt 8 ABL örneğinde yeni yapay köklerde doğruluk. Öğrenilen sınıflar ham ve karıştırılmış kontrollerden üstünse aktarım lehine kanıt; oracle karşılaştırması kalan boşluğu gösterir. Eksik sembollerde sınıf genellemesi ayrıca ölçülür. Bu yorum yalnızca tanımlı çekim üreticisi için geçerlidir.')

def run(path,plan=None,progress=True):
 t=time.monotonic();r=dict(version='turkcenin-siniflari-1',experiment='Türkçenin Sınıfları',display_name='Türkçenin Sınıfları',state='running',config=dict(seeds=list(SEEDS),scenarios=SCENARIOS,arms=ARMS,checkpoints=CHECK,limitations=['Operation identity, root/affix boundary, vowel inventory, output cue positions and chain order are supplied; grouping memberships alone learned.','Auxiliary PL/LOC 40 each; ABL 2/4/8/16; same evidence for all arms but grouping methods use auxiliary supervision differently.','Regular generator, not natural conversation; synthetic noise; unseen symbol categories cannot be identified without evidence.','Shuffled comparator preserves learned class cardinalities but may coincidentally retain memberships. Shared finite root pool, paired seed intervals conditional on protocol.']),runs=[])
 try:
  for i,(seed,s) in enumerate(plan if plan is not None else itertools.product(SEEDS,SCENARIOS),1):
   r['runs'].append(one(seed,s,i,progress))
   if i%32==0:save(path,r)
  r['summary']=summarize(r['runs']);r['state']='complete'
 except BaseException as e:r['state']='error';r['error']=repr(e);raise
 finally:r['elapsed_seconds']=time.monotonic()-t;save(path,r)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('mode',nargs='?',default='fresh');p.add_argument('--steps',type=int,default=STEPS);p.add_argument('--output');p.add_argument('--self-test',action='store_true');a=p.parse_args()
 if a.self_test:
  with tempfile.TemporaryDirectory() as t:
   f=os.path.join(t,'r.json');run(f,list(itertools.product([17,18],SCENARIOS)),False);r=json.load(open(f));assert r['state']=='complete' and len(r['runs'])==8
   for row in r['runs']:
    assert len(row['test'])==312
    for arm in row['arms'].values():
     for m in arm:assert m['groups']==metrics(row['test'],m['predictions'],m['confidence'])
   assert len(r['summary']['paired_seed_bootstrap'])==12
  print('8 worlds, 128 checkpoints, report summary verified')
 elif a.output and a.steps==STEPS:run(a.output)
 else:raise SystemExit('Expected --steps 4 --output path')
