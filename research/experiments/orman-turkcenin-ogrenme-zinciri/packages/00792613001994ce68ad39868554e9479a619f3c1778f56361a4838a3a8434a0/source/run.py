"""Linked boundary -> cue classes -> new operation -> composition, controlled morphology."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import argparse,collections as C,itertools,json,time,tempfile
import numpy as np
from world import ROOTS,V,BACK,HARD,lastv,standard,nonce
from run_helpers import emit,save
SEEDS=range(88000,88256); SCENARIOS=['clean','sparse-contrast','no-contrast','noise','held-vowel','held-final','wrong-pair','combined']; ARMS=['surface-class','contrast-raw','contrast-class','gold-raw','gold-class','oracle-class']; CHECK=[4,8,16,32,64]; TOTAL=len(SEEDS)*len(SCENARIOS); STEPS=len(CHECK)
OPS=['PL','LOC','ABL','DAT']; GROUPS=['boundary-shared','boundary-single','class-transfer','old-chain','new-op','new-chain','new-chain-parse']; LIMITS=['Regular concatenative rule generator on real and nonce roots; no true natural language or lexical exceptions. Same-lexeme pairing and operation labels/order supplied except deliberately corrupted pairs. Vowel inventory and last-vowel/last-letter cues supplied.','Gold arms see gold training roots; oracle-class additionally receives known sound classes. All use same underlying examples but information differs. No claim equal information or free discovery.','New DAT is learned from labelled examples, not given to learners as a rule. DAT uses supplied vowel-final feature. All test roots disjoint from training; real roots fixed; nonce roots may resemble real ones. No true case semantics.','No-contrast condition intentionally weakens identification; wrong-pair and noise are synthetic. Confidence is not calibrated; abstention counted incorrect.','Comparisons across seed clusters conditional on generator, not independent tokens. Final predictions retained; intermediate counts and deterministic seed permit audit.']
def suffix(w,o):
 if o=='DAT':return ('y' if w[-1] in V else '')+('a' if lastv(w) in BACK else 'e')
 return standard(w,o)
def form(w,op):
 for o in op.split('+'):w+=suffix(w,o)
 return w
def lcp(a,b):
 i=0
 while i<min(len(a),len(b)) and a[i]==b[i]:i+=1
 return a[:i]
def make(seed,s):
 r=np.random.default_rng(seed);pool=list(r.permutation(ROOTS)); held=str(r.choice(list(V))) if s=='held-vowel' else str(r.choice(list('tkşçpdsnzrlm'))) if s=='held-final' else None
 def allow(w):return lastv(w)!=held if s=='held-vowel' else w[-1]!=held if s=='held-final' else True
 # Training pools separate for base and new operation; nonce fills sparse real pool.
 nn=nonce(r,320,set(ROOTS)); avail=[w for w in pool+nn if allow(w)];base=avail[:64];new=avail[64:80];used=set(base+new);real=[w for w in pool if w not in used][:32];nov=[w for w in nn if w not in used][:48];
 def row(w,a,b,bad=False):
  x,y=form(w,a),form(w,b)
  if bad:y=form(str(r.choice([z for z in base if z!=w])),b)
  elif s in ('noise','combined') and r.random()<.15:y=y[:-1]+str(r.choice(list('aeğz')))
  return (w,a,b,x,y)
 rows=[]
 for w in base:
  p=0 if s=='no-contrast' else .25 if s in ('sparse-contrast','combined') else 1
  a,b=('PL',str(r.choice(['LOC','ABL']))) if r.random()<p else ('LOC','ABL')
  rows.append(row(w,a,b,s in ('wrong-pair','combined') and r.random()<.15))
 # New operation has a paired familiar operation, not an explicit root.
 extra=[row(w,'PL' if s!='no-contrast' else 'LOC','DAT',s in ('wrong-pair','combined') and r.random()<.15) for w in new]
 return rows,extra,real+nov,held,len(real)
def inventory(rows,arm):
 d={o:C.Counter() for o in OPS}
 for w,a,b,x,y in rows:
  if arm.startswith('gold') or arm=='oracle-class':
   for o,f in [(a,x),(b,y)]:
    if f.startswith(w) and len(f)>len(w):d[o][f[len(w):]]+=1
  elif arm.startswith('surface'):
   for o,f in [(a,x),(b,y)]:
    for k in range(1,min(5,len(f)-1)+1):d[o][f[-k:]]+=1
  else:
   p=lcp(x,y)
   if p and len(p)<min(len(x),len(y)):d[a][x[len(p):]]+=1;d[b][y[len(p):]]+=1
 if arm.startswith('surface'):d={o:C.Counter({k:n for k,n in c.items() if n>=2}) for o,c in d.items()}
 return d
def tails(d,op):
 return set(''.join(p) for p in itertools.product(*(list(d[o]) for o in op.split('+'))))
def roots(d,op,f):return {f[:-len(t)] for t in tails(d,op) if t and len(t)<len(f) and f.endswith(t)}
def parse(d,ops,forms):
 c=set.intersection(*(roots(d,o,f) for o,f in zip(ops,forms)))
 return min(c,key=lambda x:(len(x),x)) if c else None
def triples(rows,d,arm):
 out=[]
 for w,a,b,x,y in rows:
  root=w if arm.startswith('gold') or arm=='oracle-class' else parse(d,[a,b],[x,y])
  if root:
   for o,f in [(a,x),(b,y)]:
    if f.startswith(root) and len(f)>len(root):out.append((root,o,f[len(root):]))
 return out
def mode(c):
 if not c:return None
 m=max(c.values());return min(k for k,n in c.items() if n==m)
def classes(ts,arm):
 v=C.defaultdict(C.Counter); f=C.defaultdict(C.Counter)
 for w,o,y in ts:
  if o in ('PL','LOC','ABL'):
   q=next((x for x in y if x in 'ae'),None)
   if q:v[lastv(w)][q]+=1
   if o in ('LOC','ABL') and y[0] in 'dt':f[w[-1]][y[0]]+=1
 if arm=='oracle-class':return ({x:'a' if x in BACK else 'e' for x in V},{x:'t' if x in HARD else 'd' for x in 'abcçdefgğhıijklmnoöprsştuüvyz'})
 return ({k:mode(c) for k,c in v.items()},{k:mode(c) for k,c in f.items()})
def keys(w,o,arm,cl):
 a,b=lastv(w),w[-1];vf=str(b in V);raw=(a,b) if o in ('LOC','ABL') else (a,vf) if o=='DAT' else (a,)
 x,y=cl[0].get(a),cl[1].get(b)
 group=(x,y) if o in ('LOC','ABL') else (x,vf) if o=='DAT' else (x,)
 return ([('group',)+group] if 'class' in arm and None not in group else [])+[('raw',)+raw,('global',)]
def models(ts,arm,cl):
 d={o:C.defaultdict(C.Counter) for o in OPS}
 for w,o,y in ts:
  for k in keys(w,o,arm,cl):d[o][k][y]+=1
 return d
def generate(m,w,op,arm,cl):
 for o in op.split('+'):
  y=next((mode(m[o][k]) for k in keys(w,o,arm,cl) if k in m[o]),None)
  if y is None:return None
  w+=y
 return w
def evaluate(rows,extra,ws,arm):
 d=inventory(rows,arm); ts=triples(rows,d,arm);cl=classes(ts,arm); newts=[]
 for w,a,b,x,y in extra:
  root=w if arm.startswith('gold') or arm=='oracle-class' else parse(d,[a],[x])
  if root and y.startswith(root) and len(y)>len(root):newts.append((root,b,y[len(root):]))
 for w,o,y in newts:d[o][y]+=1
 m=models(ts+newts,arm,cl); pred={g:[] for g in GROUPS}; truth={g:[] for g in GROUPS}
 # Cache only relevant suffix combinations; no oracle test boundary.
 dt={o:tails(d,o) for o in ['LOC','ABL','PL+DAT','PL+ABL']}
 def p(ops,forms):
  c=set.intersection(*({f[:-len(t)] for t in dt[o] if t and len(t)<len(f) and f.endswith(t)} for o,f in zip(ops,forms)))
  return min(c,key=lambda x:(len(x),x)) if c else None
 for w in ws:
  pred['boundary-shared'].append(p(['LOC','ABL'],[form(w,'LOC'),form(w,'ABL')]))
  pred['boundary-single'].append(p(['ABL'],[form(w,'ABL')]))
  pred['new-chain-parse'].append(p(['PL+DAT','PL+ABL'],[form(w,'PL+DAT'),form(w,'PL+ABL')]))
  for g in ['boundary-shared','boundary-single','new-chain-parse']:truth[g].append(w)
  for g,o in [('class-transfer','ABL'),('old-chain','PL+ABL'),('new-op','DAT'),('new-chain','PL+DAT')]:
   pred[g].append(generate(m,w,o,arm,cl));truth[g].append(form(w,o))
 return pred,truth,dict(base_parsed=len(ts),new_parsed=len(newts),classes=[len(c) for c in cl])
def metrics(pred,truth,nreal):
 out={}
 for g in GROUPS:
  for name,sl in [('all',slice(None)),('nonce',slice(nreal,None)),('real',slice(0,nreal))]:
   p,t=pred[g][sl],truth[g][sl];out[g+'-'+name]=dict(correct=sum(x==y for x,y in zip(p,t)),total=len(t),answered=sum(x is not None for x in p))
 return out
def one(seed,s,index=1,progress=False):
 rows,extra,ws,held,nreal=make(seed,s);out=dict(seed=seed,scenario=s,arm=s,status='complete',held=held,nreal=nreal,arms={a:[] for a in ARMS})
 if progress:emit('LAB_RUN',dict(index=index,total=TOTAL,arm=s,seed=seed))
 for i,k in enumerate(CHECK,1):
  for a in ARMS:
   p,t,diag=evaluate(rows[:k],extra[:k//4],ws,a);m=dict(budget=k,new_budget=k//4,groups=metrics(p,t,nreal),diagnostics=diag)
   if i==STEPS:m['predictions']=p;out['truth']=t
   out['arms'][a].append(m)
  if progress:emit('LAB_PROGRESS',dict(step=i,steps=STEPS))
 m=out['arms']['contrast-class'][-1]['groups']['new-chain-all'];out['tests']=dict(final=dict(groups=dict(all=dict(exact=m['correct'],total=m['total']))));return out
def summarize(runs):
 agg=[];pairs=[];rng=np.random.default_rng(881)
 for s in SCENARIOS:
  rs=[r for r in runs if r['scenario']==s]
  if not rs:continue
  for i,k in enumerate(CHECK):
   for a in ARMS:
    for g in rs[0]['arms'][a][i]['groups']:
     ms=[r['arms'][a][i]['groups'][g] for r in rs];m={key:sum(x[key] for x in ms) for key in ms[0]};agg.append(dict(scenario=s,budget=k,arm=a,group=g,**m,accuracy=m['correct']/m['total'],coverage=m['answered']/m['total']))
  for g,a,b in [('boundary-shared-nonce','contrast-class','surface-class'),('class-transfer-nonce','contrast-class','contrast-raw'),('new-chain-nonce','contrast-class','contrast-raw'),('new-chain-nonce','contrast-class','gold-class'),('new-chain-parse-nonce','contrast-class','surface-class'),('new-chain-nonce','gold-class','oracle-class')]:
   i=4;v=np.array([(r['arms'][a][i]['groups'][g]['correct']-r['arms'][b][i]['groups'][g]['correct'])/r['arms'][a][i]['groups'][g]['total'] for r in rs]);ix=rng.integers(0,len(v),(10000,len(v)));lo,hi=np.quantile(v[ix].mean(1),[.025,.975]);pairs.append(dict(scenario=s,group=g,comparison=a+'-minus-'+b,n_seeds=len(v),difference=float(v.mean()),ci95=[float(lo),float(hi)],interpretation='üstünlük sinyali' if lo>0 else 'geride kalma sinyali' if hi<0 else 'fark gösterilemedi'))
 return dict(aggregates=agg,paired_seed_bootstrap=pairs,conclusion='Birincil: temiz koşulda nonce yeni zincir contrast-class–contrast-raw. Diğer karşılaştırmalar ve koşullar tanısal. Gold training sınırlarının etkisi bağımsız; altın test kökü verilmez (üretim görevi zaten kök alır).')
def run(path,plan=None,progress=True):
 t=time.monotonic();r=dict(version='turkcenin-ogrenme-zinciri-1',experiment='Türkçenin Öğrenme Zinciri',display_name='Türkçenin Öğrenme Zinciri',state='running',config=dict(seeds=list(SEEDS),scenarios=SCENARIOS,arms=ARMS,checkpoints=CHECK,limitations=LIMITS),runs=[])
 try:
  for i,(seed,s) in enumerate(plan if plan is not None else itertools.product(SEEDS,SCENARIOS),1):
   r['runs'].append(one(seed,s,i,progress))
   if i%128==0:save(path,r)
  r['summary']=summarize(r['runs']);r['state']='complete'
 except BaseException as e:r['state']='error';r['error']=repr(e);raise
 finally:r['elapsed_seconds']=time.monotonic()-t;save(path,r)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('mode',nargs='?',default='fresh');p.add_argument('--steps',type=int,default=STEPS);p.add_argument('--output');p.add_argument('--self-test',action='store_true');a=p.parse_args()
 if a.self_test:
  with tempfile.TemporaryDirectory() as t:
   f=os.path.join(t,'r.json');run(f,list(itertools.product([17,18],SCENARIOS)),False);r=json.load(open(f));assert r['state']=='complete' and len(r['runs'])==16
   for row in r['runs']:
    base,new,ws,held,nreal=make(row['seed'],row['scenario']);assert not set(ws)&{x[0] for x in base+new}
    for arm in row['arms'].values():assert arm[-1]['groups']==metrics(arm[-1]['predictions'],row['truth'],row['nreal'])
   assert len(r['summary']['paired_seed_bootstrap'])==48
  print('16 worlds, 480 checkpoints, final metrics verified')
 elif a.output and a.steps==STEPS:run(a.output)
 else:raise SystemExit('Expected --steps 5 --output path')
