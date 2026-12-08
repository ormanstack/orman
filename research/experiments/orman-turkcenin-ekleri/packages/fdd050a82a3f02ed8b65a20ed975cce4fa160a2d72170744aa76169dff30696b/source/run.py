"""Controlled regular Turkish nominal morphology, not a natural language benchmark."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='1'
import argparse,collections,itertools,json,math,time,tempfile
import numpy as np
from run_helpers import emit,save
ROOTS='kitap ağaç sokak çiçek köy su göl ev kapı okul araba pencere masa kedi köpek defter kalem taş kuş balık yaprak bahçe çocuk bulut yağmur güneş yıldız deniz dağ orman çimen toprak çanta ayakkabı bardak tabak kaşık çatal bıçak tencere dolap yatak yorgan yastık sandalye koltuk perde halı duvar tavan zemin oda mutfak banyo çatı yol köprü tren gemi uçak otobüs bisiklet motor tekerlek lastik ip tel çivi tahta demir altın gümüş bakır elma armut muz üzüm kiraz erik şeftali kavun karpuz portakal limon soğan patates domates biber salatalık havuç fasulye ekmek peynir zeytin yumurta süt yoğurt pilav çorba tuz şeker un fırın soba saatçi oyuncak bebek top kutu çöp sepet süpürge kova sünger havlu sabun tarak ayna göz kulak burun el ayak diz kol saç diş baş parmak omuz bilek yüz boyun ağız dudak dil yanak kirpik tırnak çene'.split()
V='aeıioöuü'; BACK='aıou'; HARD='fstkçşhp'; OPS=['PL','LOC','ABL']; COMBOS=['PL+LOC','PL+ABL']; TASKS=OPS+COMBOS
SCENARIOS=['regular','noise','synthetic-exceptions']; SEEDS=range(86000,86064); CHECK=[4,8,16,32]; ARMS=['direct-frequency','direct-char','direct-features','compose-char','compose-features','compose-static']; TOTAL=len(SEEDS)*len(SCENARIOS); STEPS=len(CHECK)

def lastv(w):return next((x for x in w[::-1] if x in V),'?')
def standard(w,o):
 a='a' if lastv(w) in BACK else 'e';d='t' if w[-1] in HARD else 'd'
 return 'l'+a+'r' if o=='PL' else d+a+('n' if o=='ABL' else '')
def truth(w,o,exceptions):
 cur=w
 for q in o.split('+'):cur+=exceptions.get((cur,q),standard(cur,q))
 return cur[len(w):]
def nonce(r,n,used):
 out=[]
 while len(out)<n:
  w=''.join([str(r.choice(list('bcdgklmnprstvyzçş'))),str(r.choice(list(V))),str(r.choice(list('bdfgklmnprstvyzçş'))),str(r.choice(list(V))),str(r.choice(list('bdfgklmnprstvyzçş')+['']))])
  if w not in used:used.add(w);out.append(w)
 return out

def world(seed,s):
 r=np.random.default_rng(seed);roots=list(r.permutation(ROOTS));assert len(set(roots))==len(roots)
 sup=roots[:32];real=roots[32:64];novel=nonce(r,32,set(ROOTS));allroots=sup+real+novel;exc={}
 if s=='synthetic-exceptions':
  for w in allroots:
   for o in OPS:
    if r.random()<.18:
     x=standard(w,o);exc[w,o]=x.translate(str.maketrans('ae','ea'))
 data={}
 for o in TASKS:
  rows=[]
  # same 32 support stems, independent order per operation; nested budgets.
  for w in r.permutation(sup):
   y=truth(w,o,exc);v=y
   if s=='noise' and r.random()<.15:v=y.translate(str.maketrans('ae','ea'))
   rows.append([str(w),v])
  data[o]=rows
 test=[dict(stem=w,kind=kind,op=o,truth=truth(w,o,exc),exception=(truth(w,o,exc)!=truth(w,o,{}))) for kind,ws in [('real',real),('nonce',novel)] for w in ws for o in TASKS]
 assert not set(sup)&set(real+novel)
 return data,test

def feat(w,key):
 if key=='none':return ''
 if key=='vowel':return lastv(w)
 if key=='last':return w[-1]
 if key=='tail':return w[-2:]
 if key=='vowel+last':return lastv(w)+w[-1]
 if key=='harmony':return str(lastv(w) in BACK)
 if key=='hard':return str(w[-1] in HARD)
 if key=='harmony+hard':return str((lastv(w) in BACK,w[-1] in HARD))
 raise KeyError(key)
RAW=['none','vowel','last','tail','vowel+last']; INFORMED=RAW+['harmony','hard','harmony+hard']

def ngrams(w):return set(('^'+w+'$')[i:i+n] for n in (1,2,3) for i in range(len(w)+3-n))
class Model:
 def __init__(self,rows,mode):
  self.rows=rows;self.mode=mode;self.labels=sorted(set(y for _,y in rows));self.L=len(self.labels);self.count=collections.Counter(y for _,y in rows);self.parts=[];self.ng=[ngrams(w) for w,_ in rows]
  if not self.L:return
  if mode in ('char','features'):
   keys=RAW if mode=='char' else INFORMED;logs=[]
   for k in keys:
    cells=collections.defaultdict(collections.Counter)
    for w,y in rows:cells[feat(w,k)][y]+=1
    # Integrated categorical likelihood, symmetric Dirichlet with total mass 1.
    a=1/self.L;ll=0.
    for c in cells.values():ll+=math.lgamma(1)-math.lgamma(sum(c.values())+1)+sum(math.lgamma(c[y]+a)-math.lgamma(a) for y in self.labels)
    logs.append(ll);self.parts.append((k,cells))
   self.weights=np.exp(np.array(logs)-max(logs));self.weights/=self.weights.sum()
 def predict(self,w):
  if not self.L:return {}
  a=1/self.L
  if self.mode=='frequency':return {y:(self.count[y]+a)/(len(self.rows)+1) for y in self.labels}
  p=dict.fromkeys(self.labels,0.)
  for weight,(k,cells) in zip(self.weights,self.parts):
   c=cells.get(feat(w,k),{});n=sum(c.values())
   for y in self.labels:p[y]+=float(weight)*(c.get(y,0)+a)/(n+1)
  return p

def composed(models,w,o,static=False):
 p={'':1.}
 for q in o.split('+'):
  out=collections.defaultdict(float)
  for prefix,mass in p.items():
   for suffix,prob in models[q].predict(w if static else w+prefix).items():out[prefix+suffix]+=mass*prob
  p=out
 return p

def one(seed,s,index=1,live=False):
 data,test=world(seed,s);r=dict(seed=seed,scenario=s,arm=s,status='complete',support=data,test=test,arms={a:dict(rows=[]) for a in ARMS})
 if live:emit('LAB_RUN',dict(index=index,total=TOTAL,arm=s,seed=seed))
 for i,n in enumerate(CHECK,1):
  # Both combination operations have 0,1,2,4 examples respectively. All arms receive same record pool.
  cn={4:0,8:1,16:2,32:4}[n];models={mode:{o:Model(data[o][:(n if o in OPS else cn)],mode) for o in TASKS} for mode in ('frequency','char','features')}
  for arm in ARMS:
   mode={'direct-frequency':'frequency','direct-char':'char','direct-features':'features','compose-char':'char','compose-features':'features','compose-static':'features'}[arm];ms=models[mode];pred=[];conf=[]
   for t in test:
    w,o=t['stem'],t['op'];p=composed(ms,w,o,arm=='compose-static') if arm.startswith('compose') else ms[o].predict(w)
    if p:best=max(sorted(p),key=p.get);pred.append(best);conf.append(p[best])
    else:pred.append(None);conf.append(0.)
   ok=np.array([p==t['truth'] for p,t in zip(pred,test)]);sel=np.array(conf)>=.9;groups={}
   for kind in ('real','nonce'):
    for typ in ('primitive','combo'):
     mask=np.array([t['kind']==kind and (t['op'] in OPS)==(typ=='primitive') for t in test]);groups[kind+'-'+typ]=dict(correct=int((ok&mask).sum()),total=int(mask.sum()),selected=int((sel&mask).sum()),selected_correct=int((sel&ok&mask).sum()))
   # combination only used for the main score; all predictions retained for audit
   mask=np.array([t['op'] in COMBOS for t in test]);m=dict(budget=n,combo_support=cn,correct=int((ok&mask).sum()),total=int(mask.sum()),selected_total=int((sel&mask).sum()),selected_correct=int((sel&ok&mask).sum()),groups=groups,predictions=pred,confidence=conf);r['arms'][arm]['rows'].append(m)
  if live:emit('LAB_PROGRESS',dict(step=i,steps=STEPS))
 a=r['arms']['compose-features']['rows'][-1];r['tests']=dict(final=dict(groups=dict(all=dict(exact=a['correct'],total=a['total']))))
 if live:
  m={k:r['arms'][v]['rows'][-1] for k,v in [('features','compose-features'),('raw','compose-char'),('direct','direct-features'),('static','compose-static')]};emit('LAB_LIVE',dict(run=index,step=STEPS,phase='final',metrics={k:dict(correct=v['correct'],total=v['total']) for k,v in m.items()}))
 return r

def run(path,plan=None,live=True):
 t=time.monotonic();r=dict(version='turkcenin-ekleri-1',experiment='Türkçenin Ekleri',display_name='Türkçenin Ekleri',state='running',config=dict(seeds=list(SEEDS),scenarios=SCENARIOS,arms=ARMS,checkpoints=CHECK,roots=ROOTS,limitations=['Researcher supplies operation identity, composition order and affix-only segmentation; only regular nominal morphology, not language understanding.','Finite manually chosen common roots, generator supplies gold; nonce stems not human validated. Artificial exceptions/noise are not claimed as Turkish.','Raw features include last-vowel identity (vowel inventory supplied); informed features additionally supply harmony and hard-final grouping, no suffix rule supplied. Both train suffix probabilities from examples.','Composition ignores combo examples; direct models cannot infer unseen suffix labels at zero examples. Static comparator applies second operation to original stem. Confidence is not calibrated.','64 paired seeds share root pool; results only generalize to this protocol. No external datasets imported.']),runs=[])
 try:
  for i,(seed,s) in enumerate(plan if plan is not None else itertools.product(SEEDS,SCENARIOS),1):
   r['runs'].append(one(seed,s,i,live))
   if i%16==0:save(path,r)
  r['state']='complete'
 except BaseException as e:r['state']='error';r['error']=repr(e);raise
 finally:r['elapsed_seconds']=time.monotonic()-t;save(path,r)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('mode',nargs='?',default='fresh');p.add_argument('--steps',type=int,default=STEPS);p.add_argument('--output');p.add_argument('--self-test',action='store_true');a=p.parse_args()
 if a.self_test:
  assert truth('kitap','PL+LOC',{})=='larda' and truth('çiçek','PL+ABL',{})=='lerden' and truth('kitap','LOC',{})=='ta'
  with tempfile.TemporaryDirectory() as t:
   f=os.path.join(t,'r.json');run(f,list(itertools.product([17,18],SCENARIOS)),False);r=json.load(open(f));assert r['state']=='complete' and len(r['runs'])==6
   for row in r['runs']:
    for arm in row['arms'].values():
     for m in arm['rows']:
      idx=[i for i,x in enumerate(row['test']) if x['op'] in COMBOS];ok=[m['predictions'][i]==row['test'][i]['truth'] for i in idx];sel=[m['confidence'][i]>=.9 for i in idx];assert m['correct']==sum(ok) and m['total']==len(idx) and m['selected_total']==sum(sel) and m['selected_correct']==sum(a and b for a,b in zip(ok,sel))
   print('6 worlds, 36 arms, 144 checkpoints; passed')
 elif a.output and a.steps==STEPS:run(a.output)
 else:raise SystemExit('Expected --steps 4 --output path')
