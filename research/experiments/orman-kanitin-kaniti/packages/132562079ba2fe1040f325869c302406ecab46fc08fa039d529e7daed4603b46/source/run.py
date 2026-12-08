"""Controlled reliability and identifiability with imperfect audits."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import argparse,itertools,json,math,time
import numpy as np
from run_helpers import emit,save
X=np.array(list(itertools.product((0,1),repeat=8)),dtype=np.int8)
# Every Boolean affine parity, including its complement. No oracle rule is exposed.
H=np.concatenate([(X@X.T)%2,1-(X@X.T)%2],axis=0).astype(np.int8)
N=len(H); SEEDS=range(82000,82064); SCENARIOS=['independent','bad-audit','audit-copy','collusion','random','adversarial']; ANCHORS=[0,4]
ARMS=['gold-only','trust-audit','optimistic','symmetric','dependence','oracle']; CHECK=[4,8,16,32]; TOTAL=len(SEEDS)*len(SCENARIOS)*len(ANCHORS); STEPS=len(ARMS)
# Specific ordered Bernoulli likelihood integrated under beta prior.
def beta_table(a,b):
 return np.array([[math.lgamma(i+a)+math.lgamma(j+b)-math.lgamma(i+j+a+b)-math.lgamma(a)-math.lgamma(b)+math.lgamma(a+b) for j in range(33)] for i in range(33)])
SYM=beta_table(1,1); OPT=beta_table(2,5)
CONFIG={
'independent':([.10,.20,.30,.10],False,-1),
'bad-audit':([.12,.23,.30,.75],False,-1),
'audit-copy':([.35,.20,.25,.35],False,0),
'collusion':([.70,.70,.16,.70],True,0),
'random':([.50,.50,.50,.50],False,-1),
'adversarial':([.72,.68,.65,.82],False,-1)}
def world(seed,s):
 rng=np.random.default_rng(seed); perm=rng.permutation(256); gold,pool,test=perm[:4],perm[4:36],perm[36:]; h=int(rng.integers(N)); rates,copy,ac=CONFIG[s]; rates=np.array(rates)
 err=rng.random((32,4))<rates
 if copy:err[:,1]=err[:,0]
 if ac>=0:err[:,3]=err[:,ac]
 obs=H[h,pool,None]^err
 audits=np.arange(3,32,4) # identical schedule for all arms
 return dict(h=h,gold=gold,pool=pool,test=test,truth=H[h,test],gold_truth=H[h,gold],obs=obs,audits=audits,rates=rates,copy=copy,ac=ac)
def norm(log):
 q=np.exp(log-np.max(log));return q/q.sum()
def infer(w,n,k,arm):
 p=H[:,w['pool'][:n]];o=w['obs'][:n];ix=w['audits'][w['audits']<n];n_a=len(ix)
 err=(p[:,:,None]!=o[None,:,:3]).sum(1); ae=(p[:,ix]!=o[None,ix,3]).sum(1); err=np.column_stack([err,ae]); count=np.array([n,n,n,n_a]); good=count-err
 if arm=='gold-only':ll=np.zeros(N)
 elif arm=='trust-audit':
  rate=np.array([.2,.2,.2,.01]);ll=(err*np.log(rate)+good*np.log1p(-rate)).sum(1)
 elif arm=='optimistic':ll=OPT[err,good].sum(1)
 elif arm=='symmetric':ll=SYM[err,good].sum(1)
 elif arm=='oracle':
  rate=w['rates'];l=err*np.log(rate)+good*np.log1p(-rate)
  if w['copy']:l[:,1]=0
  if w['ac']>=0:l[:,3]=0
  ll=l.sum(1)
 else:
  # Mixture over 8 exact-copy graphs, supplied candidate family. Rates are integrated, not known.
  # Matching observed copy pairs contribute deterministic probability 1, mismatches probability 0.
  l=SYM[err,good];parts=[]
  for c in (False,True):
   for a in (-1,0,1,2):
    if c and np.any(o[:,0]!=o[:,1]):continue
    if a>=0 and np.any(o[ix,a]!=o[ix,3]):continue
    keep=[0,2]+([] if c else [1])+([3] if a==-1 else [])
    prior=(.3 if c else .7)*(.7 if a==-1 else .1)
    parts.append(l[:,keep].sum(1)+math.log(prior))
  ll=np.logaddexp.reduce(parts,axis=0)
 if k:ll=np.where(np.all(H[:,w['gold'][:k]]==w['gold_truth'][:k],axis=1),ll,-1e9)
 return norm(ll)
def metric(w,n,k,a):
 q=infer(w,n,k,a);p=q@H[:,w['test']];p=np.where(np.abs(p-.5)<1e-12,.5,p);y=w['truth'];v=(p>=.5).astype(int);ok=v==y;c=np.maximum(p,1-p);m=c>=.9;h=w['h'];comp=(h+N//2)%N
 return dict(budget=n,anchor_calls=k,source_calls=3*n,audit_calls=n//4,correct=int(ok.sum()),total=len(y),selected_total=int(m.sum()),selected_correct=int((m&ok).sum()),brier=float(np.mean((p-y)**2)),true_mass=float(q[h]),complement_mass=float(q[comp]),entropy=float(-np.sum(q[q>0]*np.log2(q[q>0]))),predictions=v.tolist(),probabilities=p.tolist())
def validate(w,z,k,a):
 assert not(set(w['test'])&set(np.r_[w['gold'],w['pool']])) and not(set(w['gold'])&set(w['pool']))
 for m in z:
  p=np.array(m['probabilities']);v=np.array(m['predictions']);y=w['truth'];ok=v==y;sel=np.maximum(p,1-p)>=.9
  assert np.all(v==(p>=.5)) and m['correct']==ok.sum() and m['selected_total']==sel.sum() and m['selected_correct']==(sel&ok).sum() and np.isclose(m['brier'],np.mean((p-y)**2))
  assert m['anchor_calls']==k and m['source_calls']==3*m['budget'] and m['audit_calls']==m['budget']//4
  if k==0 and a in ('gold-only','symmetric','dependence'):assert np.allclose(p,.5) and np.isclose(m['true_mass'],m['complement_mass'])
def one(seed,s,k,index=1,live=False):
 w=world(seed,s);r=dict(seed=seed,scenario=s,anchors=k,arm=f'{s}-{k}',status='complete',data={j:v.tolist() if isinstance(v,np.ndarray) else v for j,v in w.items()},arms={})
 if live:emit('LAB_RUN',dict(index=index,total=TOTAL,arm=f'{s}-{k}',seed=seed))
 for j,a in enumerate(ARMS,1):
  z=[metric(w,n,k,a) for n in CHECK];validate(w,z,k,a);r['arms'][a]=dict(rows=z)
  if live:emit('LAB_PROGRESS',dict(step=j,steps=STEPS))
 row=r['arms']['dependence']['rows'][-1];b=r['arms']['trust-audit']['rows'][-1];r['tests']=dict(final=dict(groups=dict(all=dict(exact=row['correct'],total=row['total']))))
 if live:emit('LAB_LIVE',dict(run=index,step=STEPS,phase='final',metrics={j:dict(correct=c,total=t) for j,c,t in [('robust',row['correct'],row['total']),('naive',b['correct'],b['total']),('coverage',row['selected_total'],row['total']),('falseaccept',row['selected_total']-row['selected_correct'],row['selected_total'])] if t}))
 return r
def run(path,plan=None,live=True):
 t=time.monotonic();r=dict(version='kanitin-kaniti-1',experiment='Kanıtın Kanıtı',display_name='Kanıtın Kanıtı',state='running',config=dict(seeds=list(SEEDS),scenarios=SCENARIOS,anchors=ANCHORS,arms=ARMS,checkpoints=CHECK,deadline_seconds=None,limitations=['512 sentetik affine ikili işlev; gerçek kural bankada. Aday bağımlılık grafikleri ve model ailesi hazır. Kaynak hata oranları sabit, exact-copy veya bağımsız; kısmi bağımlılık yok.','0 veya 4 hatasız başlangıç etiketi, 32 destek girdisi × 3 kaynak ve 8 hatalı olabilen denetçi cevabı. Audit zamanları sabit ve yöntemler için eşit; gold-only gözlemleri kasıtlı kullanmaz. Aynı tohumda iki anchor koşulu ve altı senaryo eşleştirilmiş; bağımsızlık birimi tohum.','Oracle oran ve bağımlılığı bilir; optimistic hata oranı önseli Beta(2,5), symmetric/dependence Beta(1,1). İşlem bütçesi eşit değil. Gold olmayan gerçek etiketi öğrenici görmez. Başlangıç etiketi yokken simetrik posterior tam 0.5; bu teorik tanımlanamazlık kontrolü, öğrenilmiş belirsizlik becerisi değil.']),runs=[])
 try:
  for i,(seed,s,k) in enumerate(plan if plan is not None else itertools.product(SEEDS,SCENARIOS,ANCHORS),1):
   r['runs'].append(one(seed,s,k,i,live))
   if i%48==0:save(path,r)
  r['state']='complete'
 except BaseException as ex:r['state']='error';r['error']=repr(ex);raise
 finally:r['elapsed_seconds']=time.monotonic()-t;save(path,r)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('mode',nargs='?',default='fresh');p.add_argument('--steps',type=int,default=STEPS);p.add_argument('--output');p.add_argument('--self-test',action='store_true');a=p.parse_args()
 if a.self_test:
  import tempfile
  with tempfile.TemporaryDirectory() as t:
   f=os.path.join(t,'r.json');run(f,list(itertools.product([123],SCENARIOS,ANCHORS)),False);r=json.load(open(f));assert r['state']=='complete' and len(r['runs'])==12;print('12 worlds, 72 arms, 288 checkpoints; passed')
 elif a.output and a.steps==STEPS:run(a.output)
 else:raise SystemExit('Expected --steps 6 --output path')
