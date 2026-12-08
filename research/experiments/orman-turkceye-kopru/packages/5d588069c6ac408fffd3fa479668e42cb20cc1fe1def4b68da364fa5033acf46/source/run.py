import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import argparse,itertools,json,time,hashlib
import numpy as np
from run_helpers import emit,save
SEEDS=list(range(52001,52033)); REL=['shared','unrelated']; CHECKS=[2,4,8,16]; B=16; DIM=1024
STATES=np.array(list(itertools.product([0,1],repeat=4))); PAIRS=list(itertools.combinations(range(4),2)); TABLES=np.array([t for t in itertools.product([0,1],repeat=4) if t[0]!=t[2] or t[1]!=t[3] if t[0]!=t[1] or t[2]!=t[3]])
RULES=np.array([t[2*STATES[:,a]+STATES[:,b]] for a,b in PAIRS for t in TABLES]); NT=len(TABLES); K=len(PAIRS); U=np.ones(K)/K
TRAIN=np.flatnonzero(STATES.sum(1)%2==0); TEST=np.flatnonzero(STATES.sum(1)%2==1)
# Only the renderer and evaluator receive semantic state labels for target text. Feature supervision is source-only.
PHRASES=[
 [['Evdeyim.','Şu an evde bulunuyorum.','Evimin içindeyim.'],['İş yerindeyim.','Şu an iş yerindeyim.','Ofiste çalışıyorum.']],
 [['Gündüz vakti.','Şu an gündüz.','Gün içinde yazıyorum.'],['Gece vakti.','Gece oldu.','Gece yazıyorum.']],
 [['Aileme ileteceğim.','Aileden birine gidecek.','Muhatap ailem.'],['İş arkadaşıma ileteceğim.','Bir meslektaşıma gidecek.','Muhatap iş arkadaşım.']],
 [['Acele değil.','Normal öncelikli.','Bekleyebilir.'],['Acil.','Önceliği yüksek.','Hemen iletilmeli.']]]
NOVEL=[
 [['Kendi evimin içindeyim.','Ev ortamındayım.'],['Şirkette bulunuyorum.','Çalıştığım kurumdayım.']],
 [['Henüz hava aydınlık.','Gün ortasındayız.'],['Hava karardı.','Gecenin ilerleyen saatleri.']],
 [['Alıcısı bir yakınım.','Ev halkından birine yollayacağım.'],['Alıcısı ekipten biri.','Bir çalışma arkadaşıma yollayacağım.']],
 [['Zaman baskısı yok.','Sonra da olur.'],['Vakit kaybetmemeliyiz.','Gecikmemesi gerekiyor.']]]
ARMS=[('raw','fresh','random'),('learned','fresh','random'),('learned','forced','random'),('learned','mixture','random'),('learned','fresh','active'),('learned','forced','active'),('learned','mixture','active'),('oracle','fresh','active'),('oracle','mixture','active')]; STEPS=len(ARMS); TOTAL=len(SEEDS)*2

def render(idx,bank,rng,prefix):
 s=STATES[idx]; parts=[bank[i][int(v)][rng.integers(len(bank[i][int(v)]))] for i,v in enumerate(s)];rng.shuffle(parts);return prefix+' '+' '.join(parts)
def feat(text):
 text=' '+text.replace('İ','i').replace('I','ı').lower()+' '; x=np.zeros(DIM)
 for n in (2,3,4,5):
  for i in range(len(text)-n+1):
   h=int.from_bytes(hashlib.blake2b(text[i:i+n].encode(),digest_size=8).digest(),'little');x[h%DIM]+=1 if h>>63 else -1
 return x/max(np.linalg.norm(x),1e-12)
def matrix(texts):return np.array([feat(x) for x in texts])
def ridge(X,Y,Q,reg=.1):return Q@X.T@np.linalg.solve(X@X.T+reg*np.eye(len(X)),Y)
def norm(x):return x/max(x.sum(),1e-300)
def ent(p):p=np.clip(p,1e-12,1-1e-12);return -p*np.log2(p)-(1-p)*np.log2(1-p)
def prob_states(p):return np.prod(np.where(STATES[None,:,:]==1,p[:,None,:],1-p[:,None,:]),axis=2)
def source(seed,pair):
 rng=np.random.default_rng(np.random.SeedSequence([seed,91]));prior=U.copy();logs=[]
 for i in range(3):
  t=int(rng.integers(NT));idx=rng.choice(16,8,replace=False);ys=RULES[pair*NT+t,idx];post=np.repeat(prior/NT,NT)*np.prod(np.where(RULES[:,idx]==ys,.99,.01),axis=1);prior=norm(post.reshape(K,NT).sum(1));logs.append(dict(states=idx.tolist(),labels=ys.tolist(),pair_posterior=prior.tolist()))
 return prior,logs

def world(seed,rel):
 rng=np.random.default_rng(np.random.SeedSequence([seed,92]));pair=int(rng.integers(K));other=next(i for i,p in enumerate(PAIRS) if not set(p)&set(PAIRS[pair]));target=pair if rel=='shared' else other;table=int(rng.integers(NT));prior,logs=source(seed,pair)
 # Source auxiliary labels (all four fields, 64 examples) are explicit; new phrase bank never appears in source or acquisition.
 aux_idx=np.repeat(np.arange(16),4); aux=[render(i,PHRASES,rng,'Bağlam:') for i in aux_idx];ax=matrix(aux)
 pool_idx=np.repeat(TRAIN,2);pool=[render(i,PHRASES,rng,'Mesajı nereye ileteyim?') for i in pool_idx];px=matrix(pool)
 test_idx=np.tile(np.repeat(TEST,4),2);texts=[render(i,PHRASES if j<32 else NOVEL,rng,'Hangi kanalı seçmeliyim?') for j,i in enumerate(test_idx)];tx=matrix(texts)
 # Ridge outputs are only approximate scores, not calibrated probabilities.
 p=1/(1+np.exp(-4*ridge(ax,2*STATES[aux_idx]-1,np.concatenate([px,tx]),.15))); enc=(p>=.5).astype(int); sp=prob_states(p); lp=RULES@sp.T
 oracle=RULES[:,np.concatenate([pool_idx,test_idx])];y=RULES[target*NT+table,pool_idx];truth=RULES[target*NT+table,test_idx]
 return dict(seed=seed,relatedness=rel,source_pair=pair,target_pair=target,target_table=table,source_prior=prior,source_observations=logs,aux_text=aux,aux_states=STATES[aux_idx],pool=pool,pool_states=pool_idx,pool_y=y,test=texts,test_states=test_idx,truth=truth,px=px,tx=tx,learned=lp,oracle=oracle,encoder_pred=enc,encoder_probs=p)
def arm(w,rep,prior_type,query):
 rng=np.random.default_rng(np.random.SeedSequence([w['seed'],93]));prior={'fresh':U,'forced':w['source_prior'],'mixture':.5*U+.5*w['source_prior']}[prior_type];post=np.repeat(prior/NT,NT);avail=np.ones(B,bool);obs=[];out=[]
 if rep!='raw':
  # A fixed observation-noise floor prevents zero likelihoods; source answers are clean in this bridge.
  L=.02+.96*w[rep][:,:B];T=w[rep][:,B:]
 for n in range(1,B+1):
  if query=='random':q=int(rng.choice(np.flatnonzero(avail)))
  else:
   a=ent(post@L)-post@ent(L);a[~avail]=-np.inf;q=int(rng.choice(np.flatnonzero(np.isclose(a,a.max(),atol=1e-12,rtol=0))))
  avail[q]=False;y=int(w['pool_y'][q]);obs.append([q,y]);
  if rep!='raw':post=norm(post*(L[:,q] if y else 1-L[:,q]))
  if n in CHECKS:
   if rep=='raw':
    ids=[i for i,y in obs];ys=np.array([y for i,y in obs]);p=1/(1+np.exp(-4*ridge(w['px'][ids],2*ys-1,w['tx'],.15)))
   else:p=post@T
   pred=(p>=.5).astype(int);ok=pred==w['truth'];conf=np.maximum(p,1-p);sel=conf>=.9
   out.append(dict(n=n,correct=int(ok.sum()),total=len(ok),known_correct=int(ok[:32].sum()),novel_correct=int(ok[32:].sum()),split_total=32,predictions=pred.tolist(),confidence=conf.tolist(),answered=int(sel.sum()),answered_correct=int((sel&ok).sum()),brier=float(np.mean((p-w['truth'])**2)),pair_correct=int(post.reshape(K,NT).sum(1).argmax()==w['target_pair']) if rep!='raw' else None))
 return dict(observations=obs,checkpoints=out)
def one(seed,rel,index,live=True):
 w=world(seed,rel);r={k:(v.tolist() if isinstance(v,np.ndarray) else v) for k,v in w.items() if k not in ['px','tx','learned','oracle']};r['policies']={};r['status']='complete';truth_bits=STATES[w['test_states']]; enc=w['encoder_pred'][B:]; good=(enc==truth_bits).all(1);r['encoder_exact_known']=int(good[:32].sum());r['encoder_exact_novel']=int(good[32:].sum());r['encoder_bit_correct_known']=int((enc[:32]==truth_bits[:32]).sum());r['encoder_bit_correct_novel']=int((enc[32:]==truth_bits[32:]).sum())
 for step,(rep,pr,q) in enumerate(ARMS,1):
  name=f'{rep}-{pr}-{q}';a=arm(w,rep,pr,q);r['policies'][name]=a;m=a['checkpoints'][2]
  if live:
   emit('LAB_PROGRESS',dict(step=step,steps=STEPS));emit('LAB_ELI5',dict(text=f'{name}: Türkçe bağlam ve yeni bilgi birlikte sınanıyor.'))
 m=r['policies']['learned-mixture-active']['checkpoints'][-1]
 if live:emit('LAB_LIVE',dict(run=index,step=STEPS,phase='final',metrics={'known':dict(correct=m['known_correct'],total=32),'novel':dict(correct=m['novel_correct'],total=32),'ground':dict(correct=r['encoder_exact_novel'],total=32),'safe':dict(correct=m['answered'],total=64)}))
 r['tests']=dict(final=dict(groups=dict(all=dict(correct=m['correct'],total=m['total']))));return r
LIMITS=['Controlled authored Turkish paraphrases, artificial hidden channel policy, not general language comprehension. Four fields and rule grammar fixed in advance; auxiliary 64 texts have explicit semantic labels. Raw baseline has no auxiliary labels; comparison is not equal total supervision. Oracle receives true fields and is diagnostic only.','Three abstract source tasks with 8 clean labels each; source feature pair shared or disjoint with target; prior selection is forced/fixed 50:50, not learned routing.','Even parity acquisition and odd parity test. Known lexical bank shares phrases but not exact target text with auxiliary pool; novel bank never used in training. Test both banks on same states. Repeated surface realizations are not independent semantic cases; bootstrap by seed, not sentence.','Clean target labels; no verifier learning or open-ended question synthesis in this phase. Active chooses fixed pool; equal target queries not compute. Approximate ridge field scores treated as independent; confidence not calibrated.','All final seeds predeclared; no outcome-based tuning. Hash collisions possible. Multiple synthetic worlds share a single author/template bank; independent linguistic validation remains necessary.']
def run(path):
 t=time.monotonic();r=dict(version='turkceye-kopru-1',experiment='Türkçeye Köprü — Bağlamın Sınavı',state='running',config=dict(seeds=SEEDS,relatedness=REL,arms=ARMS,checkpoints=CHECKS,budget=B,fields=['location','time','recipient','urgency'],state_order=STATES.tolist(),pairs=PAIRS,tables=TABLES.tolist(),known_phrases=PHRASES,novel_phrases=NOVEL,primary='Paired 8-query learned mixture vs fresh, by relatedness and lexical split; oracle vs learned mixture active identifies grounding gap; raw baseline descriptive.',limitations=LIMITS),runs=[])
 try:
  for rel in REL:
   for seed in SEEDS:
    i=len(r['runs'])+1;emit('LAB_RUN',dict(index=i,total=TOTAL,arm=rel,seed=seed));r['runs'].append(one(seed,rel,i));save(path,r)
  r['state']='complete'
 except KeyboardInterrupt:r['state']='stopped';raise
 except Exception as e:r['state']='error';r['error']=repr(e);raise
 finally:r['elapsed_seconds']=time.monotonic()-t;save(path,r)
def self_test():
 assert len(TABLES)==10 and not set(TRAIN)&set(TEST)
 for rel in REL:
  z=one(101,rel,1,False);assert (z['source_pair']==z['target_pair'])==(rel=='shared');assert len(z['policies'])==STEPS
  assert not set(z['aux_text'])&set(z['test']);assert not set(z['pool'])&set(z['test']);assert not set(z['pool_states'])&set(z['test_states']);assert z['test_states'][:32]==z['test_states'][32:]
  for a in z['policies'].values():
   assert len(set(i for i,y in a['observations']))==B
   assert all(y==z['pool_y'][i] for i,y in a['observations'])
   for m in a['checkpoints']:
    ok=np.array(m['predictions'])==z['truth'];assert m['correct']==ok.sum() and m['known_correct']==ok[:32].sum() and m['novel_correct']==ok[32:].sum();assert 0<=m['answered_correct']<=m['answered']<=64
  json.dumps(z,allow_nan=False)
 print('Smoke: 2 worlds, 18 arms; held-out states, lexical banks, equal budgets and prediction counts passed.')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('mode',nargs='?',default='fresh');p.add_argument('--steps',type=int,default=STEPS);p.add_argument('--output');p.add_argument('--self-test',action='store_true');a=p.parse_args()
 if a.self_test:self_test()
 elif a.output and a.steps==STEPS:run(a.output)
 else:raise SystemExit('Expected --output and --steps 9')
