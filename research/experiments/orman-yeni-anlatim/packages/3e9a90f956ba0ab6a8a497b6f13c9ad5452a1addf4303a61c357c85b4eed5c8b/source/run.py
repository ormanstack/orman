import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import argparse,itertools,json,time,hashlib,re
import numpy as np
from run_helpers import emit,save
from phrases import PHRASES,NOVEL,THIRD
SEEDS=list(range(53001,53065)); STATES=np.array(list(itertools.product([0,1],repeat=4))); TRAIN=np.flatnonzero(STATES.sum(1)%2==0); TEST=np.flatnonzero(STATES.sum(1)%2==1); CHECKS=[0,2,4,8,16]; DIM=2048
ARMS=[('whole','known'),('whole','novel'),('clause','known'),('clause','novel'),('hybrid','known'),('hybrid','novel')]; STEPS=len(ARMS); TOTAL=len(SEEDS)

def render(idx,bank,rng):
 parts=[bank[i][int(v)][rng.integers(len(bank[i][int(v)]))] for i,v in enumerate(STATES[idx])];rng.shuffle(parts);return ' '.join(parts)
def vector(s,word=False):
 s=' '+s.replace('İ','i').replace('I','ı').lower()+' ';v=np.zeros(DIM)
 tokens=[s[i:i+n] for n in (2,3,4,5) for i in range(len(s)-n+1)]
 if word:tokens+=['w:'+x for x in re.findall(r'\w+',s)]
 for t in tokens:
  h=int.from_bytes(hashlib.blake2b(t.encode(),digest_size=8).digest(),'little');v[h%DIM]+=1 if h>>63 else -1
 return v/max(np.linalg.norm(v),1e-12)
def feat(s,kind):
 if kind=='whole':return vector(s)
 pieces=[p.strip() for p in s.split('.') if p.strip()];v=sum((vector(p,True) for p in pieces),np.zeros(DIM));v/=max(np.linalg.norm(v),1e-12)
 return v if kind=='clause' else np.concatenate([vector(s),v])/np.sqrt(2)
def matrix(texts,kind):return np.array([feat(t,kind) for t in texts])
def world(seed,index,live=True):
 rng=np.random.default_rng(seed); src_ids=np.repeat(np.arange(16),4); ids=np.repeat(TRAIN,2); rng.shuffle(ids); test_ids=np.repeat(TEST,4)
 source=[render(i,PHRASES,rng) for i in src_ids]; pools={k:[render(i,b,rng) for i in ids] for k,b in [('known',PHRASES),('novel',NOVEL)]}; tests={k:[render(i,b,rng) for i in test_ids] for k,b in [('known',PHRASES),('novel',NOVEL),('unseen',THIRD)]}
 # Exclude exact repeated text across feedback and test (different semantic combinations).
 assert not set(source+sum(pools.values(),[]))&set(tests['novel']+tests['unseen'])
 truth=STATES[test_ids];r=dict(seed=seed,status='complete',source=source,source_states=src_ids.tolist(),feedback=pools,feedback_states=ids.tolist(),test=tests,test_states=test_ids.tolist(),truth=truth.tolist(),policies={})
 cache={}
 for step,(kind,bank) in enumerate(ARMS,1):
  if kind not in cache:cache[kind]=(matrix(source,kind),{k:matrix(v,kind) for k,v in pools.items()},matrix(sum(tests.values(),[]),kind))
  x,p,t=cache[kind]; rows=[]
  for n in CHECKS:
   X=np.concatenate([x,p[bank][:n]]); Y=2*STATES[np.concatenate([src_ids,ids[:n]])]-1
   pred=(t@X.T@np.linalg.solve(X@X.T+.15*np.eye(len(X)),Y)>=0).astype(int).reshape(3,32,4);m={}
   for j,k in enumerate(tests):
    ok=pred[j]==truth;m[k]=dict(correct=int(ok.all(1).sum()),total=32,bit_correct=int(ok.sum()),bit_total=128,field_correct=ok.sum(0).tolist(),predictions=pred[j].tolist())
   rows.append(dict(n=n,splits=m))
  r['policies'][kind+'-'+bank]=rows
  if live:emit('LAB_PROGRESS',dict(step=step,steps=STEPS))
 m=r['policies']['clause-novel'][-1]['splits'];b=r['policies']['whole-known'][0]['splits']['novel'];r['tests']=dict(final=dict(groups=dict(all=dict(correct=m['novel']['correct'],total=32))))
 if live:emit('LAB_LIVE',dict(run=index,step=STEPS,phase='final',metrics={'known':dict(correct=m['known']['correct'],total=32),'novel':dict(correct=m['novel']['correct'],total=32),'unseen':dict(correct=m['unseen']['correct'],total=32),'before':dict(correct=b['correct'],total=32)}))
 return r
LIMITS=['Controlled authored Turkish fragments with punctuation, four known fields and explicit sentence-level labels. Clause representation exploits punctuation, not learned segmentation; it also adds word tokens and removes cross-clause ngrams, so this is a representation bundle rather than isolated segmentation effect.','64 source labels per world, then up to 16 additional labels. Feedback known and novel matched semantic states, test odd-parity combinations, all source states present with known bank. Novel feedback bank reused in novel test but not exact full sentences. Third lexical bank never appears in training; lexical overlap remains possible.','No natural-language semantic discovery, ambiguity, negation, independent linguistic evaluation, source reliability or rule-learning claim. Independent random draws use one authored bank; repeated states and seeds are not independent language corpora. Equal label counts, not parameter/compute.','Predeclared primary: paired 8-label clause-novel vs clause-known on novel split; unseen split distinguishes within-bank reuse from cross-bank transfer. Whole and hybrid are secondary; compare known preservation. No tuning on final worlds.']
def run(path):
 t=time.monotonic();r=dict(version='yeni-anlatim-1',experiment='Yeni Anlatımı Öğren',state='running',config=dict(seeds=SEEDS,arms=ARMS,checkpoints=CHECKS,states=STATES.tolist(),banks=dict(known=PHRASES,novel=NOVEL,unseen=THIRD),limitations=LIMITS),runs=[])
 try:
  for i,s in enumerate(SEEDS,1):
   emit('LAB_RUN',dict(index=i,total=TOTAL,arm='Anlatım aktarımı',seed=s));r['runs'].append(world(s,i));save(path,r)
  r['state']='complete'
 except KeyboardInterrupt:r['state']='stopped';raise
 except Exception as e:r['state']='error';r['error']=repr(e);raise
 finally:r['elapsed_seconds']=time.monotonic()-t;save(path,r)
def self_test():
 for seed in [101,102]:
  r=world(seed,1,False);assert len(r['policies'])==6;truth=np.array(r['truth']);assert not set(r['feedback_states'])&set(r['test_states'])
  for rows in r['policies'].values():
   for row in rows:
    for m in row['splits'].values():
     ok=np.array(m['predictions'])==truth;assert m['correct']==ok.all(1).sum() and m['bit_correct']==ok.sum() and m['field_correct']==ok.sum(0).tolist()
  for kind,_ in ARMS:assert r['policies'][kind+'-known'][0]==r['policies'][kind+'-novel'][0]
  json.dumps(r,allow_nan=False)
 print('Smoke: 2 worlds, 12 policies, 180 split metrics, matched feedback and held-out combinations passed')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('mode',nargs='?',default='fresh');p.add_argument('--steps',type=int,default=STEPS);p.add_argument('--output');p.add_argument('--self-test',action='store_true');a=p.parse_args()
 if a.self_test:self_test()
 elif a.output and a.steps==STEPS:run(a.output)
 else:raise SystemExit('Expected --output and --steps 6')
