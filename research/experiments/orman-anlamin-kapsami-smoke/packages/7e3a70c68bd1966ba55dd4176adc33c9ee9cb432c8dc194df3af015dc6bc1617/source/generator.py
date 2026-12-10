from legacy import *
def make_target(seed,reg,prior,t,u):
 r=np.random.default_rng(seed);base=int(r.integers(4));tt=(t+1)%4 if reg=='shifted' else t;truth=CMAT[base*12+tt*3+u].copy();noise=.22 if reg=='noisy' else .04
 for i,(obj,s,nm,vm) in enumerate(CELLS):
  if nm and vm:
   if reg=='outside_parity':truth[i]=s^(7 if s.bit_count()%2 else 1<<obj)
   if reg=='outside_context':truth[i]=s^(1<<((obj+1)%3)) if s&(1<<obj) else truth[i]
   if reg=='outside_rare' and s==7:truth[i]=s^7
   # Unseen outcome operation: rotate bit positions, not in the patch family.
   if reg=='outside_unseen':truth[i]=((s<<1)&7)|(s>>2)
 pool=[];exam=[];initial=[]
 for f in range(4):
  a=r.permutation(np.flatnonzero(F==f));pool+=a[:12].tolist();exam+=a[12:].tolist();initial+=a[:2].tolist()
 outcomes={};teacher={}
 for i in pool:
  seq=[];teach=[]
  for j in range(60):
   if reg=='echo' and 0<j<3:seq.append(seq[0])
   else:
    y=int(r.integers(8)) if r.random()<(.30 if reg=='echo' and j==0 else noise) else int(truth[i]);seq.append((i,y,i*100+j))
   # Teacher is a simulated separate channel, not a gold rule or exam label. 20% unavailable, 5% random error conditional on response.
   teach.append(None if r.random()<.20 else (i,int(r.integers(8)) if r.random()<.05 else int(truth[i]),100000+i*100+j))
  outcomes[i]=seq;teacher[i]=teach
 def obs(i,data):return outcomes[i][sum(j==i and s<100000 for j,y,s in data)]
 data=[obs(i,[]) for i in initial];rr=np.random.default_rng(seed+1)
 while len(data)<48:
  i=choose('sweep_neighbor',data,prior,pool,rr,48);data.append(obs(i,data))
 ordinary=data.copy();rr=np.random.default_rng(seed+2)
 for _ in range(12):
  i=choose("sweep_neighbor",ordinary,prior,pool,rr,60);ordinary.append(obs(i,ordinary))
 return pool,exam,truth,data,ordinary
