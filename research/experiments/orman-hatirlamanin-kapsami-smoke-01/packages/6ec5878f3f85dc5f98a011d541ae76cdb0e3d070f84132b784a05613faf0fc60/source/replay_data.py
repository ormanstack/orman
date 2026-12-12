"""Same new events and replay count, only old lesson selection changes."""
import hashlib,json,random
import data as d,ring_data as ring,meeting_data as w,edit_data as ed
from pathlib import Path
ARMS=('narrow','broad','mixed')
def batch(seed,step,arm):
 b=ring.batch(seed,step,'anchor50');new,old=b[:6],b[6:]
 broad=w.batch(seed,200000+step); broad=broad[6:] if step%2==0 else broad[:6]
 if arm=='narrow':return b
 if arm=='broad':return new+broad
 if arm=='mixed':
  # Cycle narrow slots and broad family slots across steps.
  ix=(0,2,4) if (step//2)%2==0 else (1,3,5)
  return new+[old[j] for j in ix]+[broad[j] for j in ix]
 raise ValueError(arm)
def probe():
 used={v['q'] for v in ring.DEV};out=[]
 # Additional fresh event combinations on held lexical pool; no final claim.
 for f in ring.F:
  r=random.Random(827091+ring.F.index(f)*57);n=0
  for _ in range(10000):
   e=ring.event(r,f,'new');pairs=[ring.view(f,e,v) for v in (0,4+n%2)]
   if any(q in used for q,a in pairs):continue
   for j,(q,a) in enumerate(pairs):
    used.add(q);out.append({'cell':f+'/fresh/'+('familiar' if j==0 else 'new_wording'),'pair':f+'/fresh/'+str(n),'q':q,'a':a})
   n+=1
   if n==12:break
  assert n==12,(f,n)
 return out
PROBE=probe()
def exam():return ring.exam()
def audit(steps):
 dev={v['q'] for v in ring.DEV+PROBE+w.exam()+json.loads(Path(__file__).with_name('regression.json').read_text())};stats={}
 for seed in d.SEEDS:
  hashes={a:hashlib.sha256() for a in ARMS};chars={a:0 for a in ARMS};padded=chars.copy()
  for step in range(1,steps+1):
   bs={a:batch(seed,step,a) for a in ARMS};assert all(len(b)==12 and b[:6]==bs['narrow'][:6] for b in bs.values())
   for arm,b in bs.items():
    assert not dev&{q for q,a in b},(arm,step,dev&{q for q,a in b})
    q,y=d.encode(b);chars[arm]+=int((q!=0).sum()+(y!=0).sum());padded[arm]+=q.size+y.size;hashes[arm].update(json.dumps(b,ensure_ascii=False).encode())
  for a in ARMS:stats[f'{a}/{seed}']={'chars':chars[a],'padded':padded[a],'sha256':hashes[a].hexdigest(),'examples':steps*12,'old_examples':steps*6}
 d.encode([(x['q'],x['a']) for x in PROBE]);return {'streams':stats,'dev_sha256':w.digest(ring.DEV),'probe_sha256':w.digest(PROBE),'dev_n':len(ring.DEV),'probe_n':len(PROBE),'scope':'Fixed anchor50 new stream; six old examples narrow, broad, mixed. Broad replay from prior joint training generator. Fresh event probe not sealed.'}
