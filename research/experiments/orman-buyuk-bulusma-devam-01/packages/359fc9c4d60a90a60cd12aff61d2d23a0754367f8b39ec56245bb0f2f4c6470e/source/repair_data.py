import random, hashlib, json
import data as d, smoke_data as sd
ARMS=('canonical_low','changed_high','changed_low','replay','logit_kl','pointer_kl','freeze_pointer_kl','proxy_pointer_kl')
EXCLUDED=set(sum(d.ROOTS.values(),[]))|set(sum(sd.ROOTS.values(),[]))
PROXY=[r for r in d.rootpool('bcdglmnrftvhzşçy',332100,4000) if r not in EXCLUDED][:512]
assert len(PROXY)==512 and not set(PROXY)&EXCLUDED

def pairs(rng,arm,b=12):
 rows=[]
 for i in range(b):
  typ=('morph','role','fact')[i%3]; proxy=rng.random()<.4
  e0=d.event(rng,typ,d.ROOTS['train']);e1=d.event(rng,typ,PROXY);e=e1 if arm=='proxy_pointer_kl' and proxy else e0
  t=rng.randrange(6);o=rng.randrange(2);q,a=d.view(e,t,o);pre=rng.choice(sd.TRAIN_PREFIX[:-1]);post=rng.choice(sd.TRAIN_SUFFIX);wi=rng.randrange(len(sd.TRAIN_MORPH));word=rng.random()<.5 and typ=='morph';r=q
  if word:r=sd.TRAIN_MORPH[wi].format(r=e[1],op=sd.optext(e[2]))
  r=pre+r+post
  rows.append((q,r,a,len(pre),not word))
 return rows

def arrays(rows,x):
 q,y=d.encode([(r[0],r[2]) for r in rows]);q2,y2=d.encode([(r[1],r[2]) for r in rows]);assert (y==y2).all();off=np_array([r[3] for r in rows]);align=np_array([r[4] for r in rows]);return tuple(x.array(v) for v in (q,q2,y,off,align))
def np_array(a):
 import numpy as np
 return np.array(a,np.int32)
def audit():return {'proxy_roots':PROXY,'proxy_count':len(PROXY),'proxy_disjoint':True,'diagnostic':sd.audit(),'arms':ARMS,'data_sha256':hashlib.sha256(json.dumps(PROXY).encode()).hexdigest()}
