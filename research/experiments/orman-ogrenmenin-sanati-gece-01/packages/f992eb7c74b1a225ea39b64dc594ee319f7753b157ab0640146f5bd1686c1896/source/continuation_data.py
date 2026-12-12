import random,hashlib,json
import numpy as np
import data as d, meeting_data as w, edit_data as ed
ARMS=('plain','orman','experienced','replay')
def batch(seed,i,arm):
 rows=w.batch(seed,1200+i)
 if arm=='replay':
  old,_=ed.train(seed,2000+i,'balanced')
  # Rotate replacement evenly through the 12 new and 12 historical slots.
  offset=(i-1)%4
  for j in range(offset,12,4):rows[j]=old[(j+((i-1)//4))%12]
 return rows

def paired():
 out=[];used={v["q"] for v in w.exam()}
 # Same latent event and variant, change only the train/test template switch.
 # Real form/person/negation seen wording can be exact training prompts; exclude here.
 for family in ('morph','reverse','role','fact','composite','location','revision'):
  for scope,pool,real in [('near',w.NEAR,w.HELD),('held_onset',w.FAR,w.HELD)] if family in w.FAMILIES[:5] else [('new_lexeme',w.FAR,w.HELD)]:
   rng=random.Random(653001+len(out));n=0
   for i in range(1000):
    variant=rng.randrange(120);seed=rng.getrandbits(64)
    a,b=w.sample(random.Random(seed),family,pool,real,False,variant)
    c,e=w.sample(random.Random(seed),family,pool,real,True,variant)
    assert b==e,(family,a,c,b,e)
    if a==c or a in used or c in used:continue
    used.update((a,c));pair=f'{family}/{scope}/{n}'
    out.extend([{'cell':family+'/'+scope+'/familiar','pair':pair,'q':a,'a':b},{'cell':family+'/'+scope+'/new','pair':pair,'q':c,'a':e}]);n+=1
    if n==12:break
   assert n==12
 return out

def audit(steps):
 test=w.exam();pairs=paired();reg=json.load(open(__import__('pathlib').Path(__file__).with_name('regression.json')));ev={v['q'] for v in test+pairs+reg};stats={};seen={}
 for seed in d.SEEDS:
  for arm in ('plain','replay'):
   chars=0;padded=0;overlap=set();digest=hashlib.sha256()
   for i in range(1,steps+1):
    rows=batch(seed,i,arm);q,y=d.encode(rows);chars+=int((q!=0).sum()+(y!=0).sum());padded+=q.size+y.size;overlap.update(ev&{a for a,b in rows});digest.update(json.dumps(rows,ensure_ascii=False).encode())
   assert not overlap,(seed,arm,overlap)
   stats[f'{arm}/{seed}']={'chars':chars,'padded':padded,'sha256':digest.hexdigest(),'examples':steps*12,'old_examples':steps*3 if arm=='replay' else 0}
 d.encode([(v['q'],v['a']) for v in pairs]);return {'streams':stats,'paired_sha256':w.digest(pairs),'paired_count':len(pairs),'original_dev_sha256':w.digest(test),'regression_sha256':w.digest(reg),'scope':'Same parent for experienced vs replay, replay replaces 3/12 new rows; other arms continue their own parent. No held-out final; paired questions are new diagnostic templates/events relative to current stream only.'}
