import random
import data as d, dual_data as dd, address_data as ad
EX=set(ad.EX)|set(ad.NEW)|set(sum(ad.TEST.values(),[]))
POOLS={k:dd.roots(chars,seed,36,EX) for k,chars,seed in [('near','bcdglmnr',94901),('expanded','fhtv',94902),('held_onset','zşçy',94903)]}
def exam():
 rows=[]
 for kind,pool in POOLS.items():
  rng=random.Random(94904)
  for i in range(6):
   a,b,c=rng.sample(pool,3)
   for swap in (0,1):
    s,o=(a,b) if swap==0 else (b,a)
    for order in (0,1):
     for role in (0,1):
      q,y=d.view(('role',s,o,role),i%2,order)
      for pre,prefix in [('base',''),('neutral','Bir ayrıntı daha var. '),('distractor',f'Daha önce {c} geldi. ')]:
       text=prefix+q
       assert text.count(y)==1
       rows.append(dict(cell=f'{kind}/{pre}',pair=f'{kind}/{i}',swap=swap,order=order,role=role,prefix=pre,q=text,a=y,anchor=text.index(y)))
 assert len({x['q'] for x in rows})==len(rows)
 return rows
def audit():
 rows=exam(); d.encode([(x['q'],x['a']) for x in rows])
 return {'pools':POOLS,'count':len(rows),'sha256':dd.digest(rows),'scope':'fresh roots relative to available pools, paired role and order interventions; not independent final'}
