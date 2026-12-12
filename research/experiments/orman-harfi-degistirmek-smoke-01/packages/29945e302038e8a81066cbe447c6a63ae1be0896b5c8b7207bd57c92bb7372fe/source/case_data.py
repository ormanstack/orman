import random,collections
import data as d,dual_data as dd,address_data as ad,quartet_data as qd
ARMS=('phrase','suffix_mix')
EX=set(ad.EX)|set(ad.NEW)|set(sum(ad.TEST.values(),[]))|set(qd.EX)|set(sum(qd.POOLS.values(),[]))
POOLS={k:dd.roots(chars,seed,48,EX) for k,chars,seed in [('near','bcdglmnr',96901),('expanded','fhtv',96902),('held_onset','zşçy',96903)]}
def role_view(s,o,role,t,order,style):
 obj=(o+' adlı kişiyi') if style=='phrase' else d.form(o,'belirtme',soft=style=='soft')
 sent=f'{s}, {obj} aradı.' if order==0 else f'{obj} {s} aradı.'
 q=sent+' '+(d.ROLE_AGENT if role==0 else d.ROLE_PAT)[t]
 start_s=0 if order==0 else len(obj)+1;start_o=len(s)+2 if order==0 else 0
 return q,(s,o)[role],(start_s,start_o)[role]
def train(seed,i,mode):
 rng=random.Random(seed+i*100003+83221);rows=[]
 for j in range(8):
  pool=ad.NEW if rng.random()<.5 else ad.w.BASE;s,o=rng.sample(pool,2);role=rng.randrange(2);order=rng.randrange(2);t=rng.randrange(6);pre=rng.choice(('', '', *dd.PREFIX['train']));style=rng.choice(('phrase','phrase','hard','soft'))
  q,y,_=role_view(s,o,role,t,order,style if mode=='suffix_mix' else 'phrase');rows.append((pre+q,y))
 batch=ad.train(rng,12,'both');rows += [(q,y) for j,(q,y,_) in enumerate(batch) if j in (0,2,3,5)]
 return rows
def exam():
 out=[]
 for kind,pool in POOLS.items():
  rng=random.Random(96904)
  for i in range(6):
   s,o,c=rng.sample(pool,3)
   for swap in (0,1):
    a,b=(s,o) if not swap else (o,s)
    for order in (0,1):
     for role in (0,1):
      for style in ('phrase','hard','soft'):
       for tag,t,prefix in [('base',i%2,''),('wording',6+i%2,''),('distractor',i%2,f'Daha önce {c} geldi. ')]:
        q,y,j=role_view(a,b,role,t,order,style);out.append(dict(cell=f'role/{kind}/{style}/{tag}',pair=f'{kind}/{i}/{style}/{tag}',swap=swap,order=order,role=role,q=prefix+q,a=y,anchor=j+len(prefix)))
  for i in range(12):
   for typ in ('morph','fact'):
    e=d.event(rng,typ,pool);q,y=d.view(e,i%2,i%2);out.append(dict(cell=f'{typ}/{kind}/base',q=q,a=y,anchor=q.index(e[1]) if typ=='morph' else -1))
 return out
def audit():
 rows=exam(); assert len({r['q'] for r in rows})==len(rows);d.encode([(r['q'],r['a']) for r in rows]);
 for s in d.SEEDS:
  for i in (1,100,300):
   a,b=(train(s,i,m) for m in ARMS);assert [y for q,y in a]==[y for q,y in b];assert a[8:]==b[8:]
 return {'test_roots':POOLS,'exam_sha256':dd.digest(rows),'count':len(rows),'scope':'fresh development roots relative to available pools; synthetic regular hard/soft noun forms, not natural Turkish; same answer events and steps, input character count differs'}
