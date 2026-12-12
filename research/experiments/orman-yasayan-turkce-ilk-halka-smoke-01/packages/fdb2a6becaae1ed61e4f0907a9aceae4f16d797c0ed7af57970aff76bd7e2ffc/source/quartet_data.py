import random,collections
import data as d, dual_data as dd, address_data as ad, contrast_data as cd
ARMS=('mixed','quartet')
EX=set(ad.EX)|set(ad.NEW)|set(sum(ad.TEST.values(),[]))|set(sum(cd.POOLS.values(),[]))
POOLS={k:dd.roots(chars,seed,48,EX) for k,chars,seed in [('near','bcdglmnr',95901),('expanded','fhtv',95902),('held_onset','zşçy',95903)]}
# Each epoch has precisely identical examples in both arms; only batching changes.
def epoch(seed,e,mode):
 rng=random.Random(seed+e*100003+27119);groups=[];extras=[]
 for i in range(24):
  pool=ad.NEW if i%2 else ad.w.BASE
  a,b=rng.sample(pool,2);t=rng.randrange(6);order=rng.randrange(2);prefix=rng.choice(('', '', *dd.PREFIX['train']))
  g=[]
  for s,o in ((a,b),(b,a)):
   for role in (0,1):
    q,y=d.view(('role',s,o,role),t,order);g.append((prefix+q,y))
  groups.append(g)
 for i in range(12):
  batch=ad.train(rng,12,'both');extras.append([(q,y) for j,(q,y,_) in enumerate(batch) if j in (0,2,3,5)])
 # 12 batches x 12; 8 role plus 4 non-role per batch. Same global multiset.
 flat=[v for g in groups for v in g]
 if mode=='mixed':random.Random(seed+e*100003+8193).shuffle(flat)
 return [flat[i*8:(i+1)*8]+extras[i] for i in range(12)]
def exam():
 out=[]
 for kind,pool in POOLS.items():
  rng=random.Random(95904)
  for i in range(8):
   a,b,c=rng.sample(pool,3)
   for swap in (0,1):
    s,o=(a,b) if swap==0 else (b,a)
    for order in (0,1):
     for role in (0,1):
      q,y=d.view(('role',s,o,role),i%2,order)
      for pre,prefix in [('base',''),('distractor',f'Daha önce {c} geldi. '),('wording','')]:
       text=prefix+(d.view(('role',s,o,role),6+i%2,order)[0] if pre=='wording' else q)
       out.append(dict(cell=f'role/{kind}/{pre}',pair=f'{kind}/{i}/{pre}',swap=swap,order=order,role=role,q=text,a=y,anchor=text.index(y)))
  for i in range(12):
   for typ in ('morph','fact'):
    e=d.event(rng,typ,pool);q,y=d.view(e,i%2,i%2);out.append(dict(cell=f'{typ}/{kind}/base',q=q,a=y,anchor=q.index(e[1]) if typ=='morph' else -1))
 return out
def audit():
 for s in d.SEEDS:
  for e in (0,1,24):
   x,y=(epoch(s,e,m) for m in ARMS);assert collections.Counter(v for b in x for v in b)==collections.Counter(v for b in y for v in b)
 return {'test_roots':POOLS,'exam_sha256':dd.digest(exam()),'scope':'fresh relative to available root pools; familiar and validation templates; paired development only','epoch_batches':12,'batch_size':12,'same_epoch_multiset':True}
