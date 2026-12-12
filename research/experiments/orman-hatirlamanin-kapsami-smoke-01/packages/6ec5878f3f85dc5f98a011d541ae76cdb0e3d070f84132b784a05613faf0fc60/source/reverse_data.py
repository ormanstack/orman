import random
import data as d, case_data as c, dual_data as dd, address_data as ad, quartet_data as qd
ARMS=('forward','reverse_word','reverse_context')
EX=set(c.EX)|set(sum(c.POOLS.values(),[]))|set(ad.NEW)|set(ad.w.BASE)|set(qd.EX)|set(sum(qd.POOLS.values(),[]))
POOLS={k:dd.roots(chars,seed,48,EX) for k,chars,seed in [('near','bcdglmnr',98101),('expanded','fhtv',98102),('held_onset','zşçy',98103)]}
TEMPLATES=('{r} kelimesinin yalın biçimi nedir?','{r} sözcüğünün kökünü yaz.','Yalın hâline getir: {r}.','{r} hangi kökten geliyor?')
def train(seed,i,mode):
 rng=random.Random(seed+100003*i+98104);base=c.train(seed,i,'suffix_mix');rows=base[:4]+base[8:];pool=ad.NEW+ad.w.BASE
 for j in range(4):
  root,other=rng.sample(pool,2);soft=j%2==0;surface=d.form(root,'belirtme',soft=soft);t=rng.randrange(2);order=rng.randrange(2)
  if mode=='forward':q=d.MORPH[t].format(r=root,op='belirtme');y=d.form(root,'belirtme')
  elif mode=='reverse_word':q=TEMPLATES[t].format(r=surface);y=root
  else:q,y,_=c.role_view(other,root,1,t,order,'soft' if soft else 'hard')
  rows.append((q,y))
 return rows

def exam():
 out=[];rng=random.Random(98105)
 for kind,pool in POOLS.items():
  for i,root in enumerate(rng.sample(pool,12)):
   other=rng.choice([v for v in pool if v!=root])
   for style in ('hard','soft'):
    surf=d.form(root,'belirtme',soft=style=='soft')
    for tag,t in [('seen',i%2),('wording',2+i%2)]:
     q=TEMPLATES[t].format(r=surf);out.append(dict(cell=f'reverse/{kind}/{style}/{tag}',q=q,a=root,anchor=q.index(surf),role=1))
    for role in (0,1):
     q,y,j=c.role_view(other,root,role,i%2,i%2,style);out.append(dict(cell=f'role/{kind}/{style}/{role}',q=q,a=y,anchor=j,role=role))
   q,y,j=c.role_view(other,root,1,i%2,i%2,'phrase');out.append(dict(cell=f'role/{kind}/phrase/1',q=q,a=y,anchor=j,role=1))
   q=d.MORPH[i%2].format(r=root,op='belirtme');out.append(dict(cell=f'forward/{kind}/soft/base',q=q,a=d.form(root,'belirtme'),anchor=q.index(root),role=0))
   q,y=d.view(('fact',root,rng.choice(d.COLORS)),i%2,i%2);out.append(dict(cell=f'fact/{kind}/base',q=q,a=y,anchor=-1,role=0))
 return out

def audit():
 rows=exam();assert not set(sum(POOLS.values(),[])) & set(ad.NEW+ad.w.BASE);assert len({r['q'] for r in rows})==len(rows)
 d.encode([(r['q'],r['a']) for r in rows]);
 for s in d.SEEDS:
  for i in (1,150,400):
   batches=[train(s,i,m) for m in ARMS];assert all(len(b)==12 and b[:8]==batches[0][:8] for b in batches)
   for b in batches:d.encode(b)
 return {'test_roots':POOLS,'count':len(rows),'exam_sha256':dd.digest(rows),'scope':'Fresh development roots disjoint from explicit available pools; synthetic hard/soft labels, not all historical corpus. Same shared events and update count; varying character budget.'}
