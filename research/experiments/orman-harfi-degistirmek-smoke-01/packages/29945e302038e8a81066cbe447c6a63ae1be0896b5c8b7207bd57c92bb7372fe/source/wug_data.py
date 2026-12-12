import random, itertools
import data as d, dual_data as dd
BASE=dd.R['train'];EX=set(dd.EX)|set(sum(dd.R.values(),[]));
# Each candidate uses a real training suffix (last vowel and consonant). All roots remain length 5.
# Character control independently samples prefix positions; substring samples intact 3-char prefix.
def generate(mode,seed=6301,n=128):
 r=random.Random(seed);out=[];seen=set(EX);cols=list(zip(*[s[:3] for s in BASE]));
 while len(out)<n:
  source=r.choice(BASE);prefix=r.choice(BASE)[:3] if mode=='substring' else ''.join(r.choice(c) for c in cols);s=prefix+source[3:]
  if s in seen:continue
  seen.add(s);out.append(s)
 return out
AUG={m:generate(m) for m in ('character','substring')}
# Disjoint from both augmentation pools; not a sealed final; no claims about historical corpus.
exclude=EX|set(sum(AUG.values(),[]));TEST={}
for name,onsets,seed in [('near','bcdglmnr',8312),('far','fhtvzşçy',8313)]:
 TEST[name]=dd.roots(onsets,seed,48,exclude)
ARMS=('original','character','substring')
def train(rng,b,arm):
 rows=[]
 for i in range(b):
  typ=('morph','role','fact')[i%3]; use_aug=rng.random()<.5; pool=AUG[arm] if use_aug and arm!='original' else BASE
  e=d.event(rng,typ,pool);varied=rng.random()<.5;q,a=d.view(e,rng.randrange(6 if varied else 2),rng.randrange(2))
  if varied:
   if typ=='morph' and rng.random()<.5:q=rng.choice(dd.NEW['train']).format(r=e[1],op=dd.sd.optext(e[2]))
   if rng.random()<.6:q=rng.choice(dd.PREFIX['train'])+q
  rows.append((q,a))
 return rows

def exam():
 rng=random.Random(8314);out=[]
 for kind,pool in TEST.items():
  for typ in ('morph','role','fact'):
   for i in range(12):
    e=d.event(rng,typ,pool);q,a=d.view(e,i%2,i%2)
    wording=rng.choice(dd.NEW['val']).format(r=e[1],op=dd.sd.optext(e[2])) if typ=='morph' else d.view(e,6+i%2,i%2)[0]
    for tag,text in [('base',q),('prefix',dd.PREFIX['val'][i%2]+q),('wording',wording)]:out.append({'cell':f'{typ}/{kind}/{tag}','q':text,'a':a,'root':e[1]})
 return out

def audit():
 assert not set(sum(TEST.values(),[])) & (EX|set(sum(AUG.values(),[])))
 assert all(len(set(v))==128 and not set(v)&EX and all(len(s)==5 and s[3:] in {r[3:] for r in BASE} for s in v) for v in AUG.values())
 return {'base':BASE,'augmentation':AUG,'test':TEST,'augmentation_cross_overlap':len(set(AUG['character'])&set(AUG['substring'])),'exam_sha256':dd.digest(exam()),'scope':'fresh development roots, reused validation template family; simplified artificial morphology, not real Turkish validation'}
