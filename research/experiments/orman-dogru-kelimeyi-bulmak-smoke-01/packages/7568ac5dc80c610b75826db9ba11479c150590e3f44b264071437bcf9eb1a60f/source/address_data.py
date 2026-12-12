import random
import data as d, dual_data as dd, wug_data as w
ARMS=('near_ce','near_anchor','wide_ce','wide_anchor')
EX=set(dd.EX)|set(sum(dd.R.values(),[]))|set(sum(w.AUG.values(),[]))|set(sum(w.TEST.values(),[]))
NEW=dd.roots('fhtv',92801,128,EX)
TEST={name:dd.roots(onsets,seed,48,EX) for name,onsets,seed in [('near','bcdglmnr',92802),('expanded','fhtv',92803),('unseen_onset','zşçy',92804)]}
def train(rng,b,arm):
 rows=[]
 for i in range(b):
  typ=('morph','role','fact')[i%3];expanded=rng.random()<.5;pool=NEW if expanded and arm.startswith('wide') else w.BASE
  e=d.event(rng,typ,pool);varied=rng.random()<.5;q,a=d.view(e,rng.randrange(6 if varied else 2),rng.randrange(2))
  if varied:
   if typ=='morph' and rng.random()<.5:q=rng.choice(dd.NEW['train']).format(r=e[1],op=dd.sd.optext(e[2]))
   if rng.random()<.6:q=rng.choice(dd.PREFIX['train'])+q
  target=e[1] if typ=='morph' else a if typ=='role' else None
  assert target is None or q.count(target)==1
  rows.append((q,a,q.index(target) if target is not None else -1))
 return rows

def exam():
 rng=random.Random(92805);out=[]
 for kind,pool in TEST.items():
  for typ in ('morph','role','fact'):
   for i in range(12):
    e=d.event(rng,typ,pool);q,a=d.view(e,i%2,i%2);wording=rng.choice(dd.NEW['val']).format(r=e[1],op=dd.sd.optext(e[2])) if typ=='morph' else d.view(e,6+i%2,i%2)[0]
    target=e[1] if typ=='morph' else a if typ=='role' else None
    for tag,text in [('base',q),('prefix',dd.PREFIX['val'][i%2]+q),('wording',wording)]:
     assert target is None or text.count(target)==1
     out.append({'cell':f'{typ}/{kind}/{tag}','q':text,'a':a,'root':e[1],'anchor':text.index(target) if target is not None else -1})
 return out

def audit():
 pools=[set(w.BASE),set(NEW)]+[set(v) for v in TEST.values()];assert sum(map(len,pools))==len(set.union(*pools));return {'train_near':w.BASE,'train_expanded':NEW,'test':TEST,'exam_sha256':dd.digest(exam()),'scope':'fresh development roots, validation templates reused; expanded onset and held-out onset separately'}
