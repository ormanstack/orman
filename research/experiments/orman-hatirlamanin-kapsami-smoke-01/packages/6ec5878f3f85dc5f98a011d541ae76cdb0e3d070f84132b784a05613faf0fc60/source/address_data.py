import random
import data as d, dual_data as dd, wug_data as w
ARMS=('control','masked','boundary','both')
EX=set(dd.EX)|set(sum(dd.R.values(),[]))|set(sum(w.AUG.values(),[]))|set(sum(w.TEST.values(),[]))
NEW=dd.roots('fhtv',92801,128,EX)
# Exclude every prior development root before generating fresh probes.
EX.update(['gülok', 'gineç', 'mıloç', 'limöt', 'nömeç', 'benuç', 'galet', 'cümeç', 'mönıt', 'lulöt', 'molep', 'canet', 'mimet', 'rölok', 'mümıp', 'ralot', 'menıt', 'nümep', 'gulıt', 'goneç', 'lilaç', 'moniç', 'malüp', 'gülık', 'cumuç', 'lımik', 'rolup', 'rinot', 'rınot', 'bünit', 'neloç', 'dönet', 'belep', 'celüt', 'gönıç', 'rulık', 'donit', 'bümöt', 'rumıt', 'bomıp', 'gülop', 'dılap', 'ramık', 'rümıç', 'mümap', 'danüç', 'bömok', 'benüp', 'finat', 'timop', 'vönat', 'vılüç', 'valuk', 'tönük', 'vimöp', 'hinit', 'fönük', 'vımut', 'völöç', 'höniç', 'vomüç', 'vımap', 'töliç', 'halik', 'fumop', 'tilot', 'humoç', 'völüp', 'hölüç', 'vilöp', 'tölık', 'tamet', 'vomak', 'tomıt', 'fılıp', 'vonip', 'finut', 'hamüç', 'fumok', 'femık', 'famiç', 'vımit', 'fuloç', 'vünip', 'valek', 'töluk', 'tımök', 'fönüp', 'vünuç', 'tonıt', 'fönat', 'fönok', 'honap', 'vımot', 'tunek', 'fimök', 'zenot', 'zulet', 'şumut', 'zelap', 'zanüp', 'yımıç', 'zömek', 'çelit', 'şomıç', 'yımut', 'zuneç', 'zalat', 'çinuk', 'zümıp', 'çomöç', 'yamip', 'şanık', 'çulük', 'yemık', 'şumeç', 'şümap', 'çulöç', 'şünüp', 'zimöç', 'yenöp', 'zımok', 'yülıt', 'yomök', 'yonup', 'zumak', 'yenop', 'şülıp', 'yalop', 'şıluç', 'yünit', 'zeluk', 'yülöç', 'yamöp', 'şımöç', 'yımök', 'şamiç', 'çınoç', 'çelüç', 'çınaç', 'zümaç', 'zönik', 'çulüç', 'çelük'])
TEST={name:dd.roots(onsets,seed,48,EX) for name,onsets,seed in [('near','bcdglmnr',93802),('expanded','fhtv',93803),('unseen_onset','zşçy',93804)]}
def train(rng,b,arm):
 rows=[]
 for i in range(b):
  typ=('morph','role','fact')[i%3];expanded=rng.random()<.5;pool=NEW if expanded else w.BASE
  e=d.event(rng,typ,pool);varied=rng.random()<.5;q,a=d.view(e,rng.randrange(6 if varied else 2),rng.randrange(2))
  if varied:
   if typ=='morph' and rng.random()<.5:q=rng.choice(dd.NEW['train']).format(r=e[1],op=dd.sd.optext(e[2]))
   if rng.random()<.6:q=rng.choice(dd.PREFIX['train'])+q
  target=e[1] if typ=='morph' else a if typ=='role' else None
  assert target is None or q.count(target)==1
  rows.append((q,a,q.index(target) if target is not None else -1))
 return rows

def exam():
 rng=random.Random(93805);out=[]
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
