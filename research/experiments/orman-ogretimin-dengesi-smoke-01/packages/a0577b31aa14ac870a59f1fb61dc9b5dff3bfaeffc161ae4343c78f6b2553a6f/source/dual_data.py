import random,hashlib,json
import data as d,smoke_data as sd,repair_data as rd
EX=set(sum(d.ROOTS.values(),[]))|set(sum(sd.ROOTS.values(),[]))|set(rd.PROXY)
def roots(onsets,seed,n,ex):
 z=[r for r in d.rootpool(onsets,seed,6000) if r not in ex][:n];assert len(z)==n;ex.update(z);return z
R={};
for split,seed,n in [('train',7632,128),('val',7633,64),('final',7634,64)]:
 R[split]=roots('bcdglmnr',seed,n,EX);R[split+'_far']=roots('fhtvzşçy',seed+100,n,EX)
PREFIX={'train':('Peki, ','Bir de ','Lütfen ','Acaba '),'val':('Şimdi bir şey soracağım, ','Bana yardımcı ol, '),'final':('Bir ricam daha var. ','Dikkatini buraya verir misin? ')}
# distinct templates from prior experiments where possible; same explicit task vocabulary
NEW={'train':('Bir sözcük veriyorum: {r}. Onu {op} biçimine çevir.','{r} için istenen çekim: {op}.'),'val':('{op} biçimi istenen sözcük {r}. Sonucu yaz.','{r} kelimesini al ve {op} hâlini ver.'),'final':('Sonuçta {r} kökünün {op} hâlini görmek istiyorum.','{op} çekimi yapılacak kelime: {r}. Nasıl yazılır?')}
def longprefix(n):return ('Bugün bir başka sözcük üzerine konuşuyoruz. Peki sana yeni bir soru sorabilir miyim? '*5)[:n]
def train(rng,b,phase):
 rows=[]
 for i in range(b):
  typ=('morph','role','fact')[i%3];e=d.event(rng,typ,R['train']);q,a=d.view(e,rng.randrange(2 if phase=='canonical' else 6),rng.randrange(2));
  if phase!='canonical':
   if typ=='morph' and rng.random()<.5:q=rng.choice(NEW['train']).format(r=e[1],op=sd.optext(e[2]))
   if rng.random()<.6:q=rng.choice(PREFIX['train'])+q
  rows.append((q,a))
 return rows

def exam(split):
 rng=random.Random(377 if split=='val' else 378);rows=[]
 for kind,pool in [('near',R[split]),('far',R[split+'_far'])]:
  for typ in ('morph','role','fact'):
   for i in range(18):
    e=d.event(rng,typ,pool);q,a=d.view(e,i%2,i%2);new=(rng.choice(NEW[split]).format(r=e[1],op=sd.optext(e[2])) if typ=='morph' else d.view(e,(6 if split=='val' else 8)+i%2,i%2)[0]);
    for tag,text in [('base',q),('prefix',PREFIX[split][i%2]+q),('long',longprefix(90)+q),('wording',new),('both',PREFIX[split][i%2]+new)]:rows.append({'cell':f'{typ}/{kind}/{tag}','q':text,'a':a,'root':e[1]})
 return rows

def digest(obj):return hashlib.sha256(json.dumps(obj,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
def audit():return {'root_pools':R,'root_pool_hash':digest(R),'final_definition_hash':digest(exam('final')),'exposure':'Disjoint from available data.py, smoke_data.py and repair_data.py root pools, not all historical text.'}
