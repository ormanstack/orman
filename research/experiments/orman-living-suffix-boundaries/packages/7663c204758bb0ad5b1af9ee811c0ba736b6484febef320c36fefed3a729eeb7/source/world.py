"""Controlled polyfunction of ablative. All four roles share identical surface target per group."""
import random
FAMILIES=('Kaynak','Neden','Karşılaştırma','Miktar')
LABELS=FAMILIES
ROOTS={'train':('peynir','ekmek','bal','zeytin','makarna','çorba','kek','pilav'), 'dev':('reçel','simit','sucuk','pasta'), 'novel':('börek','helva','süt','ayran','kavun','çikolata','mantı','turşu'), 'wug':('zömel','püven','nıvar','gözelm','tavun','mepir','fözün','zabun')}
V='aeıioöuü'
def abl(r):
 v=next(c for c in r[::-1] if c in V);return r+('t' if r[-1] in 'fstkçşhp' else 'd')+('e' if v in 'eiöü' else 'a')+'n'
# Parallel groups contain all four roles. All are controlled utterances, not personal data.
TRAIN=(
 ('Elimi {x} çektim.','{x} midem bulandı.','Bu {x} daha pahalı.','{x} biraz yedim.'),
 ('Bir adım {x} uzaklaştı.','{x} dolayı rahatsız oldu.','{x} daha ucuz bir şey alalım.','Biraz {x} aldım.'),
 ('Kaşığını {x} çıkardı.','{x} yüzünden karnı ağrıdı.', 'Şu {x} daha güzel kokuyor.','{x} bir parça yedi.'),
 ('{x} elini çekti.','{x} alerjim tuttu.','Bu tatlı {x} daha tatlı.','{x} bir lokma aldım.'),
 ('Çatalı {x} çıkardım.','{x} dolayı başım ağrıdı.','Bu yemek {x} daha iyi.','{x} biraz tattım.'),
 ('{x} iki adım uzaklaştım.','{x} rahatsız oldum.','Bu yiyecek {x} daha hafif.','Bir parça {x} yedim.'),
 ('Elini {x} uzaklaştırdı.','{x} dolayı hastalandı.','{x} daha tuzlu bir şey yemedim.','{x} azıcık aldım.'),
 ('Kaşığı {x} çekti.','{x} midem ağrıdı.','Bu da {x} daha lezzetli.','{x} bir miktar yedim.'),
 ('Dün elimi {x} çektim.','Dün {x} midem bulandı.','Dün aldığım şey {x} daha pahalı.','Dün {x} biraz yedim.'),
 ('Az önce {x} uzaklaştım.','Az önce {x} dolayı rahatsız oldum.','Az önce gördüğüm {x} daha ucuz.','Az önce {x} bir parça aldım.'),
 ('Sonra çatalı {x} çıkardım.','Sonra {x} midem ağrıdı.','Son gördüğüm yemek {x} daha güzel.','Sonra {x} biraz tattım.'),
 ('Berk elini {x} çekti.','Berk {x} dolayı hastalandı.','Berkinki {x} daha hafif.','Berk {x} azıcık yedi.'))
# Grammatical cause marker must be "-dan dolayı" rather than "-dan yüzünden".
TRAIN=tuple(tuple(s.replace('{x} yüzünden','{x} dolayı') for s in g) for g in TRAIN)
DEV=(('Demin elini {x} çekti.','Demin {x} karnı ağrıdı.','Demin baktığımız {x} daha pahalı.','Demin {x} biraz yedi.'),('Zeynep {x} uzaklaştı.','Zeynep {x} dolayı rahatsız oldu.','Zeynepinki {x} daha ucuz.','Zeynep {x} bir parça aldı.'))
AUDIT=(('Elini çekti {x}.','Midem bulandı {x}.','Bu daha pahalı {x}.','Biraz yedim {x}.'),('Selin çatalını {x} çıkardı.','Selin {x} dolayı hastalandı.','Selininki {x} daha hafif.','Selin {x} azıcık tattı.'),('Sabah {x} elimi çektim.','Sabah {x} karnım ağrıdı.','Sabah gördüğüm {x} daha ucuz.','Sabah {x} bir lokma aldım.'))
# Distant cue panel deliberately uses new lexical cues, not proof of general Turkish.
FAR=(('Bıçağı {x} ayırdı.','{x} ötürü fenalaştı.','Bu yemek {x} epeyce üstün.','{x} bir gram tarttı.'),('Parmaklarını {x} ayır.','{x} ötürü kaşınmaya başladı.','Şu ürün {x} pahalı.','{x} birkaç gram ayır.'))
# Last quantity examples define partitive; "birkaç gram ayır" context can be understood as portion.
def rows(pool,templates,groups=None,seed=0):
 out=[];roots=ROOTS[pool];comb=[];rng=random.Random(seed*100+17);bank=next(k for k,v in [('train',TRAIN),('dev',DEV),('audit',AUDIT),('far',FAR)] if templates is v)
 for j in range(len(templates)):
  a=list(roots);rng.shuffle(a);comb.extend((r,j) for r in a)
 for r,j in comb[:groups]:
  x=abl(r)
  for k,s in enumerate(templates[j]):
   c=s.format(x=x);out.append(dict(id=f'{pool}-{bank}-{r}-{j}-{k}',group=f'{pool}-{bank}-{r}-{j}',family=k,root=r,target=x,context=c,label=k))
 return out
