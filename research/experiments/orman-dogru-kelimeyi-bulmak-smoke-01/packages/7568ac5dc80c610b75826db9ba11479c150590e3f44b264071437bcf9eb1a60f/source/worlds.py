"""Controlled, invented worlds. No external data, no user records."""
import numpy as np, itertools
from tokenizer import CharacterTokenizer,restore_tokenizer
SEEDS=(42,83,121)
# Separately generated task families, split by seed and operation. No claims of Turkish morphology from these vector tasks.
def episode(rng,family,shots=8):
 x=rng.uniform(-1,1,(64,8)).astype('float32'); perm=rng.permutation(8); a,b,c=perm[:3]; sg=rng.choice([-1,1]);
 if family=='linear': z=sg*(x[:,a]+.65*x[:,b]-.25*x[:,c])
 elif family=='threshold':z=sg*(x[:,a]-.25*rng.choice([-1,1]))
 elif family=='xor':z=sg*x[:,a]*x[:,b]
 elif family=='gate':z=sg*np.where(x[:,a]>0,x[:,b],x[:,c])
 elif family=='radial':z=sg*(x[:,a]**2+x[:,b]**2-.55)
 elif family=='reverse':z=-sg*(x[:,a]+.65*x[:,b]-.25*x[:,c]) # distribution matched; correction below tests reversal within episode
 else:raise ValueError(family)
 y=(z>0).astype('int32');return x[:shots],y[:shots],x[8:40],y[8:40],x[40:],y[40:]

# Separate Turkish roots, names and wording templates. Fictional nouns obey specified toy vowel-harmony rules.
ROOTS={'train':['mav','sor','nül','paz','lir','zöm','fak','dun','köl','nal','tiz','gür','vaz','pel','zur','mör','yan','çel','sül','far','bor','bil','zer','dil','ner','sol','bal','kum','göl','yel','dal','ses'], 'val':['pır','tul','zem','lör','sir','çun','gün','dor'], 'final':['vör','zal','nür','pol','fem','yıl','zun','şel','mül','ral','çor','vıl']}
NAMES={'train':['Ada','Efe','Lale','Oya','Bora','Ali','Mina','Can','Nil','Suna','Ekin','Arda'], 'val':['Nora','Sarp','Mira','Okan'], 'final':['Tuna','Lina','Esin','Rana','Kaan','Işıl']}
COLORS=['mavi','sarı','yeşil','kırmızı']
def form(r,case):
 v=next(c for c in r[::-1] if c in 'aeıioöuü');front=v in 'eiöü';return r+({'çoğul':'ler' if front else 'lar','bulunma':('t' if r[-1] in 'fstkçşhp' else 'd')+('e' if front else 'a'),'yönelme':'e' if front else 'a','ayrılma':('t' if r[-1] in 'fstkçşhp' else 'd')+('en' if front else 'an')}[case])
def rows(split):
 rng=np.random.default_rng({'train':8311,'val':8312,'final':8313}[split]);out=[];roots=ROOTS[split];names=NAMES[split];cases=['çoğul','bulunma','yönelme','ayrılma'];
 for r in roots:
  for k in cases:
   qs=[f'{r} / {k}: doğru biçim?',f'{r} kökünü {k} biçimine getir.',f'{k} biçiminde {r} nasıl yazılır?']
   for q in qs if split=='train' else [qs[1 if split=='val' else 2]]:out.append((q,form(r,k),'morph'))
 for i,j in itertools.permutations(names,2):
  # quotation preserves bare names, rather than inventing irregular suffixes
  for verb in (['aradı','bekledi','selamladı'] if split=='train' else ['gördü'] if split=='val' else ['izledi']):
   if split=='train':q=f'{i}, {j} adlı kişiyi {verb}. Kim {verb}?'
   elif split=='val':q=f'{j} adlı kişiyi {i} {verb}. Yapan kim?'
   else:q=f'Dün {j} adlı kişiyi {i} {verb}. Peki yapan kimdi?'
   out.append((q,i,'role'));out.append((q.split(' Kim ')[0].split(' Yapan ')[0].split(' Peki ')[0]+' Eylem kime yönelik?',j,'role'))
 for n in roots:
  for color in COLORS:
   qs=[f'{n} nesnesi {color}. Rengi ne?',f'Kayıt: {n} = {color}. Renk?',f'{n} için kayıtlı renk {color}. Hangi renk?']
   for q in qs if split=='train' else [qs[1 if split=='val' else 2]]:out.append((q,color,'fact'))
 # Artificial but varied short responses, not human natural dialogue.
 dialog={'train':[('Selam','Merhaba!'),('Merhaba','Selam!'),('Teşekkür ederim','Rica ederim.'),('Çok sağ ol','Rica ederim.'),('Nasılsın?','İyiyim, teşekkürler.'),('İyi geceler','Sana da iyi geceler.'),('Görüşürüz','Görüşmek üzere.'),('Bunu anlamadım','Neresini anlamadın?'),('Bir şey sorabilir miyim?','Tabii, sor.'),('Bugün çok yoruldum','Biraz dinlenebilirsin.')], 'val':[('Selamlar','Merhaba!'),('Sağ ol','Rica ederim.'),('İyi misin?','İyiyim, teşekkürler.'),('Gecen iyi olsun','Sana da iyi geceler.')], 'final':[('Hey, selam!','Merhaba!'),('Yardımın için sağ ol','Rica ederim.'),('Nasıl gidiyor?','İyiyim, teşekkürler.'),('Yarın görüşürüz','Görüşmek üzere.')]}
 out += [(q,a,'dialog') for q,a in dialog[split]]
 rng.shuffle(out);return out

def balanced(rows,n=64):
 out=[]
 for k in ('morph','role','fact','dialog'):out+= [r for r in rows if r[2]==k][:max(1,n//4)]
 return out
