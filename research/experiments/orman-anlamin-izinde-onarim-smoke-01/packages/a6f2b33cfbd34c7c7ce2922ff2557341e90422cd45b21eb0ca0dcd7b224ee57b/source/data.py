import random,itertools,hashlib,json
from tokenizer import CharacterTokenizer
TOK=CharacterTokenizer(); V=TOK.vocab_size(); D=48; Q=160; A=40
SEEDS=(42,83,121)
# Artificial regular roots; rules are ONLY used for generating gold labels, never model input features.
def rootpool(onsets,seed,n):
 r=random.Random(seed); x=[''.join(s) for s in itertools.product(onsets,'aeıioöuü','lmn','aeıioöuü','ptçk')];r.shuffle(x);return x[:n]
ROOTS={'train':rootpool('bcdglmnr',14,96),'val_near':rootpool('bcdglmnr',14,144)[96:120],'final_near':rootpool('bcdglmnr',14,144)[120:144],'val_far':rootpool('fhtv',15,24),'final_far':rootpool('zşçy',16,24)}
assert sum(map(len,ROOTS.values()))==len(set(sum(ROOTS.values(),[])))
OPS=('çoğul','yönelme','bulunma','ayrılma','belirtme','iyelik','zincir')
def vowel(r):return next(c for c in reversed(r) if c in 'aeıioöuü')
def low(r):return 'a' if vowel(r) in 'aıou' else 'e'
def high(r):return dict(zip('aıeiouöü','ııiiuuüü'))[vowel(r)]
def soften(r):return r[:-1]+dict(p='b',t='d',ç='c',k='ğ').get(r[-1],r[-1])
def form(r,k,soft=True):
 if k=='çoğul':return r+'l'+low(r)+'r'
 if k=='yönelme':return (soften(r) if soft else r)+low(r)
 if k=='belirtme':return (soften(r) if soft else r)+high(r)
 if k=='iyelik':return (soften(r) if soft else r)+high(r)+'m'
 if k=='zincir':return form(form(form(r,'çoğul'),'iyelik'),'ayrılma')
 return r+('t' if r[-1] in 'fstkçşhp' else 'd')+low(r)+('n' if k=='ayrılma' else '')
MORPH=[
 '{r} sözcüğünü {op} biçiminde yaz.', '{op} hâline getir: {r}.', '{r} için {op} biçimi ne?', '{r} kelimesinin {op} biçimini söyle.', '{op} biçiminde {r} nasıl yazılır?', 'Sözcük {r}. İstenen biçim: {op}.',
 '{r} sözcüğü {op} olduğunda nasıl görünür?', 'Bana {r} kökünün {op} şeklini verir misin?', 'Şimdi {r} kelimesine {op} biçimini uygula.', '{op} şekli sorulan kelime {r}. Nasıl olur?']
ROLE_AGENT=['Eylemi yapan kim?','Kim aradı?','Arayan kişi hangisi?','Arama işini kim yaptı?','Arayanın adı ne?','Bu işin öznesi kim?','Aramayı gerçekleştiren kimdi?','Telefon eden kişi kim?','Aramayı yapanın ismini söyle.','Kim diğerini aramış?']
ROLE_PAT=['Aranan kim?','Kimi aradı?','Aranan kişi hangisi?','Arama kime yönelik?','Arananın adı ne?','Bu işin nesnesi kim?','Arama yapılan kişi kimdi?','Kimin telefonu arandı?','Aranan kişinin ismini söyle.','Kim arandı?']
FACT=['Rengi ne?','Hangi renktir?','Renk hangisi?','Rengini söyle.','Ne renk?','Renk bilgisi nedir?','Rengi nasıl?','Hangi renkte olduğunu söyle.','Bana rengini belirt.','Renk olarak ne yazıyor?']
COLORS=['mavi','sarı','yeşil','kırmızı','beyaz','mor','siyah','turuncu']
DIALOG=[('Selam!','Merhaba.'),('Merhaba!','Merhaba.'),('Çok teşekkür ederim.','Rica ederim.'),('Sağ ol.','Rica ederim.'),('Sonra görüşürüz.','Görüşürüz.'),('Hoşça kal.','Görüşürüz.'),('Bir soru sorabilir miyim?','Tabii, sorabilirsin.'),('Sana bir şey danışabilir miyim?','Tabii, sorabilirsin.')]
def event(rng,task,roots,chain=False):
 if task=='morph':return (task,rng.choice(roots), 'zincir' if chain else rng.choice(OPS[:-1]))
 if task=='role':a,b=rng.sample(roots,2);return(task,a,b,rng.randrange(2))
 if task=='fact':return(task,rng.choice(roots),rng.choice(COLORS))
 raise ValueError(task)
def view(e,t,order=0):
 if e[0]=='morph':_,r,k=e;op='çoğul, birinci tekil iyelik ve ayrılma' if k=='zincir' else ('birinci tekil iyelik' if k=='iyelik' else k);return MORPH[t].format(r=r,op=op),form(r,k)
 if e[0]=='role':_,a,b,role=e;s=f'{a}, {b} adlı kişiyi aradı.' if order==0 else f'{b} adlı kişiyi {a} aradı.';return s+' '+(ROLE_AGENT if role==0 else ROLE_PAT)[t],(a,b)[role]
 _,r,c=e;return (f'{r} nesnesi {c}. ' if order==0 else f'{c} renkli nesnenin adı {r}. ')+FACT[t],c
def negative(e):
 if e[0]=='role':return (*e[:-1],1-e[-1])
 if e[0]=='morph':return (*e[:-1],OPS[(OPS.index(e[-1])+1)%6])
 return (*e[:-1],COLORS[(COLORS.index(e[-1])+1)%len(COLORS)])
def training_batch(rng,k,b=12):
 rows=[]
 for i in range(b):
  e=event(rng,('morph','role','fact')[i%3],ROOTS['train']);o=rng.randrange(2);trng=random.Random(rng.getrandbits(64));t,u=trng.sample(range(k),2);q,a=view(e,t,o);pos,_=view(e,u,1-o);neg,_=view(negative(e),t,o);rows.append((q,a,pos,neg))
 return rows

def exam(part,k):
 rng=random.Random(600 if part=='val' else 701);out=[];new=range(6,8) if part=='val' else range(8,10)
 # same event per condition; dev and final use disjoint fresh roots, known-root events split by seed (not guaranteed disjoint, wording is).
 for kind in ('known','near','far'):
  roots=ROOTS['train' if kind=='known' else part+'_'+kind]
  for task in ('morph','role','fact'):
   for i in range(16):
    e=event(rng,task,roots);o=rng.randrange(2)
    for name,t in [('seen',i%2),('unseen',new[i%2])]:
     q,a=view(e,t,o); opts=[a];
     if task=='morph': opts += [form(e[1],op) for op in OPS[:-1] if op!=e[-1]]
     elif task=='role':opts += [e[1],e[2]]+rng.sample(roots,6)
     else:opts += COLORS
     opts=list(dict.fromkeys(opts))[:6]; rng.shuffle(opts);out.append(dict(cell=f'{task}/{kind}/{name}',q=q,a=a,options=opts))
  for i in range(8):
   e=event(rng,'morph',roots,True);q,a=view(e,new[i%2]);opts=[a]+[form(e[1],op) for op in OPS[:5]];rng.shuffle(opts);out.append(dict(cell=f'chain/{kind}/unseen',q=q,a=a,options=opts))
 # no claim that new template / chain implies natural open-domain understanding
 return out

def encode(rows):
 import numpy as np
 qs=[TOK.encode(q) for q,a in rows];ys=[[TOK.ahraz]+TOK.encode(a)+[TOK.end] for q,a in rows];assert max(map(len,qs))<=Q and max(map(len,ys))<=A
 n=max(map(len,qs));m=max(map(len,ys));pad=lambda x,l:x+[0]*(l-len(x));return np.array([pad(x,n) for x in qs],np.int32),np.array([pad(x,m) for x in ys],np.int32)
def audit():
 tr=set(ROOTS['train']);assert not tr&set(sum([v for k,v in ROOTS.items() if k!='train'],[]))
 val=exam('val',2);fin=exam('final',2);assert not ({x['q'] for x in val if '/known/' not in x['cell']} & {x['q'] for x in fin if '/known/' not in x['cell']})
 return {'roots':ROOTS,'train_from_scratch':True,'train_templates':[0,1,2,3,4,5],'validation_templates':[6,7],'final_templates':[8,9],'val_count':len(val),'final_count':len(fin),'final_definition_sha256':hashlib.sha256(json.dumps(fin,ensure_ascii=False,sort_keys=True).encode()).hexdigest()}
