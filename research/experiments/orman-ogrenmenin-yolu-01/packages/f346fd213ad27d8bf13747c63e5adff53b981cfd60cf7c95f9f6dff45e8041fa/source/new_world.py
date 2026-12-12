import numpy as np,itertools,hashlib
from local_brain import snapshot,norm
from generation import Text
from tokenizer import CharacterTokenizer
from worlds import form
from pathlib import Path
import json,os
ROOT=Path(__file__).resolve().parent
# Invented regular roots; no claim of lexical exceptions or complete Turkish morphology.
ROOTS={}
for sp,starts in [('train','bcdgklmnprs'),('val','fhtv'),('final','zçşy')]:
 ROOTS[sp]=[a+b+c+d for a,b,c,d in itertools.product(starts,'aıeiouöü','lm','at')]
 # 96 train, 32 val, 32 final, balanced vowel/consonant classes
 rng=np.random.default_rng({'train':645,'val':646,'final':647}[sp]);rng.shuffle(ROOTS[sp]);ROOTS[sp]=ROOTS[sp][:96 if sp=='train' else 32]
CASES=('çoğul','bulunma','yönelme','ayrılma');COLORS=('mavi','sarı','yeşil','kırmızı','beyaz','mor','siyah','turuncu')
# separate regular vowels at final consonant; final-vowel examples use only suffixes valid for toy task (no buffer y for vowel-final dative)
ROOTS={s:[r[:-1]+'k' if r[-1]=='a' else r for r in rs] for s,rs in ROOTS.items()}
assert len(set(sum(ROOTS.values(),[])))==sum(map(len,ROOTS.values()))
DIALOG={
 'train':[('Nasılsın bugün?','İyiyim, teşekkür ederim.'),('Yardımın için teşekkürler.','Rica ederim.'),('Selam, ne haber?','Merhaba, iyiyim.'),('Bir soru soracağım.','Tabii, sorabilirsin.'),('Artık gitmem gerekiyor.','Görüşmek üzere.'),('Anlamadım, tekrar eder misin?','Tabii, tekrar edebilirim.'),('İyi akşamlar.','Sana da iyi akşamlar.'),('Bunu sonra konuşsak?','Olur, sonra konuşuruz.')],
 'val':[('Şimdi biraz çıkmam lazım.','Görüşmek üzere.'),('Bir şey danışabilir miyim?','Tabii, sorabilirsin.'),('Çok teşekkürler, yardımcı oldun.','Rica ederim.'),('Akşamın güzel geçsin.','Sana da iyi akşamlar.')],
 'final':[('Birazdan çıkıyorum, sonra konuşalım.','Olur, sonra konuşuruz.'),('Yardımın çok işime yaradı, sağ ol.','Rica ederim.'),('Bir konuda fikrini alabilir miyim?','Tabii, sorabilirsin.'),('Tekrar söylemen mümkün mü?','Tabii, tekrar edebilirim.'),('Bugün nasılsın bakalım?','İyiyim, teşekkür ederim.'),('Ben artık kaçayım.','Görüşmek üzere.')]}
def morph_q(r,k,sp):
 return f'{r} / {k}: doğru biçim?' if sp=='train' else f'{r} kökünü {k} biçimine getir.' if sp=='val' else f'{k} biçiminde {r} nasıl yazılır?'
def anchors(r,k):
 # retrieval uses training roots only and input suffix features; no target/label from query.
 v=next(c for c in r[::-1] if c in 'aeıioöuü');rank=lambda a:(next(c for c in a[::-1] if c in 'aeıioöuü')==v, (a[-1] in 'fstkçşhp')==(r[-1] in 'fstkçşhp'),a[-1]==r[-1],a)
 cand=sorted([a for a in ROOTS['train'] if a!=r],key=rank,reverse=True)[:2]
 return 'Örnek: '+'; '.join(a+' -> '+form(a,k) for a in cand)+'. '
def morph_rows(sp,anchored=False):
 roots=ROOTS[sp] if sp=='train' else ROOTS[sp][:12]
 return [((anchors(r,k) if anchored else '')+morph_q(r,k,sp),form(r,k),'morph') for r in roots for k in CASES]
def fact_rows(sp):
 rs=[];rng=np.random.default_rng({'train':91,'val':92,'final':93}[sp]);
 for r in ROOTS[sp][:24]:
  a=COLORS[int(rng.integers(len(COLORS)))];q=f'Kayıt: {r} nesnesi {a}. Rengi ne?' if sp=='train' else f'{r} adlı nesnenin rengi {a}. Hangi renk?' if sp=='val' else f'{a} renkli {r} nesnesinden bahsediyorum. Rengi nedir?';rs.append((q,a,'context_fact'))
 return rs

def role_rows(sp):
 names={'train':['Deniz','Berk','Duru','Cem','Elif','Emre','Işık','Umut'],'val':['Buse','Mert','Irmak','Selin'],'final':['Barış','Melis','Kerem','Derya']}[sp]
 rs=[]
 for a,b in itertools.permutations(names,2):
  sentence=f'{a}, {b} adlı kişiyi aradı.' if sp=='train' else f'{b} adlı kişiyi {a} bekledi.' if sp=='val' else f'Dün akşam {b} adlı kişiyi {a} selamladı.'
  rs.extend([(sentence+' Eylemi yapan kim?',a,'role'),(sentence+' Eylem kime yönelik?',b,'role')])
 return rs

def base_rows(sp):
 return morph_rows(sp)+fact_rows(sp)+role_rows(sp)+[(q,a,'dialog') for q,a in DIALOG[sp]]
def copy_rows():
 # No suffix labels in copy task, no held-out roots.
 return [(f'Yalın olarak tekrar et: {r}',r,'copy') for r in ROOTS['train']]
def reverse_rows():return [(f'{form(r,k)} biçiminin kökü nedir?',r,'reverse') for r in ROOTS['train'] for k in CASES]
def episodes(sp,seed,n):
 rng=np.random.default_rng(seed+{'train':7300,'val':8300,'final':9300}[sp]);roots=ROOTS[sp]
 for _ in range(n):
  r,b,c=rng.choice(roots,3,replace=False);v,w,u,z=rng.choice(COLORS,4,replace=False)
  def views(root,value):return [(f'{root} rengi ne?',value,'meta'),(f'{root} hangi renktir?',value,'meta'),(f'{root} adlı nesnenin rengini söyle.',value,'meta'),(f'{root} için kayıtlı renk nedir?',value,'meta'),(f'Peki {root} ne renk?',value,'meta')]
  a=views(r,v);cor=views(r,w);other=views(b,u)+views(c,z)
  yield {'support':a[:3],'query':a[3:],'correction':cor[:3],'revised':cor[3:],'other_support':[other[0],other[5]],'other_query':[other[4],other[9]]}

def brain_data(tok):
 # Use only the previous frozen approved training and validation sets; never exposed tests.
 if not os.environ.get('ORMAN_DATA'):return [],[],{'status':'not_available','reason':'ORMAN_DATA absent'}
 allrows=snapshot(os.environ['ORMAN_DATA']);saved=json.loads((ROOT/'frozen_split.json').read_text());lookup={r['source_id']:r for r in allrows};out={};skips={};sources=[]
 for part in ('A_train','B_train','A_val','B_val'):
  out[part]=[];skips[part]=0
  for x in saved['parts'][part]:
   r=lookup.get(x['source_id']);
   if r is None or any(r[k]!=x[k] for k in ('source_id','source_revision','source_hash')):skips[part]+=1;continue
   q,a=[m['text'] for m in r['messages'][-2:]]
   try: valid=len(tok.q(q))+len(tok.a(a))+1<=192 and len(tok.a(a))<=64
   except ValueError:valid=False
   if not valid:skips[part]+=1;continue
   out[part].append((q,a,'brain'));sources.append(x)
 tr=out['A_train']+out['B_train'];va=out['A_val']+out['B_val'];assert not {norm(q) for q,_,_ in tr}&{norm(q) for q,_,_ in va}
 return tr,va,{'status':'read_only','train':len(tr),'val':len(va),'skipped':skips,'source_sha256':hashlib.sha256(json.dumps(sources,sort_keys=True).encode()).hexdigest(),'scope':'frozen approved adjacent turns, old test unused; new approved rows not used'}
