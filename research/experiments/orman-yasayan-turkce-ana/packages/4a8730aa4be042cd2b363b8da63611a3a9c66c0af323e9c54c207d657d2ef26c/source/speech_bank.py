import random,re,json,hashlib
from collections import Counter
import numpy as np
from bank import W,C,VOC,TOKEN
from harness import calculate
PAD,BOS,EOS=0,1,2
MAX_OUT=48
CALC,EQ,OCR,ENDOCR,RESULT,ENDRESULT,TRANSCRIBE,ENDTRANSCRIBE=range(3,11)
# Fixed output vocabulary, plus learned source pointer. No output templates at inference.
TOKENS=['<PAD>','<BOS>','<EOS>','[calc]','[eq]','[ocr]','[/ocr]','[result]','[/result]','[transcribe]','[/transcribe]']+list('0123456789+-*/(). ')+['Kişi','başı','düşüyor','Toplam','lira','tutuyor','Geriye','kalıyor','Sonuç','eder','oldu','İndirimle','yapıyor','TL','yazıyor','Selam','!','Rica','ederim','Tamam','Hangisini','?','Onaylandı','Bekliyor','İptal','ettim','Metni','çıkarayım','Yazıya','dökeyim','Dosyayı','yükler','misin']
assert len(set(TOKENS))==len(TOKENS)
ID={x:i for i,x in enumerate(TOKENS)};V=len(TOKENS)
def words(s):
 w=TOKEN.findall(s);assert len(w)<=W and all(len(x)<=C and all(c in VOC for c in x) for x in w),(s,w);return w
def token_text(t,w):
 if 0<=t<V:return TOKENS[t]
 if V<=t<V+len(w):return w[t-V]
 raise ValueError('invalid copy')
def result_ids(v):return [RESULT]+[ID[c] for c in v]+[ENDRESULT]
def visible_tokens(s):
 return [ID[x] for x in re.findall(r'\d|[^\W\d_]+|[^\w]',s)]
def expression_tokens(exp,w):
 out=[]
 for p in re.findall(r'\d+|[+*/()-]',exp):
  if p.isdigit():out.extend([V+w.index(p)] if p in w else [ID[c] for c in p])
  else:out.append(ID[p])
 return out
def row(user,inventory,history,task,exp,answer,fixture,episode,turn,style):
 text=(('Ek türü: '+', '.join(inventory)+'. ') if inventory else '')+(' '.join('Kullanıcı: '+u+' Ahraz: '+a for u,a in history)+' ' if history else '')+'Kullanıcı: '+user
 w=words(text);target=[];mask=[]
 def add(ids,m=1):target.extend(ids);mask.extend([m]*len(ids))
 if task=='calc':
  value=calculate(exp);assert value.isdigit();pre,post=answer.split('@');add(visible_tokens(pre));add([CALC]+expression_tokens(exp,w)+[EQ]);add(result_ids(value),0);add(visible_tokens(post));visible=pre+value+post
 elif task in ('ocr','transcribe'):
  assert exp=='attachments' and inventory==['görsel' if task=='ocr' else 'ses'];value=None;add(visible_tokens(answer));add([OCR,ENDOCR] if task=='ocr' else [TRANSCRIBE,ENDTRANSCRIBE]);visible=answer
 else: value=None;visible=answer;add(visible_tokens(answer))
 add([EOS]);assert len(target)<=MAX_OUT,(text,target)
 return dict(text=text,words=w,user=user,inventory=inventory,history=history,kind=task,expression=exp,value=value,visible=visible,fixture=fixture,episode=episode,turn=turn,style=style,target=target,mask=mask)
VARIANTS={
 'Tanesi ':('Her biri ','Birim başına '),
 'tane ne tutar?':('tane kaç para?','tane alsak kaç lira eder?'),
 'Hesap ':('Hesap geldi, ','Toplam hesap '),
 'adam başı kaç?':('kişi başı ne düşer?','herkese kaçar lira?'),
 'Pardon ':('Aa, ','Dur, aslında '),
 'bi de ':('bir de ','üstüne '),
 'Bi de ':('Bir de ','Üstüne '),
 'ekle buna.':('daha koy.','daha eklesek?'),
 'kaç kaldı?':('ne kaldı?','geriye ne kalmış?'),
 'Bunun yarısı kaç?':('Yarısı ne kadar?','Peki bunun yarısı?'),
 'Toplam ne oluyor peki?':('Toplam kaç peki?','Hepsi beraber ne tutar?'),
 'Ocak fişine bi bak ne yazıyor.':('Ocak fişini okusana.','Ocaktaki fişte ne yazmış?'),
 'Yok ya şubattakine bak.':('Yok, şubat olacaktı.','Şubat olanı okusana.'),
 'Şubat fişini okusana.':('Şubat fişine bi bak.','Şubattaki fişte ne yazıyor?'),
 'Şu faturayı okusana.':('Faturaya bi bak.','Faturadaki yazıyı okur musun?'),
 'Elektrik olanı.':('Elektrik.','Elektrik faturasını diyorum.'),
 'Şunda ne yazıyor?':('Bu görseldeki yazıları çıkar.','Şu resimdeki yazıyı al.'),
 'Şunu yazıya döksene.':('Bunu yazıya çevir.','Bu kaydın metni lazım.'),
 'Bunu da.':('Bir de bunu.','Şunu da aynı şekilde.'),
 'Yükledim.':('Attım.','Ekledim şimdi.'),
 'Selam.':('Selam!','Selam sana.'),
 'Sağ ol.':('Sağ ol!','Çok sağ ol.'),
 'Boş ver kalsın.':('Tamam kalsın.','Vazgeçtim, boş ver.'),
 'hesapla.':('bul.','ne kadar olduğunu belirt.'),
 'dosyasını oku.':('dosyasındaki yazıları oku.','dosyasındaki metni çıkar.'),
 'sayılarını topla.':('sayılarının toplamını bul.','sayılarının toplamı nedir?'),
}
def vary(u,variant):
 if variant==0:return u
 # single transformation, no multi-replacement cascade
 for a,v in VARIANTS.items():
  if a in u:return u.replace(a,v[variant-1],1)
 return u

def make_episode(split,i,kind,rng):
 # identical events, results and answer wording for A/B/C; only input style and available conversation history differ.
 a=rng.randrange(20,90)*20+{'train':0,'dev':2000,'final':4000}[split];b=rng.choice([2,4,5,10]);c=rng.choice([2,4,5,10]);
 while c==b:c=rng.choice([2,4,5,10])
 n=rng.randrange(10,90);inv=[];fix={};events=[]
 def e(task,exp,answer,A,B,C):events.append((task,exp,answer,A,B,C))
 if kind==0:
  e('calc',f'{a}*{b}','Toplam @ lira tutuyor.',f'Birim fiyatı {a} lira olan {b} ürünün toplam tutarını hesapla.',f'Tanesi {a} lira, {b} tane ne tutar?',f'Tanesi {a} lira, {b} tane ne tutar?');v=a*b
  e('calc',f'{v}*90/100','İndirimle @ lira tutuyor.',f'{v} lira üzerinden yüzde 10 indirim hesapla.',f'{v} liradan yüzde 10 düşsene.', 'Buna bi yüzde 10 indirim düşsen?')
 elif kind==1:
  a=a*2
  e('calc',f'{a}/{b}','Kişi başı @ düşüyor.',f'{a} liralık hesabı {b} kişiye eşit olarak böl.',f'Hesap {a}, {b} kişiyiz, adam başı kaç?',f'Hesap {a}, {b} kişiyiz, adam başı kaç?')
  e('calc',f'{a}/{c}','Kişi başı @ düşüyor.',f'{a} liralık hesabı {c} kişiye eşit olarak böl.',f'{a} lira hesap geldi, {c} kişiyiz.',f'Pardon {c} kişiyiz.')
 elif kind==2:
  e('calc',f'{a}+{b}+{n}','Toplam @ eder.',f'{a}, {b} ve {n} sayılarını topla.',f'{a}, {b} bi de {n} var, hepsi kaç?',f'{a}, {b} bi de {n} var, hepsi kaç?');v=a+b+n
  e('calc',f'{v}+{c}','Toplam @ oldu.',f'{v} sayısına {c} ekle.',f'{v} vardı bi de {c} ekle.',f'Bi de {c} ekle buna.')
 elif kind==3:
  a*=2;n*=2
  e('calc',f'{a}-{n}','Geriye @ kalıyor.',f'{a} sayısından {n} çıkar.',f'{a} liram vardı, {n} harcadım, kaç kaldı?',f'{a} liram vardı, {n} harcadım, kaç kaldı?');v=a-n
  e('calc',f'{v}/2','@ lira kalıyor.',f'{v} liranın yarısını hesapla.',f'{v} liranın yarısı kaç?', 'Bunun yarısı kaç?')
 elif kind==4:
  a*=5
  e('calc',f'{a}*18/100','Sonuç @ TL eder.',f'{a} liranın yüzde 18 tutarını hesapla.',f'{a} liralık işin yüzde 18 KDVsi kaç?',f'{a} liralık işin yüzde 18 KDVsi kaç?');v=a*18//100
  e('calc',f'{a}+{v}','Toplam @ TL eder.',f'{a} ile {v} sayılarını topla.',f'{a} lira bi de {v} KDV, toplam kaç?', 'Toplam ne oluyor peki?')
 elif kind==5:
  inv=['görsel']
  e('ocr','attachments','Metni çıkarayım.', 'Ekli görselin metnini çıkar.', ('Şunu yazıya döksene.' if i%20==5 else 'Şunda ne yazıyor?'), ('Şunu yazıya döksene.' if i%20==5 else 'Şunda ne yazıyor?'))
  e('chat',None,'Rica ederim.', 'Teşekkür ederim.', 'Sağ ol.', 'Sağ ol.')
 elif kind==6:
  inv=['ses']
  e('transcribe','attachments','Yazıya dökeyim.', 'Ekli ses kaydını yazıya dök.', 'Şunu yazıya döksene.', 'Şunu yazıya döksene.')
  e('transcribe','attachments','Yazıya dökeyim.', 'Yeni eklenen ses kaydını yazıya dök.', 'Şunu da deşifre et.', 'Bunu da.')
 elif kind==7:
  e('chat',None,'Selam!', 'Merhaba.', 'Selam.', 'Selam.')
  e('calc',f'{a}*{b}','Toplam @ lira tutuyor.',f'Aylık {a} lira olan ödemenin {b} aylık tutarını hesapla.',f'Aylık {a} lira, {b} ay ne tutar?',f'Aylık {a} lira, {b} ay ne tutar?')
 elif kind==8:
  e('clarify',None,'Dosyayı yükler misin?', 'Görseldeki yazıları oku.', 'Şunun yazılarını çıkar.', 'Şunun yazılarını çıkar.')
  e('ocr','attachments','Metni çıkarayım.', 'Ekli görseli oku.', 'Şimdi bunu oku.', 'Yükledim.')
 else:
  e('chat',None,'Rica ederim.', 'Teşekkür ederim.', 'Sağ ol.', 'Sağ ol.')
  e('chat',None,'Tamam.', 'İşlemi iptal et.', 'Boş ver kalsın.', 'Boş ver kalsın.')
 out={s:[] for s in 'ABC'}
 for s in out:
  history=[]
  for t,(task,exp,ans,*forms) in enumerate(events):
   u=forms['ABC'.index(s)];variant=(2 if (i//10)%2 else 0) if split=='final' else (i//10)%2;original=u;u=vary(u,variant);r=row(u,(['görsel'] if t==1 else []) if kind==8 else inv,history if s=='C' else [],task,exp,ans,fix,f'{split}:{i}',t,s);r['wording']='new' if variant==2 and u!=original else 'seen_or_base';out[s].append(r);history.append((u,r['visible']))
 return out

def make():
 banks={};meta={}
 for split,n,offset in [('train',1200,10000),('dev',60,20000),('final',120,30000)]:
  rng=random.Random(offset);sets={s:[] for s in 'ABC'}
  for i in range(n):
   e=make_episode(split,offset+i,i%10,rng)
   for s in sets:sets[s].extend(e[s])
  for s,rs in sets.items():
   k=split+'_'+s;banks[k]=rs;meta[k]={'rows':len(rs),'kinds':dict(Counter(r['kind'] for r in rs)),'source_tokens':sum(len(r['words']) for r in rs),'supervised_tokens':sum(sum(r['mask']) for r in rs),'sha256':hashlib.sha256(json.dumps(rs,ensure_ascii=False,sort_keys=True).encode()).hexdigest()}
  for a,b,c in zip(*sets.values()):assert (a['kind'],a['expression'],a['visible'])==(b['kind'],b['expression'],b['visible'])==(c['kind'],c['expression'],c['visible'])
 # Fourth teacher uses exact same events, mixed at episode level.
 rs=[banks['train_'+('A' if (i//2//10)%10<2 else 'B' if (i//2//10)%10<5 else 'C')][i] for i in range(len(banks['train_A']))]
 banks['train_D']=rs;meta['train_D']={'rows':len(rs),'kinds':dict(Counter(r['kind'] for r in rs)),'source_tokens':sum(len(r['words']) for r in rs),'supervised_tokens':sum(sum(r['mask']) for r in rs),'sha256':hashlib.sha256(json.dumps(rs,ensure_ascii=False,sort_keys=True).encode()).hexdigest()}
 rs=[]
 for i,u in enumerate(['Şunu yazıya döksene.','Bunu yazıya çevir.','Bunun metni lazım.','Yazısını çıkarabilir misin?','Metne çevirir misin?','Şunu metin olarak alayım.']):
  for typ,kind,answer in [('görsel','ocr','Metni çıkarayım.'),('ses','transcribe','Yazıya dökeyim.')]:
   r=row(u,[typ],[],kind,'attachments',answer,{},f'type:{i}',0,'type');r['wording']='type_swap';rs.append(r)
 banks['type_swap']=rs;meta['type_swap']={'rows':len(rs),'kinds':dict(Counter(r['kind'] for r in rs)),'source_tokens':sum(len(r['words']) for r in rs),'supervised_tokens':sum(sum(r['mask']) for r in rs),'sha256':hashlib.sha256(json.dumps(rs,ensure_ascii=False,sort_keys=True).encode()).hexdigest()}
 return banks,meta

def encode(rs):
 x=np.zeros((len(rs),W,C),np.int32);y=np.zeros((len(rs),MAX_OUT),np.int32);mask=np.zeros_like(y)
 for i,r in enumerate(rs):
  for j,w in enumerate(r['words']):
   for k,c in enumerate(w):x[i,j,k]=VOC[c]
  y[i,:len(r['target'])]=r['target'];mask[i,:len(r['mask'])]=r['mask']
 return x,y,mask
