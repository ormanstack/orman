"""Pure Python fixtures and strict output audit; no inference-time call formatter."""
import re,random,hashlib,json
from collections import Counter,defaultdict
import numpy as np
from bank import W,C,VOC,TOKEN,OPS,harness
from final_bank import make as old_banks
from combine_bank import decode,encode as source_encode
PAD=0; BOS=1; EOS=2; MAX_OUT=32
TAGS=['[calc]','[eq]','[ocr]','[/ocr]']
PREFIX={'M':'Hemen hesaplayayım. ','O':'Dosyayı okuyayım. ','MM':'İki işlemi de hesaplayayım. ','MO':'İkisini de sırayla yapayım. ','OM':'İkisini de sırayla yapayım. ','OO':'İki dosyayı da okuyayım. '}
CHAT_TRAIN=[('Selam!','Merhaba!'),('Merhaba.','Merhaba!'),('Selam nasılsın?','İyiyim, teşekkür ederim.'),('Nasılsın?','İyiyim, teşekkür ederim.'),('İyi misin?','İyiyim, teşekkür ederim.'),('Teşekkürler.','Rica ederim.'),('Sağ ol.','Rica ederim.'),('Çok teşekkür ederim.','Rica ederim.'),('Günaydın!','Günaydın!'),('Günaydın nasılsın?','Günaydın!'),('İyi geceler!','İyi geceler!'),('İyi geceler Ahraz.','İyi geceler!'),('Görüşürüz.','Görüşürüz!'),('Hoşça kal.','Görüşürüz!'),('Güzel bir gün.','Evet, güzel bir gün.'),('Bugün hava güzel.','Evet, güzel bir gün.'),('Yeni işinde başarılar.','Çok teşekkür ederim.'),('Çok sağ ol.','Rica ederim.'),('Merhabalar.','Merhaba!'),('Selam Ahraz.','Merhaba!'),('İyi akşamlar.','İyi akşamlar!'),('İyi akşamlar Ahraz.','İyi akşamlar!'),('Kendine iyi bak.','Görüşürüz!'),('Teşekkür ederim Ahraz.','Rica ederim.')]
CHAT_DEV=[('Selam sana.','Merhaba!'),('Merhaba Ahraz!','Merhaba!'),('Nasıl gidiyor?','İyiyim, teşekkür ederim.'),('Çok teşekkürler!','Rica ederim.'),('Günaydın Ahraz!','Günaydın!'),('İyi geceler sana.','İyi geceler!'),('Sonra görüşürüz.','Görüşürüz!'),('İyi akşamlar sana.','İyi akşamlar!')]
CHAT=dict(CHAT_TRAIN)
# Static vocabulary consists of prose words, spaces, punctuation and call markers only.
def lexical(s):return re.findall(r'\[[^\]]+\]|[^\W\d_]+|\d+|[^\w]|_',s,re.UNICODE)
prose=list(PREFIX.values())+['Anladım.','Biraz daha bilgi verir misin?']+[v for _,v in CHAT_TRAIN]
TOKENS=['<PAD>','<BOS>','<EOS>']+sorted(set(TAGS+OPS+[' ']+[t for s in prose for t in lexical(s)]))
V=len(TOKENS); ID={t:i for i,t in enumerate(TOKENS)}
CALL_PATTERN=re.compile(r'\[calc\](\d+[+\-*/]\d+)\[eq\]|\[ocr\]([a-zA-ZçğıöşüÇĞİÖŞÜ]+_\d+\.(?:png|jpg|pdf))\[/ocr\]')
def parse(s):
 calls=[]
 for m in CALL_PATTERN.finditer(s):
  if m.group(1):
   try:harness(m.group(1))
   except (ValueError,ZeroDivisionError):return None
   calls.append(('calculate',m.group(1)))
  else:calls.append(('ocr',m.group(2)))
 # Unexpected brackets, even unknown markers, invalidate the output.
 if re.search(r'[\[\]]',CALL_PATTERN.sub('',s)):return None
 return calls

def make_row(r):
 words=r['words']; labels=r['labels'];gold=decode(words,labels);assert gold is not None
 action=gold[0][0];ids=[];text=''
 def fixed(s):
  nonlocal text
  ids.extend(ID[t] for t in lexical(s));text+=s
 def copy(j):
  nonlocal text
  assert 0<=j<len(words);ids.append(V+j);text+=words[j]
 if action in ('none','clarify'):
  fixed(CHAT.get(r['text'],'Anladım.') if action=='none' else 'Biraz daha bilgi verir misin?')
 else:
  kind=r['kind'] if r['kind']!='single' else ('M' if action=='calculate' else 'O');fixed(PREFIX[kind])
  for i,g in enumerate(gold):
   if i:fixed(' ')
   a,o,l,b,f=labels[5*i:5*i+5]
   if a==0:fixed('[calc]');copy(l);fixed(OPS[o]);copy(b);fixed('[eq]')
   elif a==1:fixed('[ocr]');copy(f);fixed('[/ocr]')
   else:raise ValueError(a)
 ids.append(EOS);assert len(ids)<=MAX_OUT,(text,ids)
 expected=[g for g in gold if g[0] in ('calculate','ocr')];assert parse(text)==expected
 return {**r,'target':ids,'response':text,'expected':expected,'action':action}
def chat_row(t,s):
 words=[m.group() for m in TOKEN.finditer(t)];return {'text':t,'words':words,'labels':[2,-1,-1,-1,-1]*2,'kind':'chat','parts':[t],'target':[ID[x] for x in lexical(s)]+[EOS],'response':s,'expected':[],'action':'none'}
def make():
 old,_=old_banks();keys=('single_train','pair_train','single_dev','pair_dev','single_final','pair_final');out={k:[make_row(r) for r in old[k]] for k in keys}
 # Explicit curated chat rows: remove duplicates from other splits so tests remain unseen.
 chats=[chat_row(t,s) for t,s in CHAT_TRAIN];dev=[chat_row(t,s) for t,s in CHAT_DEV];reserved={r['text'] for r in chats+dev}
 for k in keys:out[k]=[r for r in out[k] if r['text'] not in reserved]
 out['chat_train']=chats;out['chat_dev']=dev
 seen=set();meta={}
 for k,rows in out.items():
  assert not seen.intersection(r['text'] for r in rows) and len({r['text'] for r in rows})==len(rows);seen.update(r['text'] for r in rows)
  x,y=encode(rows);assert x.shape==(len(rows),W,C) and y.shape==(len(rows),MAX_OUT)
  for r in rows:assert render(r['target'],r['words'])==(r['response'],True) and parse(r['response'])==r['expected']
  meta[k]={'rows':len(rows),'kinds':dict(Counter(r['kind'] for r in rows)),'sha256':hashlib.sha256(json.dumps(rows,sort_keys=True,ensure_ascii=False).encode()).hexdigest()}
 return out,meta

def encode(rows):
 x,_=source_encode(rows);y=np.zeros((len(rows),MAX_OUT),np.int32)
 for i,r in enumerate(rows):y[i,:len(r['target'])]=r['target']
 return x,y

def render(ids,words):
 out=[]
 for t in map(int,ids):
  if t==EOS:return ''.join(out),True
  if t in (PAD,BOS) or t<0:return ''.join(out),False
  if t<V:out.append(TOKENS[t])
  elif t-V<len(words):out.append(words[t-V])
  else:return ''.join(out),False
 return ''.join(out),False

def score(rows,pred):
 groups=defaultdict(Counter);examples=[];bad=[]
 for r,ids in zip(rows,pred):
  text,ended=render(ids,r['words']);calls=parse(text) if ended else None;exact=calls==r['expected'];same=ended and text==r['response'];prose=CALL_PATTERN.sub('',text).strip();proper=ended and bool(prose) and '[' not in prose and ']' not in prose
  for k in set(['all',r['kind'],r['action']]):
   g=groups[k];g['total']+=1;g['correct']+=int(exact);g['text_exact']+=int(same);g['ended']+=int(ended);g['valid']+=int(calls is not None);g['prose_present']+=int(proper);g['extra_calls']+=int(calls is not None and len(calls)>len(r['expected']));g['missing_calls']+=int(calls is not None and len(calls)<len(r['expected']))
  e={'text':r['text'],'expected':r['response'],'predicted':text,'ended':ended,'calls_exact':exact}
  if len(examples)<12:examples.append(e)
  if not exact and len(bad)<20:bad.append(e)
 a=groups['all'];return {'correct':a['correct'],'total':a['total'],'accuracy':a['correct']/a['total'],'groups':dict(groups),'examples':examples,'examples_wrong':bad}
if __name__=='__main__':
 rows,meta=make();print(json.dumps(meta,ensure_ascii=False,indent=2));print('V',V,'max target',max(len(r['target']) for rs in rows.values() for r in rs));print('example',rows['pair_train'][0]['response']);
 for rs in rows.values():assert score(rs,[r['target'] for r in rs])['accuracy']==1
