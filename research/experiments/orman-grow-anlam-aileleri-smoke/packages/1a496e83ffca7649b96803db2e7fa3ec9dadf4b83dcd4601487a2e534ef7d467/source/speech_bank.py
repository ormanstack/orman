import json,re,hashlib
from pathlib import Path
from fractions import Fraction
from collections import Counter
import numpy as np
from bank import W,C,VOC,TOKEN
from arithmetic import calculate
HERE=Path(__file__).parent
MAX_OUT=96
PAD,BOS,EOS,CALC,ENDCALC,OCR,TRANSCRIBE,RESULT,ENDRESULT=range(9)
BANK=json.loads((HERE/'train.json').read_text())
# Vocabulary learned only from eligible training answer text; char fallback for numeric expression.
train=[e for e in BANK['examples'] if e['review']=='candidate']
TOKENS=['<PAD>','<BOS>','<EOS>','[calc]','[/calc]','[ocr]','[transcribe]','[result]','[/result]']+list(dict.fromkeys('0123456789+-*/(). '+''.join(VOC)))
micro=json.loads((HERE/'micro.json').read_text())
families_all=json.loads((HERE/'families.json').read_text())
families=[e for e in families_all if e['review']=='candidate']
transfer=json.loads((HERE/'transfer.json').read_text())
# Shared vocabulary, fixed across all conditions; no exam text used.
for e in train+micro+families+transfer:
 for a in e['turns'][1::2]:
  for s in a['segments']:
   if s['kind']=='text':
    for w in re.findall(r'[^\W\d_]+',s['text']):
     if w not in TOKENS:TOKENS.append(w)
ID={x:i for i,x in enumerate(TOKENS)};V=len(TOKENS)
def number(v):
 v=Fraction(v);d=v.denominator;n=d
 for p in (2,5):
  while n%p==0:n//=p
 if n!=1:return str(v)
 k=0
 while 10**k%d:k+=1
 scaled=abs(v.numerator)*10**k//d;s=str(scaled).zfill(k+1)
 return ('-' if v<0 else '')+(s[:-k]+'.'+s[-k:] if k else s)
def words(s):
 w=TOKEN.findall(s)
 if len(w)>W or any(len(x)>C for x in w):raise ValueError('source overflow: '+s)
 return w
def context(user,attachment,history):
 return 'Ek türü: '+({'image':'görsel','audio':'ses',None:'yok'}[attachment])+'. '+''.join('Kullanıcı: '+u+' Ahraz: '+a+' ' for u,a in history)+'Kullanıcı: '+user
def result_ids(v):return [RESULT]+[ID[c] for c in v]+[ENDRESULT]
def text_ids(s):
 out=[]
 for p in re.findall(r'[^\W\d_]+|[^\w]|\d|_',s):
  out.extend([ID[p]] if p in ID else [ID[c] for c in p])
 return out
def exp_ids(s,w):
 out=[]
 for p in re.findall(r'\d+(?:\.\d+)?|[^\d\s]',s):out.extend([V+w.index(p)] if p in w and p[0].isdigit() else [ID[c] for c in p])
 return out
def tokenize(s,w):return TOKENS[s] if s<V else w[s-V]
def row(user,att,hist):
 t=context(user,att,hist);return dict(user=user,attachment=att,history=hist[:],text=t,words=words(t))
def target(r,segments):
 y=[];mask=[];visible='';memory='';calls=[]
 def add(ids,m=1):y.extend(ids);mask.extend([m]*len(ids))
 for s in segments:
  k=s['kind']
  if k=='text':add(text_ids(s['text']));visible+=s['text'];memory+=s['text']
  elif k=='call':
   t=s['tool'];calls.append(t)
   if t=='calc':add([CALC]+exp_ids(s['argument'],r['words'])+[ENDCALC])
   else:add([OCR if t=='ocr' else TRANSCRIBE]);memory+='['+t+']'
  else:
   v=s['text'];add(result_ids(v),0);visible+=v;memory+=v
 add([EOS]);assert len(y)<MAX_OUT,(r,len(y));return {**r,'target':y,'mask':mask,'visible':visible,'memory':memory,'segments':segments,'calls':calls}
def training(episodes=None):
 rs=[]
 for e in (train if episodes is None else episodes):
  hist=[];att=None
  for i,(u,a) in enumerate(zip(e['turns'][::2],e['turns'][1::2])):
   att=u['attachment'] or att;r=target(row(u['text'],att,hist),a['segments']);r.update(episode=e['id'],skill=e['skill'],family=e.get('family'),turn=i);rs.append(r);hist.append((u['text'],r['memory']))
 return rs
def encode(rs,targets=False):
 x=np.zeros((len(rs),W,C),np.int32);y=np.zeros((len(rs),MAX_OUT),np.int32);m=np.zeros_like(y)
 for i,r in enumerate(rs):
  for j,w in enumerate(r['words']):
   for k,c in enumerate(w):x[i,j,k]=VOC.get(c,1)
  if targets:
   n=len(r['target']);y[i,:n]=r['target'];m[i,:n]=r['mask']
 return x,y,m
