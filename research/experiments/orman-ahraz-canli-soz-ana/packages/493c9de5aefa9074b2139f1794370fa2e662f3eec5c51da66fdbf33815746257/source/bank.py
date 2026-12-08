import re,random,json,hashlib
from collections import Counter,defaultdict
from fractions import Fraction
import numpy as np
TOKEN=re.compile(r'[a-zA-ZçğıöşüÇĞİÖŞÜ]+_[0-9]+\.(?:png|jpg|pdf)|\d+|[^\W\d_]+|[^\s]',re.UNICODE)
VOC={c:i+2 for i,c in enumerate('abcdefghijklmnopqrstuvwxyzçğıöşüâîûABCDEFGHIJKLMNOPQRSTUVWXYZÇĞİÖŞÜÂÎÛ0123456789.,?!+-*/:’\'−_')}
VOC["%"] = max(VOC.values())+1
W=40; C=24; OPS=['+','-','*','/']; ACTIONS=['calculate','ocr','none','clarify']
MATH={
'+':[['{a} ile {b} sayısını topla.','{a} artı {b} kaç eder?','{a}+{b}','{a} sayısına {b} ekle.'],['{a} ve {b} toplamını hesaplar mısın?','{b} sayısını {a} sayısına ekleyebilir misin?']],
'-':[['{a} sayısından {b} çıkar.','{a} eksi {b} kaç eder?','{a}-{b}','{b} sayısını {a} sayısından çıkar.'],['{a} sayısını {b} kadar azaltır mısın?','{b} sayısını {a} sayısından eksilt.']],
'*':[['{a} ile {b} sayısını çarp.','{a} çarpı {b} kaç eder?','{a}*{b}','{a} sayısını {b} ile çarp.'],['{a} ve {b} sayısının çarpımını hesapla.','{a} sayısının {b} katı nedir?']],
'/':[['{a} sayısını {b} ile böl.','{a} bölü {b} kaç eder?','{a}/{b}','{a} sayısını {b} eşit parçaya böl.'],['{a} sayısını {b} parçaya ayırırsak her parça kaç olur?','{b} eşit parçaya ayır {a} sayısını.']]}
OCR=[['{f} dosyasındaki yazıları oku.','{f} dosyasına OCR yap.','{f} içindeki metni çıkar.','Şu dosyayı metne çevir: {f}.'],['{f} dosyasının üzerindeki yazıları aktarır mısın?','{f} içindeki yazıyı tanı.']]
NONE=[['Selam.','Nasılsın?','Teşekkür ederim.','Bugün güzel bir gün.','Hesaplama yapma.','Matematik dersi çok güzel.','{a} ile {b} sayısını toplama.','{a} sayısından {b} çıkarma.','{a} ile {b} sayısını çarpma.','{a} ile {b} sayısını bölme.','{f} dosyasına OCR yapma.','{f} dosyasını okuma.'],['Günaydın.','İyi geceler.','Biraz sohbet edelim.','Hesap yapmanı istemiyorum.','{f} içindeki metni çıkarma.','{a} sayısını {b} ile bölme.']]
CLARIFY=[['Bir toplama yap.','{a} sayısını böl.','{a} ile çarp.','{a} sayısından çıkar.','OCR yap.','Dosyadaki yazıyı oku.'],['Bir çıkarma işlemi yap.','{a} sayısını neyle çarpacağımı söylemedim.','{a} sayısını kaç parçaya böleceğimi söylemedim.','Görseldeki metni çıkar ama dosya belirtmedim.']]
NAMES=[['belge','resim','not','fatura','sayfa','tarama'],['evrak','makbuz','fotograf','afis','kitap','rapor']]
def row(t,v,action,op=-1,group='',pair=None):
 text='';spans={};start=0
 for m in re.finditer(r'\{(a|b|f)\}',t):
  text+=t[start:m.start()];k=m.group(1);s=str(v[k]);spans[k]=(len(text),len(text)+len(s));text+=s;start=m.end()
 text+=t[start:];ms=list(TOKEN.finditer(text));words=[m.group() for m in ms]
 def idx(k):return next(i for i,m in enumerate(ms) if m.span()==spans[k])
 y=[ACTIONS.index(action),op,idx('a') if action=='calculate' else -1,idx('b') if action=='calculate' else -1,idx('f') if action=='ocr' else -1]
 assert len(words)<=W and all(len(w)<=C and all(c in VOC for c in w) for w in words),(text,words)
 return {'text':text,'words':words,'labels':y,'group':group,'template':t,'pair':pair}
def build():
 nums=[list(range(1,1000,3)),list(range(2,1000,3))]
 def make(name,form,value,n):
  rng=random.Random({'train':100,'new_values':200,'new_forms':300,'both':400}[name]);out={}
  def put(r):out.setdefault(r['text'],r)
  def vals():
   a,b=rng.sample(nums[value],2);return {'a':a,'b':b,'f':f'{rng.choice(NAMES[value])}_{rng.choice(nums[value])}.{rng.choice(["png","jpg","pdf"])}'}
  for op,forms in MATH.items():
   for j,t in enumerate(forms[form]):
    for i in range(n):
     v=vals();p=f'{name}:{op}:{j}:{i}';put(row(t,v,'calculate',OPS.index(op),name,p));put(row(t,dict(v,a=v['b'],b=v['a']),'calculate',OPS.index(op),name,p))
  for t in OCR[form]:
   for _ in range(n*3):put(row(t,vals(),'ocr',group=name))
  for action,forms in [('none',NONE),('clarify',CLARIFY)]:
   for t in forms[form]:
    for _ in range(n if '{' in t else 1):put(row(t,vals(),action,group=name))
  result=list(out.values());rng.shuffle(result);return result
 b={'train':make('train',0,0,40),'new_values':make('new_values',0,1,8),'new_forms':make('new_forms',1,0,12),'both':make('both',1,1,12)}
 seen=set()
 for k,rs in b.items():
  b[k]=[r for r in rs if r['text'] not in seen];seen.update(r['text'] for r in b[k])
 return b
def encode(rows):
 x=np.zeros((len(rows),W,C),np.int32);y=np.array([r['labels'] for r in rows],np.int32)
 for i,r in enumerate(rows):
  for j,w in enumerate(r['words']):
   for k,c in enumerate(w):x[i,j,k]=VOC[c]
 return x,y
def call(words,p):
 a,o,l,r,f=map(int,p)
 if a==0:
  if not(0<=o<4 and 0<=l<len(words) and 0<=r<len(words) and l!=r and words[l].isdigit() and words[r].isdigit()):return None
  x,z=int(words[l]),int(words[r]);op=OPS[o]
  if op=='/' and z==0:return None
  return ('calculate',f'{x}{op}{z}')
 if a==1:
  if not(0<=f<len(words) and re.fullmatch(r'[a-zA-ZçğıöşüÇĞİÖŞÜ]+_[0-9]+\.(?:png|jpg|pdf)',words[f])):return None
  return ('ocr',words[f])
 return (ACTIONS[a],) if a in (2,3) else None
def harness(expression):
 # Deterministic arithmetic only; no eval, no external side effects.
 m=re.fullmatch(r'(\d+)([+\-*/])(\d+)',expression)
 if not m:raise ValueError('invalid expression')
 a,b=Fraction(int(m[1])),Fraction(int(m[3]));op=m[2]
 if op=='+':return str(a+b)
 if op=='-':return str(a-b)
 if op=='*':return str(a*b)
 return str(a/b)
def audit(b):
 seen=set();meta={}
 for k,rs in b.items():
  encode(rs);assert rs and not seen.intersection(r['text'] for r in rs);seen.update(r['text'] for r in rs)
  for r in rs:
   y=r['labels'];c=call(r['words'],y);assert c and c[0]==ACTIONS[y[0]]
   if c[0]=='calculate':harness(c[1]);assert y[2]!=y[3]
  meta[k]={'rows':len(rs),'actions':dict(Counter(ACTIONS[r['labels'][0]] for r in rs)),'sha256':hashlib.sha256(json.dumps(rs,ensure_ascii=False,sort_keys=True).encode()).hexdigest()}
 return meta
def score(rows,pred):
 g=defaultdict(lambda:{'correct':0,'total':0,'intent_correct':0,'slot_correct':0,'slot_total':0,'unsafe_calls':0,'invalid_calls':0});pairs=defaultdict(list);samples=[]
 for r,p in zip(rows,pred):
  y=r['labels'];a=y[0];active=[i for i in range(1,5) if y[i]>=0];gold=call(r['words'],y);got=call(r['words'],p);ok=gold==got;slots=[p[i]==y[i] for i in active]
  for k in ('all',ACTIONS[a]):
   z=g[k];z['total']+=1;z['correct']+=int(ok);z['intent_correct']+=int(p[0]==a);z['slot_correct']+=sum(slots);z['slot_total']+=len(slots);z['unsafe_calls']+=int(a>=2 and p[0]<2);z['invalid_calls']+=int(p[0]<2 and got is None)
  if r['pair']:pairs[r['pair']].append(ok)
  if not ok and len(samples)<20:samples.append({'text':r['text'],'expected':gold,'predicted':got,'raw':list(map(int,p))})
 complete=[p for p in pairs.values() if len(p)==2];return {'groups':dict(g),'pair_correct':sum(all(p) for p in complete),'pair_total':len(complete),'examples_wrong':samples}
if __name__=='__main__':print(json.dumps(audit(build()),ensure_ascii=False,indent=2))

def serialize(c):
 if c is None:return None
 if c[0]=='calculate':return '[calc]'+c[1]+'[eq]'
 if c[0]=='ocr':return '[ocr]'+c[1]+'[/ocr]'
 return c[0]

def audit_calls(b):
 for rs in b.values():
  for r in rs:
   c=call(r['words'],r['labels']);s=serialize(c)
   if c[0]=='calculate':
    assert re.fullmatch(r'\[calc\]\d+[+\-*/]\d+\[eq\]',s)
    assert harness(s[6:-4])==harness(c[1])
   elif c[0]=='ocr':assert s=='[ocr]'+c[1]+'[/ocr]'
   else:assert '[' not in s
 assert serialize(('calculate','347*86'))=='[calc]347*86[eq]'
 assert harness('347*86')=='29842'
 assert harness('17-39')=='-22'
 assert harness('5/2')=='5/2'
 for x in ['1+2+3','__import__("os")','1/0','1**2']:
  try:harness(x)
  except (ValueError,ZeroDivisionError):pass
  else:raise AssertionError(x)
