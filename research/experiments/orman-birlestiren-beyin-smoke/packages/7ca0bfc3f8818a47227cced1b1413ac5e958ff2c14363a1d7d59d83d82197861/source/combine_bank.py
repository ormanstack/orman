import random,hashlib,json
from collections import Counter,defaultdict
import numpy as np
from bank import W,C,VOC,TOKEN,call,serialize,harness
from retention_bank import make as prior
STOP=[2,-1,-1,-1,-1]
KINDS=('MM','MO','OM','OO')
def single(r):
 return {'text':r['text'],'words':r['words'],'labels':r['labels']+STOP,'kind':'single','parts':[r['text']]}
def combine(a,b,join):
 # Retain punctuation of each independent command; connector adds no target spans.
 sep=(' ' if a['text'][-1] in '.?!' else '. ')+join+' '
 text=a['text']+sep+b['text']; words=[m.group() for m in TOKEN.finditer(text)]
 offset=len(a['words'])+len(list(TOKEN.finditer(sep)))
 assert words[:len(a['words'])]==a['words'] and words[offset:]==b['words']
 y=list(b['labels']);y[2:5]=[i+offset if i>=0 else i for i in y[2:5]]
 kind=''.join('M' if r['labels'][0]==0 else 'O' for r in (a,b))
 out={'text':text,'words':words,'labels':a['labels']+y,'kind':kind,'parts':[a['text'],b['text']]}
 assert decode(out['words'],out['labels'])==[call(r['words'],r['labels']) for r in (a,b)]
 return out
def decode(words,y):
 a,b=call(words,y[:5]),call(words,y[5:]);
 if a is None or b is None:return None
 if a[0] in ('none','clarify'):return [a] if b==('none',) else None
 if b==('none',):return [a]
 if b[0] not in ('calculate','ocr'):return None
 return [a,b]
def make_pairs(pool,n,seed,joins):
 rng=random.Random(seed);out=[];seen=set();groups={'M':[r for r in pool if r['labels'][0]==0],'O':[r for r in pool if r['labels'][0]==1]}
 for kind in KINDS:
  count=0
  while count<n:
   a,b=[rng.choice(groups[k]) for k in kind]
   if set(w for w in a['words'] if w.isdigit() or '_' in w)&set(w for w in b['words'] if w.isdigit() or '_' in w):continue
   r=combine(a,b,rng.choice(joins))
   if r['text'] in seen:continue
   seen.add(r['text']);out.append(r);count+=1
 rng.shuffle(out);return out
def make():
 b,_=prior();train=b['old_train']+b['new_train'];dev=b['old_dev']+b['new_dev'];diag=b['old_final']+b['new_final'];joins=['Ardından','Sonra','Daha sonra']
 rows={'single_train':[single(r) for r in train], 'pair_train':make_pairs(train,160,811,joins), 'single_dev':[single(r) for r in dev], 'pair_known':make_pairs(train,48,812,joins),'pair_dev':make_pairs(dev,64,813,joins),'pair_diagnostic':make_pairs(diag,64,814,['Bunun ardından','Son olarak','Devamında'])}
 seen=set();meta={}
 for k,rs in rows.items():
  assert not seen.intersection(r['text'] for r in rs) and len({r['text'] for r in rs})==len(rs);seen.update(r['text'] for r in rs);encode(rs)
  for r in rs:
   c=decode(r['words'],r['labels']);assert c
   for a in c:
    if a[0]=='calculate':assert serialize(a).startswith('[calc]');harness(a[1])
  meta[k]={'rows':len(rs),'kinds':dict(Counter(r['kind'] for r in rs)),'sha256':hashlib.sha256(json.dumps(rs,sort_keys=True,ensure_ascii=False).encode()).hexdigest()}
 return rows,meta
def encode(rows):
 x=np.zeros((len(rows),W,C),np.int32);y=np.array([r['labels'] for r in rows],np.int32)
 for i,r in enumerate(rows):
  assert len(r['words'])<=W,(r['text'],len(r['words']))
  for j,w in enumerate(r['words']):
   assert len(w)<=C
   for k,c in enumerate(w):x[i,j,k]=VOC[c]
 return x,y
def score(rows,pred):
 groups=defaultdict(lambda:{'correct':0,'total':0,'unordered_correct':0,'first_correct':0,'second_correct':0,'invalid':0});bad=[]
 for r,p in zip(rows,pred):
  gold=decode(r['words'],r['labels']);got=decode(r['words'],p);ok=gold==got
  for k in ('all',r['kind']):
   z=groups[k];z['total']+=1;z['correct']+=int(ok);z['unordered_correct']+=int(got is not None and sorted(got)==sorted(gold));z['first_correct']+=int(got is not None and got[0]==gold[0]);z['second_correct']+=int(got is not None and len(got)==len(gold)==2 and got[1]==gold[1]);z['invalid']+=int(got is None)
  if not ok and len(bad)<20:bad.append({'text':r['text'],'expected':gold,'predicted':got})
 a=groups['all'];return {'correct':a['correct'],'total':a['total'],'accuracy':a['correct']/a['total'],'groups':dict(groups),'examples_wrong':bad}
if __name__=='__main__':
 b,m=make();print(json.dumps(m,ensure_ascii=False,indent=2));
 for k,rs in b.items():assert score(rs,[r['labels'] for r in rs])['accuracy']==1
