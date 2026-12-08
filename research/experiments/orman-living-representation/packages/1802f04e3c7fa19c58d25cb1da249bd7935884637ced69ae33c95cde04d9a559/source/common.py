import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):os.environ[k]='1'
import argparse,hashlib,json,time,re,traceback
from pathlib import Path
from collections import Counter
from functools import lru_cache
import numpy as np
import world as w
SEEDS=(11,23,37,53); BUDGETS=(5,10,20,50); ARMS={'mixed':'Serbest Öğrenme','ordered':'Sıralı Öğrenme','paired':'İlişkisel Öğrenme','curious':'Meraklı Öğrenme'}
STEPS=300; BATCH=6; D=768; H=48; LR=.045
LABELS=('Çıkarılamaz','Çıkarılabilir')
LIMIT='Kontrollü, elle yazılmış Türkçe mikro-dünya; iki seçenekli kanıt sorusu (çıkarılabilir/çıkarılamaz), ters ilişki yanlış olmak zorunda değil. Modelin girdisi ham metin; hazır ilişki/rol etiketi yok. Üç aile, sınırlı şablon ve sentetik kelime. 5/10/20/50 senaryo/aile, her senaryoda iki soru. Sabit 1800 gösterim/koşu; farklı veri bütçelerinde tekrar oranı farklı. Sıralı bloklar tekrar sırasını; ilişkisel kol aynı senaryonun iki sorusunu aynı mini-batch içinde; Meraklı kol geliştirme başarısına göre aile seçimini değiştirir, tam Grow kabul/geri alma yok. Eğitimde eşit veri setleri; Meraklı farklı tekrar dağılımı kullanır. Geliştirme ve audit şablonları ayrı, yakın panelde aynı olgular yer alabilir; yeni kök paneli sentetik, sözcüklerin gerçek anlamını keşfetme testi değil. Basit hash özellikli MLP, mimari başarısızlığı öğrenme imkânsızlığı değildir. Gerçek Collect/Brain kullanılmaz.'
def rng(*v):return np.random.default_rng(np.random.SeedSequence(v))
def save(p,obj):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False,indent=2));os.replace(tmp,p)
def emit(k,**v):print(k+' '+json.dumps(v,ensure_ascii=False,allow_nan=False),flush=True)
@lru_cache(maxsize=100000)
def slot(s):
 b=hashlib.blake2b(s.encode(),digest_size=8).digest();return int.from_bytes(b[:4],'little')%D,1 if b[4]&1 else -1
@lru_cache(maxsize=50000)
def features(c,q):
 x=np.zeros(D,np.float32)
 for tag,s in [('c',c),('q',q)]:
  toks=re.findall(r'\w+',s.replace('İ','i').replace('I','ı').lower())
  for i,t in enumerate(toks):
   keys=[(tag+':w:'+t,1.),(tag+':p:'+str(i)+':'+t,1.)]
   z='^'+t+'$';keys += [(tag+':g:'+z[j:j+n],.5) for n in (2,3) for j in range(len(z)-n+1)]
   keys += [(tag+':pg:'+str(i)+':'+z[j:j+2],.35) for j in range(len(z)-1)]
   for k,v in keys:
    idx,sign=slot(k);x[idx]+=sign*v
 return x/max(float(np.linalg.norm(x)),1.)*4

def pack(rows):return (np.stack([features(r['context'],r['question']) for r in rows]),np.array([r['label'] for r in rows],np.float32),rows)
def initial(seed):
 r=rng(seed,901);return [r.normal(0,.09,(D,H)).astype('f'),np.zeros(H,'f'),r.normal(0,.12,H).astype('f'),np.zeros(1,'f')]
def digest(p):return hashlib.sha256(b''.join(x.tobytes() for x in p)).hexdigest()
def forward(p,x):
 a,b,u,c=p;h=np.tanh(x@a+b);return h,h@u+c

def update(p,x,y):
 h,z=forward(p,x);d=(1/(1+np.exp(-np.clip(z,-30,30)))-y)/len(y);a,b,u,c=p;dh=(d[:,None]*u)*(1-h*h);gs=[x.T@dh,dh.sum(0),h.T@d,np.array([d.sum()],'f')]
 for i,g in enumerate(gs):p[i]-=LR*g
 return float(np.mean(np.logaddexp(0,z)-y*z))
def evaluate(p,data):
 x,y,rows=data;pred=(forward(p,x)[1]>0).astype(int);good=pred==y;out={}
 for f in range(3):
  idx=np.array([r['family']==f for r in rows]);out[w.FAMILIES[f]]={'exact':int(good[idx].sum()),'total':int(idx.sum())}
 out['Tümü']={'exact':int(good.sum()),'total':len(y)};out['Çift birlikte doğru']={'exact':int(good.reshape(-1,2).all(1).sum()),'total':len(y)//2};return out,good,pred

def per_family(p,d):
 a,_,_=evaluate(p,d);return np.array([a[f]['exact']/a[f]['total'] for f in w.FAMILIES])
class Cycle:
 def __init__(self,items,r):self.items=list(items);self.r=r;self.q=[]
 def take(self,n):
  out=[]
  while len(out)<n:
   if not self.q:self.q=[self.items[i] for i in self.r.permutation(len(self.items))]
   k=min(n-len(out),len(self.q));out+=self.q[:k];self.q=self.q[k:]
  return out

def live(p,d,idx,step,budget):
 a,good,pred=evaluate(p,d);row=d[2][int(np.flatnonzero(~good)[0]) if (~good).any() else 0];j=d[2].index(row)
 metrics={k:{'correct':a[v]['exact'],'total':a[v]['total']} for k,v in [('all','Tümü'),('kind',w.FAMILIES[0]),('part',w.FAMILIES[1]),('case',w.FAMILIES[2])]}
 emit('LAB_LIVE',run=idx,step=step,phase='development',metrics=metrics,example={'context':row['context'],'question':row['question'],'expected':LABELS[row['label']],'actual':LABELS[pred[j]],'explanation':'Verilen bilgiden bu sonuç çıkar mı? Geliştirme örneği; nihai sınav değil.'})
 emit('LAB_ELI5',text=f'Aile başına {budget} senaryo: yeni anlatımlarda geliştirme başarısı %{100*a["Tümü"]["exact"]/a["Tümü"]["total"]:.1f}.')
