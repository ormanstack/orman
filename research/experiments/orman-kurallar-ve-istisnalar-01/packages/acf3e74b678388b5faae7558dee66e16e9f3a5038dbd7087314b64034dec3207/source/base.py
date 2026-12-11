import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'): os.environ[k]='1'
import argparse,json,time,math,hashlib,platform,traceback
from pathlib import Path
from collections import Counter
import numpy as np
from tokenizer import CharacterTokenizer,BPETokenizer
from ahraz_transformer import initialize,forward,shapes
SEEDS=(42,83,121); CTX=64; BATCH=8
CASES=('yalın','belirtme','yönelme','bulunma','ayrılma')
# Explicit human-authored surface forms. Only the canonical diagnostic renderer sees the full table.
FORMS={
'okul':('okul','okul+u','okul+a','okul+da','okul+dan'),
'orman':('orman','orman+ı','orman+a','orman+da','orman+dan'),
'köy':('köy','köy+ü','köy+e','köy+de','köy+den'),
'deniz':('deniz','deniz+i','deniz+e','deniz+de','deniz+den'),
'kitap':('kitap','kitab+ı','kitab+a','kitap+ta','kitap+tan'),
'sokak':('sokak','sokağ+ı','sokağ+a','sokak+ta','sokak+tan'),
'çiçek':('çiçek','çiçeğ+i','çiçeğ+e','çiçek+te','çiçek+ten'),
'geçit':('geçit','geçid+i','geçid+e','geçit+te','geçit+ten'),
'oda':('oda','oda+yı','oda+ya','oda+da','oda+dan'),
'kapı':('kapı','kapı+yı','kapı+ya','kapı+da','kapı+dan'),
'kedi':('kedi','kedi+yi','kedi+ye','kedi+de','kedi+den'),
'köprü':('köprü','köprü+yü','köprü+ye','köprü+de','köprü+den'),
'top':('top','top+u','top+a','top+ta','top+tan'),
'bulut':('bulut','bulut+u','bulut+a','bulut+ta','bulut+tan'),
'saat':('saat','saat+i','saat+e','saat+te','saat+ten'),
'harf':('harf','harf+i','harf+e','harf+te','harf+ten'),
'kanat':('kanat','kanad+ı','kanad+a','kanat+ta','kanat+tan'),
'araba':('araba','araba+yı','araba+ya','araba+da','araba+dan'),
'göl':('göl','göl+ü','göl+e','göl+de','göl+den'),
'ütü':('ütü','ütü+yü','ütü+ye','ütü+de','ütü+den')}
# 12 regular roots, 4 explicitly exposed exceptions, 4 bare-only roots.
HOLD={'okul':(2,4),'orman':(2,3),'köy':(2,4),'deniz':(1,3),
'kitap':(1,4),'sokak':(2,3),'çiçek':(1,3),'geçit':(2,4),
'oda':(1,4),'kapı':(2,3),'kedi':(2,4),'köprü':(2,3),
 'top':(1,4),'bulut':(1,3),'saat':(1,4),'harf':(1,3),
 **{r:(1,2,3,4) for r in ('kanat','araba','göl','ütü')}}
TAGS=tuple('<CASE_'+str(i)+'>' for i in range(len(CASES)))
def emit(k,v): print(k+' '+json.dumps(v,ensure_ascii=False),flush=True)
def parts(root,case): return FORMS[root][case].split('+')
def surface(root,case): return ''.join(parts(root,case))
def frames(root,case): return [(CASES[case]+': ',root,''),('',root,' — '+CASES[case])]
def rows():
    train=[];test=[]
    for root in FORMS:
        for case in range(len(CASES)):
            for frame,f in enumerate(frames(root,case)):
                r=dict(root=root,case=case,frame=frame,fragments=f,prompt=''.join(f),reference=surface(root,case),group=('bare_only' if root in ('kanat','araba','göl','ütü') else 'exception' if root in ('top','bulut','saat','harf') else 'regular'))
                (test if case in HOLD[root] else train).append(r)
    return train,test
class Oracle(CharacterTokenizer):
    def __init__(self,train,canonical):
        super().__init__(); self.canonical=canonical
        extras={r['root'] for r in train}
        if canonical: extras.update(TAGS[r['case']] for r in train)
        else: extras.update(p for r in train for p in parts(r['root'],r['case']))
        for p in sorted(extras):
            if p not in self.ids:self.ids[p]=len(self.tokens);self.tokens.append(p)
    def pieces(self,ps):
        out=[]
        for p in ps: out.extend([self.ids[p]] if p in self.ids else self.encode(p))
        return out
    def prompt(self,r):
        a,b,c=r['fragments'];return self.encode(a)+self.pieces([b])+self.encode(c)
    def target(self,root,case):return self.pieces([root,TAGS[case]] if self.canonical else parts(root,case))
    def config(self):return {"kind":"oracle-canonical" if self.canonical else "oracle-surface","tokens":self.tokens}
    def render(self,ids):
        if not self.canonical:return self.decode(ids),None
        if len(ids)!=2:return None,None
        a,b=[self.tokens[i] for i in ids]
        if a not in FORMS or b not in TAGS:return None,None
        c=TAGS.index(b);return surface(a,c),(a,c)
def prefix(t,r):return [t.user]+(t.prompt(r) if isinstance(t,Oracle) else t.encode(r['prompt']))+[t.end,t.ahraz]
def target(t,root,c):return (t.target(root,c) if isinstance(t,Oracle) else t.encode(surface(root,c)))+[t.end]
def seq(t,r,c=None):
    a=prefix(t,r);b=target(t,r['root'],r['case'] if c is None else c);s=a+b;n=len(s)-1;assert n<=CTX
    return s[:-1]+[0]*(CTX-n),s[1:]+[0]*(CTX-n),[0]*(len(a)-1)+[1]*len(b)+[0]*(CTX-n)
def arrays(t,rr):
    x,y,m=zip(*(seq(t,r) for r in rr));return np.array(x,np.int32),np.array(y,np.int32),np.array(m,np.float32)
def config(V,seed):return dict(vocab=V,context=CTX,dim=64,heads=4,layers=2,seed=seed)
