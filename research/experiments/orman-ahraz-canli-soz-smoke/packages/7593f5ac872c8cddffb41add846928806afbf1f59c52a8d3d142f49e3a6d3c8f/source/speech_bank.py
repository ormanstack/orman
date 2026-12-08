"""Fixture-only linguistic labels; inference does not import suffix rules for decisions."""
import random,re,json,hashlib
from collections import Counter
import numpy as np
from bank import TOKEN,VOC,W,C
from harness import calculate
PAD,BOS,EOS=0,1,2
MAX_OUT=48
SUFFIX=['\'dır','\'dir','\'dur','\'dür','\'tır','\'tir','\'tur','\'tür']
# Result digits are ordinary decoder tokens; only delimiters are reserved for injection.
TOKENS=['<PAD>','<BOS>','<EOS>','[calc]','[eq]','[result]','[/result]','Sonuç','İşlemin','sonucu',' ','elmanız','kalır','TL','eder','.',"'nin",'%','si','yapar','+','-','*','/','(',')','2','100','0','1','3','4','5','6','7','8','9']+SUFFIX
assert len(TOKENS)==len(set(TOKENS))
ID={t:i for i,t in enumerate(TOKENS)};V=len(TOKENS)
CALC,EQ,RESULT,ENDRESULT=(ID[t] for t in ('[calc]','[eq]','[result]','[/result]'))
DIGIT={c:ID[c] for c in '0123456789-/' }
# Turkish numeral readings for integer labels (not used during inference).
UNITS=['sıfır','bir','iki','üç','dört','beş','altı','yedi','sekiz','dokuz']
TENS=['','on','yirmi','otuz','kırk','elli','altmış','yetmiş','seksen','doksan']
def suffix(value):
    n=abs(int(value));u=n%1000
    if n==0:word='sıfır'
    elif u%10:word=UNITS[u%10]
    elif u%100:word=TENS[(u%100)//10]
    elif u:word='yüz'
    elif n%1000000:word='bin'
    elif n%1000000000:word='milyon'
    else:word='milyar'
    vowel=next(c for c in reversed(word) if c in 'aıeiouöü')
    return "'"+('t' if word[-1] in 'fstkçşhp' else 'd')+('ı' if vowel in 'aı' else 'i' if vowel in 'ei' else 'u' if vowel in 'ou' else 'ü')+'r'

def result_ids(value):return [RESULT]+[DIGIT[c] for c in value]+[ENDRESULT]
# Each question has two distinct numerical spans. No gold expression is supplied to model.
FORMS={
'+':[['{a}+{b} kaç yapar?','{a} ile {b} sayısını topla.','{a} artı {b} kaç eder?'],['{a} sayısına {b} ekleyince kaç olur?','{b} sayısını {a} sayısına ekler misin?']],
'-':[['{a}-{b} kaç yapar?','{a} sayısından {b} çıkar.','{b} sayısını {a} sayısından çıkar.'],['{a} sayısını {b} kadar azalt.','{a} eksi {b} işleminin sonucu ne?']],
'*':[['{a}*{b} kaç yapar?','{a} ile {b} sayısını çarp.','{a} sayısının {b} katı kaç?'],['{a} sayısını {b} ile çarpar mısın?','{a} çarpı {b} ne eder?']],
'/':[['{a}/{b} kaç yapar?','{a} sayısını {b} ile böl.','{a} sayısını {b} eşit parçaya ayır.'],['{b} eşit parçaya bölünen {a} sayısının her parçası kaç?','{a} bölü {b} işleminin sonucu ne?']],
'story':[['{a} elmam vardı {b} tane yedim kaç elmam kalır?','{a} elmamdan {b} tane yedim kaç kaldı?'],['{a} elmamın {b} tanesini yedim kaç elmam var?']],
'percent':[['{a} TL üzerinden %{b} hesapla.','{a} TL\'nin yüzde {b} oranındaki tutarı kaç eder?'],['{a} TL için yüzde {b} tutarını hesapla.']],
}
def row(kind,form,a,b):
    text=form.format(a=a,b=b);words=[m.group() for m in TOKEN.finditer(text)]
    assert len(words)<=W and all(len(w)<=C and all(c in VOC for c in w) for w in words),(text,words)
    # Percent sign is not in original vocabulary; bank.py extends VOC in this lab.
    ia=words.index(str(a));ib=words.index(str(b));assert ia!=ib
    exp=f'{a}{kind}{b}' if kind in '+-*/' else f'{a}-{b}' if kind=='story' else f'{a}*{b}/100'
    value=calculate(exp);assert value.lstrip('-').isdigit()
    prefix=[] if kind=='story' else [ID['Sonuç'],ID[' ']] if kind!='percent' else [ID['Sonuç'],ID[' ']]
    expr=[V+ia,ID['-' if kind=='story' else '*' if kind=='percent' else kind],V+ib]
    if kind=='percent':expr += [ID['/'],ID['100']]
    call=prefix+[CALC]+expr+[EQ];injection=result_ids(value)
    tail=[ID[suffix(value)],ID['.']] if kind in '+-*/' else [ID[t] for t in ([' ','elmanız',' ','kalır','.'] if kind=='story' else [' ','TL',' ','eder','.'])]
    target=call+injection+tail+[EOS];mask=[1]*len(call)+[0]*len(injection)+[1]*(len(tail)+1)
    assert len(target)<=MAX_OUT
    return dict(text=text,words=words,kind=kind,expression=exp,value=value,call=call,tail=tail,target=target,mask=mask,suffix=suffix(value) if kind in '+-*/' else None)

def make():
    out={};seen=set()
    for split,seed,n,mod in [('train',712,280,0),('dev',713,42,1),('final',714,70,2)]:
        rng=random.Random(seed);rs=[]
        for kind,forms in FORMS.items():
            local=[];counts=Counter();attempts=0
            while len(local)<n:
                attempts+=1
                if attempts>200000:raise RuntimeError((split,kind,counts))
                # Balance eight possible endings in integer arithmetic, without teaching the rules at inference.
                if kind=='percent':a=100*rng.randint(1,500);b=rng.randint(1,99)
                elif kind=='/':b=rng.randint(2,80);a=b*rng.randint(1,500)
                elif kind=='story':a=rng.randint(4,99);b=rng.randint(1,a-1)
                else:a=rng.randint(1,999);b=rng.randint(1,99)
                if a==b or (a+b)%3!=mod:continue
                if split=='final':f=rng.choice(forms[1] if len(local)%2 else forms[0])
                else:f=rng.choice(forms[0])
                r=row(kind,f,a,b)
                if r['text'] in seen:continue
                if r['suffix'] is not None and counts[r['suffix']]>=n//7:continue
                counts[r['suffix']]+=1;seen.add(r['text']);local.append(r)
            rs.extend(local)
        rng.shuffle(rs);out[split]=rs
    # Explicit counterfactual pairs are evaluation-only; alternative injected result differs in grammatical suffix.
    meta={k:{'rows':len(rs),'kinds':dict(Counter(r['kind'] for r in rs)),'suffixes':dict(Counter(r['suffix'] for r in rs if r['suffix'])),'sha256':hashlib.sha256(json.dumps(rs,ensure_ascii=False,sort_keys=True).encode()).hexdigest()} for k,rs in out.items()}
    return out,meta

def encode(rows):
    x=np.zeros((len(rows),W,C),np.int32);y=np.zeros((len(rows),MAX_OUT),np.int32);mask=np.zeros_like(y)
    for i,r in enumerate(rows):
        for j,w in enumerate(r['words']):
            for k,c in enumerate(w):x[i,j,k]=VOC[c]
        y[i,:len(r['target'])]=r['target'];mask[i,:len(r['mask'])]=r['mask']
    return x,y,mask

def token_text(t,words):
    if 0<=t<V:return TOKENS[t]
    if V<=t<V+len(words):return words[t-V]
    raise ValueError('invalid copy')
