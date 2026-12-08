"""Isolated example-based surface edit probe; no gold answer at ordinary prediction.
Learn suffix replacement operations from training pairs only. No stemming rules.
"""
from linguist_data import canon
from probe_bank import tokens
from collections import Counter

def operation(a,b):
    a,b=canon(a),canon(b);i=0
    while i<min(len(a),len(b)) and a[i]==b[i]:i+=1
    return len(a)-i,b[i:]
def apply(a,op):
    a=canon(a);n,s=op
    return (a[:len(a)-n]+s) if n<=len(a) else a

def suffix(a,b):
    n=0
    for x,y in zip(reversed(a),reversed(b)):
        if x!=y:break
        n+=1
    return min(n,8)
def qfeatures(q):
    s=' '.join(tokens(canon(q)))
    return set(s[i:i+3] for i in range(max(0,len(s)-2)))
def fit(rows):
    # Reject accidental test inclusion and preserve all occurrences.
    assert all(r['id'].startswith('LE') and not r['hold'] for r in rows)
    return [(canon(a),qfeatures(r['turns'][-1]['text']),j,operation(a,b)) for r in rows for j,(a,b) in enumerate(zip(r['source_labels'],r['desired']))]
def predict(bank,a,q,slot,context=False):
    a=canon(a);fq=qfeatures(q); ranked=[]
    for i,(b,g,j,op) in enumerate(bank):
        if op[0]>len(a):continue
        score=suffix(a,b)+2*(a==b)+.25*(len(a.split())==len(b.split()))
        if context:score+=3*len(fq&g)/max(1,len(fq|g))+.25*(j==slot)
        ranked.append((score,i,op))
    # Weighted vote among five nearest training experiences; ties deterministic.
    votes=Counter()
    for score,i,op in sorted(ranked,key=lambda x:(-x[0],x[1]))[:5]:votes[op]+=1+score
    return apply(a,max(votes,key=lambda o:(votes[o],o==(0,''),-o[0],o[1]))) if votes else a

def measure(train,rows,preds):
    bank=fit(train);out={}
    for mode in ('copy','suffix','question'):
        rs=[]
        for r,p in zip(rows,preds):
            assert r['id']==p['id']
            q=r['turns'][-1]['text'];desired=list(map(canon,r['desired']))
            def transform(a):return [canon(s) if mode=='copy' else predict(bank,s,q,j,mode=='question') for j,s in enumerate(a)]
            oracle=transform(r['source_labels']);actual=transform(p['selected']);rs.append(dict(id=r['id'],needs_edit=r['needs_edit'],oracle=oracle,actual=actual,oracle_correct=oracle==desired,actual_correct=p['ended'] and actual==desired,source_correct=p['source_correct']))
        def compact(rr):return dict(total=len(rr),oracle_correct=sum(r['oracle_correct'] for r in rr),actual_correct=sum(r['actual_correct'] for r in rr))
        out[mode]={**compact(rs),'edit_needed':compact([r for r in rs if r['needs_edit']]),'no_edit':compact([r for r in rs if not r['needs_edit']]),'rows':rs}
    return out
