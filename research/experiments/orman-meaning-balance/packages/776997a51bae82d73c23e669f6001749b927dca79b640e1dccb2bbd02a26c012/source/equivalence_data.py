"""Paired synthetic paraphrases; no parsing or pairing at inference."""
import numpy as np
from syntax_focus_data import bank as old_bank, training as old_training, rewrite, focus_arrays, PATTERNS, JOINS
from language_data import transform
from probe_bank import candidates,tokens,norm
from composition_data import bank as base_bank
ARMS={'B':'Dar anlatım kontrolü','D':'Geniş anlatım kontrolü','M':'Dar + geniş karışım','E':'Karışım + eşanlam tutarlılığı'}

def training(cases,arm):
    narrow=old_training(cases,'B'); broad=old_training(cases,'D')
    other_narrow=[];other_broad=[]
    for i,c in enumerate(cases):
        other_narrow.extend(transform(r,style=((i//3)+1)%3) for r in c['rows'])
        a=((i//3)+2)%len(PATTERNS);b=((i//7)+3)%len(PATTERNS);join=JOINS[((i//5)+1)%len(JOINS)]
        other_broad.extend(rewrite(r,styles,join) for r,styles in zip(c['rows'],([a],[b],[a,b],[b,a])))
    left,right=(narrow,other_narrow) if arm=='B' else (broad,other_broad) if arm=='D' else (narrow,broad)
    for a,b in zip(left,right):
        assert a['id']==b['id'] and a['target']==b['target']
        qa=len(a['words'])-len(tokens(a['turns'][-1]['text']));qb=len(b['words'])-len(tokens(b['turns'][-1]['text']))
        assert qa==qb and a['words'][:qa]==b['words'][:qb]
        assert [s for s in a['spans'] if s[1]<qa]==[s for s in b['spans'] if s[1]<qb]
    return left+right

def extra_schedule(seed,ncases,steps):
    rng=np.random.default_rng(seed+54321)
    # Exactly one of each question kind per half batch, with independently drawn contexts.
    base=4*rng.integers(ncases,size=(steps,4))+np.arange(4)[None,:]
    base=np.stack([rng.permutation(row) for row in base])
    return np.concatenate([base,base+4*ncases],axis=1)

def bank():
    return base_bank(extended=True,extra_equivalence=True)

def fresh_rephrase(r,style):
    """New held-out templates only; no training use."""
    clauses=r['turns'][-1]['text'].rstrip('?').split(' ve ')
    out=[]
    for clause in clauses:
        o,p=clause.split(' ',1); assert p in ('ne renk','kaç lira')
        if style==0: out.append(f'{o} için renk bilgisini ver' if p=='ne renk' else f'{o} için tutarı belirt')
        else: out.append(f'{o} için renk tercihi ne' if p=='ne renk' else f'{o} için ödenecek tutar ne')
    # "renk tercihi" is not an observed preference: ask the recorded colour instead.
    out=[x.replace('renk tercihi','kayıtlı renk') for x in out]
    turns=[dict(t) for t in r['turns']];turns[-1]['text']='; ek olarak '.join(out)+'?'
    w,sp,v=candidates(turns);start=len(w)-len(tokens(turns[-1]['text']))
    targets=[[i for i,val in enumerate(v) if i and sp[i][1]<start and norm(val)==norm(r['values'][t[0]])] for t in r['target']]
    assert all(len(t)==1 for t in targets)
    return dict(r,turns=turns,words=w,spans=sp,values=v,target=targets,active_indices=[t[0] for t in targets])
