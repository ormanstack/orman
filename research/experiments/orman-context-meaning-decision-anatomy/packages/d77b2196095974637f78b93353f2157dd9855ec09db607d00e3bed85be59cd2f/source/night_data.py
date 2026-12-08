"""Matched context worlds; train variations never change the held-out worlds."""
import random
from domain_data import ENTITIES,VALUES,SUFFIX,NOUN,PREFIX
from probe_bank import candidates,tokens,norm
from bank import W

# Third expression family held out from all training arms.
SUFFIX=SUFFIX+(('rengi nedir','ücreti kaç','hangi konumda','kim tutuyor'),)
NOUN=NOUN+(('rengini','ücretini','mekânı','kimde duruyor'),)
PREFIX=PREFIX+(('Rengini','Ücretini','Mekân','Kim tutuyor'),)

def row(cid,items,chosen,style,distributed):
    sub=[items[i] for i in chosen];uniform=len({e[2] for e in sub})==1
    focus=[];qt=[];parts=[]
    if uniform and style%2==0:
        for e in sub:focus.append(len(qt));qt.append(e[0])
        q=', '.join(qt)+' '+SUFFIX[style//2][sub[0][2]]+'?'
    elif uniform:
        prefix='Sırayla '+PREFIX[style//2][sub[0][2]];qt=tokens(prefix)
        for e in sub:focus.append(len(qt));qt.append(e[0])
        q=prefix+': '+', '.join(e[0] for e in sub)+'?'
    elif style%2==0:
        for e in sub:
            focus.append(len(qt));part=(e[0] if e[2]==3 else e[1])+' '+NOUN[style//2][e[2]];qt+=tokens(part);parts.append(part)
        q=', '.join(parts)+'?'
    else:
        for e in sub:
            pre=PREFIX[style//2][e[2]];part=pre+': '+e[0];focus.append(len(qt)+len(tokens(pre)));qt+=tokens(part);parts.append(part)
        q=', '.join(parts)+'?'
    # Long questions with extra words are limited by fixed W; the caller uses
    # compact style for larger mixed-relationship cases.
    cuts=[items[:3],items[3:6],items[6:]] if distributed else [items]
    turns=[];src=[];offset=0
    for chunk in cuts:
        text=' '.join(f'{o} {v}.' for o,_,_,v in chunk);turns.append(dict(role='user',text=text))
        for i,e in enumerate(chunk):src.append(offset+2+2*i)
        offset+=1+len(tokens(text))
    turns.append(dict(role='user',text=q));w,sp,v=candidates(turns);start=len(w)-len(tokens(q));positions=[start+j for j in focus]
    assert len(positions)==len(chosen) and positions==sorted(set(positions))
    for j,e in zip(positions,sub):assert norm(w[j])==norm(e[1] if not uniform and style%2==0 and e[2]!=3 else e[0]),(cid,w,j,e)
    target=[]
    for i in chosen:
        p=src[i];assert norm(w[p])==norm(items[i][3]);target.append([sp.index((p,p))])
    return dict(id=cid,turns=turns,words=w,spans=sp,values=v,target=target,focus_positions=positions,active_indices=[t[0] for t in target],stale_indices=[],hold=None,operand=False,world_knowledge=False,partial=False,group='night',relation=None)

SPLITS=('fresh','new_words','new_syntax','both','repeated','distributed','long')
def bank(seed,variation='base',train_n=480,test_n=64):
    # independent RNG per split; same entities and held-out context across arms.
    result={}
    for si,split in enumerate(('train',)+SPLITS):
        rng=random.Random(seed+100003*si);cases=[];lex=int(split in ('new_words','both'))
        n=train_n if split=='train' else test_n
        for i in range(n):
            size=14 if split=='long' else 10
            entities=rng.sample(ENTITIES[lex],size)
            rels=[(i//2)%4]*size if i%2==0 or split=='long' else [j%4 for j in range(size)]
            if i%2 and split!='long':rng.shuffle(rels)
            pools=[rng.sample(list(v),size) for v in VALUES[lex]];counts=[0]*4;items=[]
            for (o,inf),r in zip(entities,rels):
                j=counts[r];counts[r]+=1
                repeat=split=='repeated' or (split=='train' and variation=='repeat' and i%2==0)
                items.append((o,inf,r,pools[r][j//2 if repeat else j]))
            order=rng.sample(range(size),size)
            style=(4+(i//8)%2) if split in ('new_syntax','both') else (i//8)%2
            if split=='train' and variation=='syntax' and i%4>=2:style=2+(i//8)%2
            distributed=split=='distributed' or (split=='train' and variation=='turns' and i%2==0)
            # Third-family per-entity phrasing would exceed W for 10 mixed requests.
            # Use shorter third family (compact noun/prefix) below via local constants.
            cid=f'{split}-{i:04}';sizes=(1,2) if split=='train' else ((1,2,3,5,10,14) if split=='long' else (1,2,3,5,10))
            rows={k:row(f'{cid}-{k}',items,order[:k],style,distributed) for k in sizes}
            singles=[] if split=='train' else [row(f'{cid}-oracle-{j}',items,[o],style,distributed) for j,o in enumerate(order)]
            reverse={} if split=='train' else {k:row(f'{cid}-reverse-{k}',items,list(reversed(order[:k])),style,distributed) for k in sizes if k>1}
            cases.append(dict(id=cid,key=tuple(sorted((o,r,v) for o,_,r,v in items)),rows=rows,singles=singles,reverse=reverse))
        result[split]=cases
    # Verify no exact worlds shared across split in this bank.
    all_keys=[c['key'] for cs in result.values() for c in cs];assert len(set(all_keys))==len(all_keys)
    return result
