"""Fresh synthetic worlds. No clause parser or gold count at inference."""
import random
import numpy as np
from bank import W,C,VOC
from probe_bank import candidates,tokens,norm,K
KNOWN=('Termos Tepsi Çizme Yelek Sepet Kutu Defter Kalem Çanta Tabak Bardak Kaşık Kapı Raf Halı Perde'.split(), 'lacivert bej turkuaz eflatun krem füme sarı mavi yeşil pembe bordo mor siyah beyaz gri turuncu'.split())
NOVEL=('Makas Sürahi Minder Panjur Kilim Bilezik Toka Broş Bere Önlük Saksı Tül Şal Askı Kova Kemer'.split(), 'kehribar zümrüt mercan fildişi kobalt indigo petrol somon bakır gümüş altın kestane lila antrasit hardal vişne'.split())

def row(cid, facts, queries, mapping, style):
    if style==0: q=', '.join(queries)+' ne renk?'
    elif style==1: q='Renkleri sırayla söyle: '+', '.join(queries)+'?'
    elif style==2: q=', '.join(queries)+' hangi renkte?'
    else: q=' ve '.join(queries)+' hangi renkte?'
    turns=[dict(role='user',text=facts),dict(role='user',text=q)]
    w,sp,v=candidates(turns); start=len(w)-len(tokens(q)); target=[]
    for entity in queries:
        # Unique surface for each answer in this main bank. Repeated answer probe is separate.
        t=[i for i,s in enumerate(v) if i and sp[i][1]<start and norm(s)==norm(mapping[entity])]
        assert len(t)==1,(cid,entity,t);target.append(t)
    focus_positions=[next(j for j in range(start,len(w)) if norm(w[j])==norm(o)) for o in queries]
    assert focus_positions==sorted(focus_positions)
    return dict(focus_positions=focus_positions,id=cid,turns=turns,words=w,spans=sp,values=v,target=target,active_indices=[t[0] for t in target],stale_indices=[],hold=None,operand=False,world_knowledge=False,partial=False,group='loop',relation=None)

def bank(seed=2026120603):
    rng=random.Random(seed);seen=set();result={}
    for split,n in [('train',480),('fresh',64),('new_words',64),('new_syntax',64),('both',64)]:
        cases=[];lex=NOVEL if split in ('new_words','both') else KNOWN
        for i in range(n):
            while True:
                entities=rng.sample(lex[0],10);values=rng.sample(lex[1],10);mapping=dict(zip(entities,values));key=tuple(sorted(mapping.items()))
                if key not in seen:seen.add(key);break
            facts=' '.join(f'{o} {mapping[o]}.' for o in entities);order=rng.sample(entities,10)
            style=(2+i%2) if split in ('new_syntax','both') else i%2
            cid=f'{split}-{i:04}'
            sizes=(1,2) if split=='train' else (1,2,3,5,10)
            rows={k:row(f'{cid}-{k}',facts,order[:k],mapping,style) for k in sizes}
            singles=[] if split=='train' else [row(f'{cid}-oracle-{j}',facts,[o],mapping,style) for j,o in enumerate(order)]
            reverse={} if split=='train' else {k:row(f'{cid}-reverse-{k}',facts,list(reversed(order[:k])),mapping,style) for k in (2,3,5,10)}
            cases.append(dict(id=cid,key=key,rows=rows,singles=singles,reverse=reverse))
        result[split]=cases
    return result

def arrays(rows,steps=3):
    n=len(rows);x=np.zeros((n,W,C),np.int32);ij=np.zeros((n,K,2),np.int32);valid=np.zeros((n,K),bool);q=np.zeros((n,W),bool);y=np.zeros((n,steps,K),bool);slots=np.zeros((n,steps),np.float32)
    for i,r in enumerate(rows):
        for j,w in enumerate(r['words']):
            for k,c in enumerate(w):x[i,j,k]=VOC.get(c,1)
        ij[i,:len(r['spans'])]=r['spans'];valid[i,:len(r['spans'])]=True
        q[i,len(r['words'])-len(tokens(r['turns'][-1]['text'])):len(r['words'])]=True
        # Preserve STOP; exclude final question candidates for all arms, not from gold labels.
        valid[i,1:] &= ~q[i,ij[i,1:,1]]
        if steps:
            assert len(r['target'])<steps,r['id']
            for j,t in enumerate(r['target']):
                assert valid[i,t].all(),r['id'];y[i,j,t]=True;slots[i,j]=1
            j=len(r['target']);y[i,j,0]=True;slots[i,j]=1
    return x,ij,valid,q,y,slots

def predict_row(r,ids):
    selected=[]
    for j in ids:
        if j==0:break
        selected.append(int(j))
    t=r['target']; ended=0 in ids; correct=ended and len(t)==len(selected) and all(j in a for j,a in zip(selected,t))
    return dict(id=r['id'],correct=bool(correct),ended=bool(ended),required=len(t),selected=[r['values'][j] for j in selected],selected_indices=selected,expected=[[r['values'][j] for j in a] for a in t],count_correct=ended and len(t)==len(selected),matched=sum(j in a for j,a in zip(selected,t)),duplicate=len(selected)!=len(set(selected)),has_stale=bool(r['stale_indices']),ghost=any(j in r['stale_indices'] for j in selected))

def summary(rows):
    return dict(correct=sum(r['correct'] for r in rows),total=len(rows),count_correct=sum(r['count_correct'] for r in rows),ended=sum(r['ended'] for r in rows),matched=sum(r['matched'] for r in rows),required=sum(r['required'] for r in rows),duplicate=sum(r['duplicate'] for r in rows),rows=rows)

def training_arrays(rows,steps=3):
    base=arrays(rows,steps=steps); focus=np.zeros((len(rows),W),bool); read=np.zeros((len(rows),W,K),bool); annotated=np.zeros(len(rows),np.float32)
    for i,r in enumerate(rows):
        if 'focus_positions' not in r:continue
        annotated[i]=1
        for j,t in zip(r['focus_positions'],r['target']):focus[i,j]=True;read[i,j,t]=True
    return (*base,focus,read,annotated)

def decode_focus(logits,reads,qmask):
    # Position-ordered independent learned question-token decisions, no language parser or gold count.
    return [int(reads[j].argmax()) for j in np.flatnonzero((logits>0)&qmask)]+[0]
