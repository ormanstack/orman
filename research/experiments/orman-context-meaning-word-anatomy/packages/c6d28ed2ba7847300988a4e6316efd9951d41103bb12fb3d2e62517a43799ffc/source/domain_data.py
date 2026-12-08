"""New controlled multi-relation worlds; labels generated only for training/diagnostics.
Distinct source positions are required even when two values have identical text.
"""
import random
from probe_bank import candidates,tokens,norm
from goal_data import KNOWN,NOVEL

# Fixed synthetic generation vocabulary only; never consulted by model inference.
ENTITIES=(
 ('Termos Termosun,Tepsi Tepsinin,Çizme Çizmenin,Yelek Yeleğin,Sepet Sepetin,Kutu Kutunun,Defter Defterin,Kalem Kalemin,Çanta Çantanın,Tabak Tabağın,Bardak Bardağın,Kaşık Kaşığın,Kapı Kapının,Raf Rafın,Halı Halının,Perde Perdenin'),
 ('Makas Makasın,Sürahi Sürahinin,Minder Minderin,Panjur Panjurun,Kilim Kilimin,Bilezik Bileziğin,Toka Tokanın,Broş Broşun,Bere Berenin,Önlük Önlüğün,Saksı Saksının,Tül Tülün,Şal Şalın,Askı Askının,Kova Kovanın,Kemer Kemerin'))
ENTITIES=tuple(tuple(tuple(x.split()) for x in s.split(',')) for s in ENTITIES)
VALUES=(
 (KNOWN[1], tuple(str(i) for i in range(21,85,4)), tuple('dolapta masada rafta çekmecede balkonda salonda mutfakta bahçede garajda kutuda odada depoda sepette çantada tezgâhta vitrinde'.split()),tuple("Ali'de Ece'de Can'da Deniz'de Elif'te Efe'de Selin'de Aslı'da Arda'da Cenk'te Bora'da Oğuz'da Dilek'te Kerem'de Nihan'da Seda'da".split())),
 (NOVEL[1],tuple(str(i) for i in range(102,166,4)),tuple('kilerde kulübede sandıkta avluda bodrumda antrede koridorda hangarda terasta otoparkta kasada komodinde portmantoda barakada serada dolapçıkta'.split()),tuple("Taylan'da Feride'de Kumru'da Oktay'da Levent'te Meltem'de Cihan'da Tarık'ta İnci'de Volkan'da Mert'te Derya'da Sevgi'de Hakan'da Ömer'de Pelin'de".split())))
SUFFIX=(('ne renk','kaç lira','nerede','kimde'),('hangi renkte','fiyatı ne','hangi yerde','kimin elinde'))
NOUN=(('rengi','fiyatı','yeri','kimde'),('tonu','bedeli','konumu','kimin elinde'))
PREFIX=(('Renk','Fiyat','Yer','Kimde'),('Ton','Ücret','Konum','Kimin elinde'))

def make_row(cid, facts, items, chosen, style):
    # items: (entity, inflected entity, relation id, surface value); chosen indices in requested order.
    sub=[items[i] for i in chosen]; uniform=len({e[2] for e in sub})==1
    focus=[];qt=[]
    if uniform and style%2==0:
        for e in sub:
            focus.append(len(qt));qt.append(e[0])
        q=', '.join(qt)+' '+SUFFIX[style//2][sub[0][2]]+'?'
    elif uniform and style%2==1:
        prefix='Sırayla '+PREFIX[style//2][sub[0][2]]
        qt=tokens(prefix)
        for e in sub:focus.append(len(qt));qt.append(e[0])
        q=prefix+': '+', '.join(e[0] for e in sub)+'?'
    elif style%2==0:
        parts=[]
        for e in sub:
            focus.append(len(qt));part=(e[0] if e[2]==3 else e[1])+' '+NOUN[style//2][e[2]];qt+=tokens(part);parts.append(part)
        q=', '.join(parts)+'?'
    else:
        parts=[]
        for e in sub:
            part=PREFIX[style//2][e[2]]+': '+e[0];focus.append(len(qt)+len(tokens(PREFIX[style//2][e[2]])));qt+=tokens(part);parts.append(part)
        q=', '.join(parts)+'?'
    turns=[dict(role='user',text=facts),dict(role='user',text=q)]
    w,sp,v=candidates(turns);start=len(w)-len(tokens(q));positions=[start+j for j in focus]
    assert [norm(w[j]) for j in positions]==[norm(e[1] if not uniform and style%2==0 and e[2]!=3 else e[0]) for e in sub]
    # All controlled facts are exactly two words; use the specific provenance, not surface matching.
    target=[]
    for i in chosen:
        p=2+i*2;assert norm(w[p])==norm(items[i][3]);target.append([sp.index((p,p))])
    return dict(id=cid,turns=turns,words=w,spans=sp,values=v,target=target,focus_positions=positions,active_indices=[t[0] for t in target],stale_indices=[],hold=None,operand=False,world_knowledge=False,partial=False,group='domain',relation=None)

def bank(seed=2026120604):
    rng=random.Random(seed);seen=set();result={}
    for split,n in [('train',480),('fresh',64),('new_words',64),('new_syntax',64),('both',64),('repeated',64)]:
        cases=[];lex=int(split in ('new_words','both'))
        for i in range(n):
            while True:
                entities=rng.sample(ENTITIES[lex],10)
                rels=[(i//2)%4]*10 if i%2==0 else [j%4 for j in range(10)]
                if i%2:rng.shuffle(rels)
                pools=[rng.sample(list(v),10) for v in VALUES[lex]];counts=[0]*4;items=[]
                for (o,inf),r in zip(entities,rels):
                    j=counts[r];counts[r]+=1;value=pools[r][j//2 if split=='repeated' else j];items.append((o,inf,r,value))
                key=tuple(sorted((o,r,v) for o,_,r,v in items))
                if key not in seen:seen.add(key);break
            facts=' '.join(f'{o} {v}.' for o,_,_,v in items);order=rng.sample(range(10),10)
            # Independent variation within both uniform and mixed groups.
            style=(2+(i//8)%2) if split in ('new_syntax','both') else (i//8)%2
            cid=f'{split}-{i:04}';sizes=(1,2) if split=='train' else (1,2,3,5,10)
            rows={k:make_row(f'{cid}-{k}',facts,items,order[:k],style) for k in sizes}
            singles=[] if split=='train' else [make_row(f'{cid}-oracle-{j}',facts,items,[o],style) for j,o in enumerate(order)]
            reverse={} if split=='train' else {k:make_row(f'{cid}-reverse-{k}',facts,items,list(reversed(order[:k])),style) for k in (2,3,5,10)}
            cases.append(dict(id=cid,key=key,rows=rows,singles=singles,reverse=reverse))
        result[split]=cases
    return result
