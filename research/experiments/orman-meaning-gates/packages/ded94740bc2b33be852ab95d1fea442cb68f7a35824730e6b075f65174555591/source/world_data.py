"""Matched 2x2 source worlds; all symbolic metadata is supervision/evaluation only."""
import random, hashlib
from probe_bank import candidates,tokens
from bank import VOC
ARMS={'A':(False,False),'B':(True,False),'C':(False,True),'D':(True,True)}
KNOWN=list(zip('Termos Tepsi Çizme Yelek Sepet Kutu Defter Kalem Çanta Tabak Bardak Kaşık Kapı Raf Halı Perde'.split(),'Termosun Tepsinin Çizmenin Yeleğin Sepetin Kutunun Defterin Kalemin Çantanın Tabağın Bardağın Kaşığın Kapının Rafın Halının Perdenin'.split()))
# Objects compatible with parts/colour and price; fictional product names for novel bank.
NOVEL=list(zip('Bürgü Lemra Tefik Naver Silme Porka Zümer Kavra Felin Norek Surna Vemir'.split(),'Bürgünün Lemranın Tefiğin Naverin Silmenin Porkanın Zümerin Kavranın Felinin Noreğin Surnanın Vemirin'.split()))
KNOWN_COL='yeşil mavi beyaz siyah mor sarı pembe bordo gri turuncu krem lacivert'.split()
NOVEL_COL='lümera mavera naru sirem felora zumek tanir kavel nurpa renik voral semra'.split()
PROPS=[(('ana renk','ana rengi','ana rengini','ana renklerini'),('desen renk','desen rengi','desen rengini','desen renklerini')), (('alış fiyat','alış fiyatı','alış fiyatını','alış fiyatlarını'),('satış fiyat','satış fiyatı','satış fiyatını','satış fiyatlarını'))]
# Use two parts with plausible attributes for all objects, rather than universal caps.
PROPS[0]=(('ana renk','ana rengi','ana rengini','ana renklerini'),('ikinci renk','ikinci rengi','ikinci rengini','ikinci renklerini'))

def world(rng, family, multi, novel=False, n=2, equal=False):
    lex=NOVEL if novel else KNOWN
    objs=rng.sample(lex,n if multi else n*2)
    pool=(NOVEL_COL if novel else KNOWN_COL) if family==0 else [str(x)+' lira' for x in (range(311,431,7) if novel else range(35,301,11))]
    vals=rng.sample(pool,2*n)
    if equal:vals[2]=vals[0] # same property, separate source identity
    facts=[(objs[i if multi else 2*i+r],r,vals[2*i+r]) for i in range(n) for r in (0,1)]
    rng.shuffle(facts)
    return facts

def key(facts,family):return family,tuple(sorted((o[0],r,v) for o,r,v in facts))

def row(cid,facts,family,natural,chosen,q):
    parts=[]; anchors=[]; span_positions=[];pos=1
    for obj,r,v in facts:
        phrase=f'{obj[1] if natural else obj[0]} {PROPS[family][r][int(natural)]} {v}'
        ts=tokens(phrase);nv=len(tokens(v));anchors.append(pos);span_positions.append((pos+len(ts)-nv,pos+len(ts)-1));pos+=len(ts);parts.append(phrase+'.')
    turns=[dict(role='user',text=' '.join(parts)),dict(role='user',text=q)]
    w,sp,v=candidates(turns);assert all(c in VOC for word in w for c in word),(cid,w)
    chosen=sorted(chosen);target=[[sp.index(span_positions[j])] for j in chosen]
    assert all(v[t[0]]==facts[j][2] for j,t in zip(chosen,target))
    return dict(id=cid,turns=turns,words=w,spans=sp,values=v,target=target,focus_positions=[anchors[j] for j in chosen],active_indices=[t[0] for t in target],stale_indices=[],hold=None,operand=False,world_knowledge=False,partial=False,group='meaning-world',relation=None)

def single(cid,facts,family,natural,j,only=False,alternate=False):
    obj,r,_=facts[j];prop=PROPS[family][r]
    q=(f'{obj[1]} {prop[1]} nedir?' if alternate else f'{obj[1]} {prop[2]} söyle.')
    if only:q=f'Yalnızca {obj[1].lower()} {prop[2]} söyle.'
    return row(cid,facts,family,natural,[j],q)

def group(cid,facts,family,natural,r,only=False):
    p=PROPS[family][r][3];q=f'{"Yalnızca " if only else ""}{p if only else p.capitalize()} metindeki sırayla söyle.'
    return row(cid,facts,family,natural,[j for j,f in enumerate(facts) if f[1]==r],q)

def banks(seed=2026120609,train_n=480,test_n=64):
    assert train_n%8==0 and test_n%2==0
    train={a:[] for a in ARMS};test={};seen=set();train_keys=set();test_keys=set()
    def reserve(f,fam,dest):
        k=key(f,fam)
        if k in seen:return False
        seen.add(k);dest.add(k);return True
    # Single and multi worlds use the same draws for values, relation sequence and slot order.
    # Unique object slots are sampled first, then collapsed to the first entity per pair.
    for i in range(train_n):
        fam=i%2;r=(i//2)%2; rng=random.Random(seed+i*379)
        while True:
            small=world(rng,fam,False); objects=[f[0] for f in small if f[1]==0]; others=[f[0] for f in small if f[1]==1]
            mapping=dict(zip(others,objects));rich=[(mapping.get(o,o),p,v) for o,p,v in small]
            if key(small,fam) not in seen and key(rich,fam) not in seen:break
        reserve(small,fam,train_keys);reserve(rich,fam,train_keys)
        j=rng.choice([j for j,f in enumerate(small) if f[1]==r])
        k=next(j for j,f in enumerate(rich) if f[0]==rich[j][0] and f[1]!=r)
        for arm,(nat,multi) in ARMS.items():
            facts=rich if multi else small;cid=f'train-{i}'
            a=single(cid+'-a',facts,fam,nat,j,only=bool((i//8)%2),alternate=bool((i//16)%2))
            b=group(cid+'-b',facts,fam,nat,r,only=bool((i//16)%2)) if (i//4)%2 else single(cid+'-b',facts,fam,nat,k,alternate=bool((i//8)%2))
            train[arm].extend([a,b])
    # Identical held-out banks for all arms; disjoint semantic assignments (surface variants intentionally paired).
    for split in ('single','multi','novel','equal','counterfactual','null','arity3','arity5'):
        for nat in (False,True):test[f'{split}_{"natural" if nat else "artificial"}']=[]
        for i in range(test_n):
            fam=i%2;r=0 if split=='equal' else (i//2)%2; rng=random.Random(seed+10000000+list(('single','multi','novel','equal','counterfactual','null','arity3','arity5')).index(split)*100000+i*29)
            while True:
                n=3 if split=='arity3' else 5 if split=='arity5' else 2
                facts=world(rng,fam,split!='single',novel=split=='novel',n=n,equal=split=='equal')
                if split=='arity5':
                    # Fit 48 words: five targets + two competing property facts.
                    keep=[j for j,f in enumerate(facts) if f[1]==r]+[j for j,f in enumerate(facts) if f[1]!=r][:2];facts=[f for j,f in enumerate(facts) if j in keep]
                j=rng.choice([j for j,f in enumerate(facts) if f[1]==r])
                if split=='null':
                    obj=facts[j][0];facts=[f for idx,f in enumerate(facts) if idx!=j];q=f'{obj[1]} {PROPS[fam][r][1]} nedir?'
                if split=='counterfactual':
                    k=next(k for k,f in enumerate(facts) if f[0]==facts[j][0] and f[1]!=r);other=list(facts);o,p,v=facts[j];oo,pp,vv=facts[k];other[j]=(o,p,vv);other[k]=(oo,pp,v)
                    if key(other,fam) in seen:continue
                if reserve(facts,fam,test_keys):
                    if split=='counterfactual':assert reserve(other,fam,test_keys)
                    break
            for nat in (False,True):
                cid=f'{split}-{i}';rows=test[f'{split}_{"natural" if nat else "artificial"}']
                if split=='null':rows.append(row(cid,facts,fam,nat,[],q))
                elif split.startswith('arity'):rows.append(group(cid,facts,fam,nat,r,only=True))
                elif split=='counterfactual':rows.extend([single(cid+'-a',facts,fam,nat,j),single(cid+'-b',other,fam,nat,j)])
                else:
                    k=next(k for k,f in enumerate(facts) if k!=j and (f[0]==facts[j][0] if split!='single' else f[1]!=r))
                    rows.extend([single(cid+'-a',facts,fam,nat,j),single(cid+'-b',facts,fam,nat,k),group(cid+'-g',facts,fam,nat,r,only=bool(i%2))])
    assert train_keys.isdisjoint(test_keys)
    return train,test,dict(train_worlds=len(train_keys),test_worlds=len(test_keys),held_hash=hashlib.sha256(repr(sorted(test_keys)).encode()).hexdigest())
