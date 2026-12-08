"""Independent synthetic worlds; semantics used only to construct supervision.
All arms receive the same contexts, sample positions and model architecture.
"""
import random,hashlib
from probe_bank import candidates,tokens
from world_data import KNOWN,PROPS,row as property_row,single
ARMS={'A':(False,False),'B':(True,False),'C':(False,True),'D':(True,True)} # combination, knowledge supervision
NAMES='Lale Sedef İnci Mercan Deniz Yaprak Yıldız Bulut Güneş Ayaz Poyraz Çınar Ada Duru Işıl Yağmur'.split()
NOVEL='Bürgü Lemra Tefik Naver Porka Zümer Kavra Felin Norek Surna Vemir Silme'.split()
HOME='avize kitaplık akvaryum televizyon'.split()
ROOMS=[('mutfak','mutfakta','mutfaktaki'),('salon','salonda','salondaki'),('koridor','koridorda','koridordaki'),('oda','odada','odadaki')]
COLORS='kırmızı mavi yeşil sarı beyaz mor'.split()

def lamp_world(rng,names=NAMES):
    name=rng.sample(names,4);a,b=rng.sample(ROOMS,2);color,other=rng.sample(COLORS,2)
    # Every conjunction has a positive and independent exclusion/colour witnesses.
    # Fourth row sometimes unknown, sometimes explicit negative, sometimes positive.
    mode=rng.choice(['missing','negative','negative_other','known','known_target'])
    fourth={'missing':('missing',None),'negative':('negative',color),'negative_other':('negative',other),'known':('known',other),'known_target':('known',color)}[mode]
    third=rng.choice([x for x in ROOMS if x not in (a,b)])
    facts=[(name[0],a,'known',color),(name[1],b,'known',other),(name[2],b,'known',color),(name[3],third,*fourth)]
    rng.shuffle(facts)
    return facts,a,b,color,other

def key(facts):return tuple(sorted((n,loc[0],st,v or '') for n,loc,st,v in facts))
def lamp_row(cid,facts,q,predicate,kind):
    parts=['Işıklar:'];pos=2;anchors=[];chosen=[]
    for n,loc,st,v in facts:
        phrase=f'{n} {loc[1]}'
        if st=='known':phrase+=f', rengi {v}'
        elif st=='negative':phrase+=f', rengi {v} değil'
        anchors.append(pos);pos+=len(tokens(phrase));parts.append(phrase+'.')
        if predicate((n,loc,st,v)):chosen.append(len(anchors)-1)
    turns=[dict(role='user',text=' '.join(parts)),dict(role='user',text=q)]
    w,sp,vals=candidates(turns);focus=[anchors[j] for j in chosen];target=[[sp.index((k,k))] for k in focus]
    assert [vals[t[0]] for t in target]==[facts[j][0] for j in chosen]
    return dict(id=cid,turns=turns,words=w,spans=sp,values=vals,target=target,focus_positions=focus,active_indices=[t[0] for t in target],stale_indices=[],hold=None,operand=False,world_knowledge=False,partial=False,group=kind,relation=None)

def query(cid,world,kind,style=0):
    f,a,b,c,o=world
    # Fixed answer order is explicit; no action is executed.
    end=' ışıkların adlarını metindeki sırayla söyle.'
    if kind=='only':q=f'Yalnızca {c}'+end;p=lambda x:x[2:] == ('known',c)
    elif kind=='exclude':q=f'{a[0].capitalize()} hariç tüm'+end;p=lambda x:x[1]!=a
    elif kind=='exclude_two':q=f'{a[0].capitalize()} ve {b[0]} dışındaki'+end;p=lambda x:x[1] not in (a,b)
    elif kind=='location':q=f'Yalnızca {b[2]}'+end;p=lambda x:x[1]==b
    elif kind=='combine':
        q=(f'{a[0].capitalize()} hariç yalnızca {c}'+end if style==0 else f'Yalnızca {c} ışıkların, {a[2]} hariç, adlarını metindeki sırayla söyle.')
        p=lambda x:x[1]!=a and x[2:]==('known',c)
    elif kind=='reverse':q=f'{c.capitalize()} olanlar hariç yalnızca {b[2]}'+end;p=lambda x:x[1]==b and ((x[2]=='known' and x[3]!=c) or x[2:]==('negative',c))
    elif kind=='not':q=f'{c.capitalize()} olmayan'+end;p=lambda x:(x[2]=='known' and x[3]!=c) or x[2:]==('negative',c)
    elif kind=='missing':q='Renginden hiç söz edilmeyen'+end;p=lambda x:x[2]=='missing'
    elif kind=='unknown':q='Kesin rengi bilinmeyen'+end;p=lambda x:x[2]!='known'
    elif kind=='explicit':q=f'Renginin {c} olmadığı belirtilen'+end;p=lambda x:x[2:]==('negative',c)
    elif kind=='absent':
        absent=next(v for v in COLORS if v not in (c,o));q=f'Yalnızca {absent}'+end;p=lambda x:x[2:]==('known',absent)
    elif kind=='other':q=f'Yalnızca {o}'+end;p=lambda x:x[2:]==('known',o)
    else:raise ValueError(kind)
    return lamp_row(cid,f,q,p,kind)

def matched_control(cid,w,desired):
    for kind in ('other','location','only','exclude_two','absent','exclude'):
        row=query(cid,w,kind)
        if len(row['target'])==desired:return row
    raise AssertionError(desired)

def price_diagnostics(rng,i):
    names=[o[0] for o in rng.sample(KNOWN,5)];v=rng.choice([40,60,80,100,120]);w=v+20
    facts=list(zip(names,["satılık.",f"satılık, fiyatı {v} lira değil.","satılık değil, satış fiyatı yok.","satılık, fiyatı 0 lira.",f"satılık, fiyatı {w} lira."]))
    tagged=list(enumerate(facts));rng.shuffle(tagged);parts=[];anchors={};pos=1
    for state,(name,text) in tagged:
        phrase=f"{name} {text}";anchors[state]=pos;pos+=len(tokens(phrase));parts.append(phrase)
    questions=[("Satılık olup kesin fiyatı bilinmeyen nesnelerin adlarını metindeki sırayla söyle.",{0,1}),
               (f"Fiyatının {v} lira olmadığı bilinen satılık nesnelerin adlarını metindeki sırayla söyle.",{1,3,4}),
               ("Satılık olmayan nesnenin adını söyle.",{2}),
               ("Ücretsiz nesnenin adını söyle.",{3}),
               ("Kesin fiyatı bilinen satılık nesnelerin adlarını metindeki sırayla söyle.",{3,4})]
    out=[]
    for j,(q,states) in enumerate(questions):
        turns=[dict(role='user',text=' '.join(parts)),dict(role='user',text=q)];words,sp,vals=candidates(turns);focus=sorted(anchors[k] for k in states);target=[[sp.index((k,k))] for k in focus]
        out.append(dict(id=f'price-{i}-{j}',turns=turns,words=words,spans=sp,values=vals,target=target,focus_positions=focus,active_indices=[t[0] for t in target],stale_indices=[],hold=None,operand=False,world_knowledge=False,partial=False,group='price_states',relation=None))
    return out

def property_world(rng,n,p,fam):
    objs=rng.sample(KNOWN,n);pool=(COLORS+['bordo','krem','gri','turuncu','pembe','lacivert']) if fam==0 else [f'{i} lira' for i in range(30,330,7)]
    vals=rng.sample(pool,n*p);facts=[(obj,r,vals[i*p+j]) for i,obj in enumerate(objs) for j,r in enumerate(range(p))];rng.shuffle(facts);return facts

def prop_key(facts,fam):return fam,tuple(sorted((o[0],r,v) for o,r,v in facts))

def banks(seed=2026120618,train_n=480,eval_n=48):
    rng=random.Random(seed);seen=set();prop_seen=set();train={a:[] for a in ARMS};dev={};test={};counts={}
    def new(names=NAMES):
        while True:
            w=lamp_world(rng,names);k=key(w[0]);
            if k not in seen:seen.add(k);return w
    def new_prop(n,p,fam):
        while True:
            f=property_world(rng,n,p,fam);k=prop_key(f,fam)
            if k not in prop_seen:prop_seen.add(k);return f
    for i in range(train_n):
        if i%6==0:
            fam=(i//6)%2;f=new_prop(2,2,fam);j=rng.randrange(4);o,r,v=f[j];k=next(k for k,x in enumerate(f) if x[0]==o and x[1]!=r)
            q=f'{o[1]} {PROPS[fam][r][1]} dışındaki {"rengini" if fam==0 else "fiyatını"} söyle.'
            pair=[single(f'train-{i}-a',f,fam,True,j),property_row(f'train-{i}-b',f,fam,True,[k],q)]
            for arm in ARMS:train[arm].extend(pair)
            continue
        w=new();kind=['only','exclude','location'][i%3];common=query(f'train-{i}-a',w,kind)
        for arm,(bridge,knowledge) in ARMS.items():
            cid=f'train-{i}-b'
            if i%6 in (1,2):
                experimental=query(cid,w,'combine');second=experimental if bridge else matched_control(cid,w,len(experimental['target']))
            elif i%6 in (3,4):
                experimental=query(cid,w,['not','missing','unknown','explicit'][(i//6)%4]);second=experimental if knowledge else matched_control(cid,w,len(experimental['target']))
            else:second=query(cid,w,'exclude_two')
            train[arm].extend([common,second])
    train_worlds=len(seen);train_prop=len(prop_seen);train_keys=set(seen);train_prop_keys=set(prop_seen)
    for out,num,prefix in [(dev,16,'dev'),(test,eval_n,'test')]:
        for i in range(num):
            w=new()
            for kind in ('only','exclude','exclude_two','combine','not','missing','unknown','explicit','reverse'):
                out.setdefault(kind,[]).append(query(f'{prefix}-{i}-{kind}',w,kind,style=0))
            if prefix=='test':
                out.setdefault('new_order',[]).append(query(f'{prefix}-{i}-order',w,'combine',style=1))
                for kind in ('combine','not'):
                    # same question, colour swap between two outside witnesses
                    f,a,b,c,o=w;ff=[(n,l,s,(o if v==c else c) if l==b and s=='known' else v) for n,l,s,v in f];kk=key(ff)
                    if kk not in seen:
                        seen.add(kk);out.setdefault('counterfactual',[]).extend([query(f'{prefix}-{i}-{kind}-cf-a',w,kind),query(f'{prefix}-{i}-{kind}-cf-b',(ff,a,b,c,o),kind)])
                        break
        if prefix=='dev':dev_keys=set(seen)-train_keys
        if prefix=='test':
            for i in range(num):
                w=new(HOME);out.setdefault('home',[]).extend([query(f'home-{i}-{k}',w,k) for k in ('combine','not','exclude')])
                w=new(NOVEL);out.setdefault('novel',[]).extend([query(f'novel-{i}-{k}',w,k) for k in ('combine','not')])
            for i in range(num):out.setdefault("price_states",[]).extend(price_diagnostics(rng,i))
            for n in (2,4):
                for p in (1,2):
                    for i in range(num):
                        fam=i%2;f=new_prop(n,p,fam);j=rng.choice([j for j,x in enumerate(f) if x[1]==0]);out.setdefault(f'shape_{n}x{p}',[]).append(single(f'shape-{n}-{p}-{i}',f,fam,True,j))
    assert all(len(r['target'])<=3 for rows in train.values() for r in rows)
    for a,rs in train.items():counts[a]={k:sum(len(r['target'])==k for r in rs) for k in (0,1,2,3)}
    return train,dev,test,dict(train_worlds=train_worlds,train_property_worlds=train_prop,all_lamp_worlds=len(seen),all_property_worlds=len(prop_seen),train_target_histograms=counts,dev_worlds=len(dev_keys),test_worlds=len(seen-train_keys-dev_keys),held_hash=hashlib.sha256(repr(sorted(seen-train_keys-dev_keys)).encode()).hexdigest())
