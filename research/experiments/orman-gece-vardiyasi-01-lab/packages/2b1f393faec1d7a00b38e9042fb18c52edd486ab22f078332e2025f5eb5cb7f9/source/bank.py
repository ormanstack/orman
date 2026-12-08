import itertools as it,random,json,hashlib,collections
# root, accusative stem, accusative ending, dative stem, dative ending.
LEX=[('doktor','doktor','u','doktor','a'),('mimar','mimar','ı','mimar','a'),('şair','şair','i','şair','e'),('terzi','terzi','yi','terzi','ye'),('pilot','pilot','u','pilot','a'),('ressam','ressam','ı','ressam','a'),('öğretmen','öğretmen','i','öğretmen','e'),('yazar','yazar','ı','yazar','a'),('aşçı','aşçı','yı','aşçı','ya'),('oyuncu','oyuncu','yu','oyuncu','ya'),('eczacı','eczacı','yı','eczacı','ya'),('avukat','avukat','ı','avukat','a'),('çırak','çırağ','ı','çırağ','a'),('konuk','konuğ','u','konuğ','a'),('müdür','müdür','ü','müdür','e'),('sözcü','sözcü','yü','sözcü','ye'),('kuaför','kuaför','ü','kuaför','e'),('çiftçi','çiftçi','yi','çiftçi','ye'),('hekim','hekim','i','hekim','e'),('müzisyen','müzisyen','i','müzisyen','e'),('yönetici','yönetici','yi','yönetici','ye'),('işçi','işçi','yi','işçi','ye')]
# Artificial root bank, interpreted only as names of people within this synthetic world.
NONCE=[('nürel','nürel','i','nürel','e'),('pavun','pavun','u','pavun','a'),('sömek','sömeğ','i','sömeğ','e'),('zılak','zılağ','ı','zılağ','a'),('lömü','lömü','yü','lömü','ye'),('nava','nava','yı','nava','ya'),('zöven','zöven','i','zöven','e'),('pürük','pürüğ','ü','pürüğ','e'),('tavul','tavul','u','tavul','a'),('mire','mire','yi','mire','ye'),('suvak','suvağ','ı','suvağ','a'),('dölen','dölen','i','dölen','e')]
VERBS=('tanıttı','gösterdi','önerdi')
AXES=('cell','order','joint','root','root_order')
# Roles are indices of the three mentions; all individual role/position combinations
# appear in training. Only two complete permutations are withheld.
TRAIN_PERMS=(((0,1,2),(0,2,1)),((1,0,2),(2,1,0)))
NEW_PERMS=(((1,2,0),(2,0,1)),)
def pairs(triples,positions,verbs,axis,split):
    out=[];groups=TRAIN_PERMS if positions==(0,1) else NEW_PERMS
    for triple in triples:
        for mentions in it.permutations(triple):
            for j,group in enumerate(groups):
                for verb in verbs:
                    pid=f'{split}:{axis}:{"-".join(x[0] for x in mentions)}:{verb}:{j}'
                    for k,roles in enumerate(group):
                        roles=list(roles);cases=[roles.index(i) for i in range(3)];words=[];parts=[];canon=[]
                        for lex,case in zip(mentions,cases):
                            root,astem,ae,dstem,de=lex
                            stem,end=(root,'') if case==0 else (astem,ae) if case==1 else (dstem,de)
                            words.append(stem+end);parts.append([stem,end]);canon.append([root,case])
                        text=' '.join(words+[verb])+'.';out.append({'id':pid+':'+str(k),'pair':pid,'axis':axis,'text':text,'words':words,'parts':parts,'canonical':canon,'verb':verb,'roles':roles,'difficulty':0 if roles==[0,2,1] else 1 if roles[0]==0 else 2})
    return out

def build():
    rng=random.Random(684211);known=LEX[:16];new=LEX[16:];triples=list(it.combinations(known,3));rng.shuffle(triples)
    tr, dv, te=triples[:96],triples[96:120],triples[120:144]
    # Independent held-out root sets and triples. Axes are macro-averaged.
    dvseen, teseen=tr[:24],tr[24:48]
    b={'train':pairs(tr,(0,1),VERBS,'train','train')}
    for s,held,seen,nov in [('dev',dv,dvseen,new[:3]+NONCE[:6]),('test',te,teseen,new[3:]+NONCE[6:])]:
        nt=list(it.combinations(nov,3));rng.shuffle(nt);nt=nt[:24]
        b[s]=pairs(held,(0,1),VERBS,'cell',s)+pairs(seen,(2,),VERBS,'order',s)+pairs(held,(2,),VERBS,'joint',s)+pairs(nt,(0,1),VERBS,'root',s)+pairs(nt,(2,),VERBS,'root_order',s)
    return b

def digest(rows):return hashlib.sha256(json.dumps(rows,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def validate(b):
    seen=set();out={};trroots={x[0] for x in LEX[:16]};traincells={tuple(sorted(w[0] for w in r['canonical'])) for r in b['train']};
    for split,rows in b.items():
        texts={r['text'] for r in rows};assert len(texts)==len(rows) and not seen&texts;seen|=texts;pairs_=collections.defaultdict(list)
        for r in rows:
            pairs_[r['pair']].append(r);assert sorted(r['roles'])==[0,1,2];assert all(r['canonical'][i][1]==k for k,i in enumerate(r['roles']));assert all(''.join(p)==w for p,w in zip(r['parts'],r['words'])); roots={w[0] for w in r['canonical']};cell=tuple(sorted(roots));axis=r['axis']
            if split=='train':assert roots<=trroots and tuple(r['roles']) in {p for g in TRAIN_PERMS for p in g}
            else:
                assert (tuple(r['roles']) in {p for g in NEW_PERMS for p in g})==(axis in ('order','joint','root_order'))
                assert (roots.isdisjoint(trroots))==(axis in ('root','root_order'))
                assert (cell in traincells)==(axis=='order')
        for a,z in pairs_.values():
            assert [v[0] for v in a['canonical']]==[v[0] for v in z['canonical']];assert a['roles']!=z['roles']
        out[split]={'rows':len(rows),'pairs':len(pairs_),'axes':dict(collections.Counter(r['axis'] for r in rows)),'hash':digest(rows)}
    assert {tuple(r['roles']) for r in b['train']}=={p for g in TRAIN_PERMS for p in g}
    assert all({r['roles'][k] for r in b['train']}==set(range(3)) for k in range(3))
    return out
