import itertools as it,random,json,hashlib,collections
# root, accusative stem, accusative ending, dative stem, dative ending.
LEX=[('berber','berber','i','berber','e'),('kasap','kasab','ı','kasab','a'),('garson','garson','u','garson','a'),('tercüman','tercüman','ı','tercüman','a'),('hemşire','hemşire','yi','hemşire','ye'),('sekreter','sekreter','i','sekreter','e'),('hâkim','hâkim','i','hâkim','e'),('savcı','savcı','yı','savcı','ya'),('şoför','şoför','ü','şoför','e'),('tesisatçı','tesisatçı','yı','tesisatçı','ya'),('bakkal','bakkal','ı','bakkal','a'),('manav','manav','ı','manav','a'),('öğrenci','öğrenci','yi','öğrenci','ye'),('asker','asker','i','asker','e'),('yönetmen','yönetmen','i','yönetmen','e'),('fotoğrafçı','fotoğrafçı','yı','fotoğrafçı','ya'),('balıkçı','balıkçı','yı','balıkçı','ya'),('çoban','çoban','ı','çoban','a'),('mühendis','mühendis','i','mühendis','e'),('bahçıvan','bahçıvan','ı','bahçıvan','a'),('kaptan','kaptan','ı','kaptan','a'),('hostes','hostes','i','hostes','e')]
# Artificial names; no claim about independent Turkish lexical status.
NONCE=[('mürel','mürel','i','mürel','e'),('gopun','gopun','u','gopun','a'),('levek','leveğ','i','leveğ','e'),('zırak','zırağ','ı','zırağ','a'),('dömü','dömü','yü','dömü','ye'),('daval','daval','ı','daval','a'),('növen','növen','i','növen','e'),('fürük','fürüğ','ü','fürüğ','e'),('navul','navul','u','navul','a'),('pirel','pirel','i','pirel','e'),('buvak','buvağ','ı','buvağ','a'),('gölen','gölen','i','gölen','e')]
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
    rng=random.Random(684219);known=LEX[:16];new=LEX[16:];triples=list(it.combinations(known,3));rng.shuffle(triples)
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
