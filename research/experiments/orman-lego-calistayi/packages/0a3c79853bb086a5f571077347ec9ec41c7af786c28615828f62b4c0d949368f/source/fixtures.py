"""Controlled Turkish role binding. No hidden roles are supplied to the model."""
import itertools,hashlib,json,collections
COLORS=('kırmızı','mavi','sarı','yeşil')
OBJECTS=('kutuyu','topu','kitabı','bardağı')
SOURCES=('masadaki','raftaki','dolaptaki','yerdeki')
DESTS=('masaya','rafa','dolaba','yere')
FORMS={
 'train':('Lütfen {a} {d} taşı, {b} değil.','Lütfen {b} değil, {a} {d} taşı.','{d} {a} taşı, {b} değil.','{d} {b} değil, {a} taşı.'),
 'dev':('{a} taşı {d}, {b} değil lütfen.','{b} değil, {a} taşı {d} lütfen.'),
 'test':('{a} {d} taşı lütfen, {b} değil.','{b} değil, lütfen {a} {d} taşı.')}
# Both halves of a pair share identical words, with targets exchanged.
def combos(split):
    allowed={'train':(0,1),'dev':(2,),'test':(3,)}[split]
    return [(c,o) for c in range(4) for o in range(4) if (o-c)%4 in allowed]
def phrase(e):return f'{SOURCES[e[2]]} {COLORS[e[0]]} {OBJECTS[e[1]]}'
def bank(split,axis,compound,forms):
    rows=[]
    for u,v in itertools.combinations(combos(compound),2):
        if u[0]==v[0] or u[1]==v[1]:continue
        for s,t in itertools.permutations(range(4),2):
            for d in range(4):
                if d in (s,t):continue
                e,f=(*u,s),(*v,t)
                for k,form in enumerate(FORMS[forms]):
                    pid=f'{split}:{axis}:{e}:{f}:{d}:{k}'
                    for i,(a,b) in enumerate(((e,f),(f,e))):
                        rows.append(dict(id=f'{pid}:{i}',pair=pid,text=form.format(a=phrase(a),b=phrase(b),d=DESTS[d]),label=0,roles=[*a,d],distractor=list(b),axis=axis,form=f'{forms}:{k}',target_first=k%2==0))
    return rows

def build():
    return {'train':bank('train','train','train','train'),**{s:bank(s,'cell',s,'train')+bank(s,'wrapper','train',s)+bank(s,'joint',s,s) for s in ('dev','test')}}
def digest(rows):return hashlib.sha256(json.dumps(rows,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def validate(b):
    seen=set();out={}
    for split,rows in b.items():
        texts={r['text'] for r in rows};assert len(texts)==len(rows) and not seen&texts;seen|=texts
        pairs=collections.defaultdict(list)
        for r in rows:
            pairs[r['pair']].append(r);c,o,s,d=r['roles'];a,b_,t=r['distractor'];assert c!=a and o!=b_ and len({s,d,t})==3
            expected='train' if split=='train' or r['axis']=='wrapper' else split
            assert (c,o) in combos(expected) and (a,b_) in combos(expected)
        for a,b_ in pairs.values():
            assert a['roles'][:3]==b_['distractor'] and b_['roles'][:3]==a['distractor'] and a['roles'][3]==b_['roles'][3]
            assert collections.Counter(a['text'].replace(',','').replace('.','').lower().split())==collections.Counter(b_['text'].replace(',','').replace('.','').lower().split())
        out[split]={'rows':len(rows),'pairs':len(pairs),'axes':dict(collections.Counter(r['axis'] for r in rows)),'hash':digest(rows)}
    assert set(combos('train')).isdisjoint(combos('dev')) and set(combos('train')).isdisjoint(combos('test')) and set(combos('dev')).isdisjoint(combos('test'))
    for k in range(4):assert {r['roles'][k] for r in b['train']}==set(range(4))
    return out
