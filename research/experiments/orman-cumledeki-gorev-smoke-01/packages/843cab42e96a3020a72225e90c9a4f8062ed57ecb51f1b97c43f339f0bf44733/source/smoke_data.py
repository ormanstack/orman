
import random, hashlib, json
import data as d
# Training stays inside the original training root set. New probe roots do not reuse any original root pool.
EXCLUDE=set(sum(d.ROOTS.values(),[]))
def pool(onsets,seed,n):
    return [x for x in d.rootpool(onsets,seed,512) if x not in EXCLUDE][:n]
ROOTS={'known':d.ROOTS['train'],'near':pool('bcdglmnr',91216,32),'far':pool('zşçy',91217,32)}
assert len(ROOTS['near'])==len(ROOTS['far'])==32
assert not set(ROOTS['near'])&set(ROOTS['far'])
TRAIN_PREFIX=('Peki, ','Bir de ','Lütfen ','Hadi, ','Acaba ','')
TRAIN_SUFFIX=(' Lütfen.',' Bir de bunu yap.',' Rica etsem?','', '')
TEST_PREFIX=('Şimdi ','Olur mu, ','Bana yardım et, ')
TEST_SUFFIX=(' Rica ediyorum.',' Mümkün mü?',' Çok sevinirim.')
TRAIN_MORPH=(
 '{r} kelimesini {op} biçimine dönüştür.',
 '{op} biçiminde yazmanı istediğim kelime {r}.',
 'Bir sözcük var: {r}. Onu {op} hâlinde yaz.',
 '{op} için şu sözcüğü kullan: {r}.',
)
TEST_MORPH=(
 'İstenen çekim {op}; üzerinde çalışılacak sözcük {r}.',
 '{r} için bana {op} şeklini verebilir misin?',
 'Şu kelimeyi kullan: {r}. Sonuç {op} olsun.',
 '{op} olarak yazılacak sözcük {r}; sonucunu söyle.',
)
ARMS=('control','offset','wording','both')
def optext(op):return 'birinci tekil iyelik' if op=='iyelik' else op
def training_batch(rng,arm,b=12):
    rows=[]
    for i in range(b):
        e=d.event(rng,('morph','role','fact')[i%3],d.ROOTS['train'])
        order=rng.randrange(2);t=rng.randrange(6)
        # All arms consume identical RNG choices and underlying events.
        useword=rng.random()<.6;wi=rng.randrange(len(TRAIN_MORPH))
        pre=rng.choice(TRAIN_PREFIX);post=rng.choice(TRAIN_SUFFIX)
        useoffset=rng.random()<.7
        q,a=d.view(e,t,order)
        if arm in ('wording','both') and e[0]=='morph' and useword:
            q=TRAIN_MORPH[wi].format(r=e[1],op=optext(e[2]))
        if arm in ('offset','both') and useoffset:q=pre+q+post
        rows.append((q,a,q,q))
    return rows
def probe():
    rng=random.Random(27619);rows=[]
    def add(cell,q,a,opts):
        opts=list(dict.fromkeys([a]+list(opts)))[:6];rng.shuffle(opts)
        rows.append({'cell':cell,'q':q,'a':a,'options':opts})
    for kind,roots in ROOTS.items():
        for i in range(24):
            e=d.event(rng,'morph',roots);_,r,op=e
            q,a=d.view(e,i%2);opts=[d.form(r,x) for x in d.OPS[:-1] if x!=op]
            add(f'morph/{kind}/seen',q,a,opts)
            add(f'morph/{kind}/prefix',TEST_PREFIX[i%3]+q,a,opts)
            add(f'morph/{kind}/suffix',q+TEST_SUFFIX[i%3],a,opts)
            q2=TEST_MORPH[i%4].format(r=r,op=optext(op))
            add(f'morph/{kind}/wording',q2,a,opts)
            add(f'morph/{kind}/combined',TEST_PREFIX[i%3]+q2,a,opts)
        for task in ('role','fact'):
            for i in range(16):
                e=d.event(rng,task,roots);o=rng.randrange(2)
                opts=([e[1],e[2]]+rng.sample(roots,6)) if task=='role' else d.COLORS
                for label,t in [('seen',i%2),('new',i%2+8)]:
                    q,a=d.view(e,t,o)
                    add(f'{task}/{kind}/{label}',q,a,opts)
                    add(f'{task}/{kind}/{label}_prefix',TEST_PREFIX[i%3]+q,a,opts)
    assert max(len(d.TOK.encode(r['q'])) for r in rows)<=d.Q
    return rows
def audit():
    p=probe()
    return {'roots':ROOTS,'disjoint_from_old_root_pools':True,'train_prefix':TRAIN_PREFIX,'train_suffix':TRAIN_SUFFIX,'train_morph':TRAIN_MORPH,'probe_prefix':TEST_PREFIX,'probe_suffix':TEST_SUFFIX,'probe_morph':TEST_MORPH,'probe_count':len(p),'probe_sha256':hashlib.sha256(json.dumps(p,ensure_ascii=False,sort_keys=True).encode()).hexdigest()}
