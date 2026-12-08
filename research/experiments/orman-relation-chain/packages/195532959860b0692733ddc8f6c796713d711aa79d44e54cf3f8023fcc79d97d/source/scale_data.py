"""Controlled cardinality/lexical split, independent development and final contexts."""
import random
from collections import Counter
from probe_bank import candidates
from goal_data import training_arrays
SEEDS=(42,43,44); STEPS=480; BATCH=8
ARMS={'A':(False,False),'B':(True,False),'C':(False,True),'D':(True,True)} # learned threshold, empty training
NAMES='Abajur Lambader Avize Fener Lale Sedef Güneş Ayaz Deniz Çınar Atlas Yıldız Mercan Nil Poyraz Bulut'.split()
NEW_NAMES='Bürgü Naver Tırel Zümek Kavel Yosun Misket Lodos Ilgın Pera Çakıl Yonca Kıvılcım Tanel Rüzgar Ekin'.split()
COLORS='kırmızı mavi yeşil sarı beyaz mor turuncu pembe gri siyah lacivert bordo'.split()
NEW_COLORS='kehribar zümrüt mercan lila kobalt fildişi petrol vişne hardal bakır gümüş füme'.split()
# Names and colors deliberately disjoint even across lexical roles.
NAMES[12]='Kumsal'
LOCS=('mutfakta','salonda','koridorda','odada')

def row(facts,color,ident,group):
    turns=[dict(role='user',text=' '.join(f'{n} {loc}, rengi {c}.' for n,loc,c in facts)),dict(role='user',text=f'rengi {color} olan ışıkların adlarını söyle.')]
    words,spans,values=candidates(turns)
    anchors=[words.index(n) for n,_,_ in facts]
    focus=[j for j,(_,_,c) in zip(anchors,facts) if c==color]
    t=[spans.index((j,j)) for j in focus]
    return dict(id=ident,group=group,turns=turns,words=words,spans=spans,values=values,anchors=anchors,focus_positions=focus,target=[[k] for k in t],active_indices=t,stale_indices=[],hold=None,operand=False,world_knowledge=False,partial=False)

def banks(seed=2026120607):
    rng=random.Random(seed); seen=set()
    def world(names,colors,n,count):
        # Target count changes assignments, never the query template or target word frequency by design.
        while True:
            ns=rng.sample(names,n); wanted=rng.choice(colors); other=rng.choice([c for c in colors if c!=wanted]);
            vals=[wanted]*count+[other]*(n-count);rng.shuffle(vals)
            facts=[(name,rng.choice(LOCS),c) for name,c in zip(ns,vals)]
            key=tuple(sorted(facts))
            if key not in seen:
                seen.add(key);return facts,wanted,other
    train=[];zero=[]
    for i in range(384):
        n=2+i%3;p=1+(i//3)%2
        facts,wanted,other=world(NAMES,COLORS,n,p)
        absent=rng.choice([c for c in COLORS if c not in {f[2] for f in facts}])
        train.append(row(facts,wanted,f'train-{i}','train'))
        zero.append(row(facts,absent if i%8==0 else wanted,f'train-{i}','train'))
    dev={}
    for p in (0,1,2):
        dev[str(p)]=[]
        for i in range(24):
            facts,wanted,_=world(NAMES,COLORS,2+i%3,p)
            dev[str(p)].append(row(facts,wanted,f'dev-{p}-{i}',str(p)))
    held={}
    for lex,ns,cs in [('known',NAMES,COLORS),('new_names',NEW_NAMES,COLORS),('new_colors',NAMES,NEW_COLORS),('both',NEW_NAMES,NEW_COLORS)]:
        for size,counts in [('small',(0,1,2)),('ten',(0,1,2,5,9))]:
            for p in counts:
                key=f'{lex}_{size}_{p}';held[key]=[]
                for i in range(20):
                    facts,wanted,_=world(ns,cs,10 if size=='ten' else 2+i%3,p)
                    held[key].append(row(facts,wanted,f'{key}-{i}',key))
    return train,zero,dev,held

def validate(b=None):
    tr,ze,d,h=b or banks();assert len(tr)==len(ze)==384
    assert Counter(len(r['target']) for r in tr)=={1:192,2:192}
    assert sum(not r['target'] for r in ze)==48
    assert all(a['turns'][0]==b['turns'][0] for a,b in zip(tr,ze))
    assert set(NAMES).isdisjoint(NEW_NAMES) and set(COLORS).isdisjoint(NEW_COLORS)
    assert set(NAMES+NEW_NAMES).isdisjoint(COLORS+NEW_COLORS)
    rows=tr+list(sum(d.values(),[]))+list(sum(h.values(),[]));assert len({r['id'] for r in rows})==len(rows)
    assert len({r['turns'][0]['text'] for r in rows})==len(rows)
    for r in rows+ze:
        assert len(r['words'])<=48
        assert len(r['anchors']) in (2,3,4,10)
        q=r['turns'][-1]['text'].split()[1]
        assert r['focus_positions']==[j for j in r['anchors'] if r['words'][j+3]==q]
        assert all(r['spans'][t[0]]==(j,j) for j,t in zip(r['focus_positions'],r['target']))
    for k,rr in h.items():assert all(len(r['target'])==int(k.rsplit('_',1)[1]) for r in rr)
    for rr in (tr,ze):
        a=training_arrays(rr[:16],steps=3);assert all(int(x)==len(r['target']) for x,r in zip(a[6].sum(axis=1),rr))
    return True
if __name__=='__main__':validate();print('data OK')
