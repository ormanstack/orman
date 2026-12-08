"""Disjoint synthetic worlds. The same raw facts are used for the matched training arms."""
import random,itertools
from probe_bank import candidates,tokens
from scale_data import NAMES,NEW_NAMES,COLORS,NEW_COLORS,LOCS
from goal_data import training_arrays
SEEDS=(42,43,44);STEPS=1000;BATCH=8
ARMS={'single':'Tekil Ders','mixed':'Karışık Ders'}
STATES=('açık','kapalı'); PAIRS=((0,1),(0,2)); WITHHELD=(1,2)

def row(facts,wanted,axes,ident,style=0):
    chunks=[f'{n} {l}, rengi {c}, durumu {s}.' for n,c,l,s in facts]
    phrases=[f'rengi {wanted[0]}',f'konumu {wanted[1]}',f'durumu {wanted[2]}']
    parts=[phrases[i] for i in axes]
    question=(' ve '.join(parts)+' olan ışıkların adlarını söyle.' if style==0 else 'Hangi ışıkların '+' ve '.join(parts)+'?')
    turns=[dict(role='user',text=' '.join(chunks)),dict(role='user',text=question)]
    words,spans,values=candidates(turns);anchors=[];at=1
    for chunk,f in zip(chunks,facts):
        assert words[at]==f[0];anchors.append(at);at+=len(tokens(chunk))
    focus=[j for j,f in zip(anchors,facts) if all(f[i+1]==wanted[i] for i in axes)]
    ids=[spans.index((j,j)) for j in focus]
    return dict(id=ident,group='workshop',axes=axes,style=style,facts=facts,wanted=wanted,turns=turns,words=words,spans=spans,values=values,anchors=anchors,focus_positions=focus,target=[[i] for i in ids],active_indices=ids,stale_indices=[],hold=None,operand=False,world_knowledge=False,partial=False)

def components(r):
    return [row(r['facts'],r['wanted'],(a,),r['id']+'-part-'+str(a),r['style']) for a in r['axes']]

def banks(seed=2026120639):
    rng=random.Random(seed);seen=set()
    def world(axes,count,ns,cs):
        # 4 objects, exactly count matching the requested conjunction; every nonmatch misses at least one requested axis.
        for _ in range(10000):
            wanted=(rng.choice(cs),rng.choice(LOCS),rng.choice(STATES)); pools=(cs,LOCS,STATES)
            bits=[]
            for j in range(4):
                b=[rng.randrange(2) for _ in range(3)]
                if j<count:
                    for a in axes:b[a]=1
                else:
                    # Most distractors satisfy all but one condition; others are arbitrary nonmatches.
                    if j%2==0:
                        for a in axes:b[a]=1
                    if all(b[a] for a in axes):b[rng.choice(axes)]=0
                bits.append(b)
            facts=[(n,*[wanted[a] if b[a] else rng.choice([v for v in pools[a] if v!=wanted[a]]) for a in range(3)]) for n,b in zip(rng.sample(ns,4),bits)]
            rng.shuffle(facts);key=tuple(sorted(facts))
            if key not in seen:seen.add(key);return facts,wanted
        raise RuntimeError('world exhaustion')
    train={'single':[],'mixed':[]}
    for i in range(576):
        axis=(i//2)%3; ax=(axis,) if i%2==0 else PAIRS[(i//2)%2]
        f,w=world(ax,(i//6)%3,NAMES,COLORS)
        style=(i//12)%2
        # Both arms see exactly the same 576 contexts and one query each. Even rows identical.
        train['single'].append(row(f,w,(axis,),f'train-single-{i}',style))
        train['mixed'].append(row(f,w,ax,f'train-mixed-{i}',style))
    def split(prefix,n):
        groups={}
        for tag,choices,ns,cs in [('single',((0,),(1,),(2,)),NAMES,COLORS),('pair_seen',PAIRS,NAMES,COLORS),('pair_new',(WITHHELD,),NAMES,COLORS),('triple',((0,1,2),),NAMES,COLORS),('novel_names',((0,1,2),),NEW_NAMES,COLORS),('novel_colors',((0,1,2),),NAMES,NEW_COLORS)]:
            rows=[]
            for i in range(n):
                ax=choices[i%len(choices)];f,w=world(ax,(i//len(choices))%3,ns,cs)
                rows.append(row(f,w,ax,f'{prefix}-{tag}-{i}',(i//(3*len(choices)))%2))
            groups[tag]=rows
        return groups
    return train,split('dev',24),split('held',72)

def validate(data=None):
    tr,dev,held=data or banks()
    assert len(tr['single'])==len(tr['mixed'])==576
    assert all(a['facts']==b['facts'] and a['wanted']==b['wanted'] for a,b in zip(tr['single'],tr['mixed']))
    assert all(len(r['axes'])==1 for r in tr['single'])
    assert sum(len(r['axes'])==2 for r in tr['mixed'])==288
    assert all(r['axes']!=WITHHELD and len(r['axes'])<3 for r in tr['mixed'])
    allrows=tr['single']+sum(dev.values(),[])+sum(held.values(),[])
    assert len({tuple(sorted(r['facts'])) for r in allrows})==len(allrows)
    for r in allrows+tr['mixed']:
        gold=[j for j,f in zip(r['anchors'],r['facts']) if all(f[a+1]==r['wanted'][a] for a in r['axes'])]
        assert r['focus_positions']==gold and len(r['words'])<=48
        assert all(r['spans'][t[0]]==(j,j) for t,j in zip(r['target'],gold))
        c=components(r); assert set.intersection(*(set(p['focus_positions']) for p in c))==set(gold)
        for p in c:
            assert p['turns'][0]==r['turns'][0] and p['anchors']==r['anchors']
            assert all(p['spans'][i]==r['spans'][i] for i in range(1,1+len(tokens(r['turns'][0]['text']))*3-3))
    for rr in (tr['single'],tr['mixed']):
        a=training_arrays(rr[:24],steps=5);assert all(int(n)==len(r['target']) for n,r in zip(a[6].sum(axis=1),rr))
    for g in (dev,held):
        for rows in g.values():assert {len(r['target']) for r in rows}=={0,1,2}
    return True
