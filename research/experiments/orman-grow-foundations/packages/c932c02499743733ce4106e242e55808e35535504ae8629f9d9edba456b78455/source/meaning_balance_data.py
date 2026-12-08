"""Matched worlds, independently shuffled question and target cardinality; no gold input."""
import random
from collections import Counter
from probe_bank import candidates,tokens
from goal_data import training_arrays
from scale_data import NAMES,NEW_NAMES,COLORS,NEW_COLORS,LOCS
SEEDS=(42,43,44);STEPS=3000;BATCH=8
ARMS={'base':'İki Bilgi','padding':'Uzun Metin','extra':'Üç Bilgi','active':'Üç Ders'}
STATES=('açık','kapalı')

def row(facts,wanted,axes,ident,arm):
    suffix=lambda s: '' if arm=='base' else ', bilgi mevcut' if arm=='padding' else f', durumu {s}'
    chunks=[f'{n} {l}, rengi {c}{suffix(s)}.' for n,l,c,s in facts]
    l,c,s=wanted
    qs={(0,):f'{l} olan ışıkların adlarını söyle.',(1,):f'rengi {c} olan ışıkların adlarını söyle.',(2,):f'durumu {s} olan ışıkların adlarını söyle.',(0,1):f'{l} olan {c} renkli ışıkları söyle.',(0,2):f'{l} olan {s} ışıkları söyle.',(1,2):f'{c} renkli {s} ışıkları söyle.',(0,1,2):f'{l} olan {c} renkli {s} ışıkları söyle.'}
    assert 2 not in axes or arm in ('extra','active')
    turns=[dict(role='user',text=' '.join(chunks)),dict(role='user',text=qs[axes])];words,spans,values=candidates(turns);anchors=[];at=1
    for chunk,f in zip(chunks,facts):
        assert words[at]==f[0];anchors.append(at);at+=len(tokens(chunk))
    focus=[j for j,f in zip(anchors,facts) if all(f[a+1]==wanted[a] for a in axes)];ids=[spans.index((j,j)) for j in focus]
    return dict(id=ident,group='balance',axes=axes,facts=facts,wanted=wanted,turns=turns,words=words,spans=spans,values=values,anchors=anchors,focus_positions=focus,target=[[i] for i in ids],active_indices=ids,stale_indices=[],hold=None,operand=False,world_knowledge=False,partial=False)

def banks(seed=2026120641):
    rng=random.Random(seed);seen=set()
    def world(axes,count,ns,cs,n):
        pools=(LOCS,cs,STATES)
        for _ in range(10000):
            wanted=tuple(rng.choice(p) for p in pools);facts=[]
            for i,name in enumerate(rng.sample(ns,n)):
                bits=[rng.randrange(2) for _ in pools]
                if i<count:
                    for a in axes:bits[a]=1
                elif all(bits[a] for a in axes):bits[rng.choice(axes)]=0
                facts.append((name,*[wanted[a] if bits[a] else rng.choice([v for v in p if v!=wanted[a]]) for a,p in enumerate(pools)]))
            rng.shuffle(facts);key=tuple(sorted(f[:3] for f in facts))
            if key not in seen:seen.add(key);return facts,wanted
        raise RuntimeError('world exhaustion')
    # Make status target count matched to the old question, even on rows where status replaces it.
    tr={a:[] for a in ARMS}
    specs=[(i%2,(i//2)%3,2+(i//6)%3,i%3==0) for i in range(576)];rng.shuffle(specs)
    for i,(axis,count,n,replace) in enumerate(specs):
        f,w=world((axis,),count,NAMES,COLORS,n);idx=set(rng.sample(range(n),count));f=[(*x[:3],w[2] if j in idx else next(s for s in STATES if s!=w[2])) for j,x in enumerate(f)]
        for arm in ARMS:tr[arm].append(row(f,w,(2,) if arm=='active' and replace else (axis,),f'train-{i}',arm))
    def split(prefix,num):
        out={a:{} for a in ARMS}
        groups=[('color',(1,),NAMES,COLORS),('location',(0,),NAMES,COLORS),('pair',(0,1),NAMES,COLORS),('new_names',(1,),NEW_NAMES,COLORS),('new_colors',(1,),NAMES,NEW_COLORS),('status',(2,),NAMES,COLORS),('triple',(0,1,2),NAMES,COLORS)]
        for tag,axes,ns,cs in groups:
            for a in ARMS:
                if 2 not in axes or a in ('extra','active'):out[a][tag]=[]
            specs=[(i%3,2+(i//3)%3) for i in range(num)];rng.shuffle(specs)
            for i,(count,n) in enumerate(specs):
                f,w=world(axes,count,ns,cs,n)
                for a in ARMS:
                    if tag in out[a]:out[a][tag].append(row(f,w,axes,f'{prefix}-{tag}-{i}',a))
        return out
    return tr,split('dev',36),split('held',72)

def validate(data=None):
    tr,dev,held=data or banks();assert all(len(v)==576 for v in tr.values())
    assert sum(r['axes']==(2,) for r in tr['active'])==192
    for rr in zip(*(tr[a] for a in ARMS)):
        assert all(r['facts']==rr[0]['facts'] and r['wanted']==rr[0]['wanted'] and len(r['target'])==len(rr[0]['target']) for r in rr)
        assert rr[0]['axes']==rr[1]['axes']==rr[2]['axes']
        assert len(rr[1]['words'])==len(rr[2]['words'])
    assert Counter(r['axes'] for r in tr['base'])==Counter({(0,):288,(1,):288})
    for a in ARMS:
        rows=tr[a]+sum(dev[a].values(),[])+sum(held[a].values(),[])
        assert len({tuple(sorted(f[:3] for f in r['facts'])) for r in rows})==len(rows)
        for r in rows:
            assert len(r['words'])<=48
            assert r['focus_positions']==[j for j,f in zip(r['anchors'],r['facts']) if all(f[x+1]==r['wanted'][x] for x in r['axes'])]
            assert all(r['spans'][t[0]]==(j,j) for t,j in zip(r['target'],r['focus_positions']))
        z=training_arrays(tr[a][:24],steps=5);assert all(int(n)==len(r['target']) for n,r in zip(z[6].sum(axis=1),tr[a]))
    for split in (dev,held):
        for tag in split['base']:
            for rr in zip(*(split[a][tag] for a in ARMS)):
                assert all(r['facts']==rr[0]['facts'] and r['wanted']==rr[0]['wanted'] and r['axes']==rr[0]['axes'] and len(r['target'])==len(rr[0]['target']) for r in rr)
                assert len(rr[1]['words'])==len(rr[2]['words'])
        for a in ARMS:
            for rows in split[a].values():assert len({len(r['target']) for r in rows})==3
    return True
