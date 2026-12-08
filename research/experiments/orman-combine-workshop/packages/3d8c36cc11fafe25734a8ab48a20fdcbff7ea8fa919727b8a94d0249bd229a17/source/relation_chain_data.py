"""Controlled sequential learning; supervision only in labels, never model inputs."""
import random
from collections import Counter
from probe_bank import candidates,tokens
from goal_data import training_arrays
from scale_data import NAMES,NEW_NAMES,COLORS,NEW_COLORS,LOCS
SEEDS=(42,43,44); STEPS=3000; BATCH=8
MODES={'window':'Yakın Bakış','direct':'Doğrudan Bağ','hybrid':'Birleşik Bağ'}
PHASES={'base':'Temel','varied':'Çeşitlilik','new':'Yeni Bilgi','replay':'Tekrarla Öğren'}
STYLES=('normal','unpunctuated','joined','cross_sentence')

def row(facts,kind,wanted,ident,style='normal',qstyle=0):
    chunks=[]
    for name,loc,color in facts:
        sep={'normal':', ','unpunctuated':' ','joined':', ','cross_sentence':'. '}[style]
        end={'normal':'.','unpunctuated':'','joined':';','cross_sentence':'.'}[style]
        chunks.append(f'{name} '+('şu anda ' if style=='joined' else '')+f'{loc}{sep}'+('Rengi ise' if style=='cross_sentence' else 'rengi')+f' {color}{end}')
    text=' '.join(chunks)
    if kind=='color':
        c=wanted; qs=[f'rengi {c} olan ışıkların adlarını söyle.',f'{c} renkli ışıklar hangileri?',f'Hangi ışıklar {c}?']; chosen=lambda l,v:v==c
    elif kind=='location':
        l=wanted; qs=[f'{l} olan ışıkların adlarını söyle.',f'{l} hangi ışıklar var?',f'Hangi ışıklar {l}?'];chosen=lambda a,v:a==l
    elif kind=='combine':
        l,c=wanted;qs=[f'{l} olan {c} renkli ışıkları söyle.',f'Hangi {c} ışıklar {l}?',f'{l} yalnızca {c} ışıkları söyle.'];chosen=lambda a,v:a==l and v==c
    else:raise ValueError(kind)
    turns=[dict(role='user',text=text),dict(role='user',text=qs[qstyle])];words,spans,values=candidates(turns)
    anchors=[];at=1
    for chunk,(n,loc0,col0) in zip(chunks,facts):
        assert words[at]==n;anchors.append(at);at+=len(tokens(chunk))
    focus=[j for j,(_,l,c) in zip(anchors,facts) if chosen(l,c)];t=[spans.index((j,j)) for j in focus]
    return dict(id=ident,group=kind,style=style,wanted=wanted,facts=facts,turns=turns,words=words,spans=spans,values=values,anchors=anchors,focus_positions=focus,target=[[k] for k in t],active_indices=t,stale_indices=[],hold=None,operand=False,world_knowledge=False,partial=False)

def banks(seed=2026120627):
    rng=random.Random(seed);seen=set()
    def world(ns,cs,n,p,kind):
        # Select target cardinality independent of word identities. Other axis is a distractor.
        for _ in range(100000):
            names=rng.sample(ns,n); c=rng.choice(cs); l=rng.choice(LOCS);idx=set(rng.sample(range(n),p));facts=[]
            for i,name in enumerate(names):
                if kind=='color': v=c if i in idx else rng.choice([a for a in cs if a!=c]);a=rng.choice(LOCS)
                else: a=l if i in idx else rng.choice([a for a in LOCS if a!=l]);v=rng.choice(cs)
                facts.append((name,a,v))
            key=tuple(sorted(facts))
            if key not in seen:seen.add(key);return facts,c if kind=='color' else l
        raise RuntimeError('world generation exhausted')
    def group(tag,num,kind,ns=NAMES,cs=COLORS,style='mixed',count=None,nfixed=None,qmixed=True):
        out=[]
        # Independently shuffled axes: no template or punctuation cue for target count.
        sizes=[nfixed or 2+i%3 for i in range(num)];counts=[count if count is not None else (0 if i%8==0 else 1+(i//3)%2) for i in range(num)]
        styles=[STYLES[i%4] if style=='mixed' else style for i in range(num)];queries=[i%3 if qmixed else 0 for i in range(num)]
        for axis in (sizes,counts,styles,queries):rng.shuffle(axis)
        for i,(n,p,s,qstyle) in enumerate(zip(sizes,counts,styles,queries)):
            f,w=world(ns,cs,n,p,kind)
            out.append(row(f,kind,w,f'{tag}-{i}',s,qstyle))
        return out
    tr={'base':group('base',576,'color',style='normal',qmixed=False),'varied':group('varied',768,'color'),'new':group('new',576,'location')}
    def combined(tag,num):
        out=[]
        # Explicit witnesses: selected, color-only, location-only, neither; no training on combinations.
        for i in range(num):
            while True:
                ns=rng.sample(NAMES,4);c,o=rng.sample(COLORS,2);l,a=rng.sample(LOCS,2)
                f=list(zip(ns,[l,a,l,a],[c,c,o,o]));rng.shuffle(f);key=tuple(sorted(f))
                if key not in seen:seen.add(key);break
            out.append(row(f,'combine',(l,c),f'{tag}-{i}',STYLES[i%4],i%3))
        return out
    def evalbank(prefix,num):
        return {'old':group(prefix+'-old',num,'color',style='normal',qmixed=False),'varied':group(prefix+'-varied',num,'color'),'novel':group(prefix+'-novel',num,'color',NEW_NAMES,NEW_COLORS),'new_names':group(prefix+'-new_names',num,'color',NEW_NAMES,COLORS),'new_colors':group(prefix+'-new_colors',num,'color',NAMES,NEW_COLORS),'zero':group(prefix+'-zero',num,'color',count=0),'location':group(prefix+'-location',num,'location'),'combine':combined(prefix+'-combine',num),'five':group(prefix+'-five',num,'color',style='normal',count=5,nfixed=10,qmixed=False),'nine':group(prefix+'-nine',num,'color',style='normal',count=9,nfixed=10,qmixed=False)}
    return tr,evalbank('dev',24),evalbank('held',64)

def validate(b=None):
    tr,dev,held=b or banks();assert list(tr)==['base','varied','new'];assert all(len(v)==n for v,n in zip(tr.values(),(576,768,576)))
    rows=sum(tr.values(),[])+sum(dev.values(),[])+sum(held.values(),[])
    assert len({r['id'] for r in rows})==len(rows)
    assert len({r['turns'][0]['text'] for r in rows})==len(rows)
    for r in rows:
        assert len(r['words'])<=48
        assert r['focus_positions']==sorted(set(r['focus_positions']))
        assert set(r['focus_positions'])<=set(r['anchors'])
        assert all(r['spans'][t[0]]==(j,j) for j,t in zip(r['focus_positions'],r['target']))
        wanted=r['wanted'];kind=r['group']
        expected=[j for j,(_,l,c) in zip(r['anchors'],r['facts']) if (c==wanted if kind=='color' else l==wanted if kind=='location' else (l,c)==wanted)]
        assert r['focus_positions']==expected
        if kind=='combine':assert len(r['target'])==1 and len(r['anchors'])==4
    for k,rr in tr.items():
        assert all(len(r['target'])<=2 for r in rr)
        assert sum(not r['target'] for r in rr)==len(rr)//8
        a=training_arrays(rr[:24]);assert all(int(n)==len(r['target']) for n,r in zip(a[6].sum(axis=1),rr))
    for g in (dev,held):
        for k,n in [('zero',0),('five',5),('nine',9)]:assert all(len(r['target'])==n for r in g[k])
    return True
