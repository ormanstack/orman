"""Paired raw punctuation contrasts. Gold fact ends used ONLY in the named oracle arm and diagnostics."""
import random
import numpy as np
from bank import W
from probe_bank import candidates,TOKEN
from goal_data import arrays,training_arrays
from scale_data import NAMES,NEW_NAMES,COLORS,NEW_COLORS,LOCS
SEEDS=(42,43,44);STEPS=480;BATCH=8
ARMS={'fixed':'Sabit Pencere','punct':'Nokta Sınırı','learned':'Öğrenilen Sınır','oracle':'Hazır Sınır (Oracle)'}
STYLES=('normal','unpunctuated','joined','cross_sentence')

def row(facts,wanted,ident,style):
    chunks=[]
    for name,loc,color,form in facts:
        prefix=f'{name} '+('şu anda ' if form==1 else '')+loc
        suffix=('Rengi' if style=='cross_sentence' else 'rengi')+(' ise' if form==2 else '')+' '+color
        sep=' ' if style=='unpunctuated' else '. ' if style=='cross_sentence' else ', '
        end='.' if style in ('normal','cross_sentence') else ',' if style=='joined' else ''
        chunks.append(prefix+sep+suffix+end)
    text=' '.join(chunks)
    if style=='joined':text=text.rstrip(',')+'.'
    turns=[dict(role='user',text=text),dict(role='user',text=f'rengi {wanted} olan ışıkların adlarını söyle.')]
    words,spans,values=candidates(turns)
    # Punctuation features are extracted from the raw text, not generated labels.
    matches=list(TOKEN.finditer(text)); assert [m.group() for m in matches]==words[1:1+len(matches)]
    marks=np.zeros((W,2),np.float32)
    for i,m in enumerate(matches):
        gap=text[m.end():matches[i+1].start() if i+1<len(matches) else len(text)]
        marks[i+1]=[float(any(c in gap for c in '.!?;')),float(',' in gap)]
    anchors=[];ends=[];at=1
    for chunk,fact in zip(chunks,facts):
        nw=len(TOKEN.findall(chunk));assert words[at]==fact[0] and words[at+nw-1]==fact[2]
        anchors.append(at);ends.append(at+nw-1);at+=nw
    assert at==len(matches)+1
    focus=[j for j,f in zip(anchors,facts) if f[2]==wanted];targets=[spans.index((j,j)) for j in focus]
    oracle=np.zeros(W,np.float32);oracle[ends]=1.
    return dict(id=ident,group=style,turns=turns,words=words,spans=spans,values=values,anchors=anchors,focus_positions=focus,target=[[k] for k in targets],active_indices=targets,stale_indices=[],hold=None,operand=False,world_knowledge=False,partial=False,marks=marks.tolist(),oracle=oracle.tolist(),fact_ends=ends)

def banks(seed=2026120621):
    rng=random.Random(seed);seen=set()
    def world(names,colors,n,p):
        while True:
            ns=rng.sample(names,n);wanted=rng.choice(colors);other=rng.choice([c for c in colors if c!=wanted]);vals=[wanted]*p+[other]*(n-p);rng.shuffle(vals)
            facts=[(name,rng.choice(LOCS),c,rng.randrange(3)) for name,c in zip(ns,vals)]
            key=tuple(sorted((n,l,c) for n,l,c,_ in facts))
            if key not in seen:seen.add(key);return facts,wanted
    tr=[]
    for i in range(384):
        n=2+i%3;p=0 if i%8==0 else 1+(i//3)%2
        f,w=world(NAMES,COLORS,n,p);tr.append(row(f,w,f'train-{i}','normal'))
    def group(n,ns,cs,prefix):
        out={s:[] for s in STYLES}
        for i in range(n):
            f,w=world(ns,cs,2+i%3,(i//3)%3)
            for s in STYLES:out[s].append(row(f,w,f'{prefix}-{i}-{s}',s))
        return out
    dev=group(12,NAMES,COLORS,'dev');held={}
    for lex,ns,cs in [('known',NAMES,COLORS),('new_names',NEW_NAMES,COLORS),('new_colors',NAMES,NEW_COLORS)]:
        held.update({lex+'_'+s:r for s,r in group(32,ns,cs,lex).items()})
    return tr,dev,held

def extra(rows):return np.asarray([r['marks'] for r in rows],np.float32),np.asarray([r['oracle'] for r in rows],np.float32)
def validate(b=None):
    tr,d,h=b or banks();assert len(tr)==384 and sum(not r['target'] for r in tr)==48
    assert sum(map(len,d.values()))==48 and sum(map(len,h.values()))==384
    rows=tr+sum(d.values(),[])+sum(h.values(),[])
    assert len({r['id'] for r in rows})==len(rows)
    for r in rows:
        assert len(r['words'])<=W and len(r['target'])<=2
        assert all(r['spans'][t[0]]==(j,j) for j,t in zip(r['focus_positions'],r['target']))
        assert [j for j,x in enumerate(r['oracle']) if x]==r['fact_ends']
        if r['group']=='unpunctuated':assert not np.any(r['marks'])
    for g in [d]+[{s:h[lex+'_'+s] for s in STYLES} for lex in ('known','new_names','new_colors')]:
        for pack in zip(*(g[s] for s in STYLES)):
            assert all(r['focus_positions']==pack[0]['focus_positions'] and r['target']==pack[0]['target'] for r in pack)
            assert pack[0]['words']==pack[1]['words']==pack[2]['words']
    for r in tr:
        assert np.array_equal(np.asarray(r['marks'])[:,0],np.asarray(r['oracle']))
    assert all(int(x)==len(r['target']) for x,r in zip(training_arrays(tr[:16])[6].sum(axis=1),tr))
    return True
