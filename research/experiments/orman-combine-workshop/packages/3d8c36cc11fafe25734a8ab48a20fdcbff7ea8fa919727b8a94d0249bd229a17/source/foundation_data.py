"""Balanced 2-object counterfactual diagnostic. Labels never enter inference."""
from itertools import product, combinations
from probe_bank import candidates
from goal_data import training_arrays
import numpy as np
SEEDS=(42,43,44); STEPS=240; BATCH=8
# Full distance x window x hard negatives factorial; extra arms isolate loop and margin.
ARMS={}
for i,(distance,window,loss) in enumerate(product(('near','far'),('center','forward'),('original','hard'))):
    ARMS[chr(65+i)]=(distance,window,loss,True,False,False)
ARMS.update(I=('far','forward','hard',False,False,False),J=('far','forward','hard',False,True,False),K=('far','forward','hard',False,True,True))

def octet(names,colors,distance,tag):
    rows=[]
    for reverse,swap,query in product((0,1),repeat=3):
        facts=[(names[0],colors[swap]),(names[1],colors[1-swap])]
        if reverse:facts.reverse()
        phrases=[f'{n} {c}.' if distance=='near' else f'{n} mutfakta, rengi {c}.' for n,c in facts]
        turns=[dict(role='user',text=' '.join(phrases)),dict(role='user',text=f'{colors[query].capitalize()} ışığın adını söyle.')]
        # Keep case consistent for character-level lexical match.
        turns[-1]['text']=f'{colors[query]} ışığın adını söyle.'
        words,spans,values=candidates(turns)
        anchors=[words.index(n) for n,c in facts]; target=anchors[next(i for i,(_,c) in enumerate(facts) if c==colors[query])]
        t=spans.index((target,target))
        rows.append(dict(id=f'{tag}-{reverse}{swap}{query}',turns=turns,words=words,spans=spans,values=values,target=[[t]],focus_positions=[target],anchors=anchors,active_indices=[t],stale_indices=[],hold=None,operand=False,world_knowledge=False,partial=False,group=tag))
    return rows

def banks(distance,shuffled=False):
    train=octet(('Abajur','Lambader'),('kırmızı','mavi'),distance,'train')
    if shuffled:
        # Flip exactly two of four paired contexts. Still one target each, contradictory to the true rule.
        for i in (0,1,6,7):
            r=train[i];j=next(j for j in r['anchors'] if j!=r['focus_positions'][0]);t=r['spans'].index((j,j));r.update(target=[[t]],focus_positions=[j],active_indices=[t])
    novel=[];newcolors=[]
    for i,names in enumerate(combinations(('Lale','Sedef','Bürgü','Naver'),2)):
        novel+=octet(names,('kırmızı','mavi'),distance,f'name-{i}')
        newcolors+=octet(names,('yeşil','sarı'),distance,f'color-{i}')
    return train,novel,newcolors

def validate():
    for dist in ('near','far'):
        train,novel,colors=banks(dist)
        assert [len(x) for x in (train,novel,colors)]==[8,48,48]
        assert len({tuple(r['words']) for r in train+novel+colors})==104
        for r in train+novel+colors:
            assert len(r['anchors'])==2 and len(r['focus_positions'])==1
            assert r['focus_positions'][0] in r['anchors']
            assert r['spans'][r['target'][0][0]]==(r['focus_positions'][0],)*2
            for j in r['anchors']:assert r['words'][j+(1 if dist=='near' else 3)] in ('kırmızı','mavi','yeşil','sarı')
        for rows in (train,novel,colors,banks(dist,True)[0]):
            for a,b in zip(rows[::2],rows[1::2]):
                assert a['turns'][0]==b['turns'][0] and a['focus_positions']!=b['focus_positions']
        a=training_arrays(train,steps=2);assert np.all(a[6].sum(axis=1)==1)

if __name__=='__main__':validate();print('data OK')
