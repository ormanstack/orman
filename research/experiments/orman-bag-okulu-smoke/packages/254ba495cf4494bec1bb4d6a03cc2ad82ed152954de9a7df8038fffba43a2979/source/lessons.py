"""Training-only scaffolds. Original v3 development and challenge bank unchanged."""
import itertools,hashlib,json,collections
import numpy as np
from bank import NAMES,OBJECTS

def build_lessons(advanced):
    levels=[[],[],[],advanced]
    def add(level,s,w,names,starts,label,group):
        levels[level].append(dict(text=s,target=w,start=s.rindex(w),end=s.rindex(w)+len(w),candidates=names,candidate_starts=starts,label=label,group=group,axis='lesson',family=f'lesson{level+1}',template=level))
    for i,a in enumerate(NAMES[0]):
      for j,w in enumerate(OBJECTS[0]):
       for k,(verb,loc,adj,time) in enumerate([('aldım','yanında','yeşil','dün'),('buldum','evinde','eski','bugün'),('gördüm','odasında','siyah','az önce'),('getirdim','bahçesinde','yeni','sabah')]):
        slot=(i+j+k)%2;names=[a,''] if slot==0 else ['',a];starts=[0,0]
        for l,(yes,no) in enumerate([(f'{a} {w} {verb}.',f'{a} {loc} {w} {verb}.'),(f'{a} {time} {adj} {w} {verb}.',f'{a} {adj} {loc} {time} {adj} {w} {verb}.')]):
          # Distinct adjective of place and target avoids repeated adjective.
          if l==1:no=f'{a} küçük {loc} {time} {adj} {w} {verb}.' if loc!='yanında' else f'{a} tam da {loc} {time} {adj} {w} {verb}.'
          for s,y in [(yes,slot),(no,2)]:add(l,s,w,names,starts,y,f'L{l}:{a}:{w}:{k}')
    for a,b in itertools.permutations(NAMES[0],2):
      for w in OBJECTS[0]:
       for k,(loc,time,verb) in enumerate([('evinde','molası sırasında','buldum'),('odasında','konuşması sırasında','gördüm'),('bahçesinde','tatili sırasında','aldım')]):
        ss=[f'{a} {w} {b} {loc} {verb}.',f'{a} {loc} {b} {w} {verb}.',f'{a} {time} {b} {loc} {w} {verb}.']
        for y,s in enumerate(ss):add(2,s,w,[a,b],[0,s.index(b)],y,f'L2:{a}:{b}:{w}:{k}')
    return levels

def validate_lessons(levels,dev,test):
    seen={r['text'] for r in dev+test};meta=[]
    for i,rows in enumerate(levels):
      texts={r['text'] for r in rows};assert len(texts)==len(rows) and not seen&texts;seen|=texts
      groups=collections.defaultdict(list)
      for r in rows:
        groups[r['group']].append(r);assert r['text'][r['start']:r['end']]==r['target'];assert all(r['text'][p:p+len(c)]==c for c,p in zip(r['candidates'],r['candidate_starts']));assert r['label']==2 or r['candidates'][r['label']]
      for g in groups.values():assert len(g)==(2 if i<2 else 3) and len({r['label'] for r in g})==len(g)
      meta.append(dict(rows=len(rows),groups=len(groups),sha256=hashlib.sha256(json.dumps(rows,ensure_ascii=False,sort_keys=True).encode()).hexdigest()))
    return meta

def orders(levels,steps,batch,seed):
    assert steps%len(levels)==0
    rng=np.random.default_rng(seed);blocks=[];offset=0
    for rows in levels:
      n=steps//len(levels)*batch
      ids=np.concatenate([rng.permutation(len(rows)) for _ in range((n+len(rows)-1)//len(rows))])[:n]+offset
      blocks.append(ids);offset+=len(rows)
    staged=np.concatenate(blocks);mixed=rng.permutation(staged)
    assert np.array_equal(np.sort(staged),np.sort(mixed))
    return {'staged':staged.reshape(steps,batch),'mixed':mixed.reshape(steps,batch)}
