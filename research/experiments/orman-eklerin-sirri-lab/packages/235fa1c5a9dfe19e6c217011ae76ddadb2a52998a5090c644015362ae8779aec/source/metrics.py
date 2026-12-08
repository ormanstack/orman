import collections,itertools,math
import numpy as np
from bank import AXES
ROLE_NAMES=('kim','kimi','kime')
def score(rows,pred):
    y=np.asarray([r['roles'] for r in rows]);p=np.asarray(pred);assert p.shape==y.shape;ok=p==y;exact=ok.all(axis=1);b=collections.defaultdict(list)
    for i,r in enumerate(rows):b['all'].append(i);b['axis:'+r['axis']].append(i)
    g={}
    for k,ids in b.items():
        ps=collections.defaultdict(list)
        for i in ids:ps[rows[i]['pair']].append(i)
        assert all(len(v)==2 for v in ps.values());g[k]={'exact':int(exact[ids].sum()),'total':len(ids),'pair_correct':sum(bool(exact[v].all()) for v in ps.values()),'pair_total':len(ps),'role_correct':dict(zip(ROLE_NAMES,map(int,ok[ids].sum(axis=0))))}
    macro=float(np.mean([g['axis:'+a]['pair_correct']/g['axis:'+a]['pair_total'] for a in AXES])) if all('axis:'+a in g for a in AXES) else None
    return {'groups':g,'macro_pair_accuracy':macro}
def suffix_baseline(train,rows):
    # Controlled format oracle: first three whitespace words are mentions. Learns suffix counts on train only.
    counts=collections.Counter();tot=collections.Counter()
    for r in train:
        for role,i in enumerate(r['roles']):
            w=r['words'][i]
            for n in (1,2,3):counts[role,n,w[-n:]]+=1;tot[n,w[-n:]]+=1
    pred=[]
    for r in rows:
        w=r['text'].split()[:3]
        def val(p):return sum(sum(math.log((counts[role,n,w[i][-n:]]+1)/(tot[n,w[i][-n:]]+3)) for n in (1,2,3)) for role,i in enumerate(p))
        pred.append(max(itertools.permutations(range(3)),key=val))
    return score(rows,pred)
