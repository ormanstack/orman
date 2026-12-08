import numpy as np
from collections import defaultdict
AXES=('cell','wrapper','joint')
ROLE_NAMES=('renk','nesne','kaynak','hedef')
def score(rows,pred):
    truth=np.array([r['roles'] for r in rows]);p=np.asarray(pred);assert p.shape==truth.shape
    ok=(p==truth);good=ok.all(axis=1);buckets=defaultdict(list)
    for i,r in enumerate(rows):
        buckets['all'].append(i);buckets['axis:'+r['axis']].append(i);buckets['form:'+r['form']].append(i)
    groups={}
    for key,ids in buckets.items():
        pairs=defaultdict(list)
        for i in ids:pairs[rows[i]['pair']].append(i)
        assert all(len(v)==2 for v in pairs.values())
        groups[key]={'exact':int(good[ids].sum()),'total':len(ids),'pair_correct':sum(bool(good[v].all()) for v in pairs.values()),'pair_total':len(pairs),'role_correct':dict(zip(ROLE_NAMES,map(int,ok[ids].sum(axis=0))))}
    macro=sum(groups['axis:'+a]['pair_correct']/groups['axis:'+a]['pair_total'] for a in AXES)/3 if all('axis:'+a in groups for a in AXES) else None
    return {'groups':groups,'macro_pair_accuracy':macro}
def shortcut(rows,first):
    # Oracle: knows both candidates, their bound roles and the destination, but guesses which candidate is intended.
    return score(rows,[r['roles'] if r['target_first']==first else [*r['distractor'],r['roles'][3]] for r in rows])
