"""Experimental anchor arbiter. Input: observed rows, access keys, and state only.
No truth, regime, exam, unseen reports or teacher answers in selection.
"""
import numpy as np
import anchor_policy as ap
import equivalence as eq

ARMS=('legacy_bf','strict_90','tri_random','tri_top','tri_all','tri_teacher')
TEACHER_ETA=.20

def evidence(s,rows,teacher=()):
    clean=[r for r in ap.cv.unique_latest(rows) if r[0] not in ap.patched(s)]
    a=eq.infer(clean,ap.U,'two',teacher=teacher,teacher_eta=TEACHER_ETA)
    root=int(s['root']);p=float(a['root'][root]);rivals=[int(h) for h in eq.REPS if h!=root]
    top=max(rivals,key=lambda h:(a['root'][h],-h))
    alt=a['root'].copy();alt[root]=0;alt/=max(float(alt.sum()),1e-300)
    return a,dict(p=p,rival_p=float(a['root'][top]),top=top,region='green' if p>=.90 else 'counter' if a['root'][top]>=.90 else 'uncertain'),alt

def eligible(s,rows):
    if s['root'] is None:return False
    expected,_=ap.cv.predict_brain(s);votes=ap.cv.consensus(rows)
    bad=[i for i,y in votes.items() if y!=expected[i]]
    return s.get('freeze_since') is not None or len({int(ap.cv.F[i]) for i in bad})>=2

def plan(s,rows,left,teacher_keys,arm,seed):
    """Return pair or teacher cell, selected before any answers. Same pool for random/target arms."""
    if not eligible(s,rows):return [],None,{'reason':'not_triggered'}
    a,b,alt=evidence(s,rows);d=dict(before=b,reason='green' if b['region']=='green' else 'no_pair')
    if b['region']=='green':return [],None,d
    root=int(s['root']);mat=ap.cv.CMAT;excluded=ap.patched(s);v=ap.cv.consensus(rows)
    # No already resolved current-visit cell, no known exception, two different sources.
    keys=sorted({(int(i),int(z)) for i,z in left if i not in excluded and i not in v})
    pool={i:sorted(z for j,z in keys if j==i) for i in sorted({i for i,z in keys})}
    pool={i:zz for i,zz in pool.items() if len(zz)>=2}
    mass=alt@(mat!=mat[root]);topdiff=mat[b['top']]!=mat[root]
    def score(i,zz):
        dis=float(topdiff[i]) if arm=='tri_top' else float(mass[i]); reliability=sum(1-float(a['eta'][z]) for z in zz)/len(zz)
        return dis*reliability
    if pool:
        pairs={i:sorted(zz,key=lambda z:(float(a['eta'][z]),z))[:2] for i,zz in pool.items()}
        if arm=='tri_random':i=sorted(pairs)[int(np.random.default_rng(seed).integers(len(pairs)))]
        else:
            i=max(pairs,key=lambda j:(score(j,pairs[j]),-j))
            if score(i,pairs[i])<=1e-12:i=None
        if i is not None:
            d.update(reason='pair',cell=i,score=score(i,pairs[i]),candidate_pairs=len(pairs));return [(i,z) for z in pairs[i]],None,d
    if arm=='tri_teacher':
        # Teacher is a fallback, not a source of independently corroborated anchors.
        cand=[int(i) for i in teacher_keys if i not in excluded and i not in v and float(mass[i])>1e-12]
        if cand:
            i=max(cand,key=lambda j:(float(mass[j]),-j));d.update(reason='teacher',cell=i,score=float(mass[i]));return [],i,d
    return [],None,d

def assess(s,known,rows,arm,teacher=()):
    old=ap.assess(s,known,rows,'anchor_bf')
    _,b,_=evidence(s,rows,teacher if arm=='tri_teacher' else ())
    # Retain the existing independently corroborated anchor test; no teacher-only write.
    safe=old['safe'] if arm=='legacy_bf' else bool(old['discriminating']) and b['p']>=.90
    return dict(old,safe=bool(safe),**b,legacy_safe=bool(old['safe']),teacher_used=bool(teacher and arm=='tri_teacher'),ordinary_only_p=1/(1+old['bf']*(len(eq.GROUPS)-1)))
