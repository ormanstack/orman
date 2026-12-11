"""Smoke-only scheduling and transfer primitives; no persistent data writes."""
import numpy as np
JOBS=('Başlangıç','Sızıntı kontrolü','Kavram ve dil','Gölge güncelleme','Grup seçimi','İki yönlü kapı','Dinamik spiral','Gradyan çatışması','Sözlük aktarımı','Temsil teşhisi','Uzun koşu kontrolü','Rapor')
STEPS=12

def gate(old0,new0,old,new,anchor,learn=.03,forget=.05):
    if new0-new<learn:return 'FAIL_PLASTICITY'
    if old-old0>forget or old-anchor>forget:return 'FAIL_STABILITY'
    return 'ACCEPTED'

def choose(points,anchor,learn=.03,forget=.05):
    a=points[0]; assert a['step']==0
    valid=[p for p in points[1:] if gate(a['old'],a['new'],p['old'],p['new'],anchor,learn,forget)=='ACCEPTED']
    if valid:return max(valid,key=lambda p:(a['new']-p['new']-max(0,p['old']-a['old']),-p['step'])),'ACCEPTED'
    return a,'FAIL_STABILITY' if any(a['new']-p['new']>=learn for p in points[1:]) else 'FAIL_PLASTICITY'

def transfer(p,c,old,new,initializer):
    """Untied embedding AND output columns/bias remapped by token string."""
    cc={**c,'vocab':new.vocab_size()};q=initializer(cc)
    for k in p:
        if k not in ('E','O','ob'):q[k]=np.array(p[k]).copy()
    for j,s in enumerate(new.tokens):
        ids=[old.ids[s]] if s in old.ids else old.encode(s)
        q['E'][j]=np.asarray(p['E'])[ids].mean(0);q['O'][:,j]=np.asarray(p['O'])[:,ids].mean(1);q['ob'][j]=np.asarray(p['ob'])[ids].mean()
    return q,cc

def schedule(loss,age,lp,anchor,cool,turn):
    # Fixed anchor is not overwritten by cooldown. Task-specific values normalized externally.
    stale=[i for i,a in enumerate(age) if a>=2*len(age)]
    if stale:return max(stale,key=lambda i:age[i]),'coverage'
    alarm=[i for i,x in enumerate(loss) if x-anchor[i]>.06 and not cool[i]]
    if alarm:return max(alarm,key=lambda i:loss[i]-anchor[i]),'guard'
    if turn%7==0:return max(range(len(age)),key=lambda i:age[i]),'explore'
    return max(range(len(age)),key=lambda i:max(0,lp[i])*max(0,loss[i])+.01*age[i]),'progress'

def audit(splits):
    seen=set()
    for k,rs in splits.items():
        ids={r[0] for r in rs};assert len(ids)==len(rs) and not seen&ids,(k,'duplicate IDs');seen|=ids
    return {k:len(v) for k,v in splits.items()}
