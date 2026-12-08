"""Fresh worlds, paired stages; no held labels enter training or model choice."""
import numpy as np
from meaning_balance_data import banks as balance_banks, validate as validate_balance, row
from rooms_data import routes
from goal_data import training_arrays
STEPS=9000; BATCH=8; SEEDS=(42,43,44)
AXES=((0,),(1,),(2,)); PAIRS=((0,1),(0,2),(1,2)); GROUPS=('location','color','status')
# Each stage has the same number of optimizer updates. Parent checkpoint is within seed.
def specs():
    out=[]
    def add(id,label,mode,weight,kind,parent=None,replay=0):out.append(dict(id=id,label=label,mode=mode,weight=weight,kind=kind,parent=parent,replay=replay))
    for id,label,mode,w in [('shared','Ortak Oda','shared',0),('guided','Hazır Yön','separate',0),('free','Serbest Yön','learned',0),('weak','Hafif Rehber','learned',.1),('taught','Öğretilen Yön','learned',.5),('strong','Güçlü Rehber','learned',1.)]:add(id,'Mimari · '+label,mode,w,'single')
    for parent,mode,w,label in [('guided','separate',0,'Hazır Yön'),('taught','learned',.5,'Öğretilen Yön')]:
        for kind,title in [('single','Tekil Ders'),('mixed','İkili Ders')]:add(parent+'-'+kind,'Birleştirme · '+label+' · '+title,mode,w,kind,parent)
    for parent,mode,w,label in [('guided','separate',0,'Hazır Yön'),('taught','learned',.5,'Öğretilen Yön')]:
        # Fresh two-axis training baseline, then branches share exact weights.
        old=parent+'-old';add(old,'Hafıza · '+label+' · Eski Dersler',mode,w,'old')
        for n in (0,1,2,4):add(old+'-'+str(n),'Hafıza · '+label+' · %'+str(n*12.5).replace('.0','').replace('.',','),mode,w,'replay',old,n)
    for parent,mode,w,label in [('guided','separate',0,'Hazır Yön'),('taught','learned',.5,'Öğretilen Yön')]:
        for kind,title in [('uniform','Eşit Ders'),('adaptive','Eksik Odaklı')]:add(parent+'-'+kind,'Grow Provası · '+label+' · '+title,mode,w,kind,parent+'-mixed')
    return out

def rebuild(r,axes,tag):return row(r['facts'],r['wanted'],axes,r['id']+'-'+tag,'active')
def banks():
    raw=balance_banks(2026120684);validate_balance(raw);tr,dev,held=raw
    base=tr['active'];pools={str(i):[rebuild(r,axes,'axis'+str(i)) for r in base] for i,axes in enumerate(AXES)}
    # Preserve the old smoke's original single-question set; mixed uses the same worlds.
    pools['single']=base;pools['pair']=[rebuild(r,PAIRS[i%3],'pair') for i,r in enumerate(base)]
    return pools,dev['active'],held['active']

def validate(data):
    pools,dev,held=data
    assert len(specs())==24 and len({s['id'] for s in specs()})==24
    ids=set()
    for s in specs():
        assert not s['parent'] or s['parent'] in ids;ids.add(s['id'])
    keys=lambda rs:{tuple(sorted(f[:3] for f in r['facts'])) for r in rs}
    tr=keys(pools['single']);de=keys(sum(dev.values(),[]));he=keys(sum(held.values(),[]));assert not tr&de and not tr&he and not de&he
    for k,rs in pools.items():
        assert len(rs)==576 and keys(rs)==tr
        for r in rs:
            assert len(r['words'])<=48 and len(r['target'])<5
            assert r['focus_positions']==[j for j,f in zip(r['anchors'],r['facts']) if all(f[a+1]==r['wanted'][a] for a in r['axes'])]
        assert np.allclose(routes(rs).sum(axis=1),1)
    assert {tuple(r['axes']) for r in pools['pair']}==set(PAIRS)
    return True

def batches(pools):return {k:(*training_arrays(v,steps=5),routes(v)) for k,v in pools.items()}
def schedule(kind,replay,seed,step,probs=None):
    # Deterministic per-step common random numbers across all compared arms.
    rng=np.random.default_rng(np.random.SeedSequence([seed,step]));indices=rng.integers(0,576,size=BATCH);u=rng.random(BATCH)
    if kind=='single':keys=['single']*BATCH
    elif kind=='mixed':keys=['single']*4+['pair']*4
    elif kind=='old':keys=[str(int(v>=.5)) for v in u]
    elif kind=='replay':keys=['2']*(BATCH-replay)+[str(int(v>=.5)) for v in u[:replay]]
    elif kind in ('uniform','adaptive'):
        p=np.ones(3)/3 if kind=='uniform' else np.asarray(probs);keys=[str(min(2,int(np.searchsorted(np.cumsum(p),v,side='right')))) for v in u[:6]]+['pair']*2
    else:raise ValueError(kind)
    return keys,indices

def probabilities(dev):
    # Smoothed error rate with nonzero floor, based solely on development questions.
    errors=np.asarray([1-dev[k]['correct']/dev[k]['total'] for k in GROUPS])+0.15
    return errors/errors.sum()
