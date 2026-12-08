"""Controlled resource-world experiment: capacity 1 vs 2, same most-recent rule."""
import numpy as np, collections, hashlib, json, itertools
CONTEXT=24

def solve(events,candidates,capacity):
    stacks=collections.defaultdict(list)
    for i,(kind,shape) in enumerate(events):
        if kind==1: stacks[shape].append([i,capacity])
        elif kind==2 and stacks[shape]:
            stacks[shape][-1][1]-=1
            if not stacks[shape][-1][1]: stacks[shape].pop()
        elif kind==4:
            v=stacks[shape][-1][0] if stacks[shape] else None
            return candidates.index(v) if v in candidates else 2
    raise ValueError('no query')

def independent(events,candidates,capacity):
    remaining={}
    for i,(kind,shape) in enumerate(events):
        if kind==1: remaining[i]=capacity
        if kind in (2,4):
            live=[j for j,n in remaining.items() if n>0 and events[j][1]==shape]
            latest=max(live,default=-1)
            if kind==4:return candidates.index(latest) if latest in candidates else 2
            if latest>=0:remaining[latest]-=1
    raise ValueError('no query')

def patterns(cap):
    out=collections.defaultdict(list)
    for arrives in itertools.combinations(range(6),2):
        for bits in itertools.product((1,2),repeat=4):
            it=iter(bits); ev=[(1,1) if j in arrives else (2,next(it)) for j in range(6)]
            label=solve(ev+[(4,1)],list(arrives),cap)
            out[label].append(ev)
    return out

def generate(seed,groups,heldout,capacity,seen,long=False):
    rng=np.random.default_rng(seed); rows=[]; cores=patterns(capacity); attempts=0
    pairs=[(a,b) for a in range(1,7) for b in range(1,7) if a!=b and ((a+b)%3==0)==heldout]
    while len(rows)<groups*3:
        attempts+=1
        if attempts>groups*300:raise RuntimeError('collisions')
        s,d=pairs[int(rng.integers(len(pairs)))];n=int(rng.integers(10,16) if long else rng.integers(4,9)); noise=[(3,int(rng.integers(1,7))) if rng.random()<.5 else (int(rng.integers(1,3)),d) for _ in range(n)]
        gaps=sorted(rng.integers(0,n+1,size=6).tolist()); reverse=bool(rng.integers(2)); trip=[]
        for label in range(3):
            p=cores[label][int(rng.integers(len(cores[label])))]; ev=[]; cand=[]
            for j in range(n+1):
                for k,g in enumerate(gaps):
                    if g==j:
                        kind,shape=p[k]
                        if kind==1:cand.append(len(ev))
                        ev.append((kind,s if shape==1 else d))
                if j<n:ev.append(noise[j])
            ev.append((4,s));cand=cand[::-1] if reverse else cand
            y=solve(ev,cand,capacity);assert y==([1,0,2][label] if reverse else label)
            trip.append(dict(events=ev,candidates=cand,label=y,group=len(rows)//3,capacity=capacity))
        keys=[tuple(r['events']) for r in trip]
        if len(set(keys))!=3 or any(k in seen for k in keys):continue
        seen.update(keys);rows.extend(trip)
    return rows

def bank():
    seen=set();out={}
    for i,(prefix,cap) in enumerate((('source1',1),('source2',2),('target',2))):
        for j,(part,n,held,long) in enumerate((('train',512,False,False),('dev',96,True,False),('long',96,True,True))):
            out[prefix+'_'+part]=generate(8001+100*i+j,n,held,cap,seen,long)
    # Append fresh final banks after all smoke splits, preserving their exact hashes.
    for i,(prefix,cap) in enumerate((('source1',1),('source2',2),('target',2))):
        for j,(part,long) in enumerate((('final',False),('final_long',True))):
            out[prefix+'_'+part]=generate(19001+100*i+j,288,True,cap,seen,long)
    return out

def validate(b):
    seen=set();out={}
    for name,rows in b.items():
        counts=collections.Counter();gs=collections.defaultdict(list);changed=0
        for r in rows:
            e,c,y,cap=r['events'],r['candidates'],r['label'],r['capacity'];key=tuple(e)
            assert key not in seen;seen.add(key)
            assert len(e)<=CONTEXT and e[-1][0]==4 and len(c)==2 and len(set(c))==2
            assert all(e[i]==(1,e[-1][1]) for i in c)
            assert solve(e,c,cap)==independent(e,c,cap)==y
            changed+=solve(e,c,1)!=solve(e,c,2);counts[y]+=1;gs[r['group']].append(r)
        assert set(counts)=={0,1,2} and len(set(counts.values()))==1
        for g in gs.values():assert len(g)==3 and {r['label'] for r in g}=={0,1,2} and len({len(r['events']) for r in g})==1
        out[name]={'rows':len(rows),'triplets':len(gs),'max_events':max(len(r['events']) for r in rows),'rule_change_rows':changed,'sha256':hashlib.sha256(json.dumps(rows,sort_keys=True).encode()).hexdigest()}
    return out
MAPS={'source':([0,1,2,3,4],[0,1,2,3,4,5,6]),'target':([0,3,4,1,2],[0,4,6,2,5,1,3])}
def encode(rows,domain):
    tm,sm=MAPS[domain];x=np.zeros((len(rows),CONTEXT),np.int32);s=x.copy();t=x.copy();c=np.zeros((len(rows),2,CONTEXT),np.int32);y=np.array([r['label'] for r in rows],np.int32)
    for i,r in enumerate(rows):
        for j,(kind,shape) in enumerate(r['events']):x[i,j]=tm[kind];s[i,j]=sm[shape]
        t[i,len(r['events'])-1]=1
        for a,p in enumerate(r['candidates']):c[i,a,p]=1
    return x,s,t,c,y


def score(rows,pred):
    gs=collections.defaultdict(list)
    for i,r in enumerate(rows):gs[r['group']].append(i)
    ok=[int(p)==r['label'] for p,r in zip(pred,rows)];assert len(ok)==len(rows)==len(pred)
    g={'exact':sum(ok),'total':len(ok),'pair_correct':sum(all(ok[i] for i in ids) for ids in gs.values()),'pair_total':len(gs)}
    changed=[i for i,r in enumerate(rows) if solve(r['events'],r['candidates'],1)!=solve(r['events'],r['candidates'],2)]
    changed_set=set(changed)
    stable=[i for i in range(len(rows)) if i not in changed_set]
    def subset(ids):
        return {'exact':sum(ok[i] for i in ids),'total':len(ids),'old_rule_matches':sum(int(pred[i])==solve(rows[i]['events'],rows[i]['candidates'],1) for i in ids),'labels':dict(collections.Counter(rows[i]['label'] for i in ids))}
    return {'groups':{'all':g},'macro_pair_accuracy':g['pair_correct']/g['pair_total'],'rule_change':subset(changed),'rule_stable':subset(stable),'predictions':list(map(int,pred))}
if __name__=='__main__':print(json.dumps(validate(bank()),indent=2))
