"""Synthetic resource allocation, no Turkish text or parse labels as input."""
import numpy as np, collections, hashlib, json
CONTEXT=24
# 0 pad, 1 resource arrives, 2 consuming lock, 3 neutral object, 4 query lock
# Shape 0 reserved for padding; 1..6 active. Every lock uses latest available matching resource.
def solve(events,candidates):
    stacks=collections.defaultdict(list)
    for i,(kind,shape) in enumerate(events):
        if kind==1: stacks[shape].append(i)
        elif kind==2 and stacks[shape]: stacks[shape].pop()
        elif kind==4:
            v=stacks[shape][-1] if stacks[shape] else None
            return candidates.index(v) if v in candidates else 2
    raise ValueError('no query')

def generate(seed, groups, partition, long=False):
    rng=np.random.default_rng(seed); rows=[]; seen=set(); attempts=0
    # Hold out unordered pairs of target and decoy shapes on validation.
    pairs=[(a,b) for a in range(1,7) for b in range(1,7) if a!=b and ((a+b)%3==0)==(partition=='heldout')]
    while len(rows)<groups*3:
        attempts+=1
        if attempts>groups*100: raise RuntimeError('too many collisions')
        s,d=pairs[int(rng.integers(len(pairs)))]; n=int(rng.integers(10,16) if long else rng.integers(4,9))
        # Each group: identical noise, two candidate resources, two consuming locks.
        # One decoy-shape lock replaces the second target-shape lock in A/B.
        noise=[(3,int(rng.integers(1,7))) if rng.random()<.5 else (int(rng.integers(1,3)),d) for _ in range(n)]
        gaps=sorted(rng.integers(0,n+1,size=4).tolist()); reverse=bool(rng.integers(2)); trip=[]
        for variant,core in enumerate(([(1,s),(1,s),(2,s),(2,d)],[(1,s),(2,s),(1,s),(2,d)],[(1,s),(2,s),(1,s),(2,s)])):
            events=[]; cand=[]
            for j in range(n+1):
                for k,g in enumerate(gaps):
                    if g==j:
                        if core[k][0]==1:cand.append(len(events))
                        events.append(core[k])
                if j<n:events.append(noise[j])
            events.append((4,s)); cand=cand[::-1] if reverse else cand
            label=solve(events,cand)
            assert label==([1,0,2][variant] if reverse else [0,1,2][variant])
            trip.append(dict(events=events,candidates=cand,label=label,group=len(rows)//3))
        keys=[tuple(r['events']) for r in trip]
        if len(set(keys))!=3 or any(k in seen for k in keys):continue
        seen.update(keys);rows.extend(trip)
    return rows

def bank():
    return {'source_train':generate(101,512,'train'), 'source_dev':generate(102,96,'heldout'), 'source_long':generate(103,96,'heldout',True), 'target_train':generate(201,512,'train'), 'target_dev':generate(202,96,'heldout'), 'target_long':generate(203,96,'heldout',True), 'source_final':generate(104,192,'heldout'), 'target_final':generate(204,192,'heldout'), 'target_final_long':generate(205,192,'heldout',True)}

def validate(b):
    keys=set(); out={}
    for name,rows in b.items():
        counts=collections.Counter(); gs=collections.defaultdict(list)
        for r in rows:
            e=r['events'];c=r['candidates'];y=r['label']; k=tuple(e)
            assert k not in keys,('duplicate',name);keys.add(k)
            assert len(e)<=CONTEXT and e[-1][0]==4 and len(c)==2
            assert all(e[i][0]==1 and e[i][1]==e[-1][1] for i in c)
            assert solve(e,c)==y; counts[y]+=1;gs[r['group']].append(r)
        assert len(set(counts.values()))==1 and set(counts)=={0,1,2}
        for group in gs.values():
            assert len(group)==3 and {r['label'] for r in group}=={0,1,2}
            assert len(set(len(r['events']) for r in group))==1
        out[name]={'rows':len(rows),'triplets':len(gs),'max_events':max(len(r['events']) for r in rows),'sha256':hashlib.sha256(json.dumps(rows,sort_keys=True).encode()).hexdigest()}
    return out
# Independent symbol alphabets, no pretrained target adapter reused.
# The source uses identity codes; the target permutes both type and shape IDs.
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
    ok=[int(p)==r['label'] for p,r in zip(pred,rows)];assert len(ok)==len(rows)
    g={'exact':sum(ok),'total':len(ok),'pair_correct':sum(all(ok[i] for i in ids) for ids in gs.values()),'pair_total':len(gs)}
    return {'groups':{'all':g},'macro_pair_accuracy':g['pair_correct']/g['pair_total'],'predictions':list(map(int,pred))}
if __name__=='__main__':print(json.dumps(validate(bank()),indent=2))
