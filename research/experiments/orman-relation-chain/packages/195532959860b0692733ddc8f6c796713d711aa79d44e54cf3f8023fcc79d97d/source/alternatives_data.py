"""Matched worlds for the compact-world intervention and minimal question probes.
All labels are training/evaluation metadata, never inputs at inference."""
import random,copy
from contrasts_data import bank as old_bank,world,key,selective_row,singles
from probe_bank import candidates

def rephrase(row,cid,q):
    r=copy.deepcopy(row);r['id']=cid;r['turns'][-1]['text']=q
    w,sp,v=candidates(r['turns'])
    assert all(sp[j]==row['spans'][j] and v[j]==row['values'][j] for t in row['target'] for j in t)
    r.update(words=w,spans=sp,values=v);return r

def bank(seed,variation='base',train_n=480,test_n=64):
    assert variation in ('base','small') and train_n%2==0
    out=old_bank(seed,'base',train_n,test_n)
    # Recreate the original contrast worlds with identical random draws. In the small arm,
    # remove only unrelated distractor facts; target/reference identities and question text match.
    if variation=='small':
        rng=random.Random(seed+45231);train=[]
        for i in range(train_n//2):
            r=i%4;explicit=bool((i//16)%2);size=2+(i//4)%2;items,ref=world(rng,0,r,size)
            keep=set(j for j,e in enumerate(items) if e[2]==r)
            others=[j for j in range(len(items)) if j not in keep]
            # Include 0, 1, or 3 unrelated facts independently of target count.
            keep.update(others[:(0,1,3)[(i//32)%3]])
            ids=sorted(keep);ref=ids.index(ref);items=[items[j] for j in ids]
            cid=f'newtrain-{i}';a=selective_row(cid+'-a',items,r,ref,'only',0,explicit)
            b=selective_row(cid+'-b',items,r,ref,'all' if (i//8)%2==0 and size==2 else 'exclude',0,explicit)
            rows={'a':a,'b':b} if i%2==0 else {'a':b,'b':a}
            train.append(dict(id=cid,key=(key(items),),rows=rows,singles_by_arity={},reverse={}))
        out['train']=out['train'][:train_n-len(train)]+train
    for si,split in enumerate(('minimal_focus','compact_exclude','compact_exclude_new_words')):
        rng=random.Random(seed+914772+si*100003);cs=[]
        for i in range(test_n):
            r=i%4;explicit=bool((i//4)%2);rows={};ss={};keys=[]
            if split=='minimal_focus':
                items,ref=world(rng,0,r,2+(i//8)%3);keys.append(key(items))
                base=selective_row(f'{split}-{i}-3',items,r,ref,'only',0,explicit)
                plain=base['turns'][-1]['text'].removeprefix('Yalnızca ')
                for k,q in [(1,plain),(2,'Lütfen '+plain),(3,'Yalnızca '+plain)]:
                    row=rephrase(base,f'{split}-{i}-{k}',q);rows[k]=row;ss[k]=singles(row['id'],items,row,0,explicit)
            else:
                for k in (1,2,3,5,9):
                    full,ref=world(rng,int(split.endswith('new_words')),r,k+1)
                    ids=[j for j,e in enumerate(full) if e[2]==r];ref=ids.index(ref);items=[full[j] for j in ids]
                    keys.append(key(items));row=selective_row(f'{split}-{i}-{k}',items,r,ref,'exclude',0,explicit)
                    rows[k]=row;ss[k]=singles(row['id'],items,row,0,explicit)
            cs.append(dict(id=f'{split}-{i}',key=tuple(keys),rows=rows,singles_by_arity=ss,reverse={}))
        out[split]=cs
    keys=[k for cs in out.values() for c in cs for k in c['key']];assert len(keys)==len(set(keys))
    return out
