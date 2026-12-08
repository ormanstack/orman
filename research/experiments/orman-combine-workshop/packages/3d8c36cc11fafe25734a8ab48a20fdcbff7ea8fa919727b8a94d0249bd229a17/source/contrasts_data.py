"""Controlled inclusion/exclusion. No rule, count, or structured record at inference."""
import random
from dimensions_data import bank as previous_bank,items_for,explicit_row,PRED,REL
from night_extra import group_row
from probe_bank import candidates,tokens,norm

NOUN=('rengini','fiyatını','yerini','sahibini')
ALT=('tonunu','bedelini','konumunu','sorumlusunu')

def selective_row(cid,items,relation,ref,kind,style,explicit):
    # Gold generation only. Model receives normal token arrays, not these fields.
    group=[i for i,e in enumerate(items) if e[2]==relation];assert ref in group
    o,inf,_,_=items[ref];pred=PRED[style%2][relation]
    if kind=='all':q=pred+'?';chosen=group
    elif kind=='only':
        q=(f'Yalnızca {inf} {NOUN[relation]} söyle?' if style==0 else f'Sadece {inf} {ALT[relation]} nedir?');chosen=[ref]
    elif kind=='exclude':
        q=(f'{o} hariç {pred.lower()}?' if style==0 else f'{o} dışındakilerin '+('renklerini','ücretlerini','konumlarını','sahiplerini')[relation]+' baştan sona say?');chosen=[j for j in group if j!=ref]
    else:raise ValueError(kind)
    stride=3 if explicit else 2
    source=' '.join(f'{o} {REL[r]} {v}.' if explicit else f'{o} {v}.' for o,_,r,v in items)
    turns=[dict(role='user',text=source),dict(role='user',text=q)]
    w,sp,v=candidates(turns);pos=[1+stride*j for j in chosen];target=[[sp.index((stride*(j+1),stride*(j+1)))] for j in chosen]
    assert all(norm(w[stride*(j+1)])==norm(items[j][3]) for j in chosen)
    return dict(id=cid,turns=turns,words=w,spans=sp,values=v,target=target,focus_positions=pos,active_indices=[t[0] for t in target],stale_indices=[],hold=None,operand=False,world_knowledge=False,partial=False,group='contrasts',relation=None)

def world(rng,lex,r,n):
    rels=[r]*n+[rng.choice([a for a in range(4) if a!=r]) for _ in range(10-n)]
    items=items_for(rng,lex,rels);ref=rng.choice([j for j,e in enumerate(items) if e[2]==r]);return items,ref

def key(items):return tuple(sorted((o,r,v) for o,_,r,v in items))

def singles(cid,items,row,style,explicit):
    stride=3 if explicit else 2
    fn=explicit_row if explicit else group_row
    return [fn(f'{cid}-single-{i}',items,[(p-1)//stride],style%2,False) for i,p in enumerate(row['focus_positions'])]

def bank(seed,variation='base',train_n=480,test_n=64):
    assert variation=='base';out=previous_bank(seed,variation,train_n,test_n)
    rng=random.Random(seed+45231);train=[]
    for i in range(train_n//2):
        # 1 and 2 target exposure only, with reference polarity varied in paired questions.
        r=i%4;explicit=bool((i//16)%2);size=2+(i//4)%2;items,ref=world(rng,0,r,size)
        cid=f'newtrain-{i}';a=selective_row(cid+'-a',items,r,ref,'only',0,explicit)
        b=selective_row(cid+'-b',items,r,ref,'all' if (i//8)%2==0 and size==2 else 'exclude',0,explicit)
        # Reverse pair ordering to avoid position cues; all examples are <=2 targets.
        rows={'a':a,'b':b} if i%2==0 else {'a':b,'b':a}
        train.append(dict(id=cid,key=(key(items),),rows=rows,singles_by_arity={},reverse={}))
    out['train']=out['train'][:train_n-len(train)]+train
    for si,(split,lex,style,kind) in enumerate((('exclude',0,0,'exclude'),('exclude_new_words',1,0,'exclude'),('exclude_new_syntax',0,1,'exclude'),('only',0,0,'only'),('only_new_words',1,0,'only'),('only_new_syntax',0,1,'only'),('selection_pair',0,0,'pair'))):
        rng=random.Random(seed+817003+si*100003);cs=[]
        for i in range(test_n):
            rows={};ss={};keys=[];explicit=bool(i%2);r=(i//2)%4
            if kind=='pair':
                items,ref=world(rng,lex,r,3);keys.append(key(items))
                for k,op in [(1,'only'),(2,'exclude')]:
                    row=selective_row(f'{split}-{i}-{k}',items,r,ref,op,style,explicit);rows[k]=row;ss[k]=singles(row['id'],items,row,style,explicit)
            else:
                for k in ((1,2,3,5,9) if kind=='exclude' else (1,)):
                    size=k+1 if kind=='exclude' else (2,3,6,10)[(i//8)%4]
                    items,ref=world(rng,lex,r,size);keys.append(key(items));row=selective_row(f'{split}-{i}-{k}',items,r,ref,kind,style,explicit);rows[k]=row;ss[k]=singles(row['id'],items,row,style,explicit)
            cs.append(dict(id=f'{split}-{i}',key=tuple(keys),rows=rows,singles_by_arity=ss,reverse={}))
        out[split]=cs
    keys=[k for cs in out.values() for c in cs for k in c['key']];assert len(keys)==len(set(keys))
    return out
