import random, numpy as np
import data as d, model as m, smoke_data as sd

def cases():
 rng=random.Random(18267);rows=[]
 for pool in ('known','near','far'):
  for i in range(16):
   e=d.event(rng,'morph',sd.ROOTS[pool]);q,a=d.view(e,i%2);rows.append((pool,q,a))
 return rows

def run(p,x):
 rows=cases();rec=[]
 for length in (15,25):
  text=('Şimdi lütfen, ' if length==15 else 'Bana yardım eder misin? ');text=(text+' '*length)[:length];assert len(text)==length
  for cond in ('base','index_only','masked_prefix','spaces_reset','spaces_shift','words_reset','words_shift'):
   qs=[];ps=[]
   for pool,q,a in rows:
    raw=d.TOK.encode(q);n=len(raw)
    if cond in ('base','index_only'):
     tokens=raw;pos=list(range(n)) if cond=='base' else list(range(length,length+n))
    else:
     pref=([0]*length if cond=='masked_prefix' else d.TOK.encode(' '*length if cond.startswith('spaces') else text))
     tokens=pref+raw;pos=list(range(length))+ (list(range(n)) if cond.endswith('reset') else list(range(length,length+n)))
    qs.append(tokens);ps.append(pos)
   width=max(map(len,qs));q=x.array(np.array([z+[0]*(width-len(z)) for z in qs],np.int32));pos=x.array(np.array([z+[0]*(width-len(z)) for z in ps],np.int32));ys=np.full((len(rows),1),d.TOK.ahraz,np.int32);done=np.zeros(len(rows),bool);outs=[[] for _ in rows]
   for _ in range(d.A-1):
    z,_=m.forward(p,q,x.array(ys),x,'surface','address',pos_ids=pos);z=np.array(z[:,-1,:]);z[:,:3]=-np.inf;ids=np.where(done,d.TOK.end,z.argmax(-1))
    for i,v in enumerate(ids):
     if not done[i] and v!=d.TOK.end:outs[i].append(int(v))
    done|=ids==d.TOK.end;ys=np.concatenate([ys,ids[:,None].astype(np.int32)],1)
    if done.all():break
   for i,(pool,question,a) in enumerate(rows):
    pred=d.TOK.decode(outs[i]);rec.append(dict(length=length,condition=cond,pool=pool,q=question,a=a,output=pred,correct=bool(done[i] and pred==a)))
 return rec
if __name__=='__main__':
 import json,parent_run as pr,collections
 src=json.load(open('parents.json'));counts=collections.Counter()
 for seed in d.SEEDS:
  rows=run(pr.unpack(src['checkpoints'][str(seed)],np),np)
  for row in rows:counts[row['length'],row['condition']]+=row['correct']
  print(seed,flush=True)
 print(dict(counts))
