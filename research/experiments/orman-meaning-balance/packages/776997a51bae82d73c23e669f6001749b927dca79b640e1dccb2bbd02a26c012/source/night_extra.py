"""Independent multi-property and implicit group probes, with provenance labels.
No relation dictionary, group flag, count, or source anchors supplied at inference.
"""
import random
from domain_data import ENTITIES,VALUES,NOUN
from probe_bank import candidates,tokens,norm

def pack(cid,items,q,focus,chosen,source_focus=False):
 turns=[dict(role='user',text=' '.join(f'{o} {v}.' for o,_,r,v in items)),dict(role='user',text=q)]
 w,sp,v=candidates(turns);start=len(w)-len(tokens(q));positions=[1+2*j for j in chosen] if source_focus else [start+j for j in focus]
 target=[[sp.index((2+2*j,2+2*j))] for j in chosen];assert all(norm(w[2+2*j])==norm(items[j][3]) for j in chosen)
 assert len(set(positions))==len(target) and positions==sorted(positions)
 return dict(id=cid,turns=turns,words=w,spans=sp,values=v,target=target,focus_positions=positions,active_indices=[t[0] for t in target],stale_indices=[],hold=None,operand=False,world_knowledge=False,partial=False,group='night-extra',relation=None)

def property_row(cid,items,chosen,style=0,compact=False):
 parts=[];f=[];n=0;last=None
 for j in chosen:
  o,inf,r,v=items[j];pred=(('rengi','fiyatı','yeri','sahibi'),('tonu','bedeli','konumu','sorumlusu'))[style][r]
  prefix='' if compact and last==o else inf+' '
  part=prefix+pred;f.append(n+len(tokens(prefix)));parts.append(part);n+=len(tokens(part));last=o
 return pack(cid,items,', '.join(parts)+' nedir?',f,chosen)

def group_row(cid,items,chosen,style=0,implicit=True):
 r=items[chosen[0]][2];assert all(items[j][2]==r for j in chosen)
 if implicit:
  q=(('Renkleri sırayla söyle','Fiyatları sırayla söyle','Yerleri sırayla söyle','Sahipleri sırayla söyle'),('Renkleri baştan sona say','Ücretleri baştan sona say','Konumları baştan sona say','Kimlerde olduklarını baştan sona say'))[style][r]
  return pack(cid,items,q+'?',[],chosen,True)
 q=', '.join(items[j][0] for j in chosen)+' '+(('ne renk','kaç lira','nerede','kimde'),('hangi renkte','fiyatı ne','hangi yerde','kimin elinde'))[style][r]+'?'
 return pack(cid,items,q,list(range(len(chosen))),chosen)

def bank(seed,variation='base',kind='properties',train_n=480,test_n=64):
 out={}
 for si,split in enumerate(('train','fresh','new_words','new_syntax','both')):
  rng=random.Random(seed+si*100003);lex=int(split in ('new_words','both'));style=int(split in ('new_syntax','both'));cs=[]
  for i in range(train_n if split=='train' else test_n):
   sizes=(1,2) if split=='train' else (1,2,3,5,10);rows={};singles={};rev={};keys=[]
   for k in sizes:
    if kind=='properties':
     ents=rng.sample(ENTITIES[lex],5);pools=[rng.sample(list(v),10) for v in VALUES[lex]];counts=[0]*4;items=[]
     for o,inf in ents:
      for r in rng.sample(range(4),2):
       items.append((o,inf,r,pools[r][counts[r]]));counts[r]+=1
     # Same random draws in both arms. Only training query composition changes.
     pair_order=rng.sample(range(5),5);same=[2*j+t for j in pair_order for t in (0,1)];different=[2*j for j in pair_order]+[2*j+1 for j in pair_order]
     chosen=(different if split=='train' and variation=='base' else same)[:k]
     # Shared entity is expressed once in compact cases; held-out lexical/style families remain separate.
     compact=(i%2==0);row=property_row(f'{split}-{i}-{k}',items,chosen,style,compact)
     if split!='train':
      singles[k]=[property_row(f'{split}-{i}-{k}-single-{j}',items,[p],style) for j,p in enumerate(chosen)]
      if k>1:rev[k]=property_row(f'{split}-{i}-{k}-reverse',items,chosen[::-1],style,compact)
    else:
     ents=rng.sample(ENTITIES[lex],10);r=i%4;relevant=sorted(rng.sample(range(10),k));pools=[rng.sample(list(v),10) for v in VALUES[lex]];counts=[0]*4;items=[]
     for j,(o,inf) in enumerate(ents):
      rr=r if j in relevant else rng.choice([x for x in range(4) if x!=r]);items.append((o,inf,rr,pools[rr][counts[rr]]));counts[rr]+=1
     chosen=relevant;row=group_row(f'{split}-{i}-{k}',items,chosen,style,implicit=(split!='train' or variation!='base'))
     if split!='train':singles[k]=[group_row(f'{split}-{i}-{k}-single-{j}',items,[p],style,False) for j,p in enumerate(chosen)]
    keys.append(tuple(sorted((o,r,v) for o,_,r,v in items)));rows[k]=row
   cs.append(dict(id=f'{split}-{i}',key=tuple(keys),rows=rows,singles_by_arity=singles,reverse=rev))
  out[split]=cs
 all_keys=[key for cs in out.values() for c in cs for key in c['key']];assert len(all_keys)==len(set(all_keys))
 return out
