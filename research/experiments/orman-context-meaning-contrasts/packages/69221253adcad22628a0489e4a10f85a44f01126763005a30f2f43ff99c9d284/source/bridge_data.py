"""Human source, manually audited value-core annotations. No generated conversations."""
import re
from pathlib import Path
from probe_bank import candidates,norm,tokens,encode
HERE=Path(__file__).parent
HOLD={'E2.5':'Calling does not establish contact.', 'E2.13':'Speaker perspective inconsistent; future stay not established.', 'E3.27':'Choice not explicit evidence of eating.'}
WORLD={'E2.11','E2.12','E2.18','E2.19','E2.24','E2.29','S19'}
def load_bridge():
 labels={}
 for line in (HERE/'bridge_labels.txt').read_text().splitlines():
  if not line or line.startswith('#'):continue
  g,v=line.split('|');a=v.split(';');assert len(a)==(60 if g=='S' else 30),(g,len(a))
  for i,t in enumerate(a,1):labels[f'{g}{i}' if g=='S' else f'{g}.{i}']=[x.strip() for x in t.split(',')]
 out=[]
 for line in (HERE/'bridge_source.txt').read_text().splitlines():
  if not line.startswith('* **') or '**Konuşma:**' not in line:continue
  head,conv,ans,src=line.split(' | ');id=re.search(r'\*\*([ES]\d+(?:\.\d+)?)',head)[1]
  conv=conv.removeprefix('**Konuşma:** ');ans=ans.removeprefix('**Cevap:** ');src=src.removeprefix('**Kaynak:** ')
  turns=[dict(role='user' if m[1]=='K' else 'assistant',text=m[2].strip()) for m in re.finditer(r'(?:^|\s)([KA]):\s*(.*?)(?=\s[KA]:\s|$)',conv)]
  assert turns[-1]['role']=='user' and len(turns)>=3,id
  w,sp,v=candidates(turns);end=len(w)-len(tokens(turns[-1]['text']))-1
  target=[]
  for alias in labels[id]:
   val,_,occ=alias.partition('@');inds=[i for i,x in enumerate(v) if i and sp[i][1]<end and norm(x)==norm(val)]
   if not inds:raise ValueError((id,alias,v[:]))
   if occ:inds=[inds[int(occ)-1]]
   target.append(inds)
  assert len(target)<=3 and all(target),id
  group=int(id[1]) if id.startswith('E') else (1 if int(id[1:])<=15 else 2 if int(id[1:])<=30 else 3 if int(id[1:])<=46 else 4)
  out.append(dict(id=id,turns=turns,answer=ans,source=src,words=w,spans=sp,values=v,target=target,active_indices=sorted({i for t in target for i in t}),stale_indices=[],hold=HOLD.get(id),operand=False,world_knowledge=id in WORLD,partial=group>=3,group=str(group),relation=group))
 assert len(out)==180 and len({r['id'] for r in out})==180
 return out
if __name__=='__main__':
 r=load_bridge();print(len(r),max(len(x['words']) for x in r))
