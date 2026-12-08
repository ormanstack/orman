"""Source-only, hand-audited span supervision. All candidate spans exist at inference independently of annotations."""
import json,re,unicodedata
from pathlib import Path
from collections import Counter
import numpy as np
from bank import W,C,VOC
HERE=Path(__file__).parent
K=3*W+1; S=4
TOKEN=re.compile(r"\d+(?:[.,]\d+)?|[^\W\d_]+(?:['’][^\W\d_]+)?",re.UNICODE)
HOLD={'E2.5':'Source marks open to interpretation; not trained in first smoke.', 'D19':'Two possible referents; recency is not proof.', 'D20':'Original zipper clue is ambiguous; alternative in annotation not actually in conversation.', **{f'D{i}':'Ambiguity / clarification, outside value selection task.' for i in range(35,41)}}
OPERAND={'E2.1','E2.2','E2.3','E2.4','E2.5','D14','D18','D25','D26','D33'}
WORLD={'E2.13','E2.16','D7','D8'}
PARTIAL={f'E4.{i}' for i in range(1,21)}|{'D13','D14','D15','D16','D23','D29','D34'}
def norm(t):return unicodedata.normalize('NFC',t).replace('İ','i').replace('I','ı').lower().replace('’',"'")
def tokens(t):return TOKEN.findall(t)
def candidates(turns):
 words=[]; spans=[(0,0)]; values=['<STOP>']; ranges=[]
 for turn in turns:
  words.append('Kullanıcı' if turn['role']=='user' else 'Ahraz')
  start=len(words);words.extend(tokens(turn['text']));ranges.append((start,len(words)))
 if len(words)>W or any(len(w)>C for w in words):raise ValueError(('source overflow',len(words),words))
 for start,end in ranges:
  for i in range(start,end):
   for n in range(1,min(3,end-i)+1):
    spans.append((i,i+n-1));values.append(' '.join(words[i:i+n]))
 assert len(spans)<=K
 return words,spans,values

def groups(s):return [tuple(norm(x.strip()) for x in v.split('~')) for v in s.split(';') if v.strip()]
def load():
 raw=json.loads((HERE/'source_bank.json').read_text()); labels={}
 for line in (HERE/'labels.txt').read_text().splitlines():
  if line.startswith('#') or not line.strip():continue
  id,t,a,z=line.split('|');labels[id]=(groups(t),groups(a),groups(z))
 out=[]
 for r in raw:
  id=r['id'];w,sp,v=candidates(r['turns']);r.update(words=w,spans=sp,values=v,hold=HOLD.get(id),operand=id in OPERAND,world_knowledge=id in WORLD,partial=id in PARTIAL)
  # D35–40 are retained as source diagnostics, not forced into a single target.
  if id not in labels:out.append(r);continue
  t,a,z=labels[id];nv=list(map(norm,v))
  def indices(g):
   m=[i for i,x in enumerate(nv) if i and x in g]
   if not m:raise ValueError((id,g,v))
   return m
  target=[indices(g) for g in t]; active=sorted({i for g in t+a for i in indices(g)});stale=sorted({i for g in z for i in indices(g)})
  assert not set(active)&set(stale),(id,active,stale)
  assert len(target)<S
  r.update(target=target,active_indices=active,stale_indices=stale,target_aliases=t,active_aliases=t+a,stale_aliases=z)
  if id.startswith('E'):r.update(relation=int(id[1]),domain=re.search(r'Alan: (\w+)',r['header'])[1])
  else:
   n=int(id[1:]);r.update(group='Z' if n<=16 else 'K' if n<=26 else 'S' if n<=34 else 'B')
   if n<=16:r.update(relation=(n-1)//4+1,domain=['Yer','Renk','Kişi','Sayı'][(n-1)//4])
  out.append(r)
 return out

def encode(rs):
 # x = words; ij = inclusive span endpoints; valid = candidate mask; target = marginal positive spans; state = 0 unannotated,1 active,2 stale; slots = required output + first STOP.
 n=len(rs);x=np.zeros((n,W,C),np.int32);ij=np.zeros((n,K,2),np.int32);valid=np.zeros((n,K),bool);y=np.zeros((n,S,K),bool);state=np.zeros((n,K),np.int32);slots=np.zeros((n,S),np.float32)
 for i,r in enumerate(rs):
  for j,w in enumerate(r['words']):
   for k,c in enumerate(w):x[i,j,k]=VOC.get(c,1)
  ij[i,:len(r['spans'])]=r['spans'];valid[i,:len(r['spans'])]=True
  if 'target' not in r:continue
  for j,t in enumerate(r['target']):y[i,j,t]=True;slots[i,j]=1
  j=len(r['target']);y[i,j,0]=True;slots[i,j]=1
  state[i,r['active_indices']]=1;state[i,r['stale_indices']]=2
 return x,ij,valid,y,state,slots

def evaluate(r,ids,states=None):
 selected=[]
 for i in ids:
  if i==0:break
  selected.append(int(i))
 target=r['target'];correct=len(selected)==len(target) and all(i in t for i,t in zip(selected,target)) and 0 in ids
 # ordered answer span selection, not natural language / arithmetic execution.
 ghost=any(i in r['stale_indices'] for i in selected)
 missing=sum(not any(i in t for i in selected) for t in target)
 out=dict(id=r['id'],group=r.get('group','train'),relation=r.get('relation'),domain=r.get('domain'),operand=r['operand'],world_knowledge=r['world_knowledge'],partial=r['partial'],correct=correct,selected=[r['values'][i] for i in selected],expected=[list(dict.fromkeys(r['values'][i] for i in t)) for t in target],ghost=ghost,has_stale=bool(r['stale_indices']),missing=missing,required=len(target),ended=0 in ids)
 if states is not None:
  out.update(active_correct=sum(states[i]==1 for i in r['active_indices']),active_total=len(r['active_indices']),stale_correct=sum(states[i]==2 for i in r['stale_indices']),stale_total=len(r['stale_indices']))
 return out
if __name__=='__main__':
 rs=load();tr=[r for r in rs if r['id'].startswith('E') and not r['hold']];va=[r for r in rs if r['id'].startswith('D') and not r['hold']];print('train',len(tr),'strict probe',len(va),'held',sum(bool(r['hold']) for r in rs)); print(Counter((r['relation'],r['domain']) for r in tr));print('max words',max(len(r['words']) for r in rs)); print('labels',sum(len(r['active_indices']) for r in tr),sum(len(r['stale_indices']) for r in tr));print([a.shape for a in encode(tr)])
