"""Third human bank. Preserve raw source. Explicit source-form labels, distinct from desired answer form.
No morphology rules or annotations at inference. Uncertain examples are held, not silently rewritten.
"""
from pathlib import Path
import re
import numpy as np
from probe_bank import candidates,tokens,norm,K
HERE=Path(__file__).parent
# Source lists sometimes follow turn order rather than requested answer order.
PERM={'E4.10':[0,2,1],'E4.13':[0,2,1],'E4.28':[0,2,1], 'S26':[0,2,1],'S28':[0,2,1],'S31':[0,2,1],'S37':[0,2,1]}
# Repeated surface form with known occurrence, one-based among source matches.
OCC={('E4.22',0):1,('E4.22',2):2,('S41',0):2}
HOLD={'E1.7':'Question future tense conflicts with completed first action.', 'E2.12':'Age comparison requires numeric reasoning rather than direct selection.', 'E2.16':'Presence does not necessarily establish cooking.', 'E2.19':'Assigned hotel task not necessarily completed.', 'E2.20':'Seasonal residence inferred from summer house.', 'S38':'Intent and brewing do not establish drinking.', 'S57':'Instrument purchase/choice does not establish performer.', 'S58':'Instrument purchase/choice does not establish performer.'}
# Additional stale spans explicitly reviewed in selective updates. No blanket recency rule.
STALE={'E4.1':['250 lira'],'E4.2':['sarı'],'E4.3':['İlker'],'E4.4':['masadaydı'],'E4.5':['ezogelin'],'E4.6':['4'],'E4.7':["Kars"],'E4.8':['çay'],'E4.9':['20 lira'],'E4.10':['Tuna'],'E4.11':['siyah'],'E4.12':['9'],'E4.13':["Tuzla'da"],'E4.14':['bozuk para'],'E4.15':['Emre'],'E4.16':['30 santim'],'E4.17':['fizik'],'E4.18':['mavi'],'E4.19':['35 lira','65 lira'],'E4.20':['tabak'],'E4.21':["Beşiktaş'ta"],'E4.22':['ablam'],'E4.23':['maviydi'],'E4.24':['30 lira'],'E4.25':['balkonda'],'E4.26':['10 kalem'],'E4.27':['beyaz','bordo'],'E4.28':['ayran'],'E4.29':['pazartesi'],'E4.30':['elma','üzüm']}
# Held test invalidation annotations for diagnostics only.
STALE.update({'S21':['90 lira'],'S22':['mor'],'S23':['Taylan'],'S24':['bahçede'],'S25':['20'],'S26':['Tokat'],'S27':['gri','siyah'],'S28':['biber'],'S29':["11'de"],'S30':['incir'],'S32':['900 lira'],'S33':["Nevşehir'de"],'S35':['sarıydı','kırmızı'],'S37':['11 kilo'],'S39':['pense'],'S40':['kot'],'S42':['tuz'],'S43':['90 lira','35 lira'],'S44':['bej'],'S46':["Bolu'da"],'S48':['masada'],'S49':['80 lira'],'S50':['60 lira','80 lira'],'S52':['zümrüt yeşili'],'S54':['kavun'],'S56':['90 lira'],'S60':['defter']})
def canon(s):return norm(' '.join(tokens(s)))
def load_linguist():
 out=[]
 for line in (HERE/'linguist_source.txt').read_text().splitlines():
  if not line.startswith('* **') or '**Konuşma:**' not in line:continue
  head,conv,question,ans,src=line.split(' | ')
  rawid=re.search(r'\*\*([ES]\d+(?:\.\d+)?)',head)[1]
  conv=conv.split('**Konuşma:** ',1)[1];question=question.split('**Soru:** ',1)[1];desired=re.findall(r'`([^`]+)`',ans)
  source=re.findall(r'"([^"]+)"',src)
  # Only first required quotations are answer citations; later quotations explain language phenomena.
  source=source[:len(desired)]
  if rawid=='S50':source=source*2
  if rawid in PERM:source=[source[i] for i in PERM[rawid]]
  assert len(source)==len(desired),(rawid,source,desired)
  turns=[dict(role='user' if m[1]=='K' else 'assistant',text=m[2].strip()) for m in re.finditer(r'(?:^|\s)([KA]):\s*(.*?)(?=\s[KA]:\s|$)',conv)]
  turns.append(dict(role='user',text=question))
  w,sp,v=candidates(turns);end=len(w)-len(tokens(question))-1
  def indices(label):return [i for i,x in enumerate(v) if i and sp[i][1]<end and norm(x)==canon(label)]
  target=[]
  for j,label in enumerate(source):
   inds=indices(label)
   assert inds,(rawid,label,v)
   if (rawid,j) in OCC:inds=[inds[OCC[rawid,j]-1]]
   target.append(inds)
  old=[]
  if rawid.startswith('E3.'):
   m=re.search(r'\(Eski: ([^)]+)\)',src)
   if m:old=[x.strip() for x in m[1].split(',')]
  old+=STALE.get(rawid,[])
  # Match only explicitly annotated whole candidate spans. No heuristic stem matching.
  active={i for t in target for i in t};stale=sorted({i for a in old for i in indices(a)}-active)
  group=int(rawid[1]) if rawid.startswith('E') else (1 if int(rawid[1:])<=20 else 2 if int(rawid[1:])<=44 else 3)
  out.append(dict(id='L'+rawid,raw_id=rawid,turns=turns,answer=ans,source=src,source_labels=source,desired=desired,words=w,spans=sp,values=v,target=target,active_indices=sorted(active),stale_indices=stale,hold=HOLD.get(rawid),operand=False,world_knowledge=False,partial=group>=3,group=str(group),relation=group,needs_edit=any(canon(a)!=canon(b) for a,b in zip(source,desired))))
 assert len(out)==180 and len({r['id'] for r in out})==180
 return out

def stale_arrays(rows):
 a=np.zeros((len(rows),K),bool)
 for i,r in enumerate(rows):a[i,r['stale_indices']]=True
 return a

def measure_rows(rows,pred):
 # Copy-only output is independently scored against desired surface. Even source-perfect selection may fail here.
 result=[]
 for r,p in zip(rows,pred):
  assert r['id']==p['id']
  p=dict(p);p.update(desired=r['desired'],source_labels=r['source_labels'],needs_edit=r['needs_edit'],copy_exact=p['ended'] and list(map(norm,p['selected']))==list(map(canon,r['desired'])))
  p['source_correct']=p['correct'];result.append(p)
 def compact(rr):return dict(total=len(rr),source_correct=sum(x['source_correct'] for x in rr),copy_exact=sum(x['copy_exact'] for x in rr),ghost=sum(x['ghost'] for x in rr),ghost_total=sum(x['has_stale'] for x in rr))
 by={r['id']:r for r in result};pairs=[]
 for i in range(45,61,2):
  a,b='LS'+str(i),'LS'+str(i+1)
  if a in by and b in by:pairs.append(dict(ids=[a,b],both_correct=by[a]['source_correct'] and by[b]['source_correct']))
 return {**compact(result),'rows':result,'edit_needed':compact([x for x in result if x['needs_edit']]),'no_edit':compact([x for x in result if not x['needs_edit']]),'by_arity':{str(n):compact([x for x in result if x['required']==n]) for n in (1,2,3)},'contrastive_pairs':pairs,'pair_correct':sum(x['both_correct'] for x in pairs),'pair_total':len(pairs)}
if __name__=='__main__':
 rs=load_linguist();print('rows',len(rs));
 for r in rs:
  if any(len(x)>1 for x in r['target']):print(r['raw_id'],r['source_labels'],[(r['values'][j],r['spans'][j]) for t in r['target'] for j in t] )
 for split in ('LE','LS'):
  a=[r for r in rs if r['id'].startswith(split) and not r['hold']];print(split,len(a),'edit',sum(r['needs_edit'] for r in a),'stale',sum(bool(r['stale_indices']) for r in a))
