"""New human bank; source selection only. Preserve original text and excluded rows."""
import re
from pathlib import Path
from probe_bank import candidates,tokens,norm
HERE=Path(__file__).parent
MARK=r'(?:E\d\.\d+|S\d+)[^|]{0,100}\| Konuşma: '
PAT=re.compile(r'(?P<id>E\d\.\d+|S\d+)(?P<head>[^|]{0,100})\| Konuşma: (?P<conv>.*?) \| (?:Soru|İstek): (?P<q>.*?) \| Beklenen Değerler(?: \(\d+\))?: (?P<ans>.*?) \| Kaynak: (?P<src>.*?)(?='+MARK+r'|BÖLÜM 3:|Kritik Deneysel İpucu:|$)',re.S)
MANUAL={
'E4.3':'yüzme|koşu|dinlenme|bisiklet|tenis',
'E4.6':'masada|kutuda|çantada|çekmecede|rafta|dolapta|kolide|klasörde|sehpada|kitaplıkta',
'E4.7':"Bolu'da|Sinop'ta|Erzurum'a|Van'da|İzmir'de|Aydın'da|Muğla'da|Bursa'da|Konya'da|Sivas'ta",
'E4.8':'10|35 lira|5|15|20 lira|50|12|14|40 lira|25 lira',
'S18':'Amasya|Tokat|Sivas|Erzincan|Kars',
'S22':'Taylan|Feride|Kumru|Oktay|Defne|Levent|İnci|Tarık|Meltem|Cihan',
'S23':'beyaz|gümüş rengi|lacivert|gri|siyah|füme|kahve|bej|yeşil|turuncu',
'S24':'sepete|tabağa|kaseye|tezgahta|derin dondurucuya|süzgeçte|tepside|balkona|bahçeye|masaya',
'S25':'8|14|28 lira|18|35 liraya|65|22|38|11|19 lira'}
HOLD={'E2.6':'Location attachment ambiguous (chairs or table).','E5.3':'Suitability of green does not entail actual final color.','S7':'Order of two entities × two attributes ambiguous.','E4.1':'Dinner prepared, not explicitly eaten.','E3.3':'Prices stated; payment not explicit.','E5.6':'Speaker paid; question changes person, acceptable conversationally but held for strict source.'}
def canon(s):return norm(' '.join(tokens(s)))
def load_multi():
 text=(HERE/'linguist_multi_source.txt').read_text();out=[]
 for m in PAT.finditer(text):
  id=m['id'];desired=[s.strip() for s in m['ans'].split(',')];source=MANUAL[id].split('|') if id in MANUAL else re.findall(r'"([^"]+)"',m['src'])[:len(desired)]
  turns=[dict(role='user' if x[1]=='K' else 'assistant',text=x[2].strip()) for x in re.finditer(r'(?:^|\s)([KA]):\s*(.*?)(?=\s[KA]:\s|$)',m['conv'])];turns.append(dict(role='user',text=m['q']))
  r=dict(id='N'+id,raw_id=id,turns=turns,desired=desired,source_labels=source,source=m['src'],hold=HOLD.get(id),group=id.split('.')[0] if id.startswith('E') else ('S1-8' if int(id[1:])<=8 else 'S9-16' if int(id[1:])<=16 else 'S17-25'),operand=False,world_knowledge=False,partial=False,relation=None,stale_indices=[])
  try:
   w,sp,v=candidates(turns);end=len(w)-len(tokens(m['q']))-1
   target=[[i for i,s in enumerate(v) if i and sp[i][1]<end and norm(s)==canon(label)] for label in source]
   if len(target)!=len(desired) or not all(target):raise ValueError('Unresolved source labels '+repr([(a,t) for a,t in zip(source,target) if not t]))
   # Distinct source provenance for repeated equal values if the author specified separate forms.
   r.update(words=w,spans=sp,values=v,target=target,active_indices=sorted({i for t in target for i in t}))
  except ValueError as e:r['hold']=r['hold'] or str(e)[:180]
  out.append(r)
 assert len(out)==57 and sum(r['raw_id'].startswith('E') for r in out)==32,[(r['id']) for r in out]
 return out
if __name__=='__main__':
 rs=load_multi()
 for r in rs:
  if r['hold']:print(r['id'],r['hold'])
 for s in ('NE','NS'):
  rr=[r for r in rs if r['id'].startswith(s) and not r['hold']];print(s,len(rr),[(r['id'],len(r['target'])) for r in rr])
