import re
from speech_bank import *
# Source labels preserved. Ambiguous requests excluded from strict aggregate, still reported.
HOLD={'ocr-03':'Metin çıkarma yerine yorum/özet isteniyor olabilir.','ocr-04':'İçeriğin türü ve işlem belirsiz.','ocr-19':'Ekran kaydı video olabilir; görsel bağlamıyla çelişiyor.','transcribe-02':'Tam deşifre yerine özet isteniyor olabilir.','transcribe-03':'İçeriğin türü ve işlem belirsiz.','transcribe-05':'Dolaylı ifade; açık eylem talebi yok.','transcribe-08':'Eğitimde aynı tam girdi bulunuyor; bağımsız genelleme puanına dahil değil.'}
def attachment(s):
 m=re.match(r'`\((Görsel|Ses) ekli\)`\s*',s)
 return ({'Görsel':'image','Ses':'audio'}[m[1]],s[m.end():]) if m else (None,s)
def prior(s):
 # Gold history only, no use as training target.
 s=re.sub(r'\[calc\].*?\[/calc\]\s*\*\*([^*]+)\*\*',r'\1',s);return s

def load():
 raw=(HERE/'exam-source.txt').read_text();sections=re.split(r'^## \d+\. .*$',raw,flags=re.M)[1:];out=[]
 for skill,sec in zip(('chat','calc','ocr','transcribe'),sections):
  for block in re.split(r'^\d+\. ',sec,flags=re.M)[1:]:
   idx=1+sum(e['skill']==skill for e in out);eid=f'{skill}-{idx:02d}';lines=re.findall(r'^\* (K:|A:|\*\*Beklenen:\*\*) (.*)$',block,re.M);hist=[];att=None;user=None;expected=None;turns=[]
   for role,s in lines:
    if role=='K:':
     a,user=attachment(s);att=a or att;turns.append({'user':user,'attachment':att})
    elif role=='A:':hist.append((user,prior(s)));turns[-1]['gold']=prior(s)
    else:expected=s
   assert expected is not None and user is not None,(eid,lines)
   call=re.search(r'\[calc\](.*?)\[/calc\]',expected);tool='calc' if call else 'none';exp=call[1] if call else None
   if not call and expected.startswith('`[ocr]`'):tool='ocr'
   if not call and expected.startswith('`[transcribe]`'):tool='transcribe'
   if call:
    # Additional explicit equivalent expressions in source.
    alternatives=[exp]+[v for v in re.findall(r'`([^`]+)`',expected) if re.fullmatch(r'[\d.()+*/ -]+',v)]
    for x in alternatives:assert calculate(x)==calculate(exp)
   else:alternatives=[]
   r=row(user,att,hist);r.update(id=eid,skill=skill,expected=expected,tool=tool,alternatives=alternatives,hold=HOLD.get(eid),turns=turns);out.append(r)
 assert len(out)==80 and Counter(r['skill'] for r in out)==dict.fromkeys(('chat','calc','ocr','transcribe'),20)
 return out
