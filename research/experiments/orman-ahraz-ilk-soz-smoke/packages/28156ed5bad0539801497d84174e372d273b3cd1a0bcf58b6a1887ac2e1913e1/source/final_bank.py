import json,hashlib
from collections import Counter,defaultdict
from combine_bank import make as smoke,make_pairs,single,encode,decode,score
from retention_bank import make as prior
from extra import generate
from bank import call,harness
F={'+':['{a} sayısının üzerine {b} koyarsak kaç eder?','{a} ile {b} toplamı kaç yapıyor?','{b} ekle {a} sayısına.'], '-':['{a} sayısından {b} düşüp sonucu söyle.','{a} sayısı {b} eksilirse sonuç ne olur?','{b} çıkar {a} sayısından.'], '*':['{a} sayısını {b} ile çarpar mısın?','{a} sayısının {b} katı kaç yapıyor?','{a} çarpı {b} sonucunu söyle.'], '/':['{a} sayısını {b} eşit gruba böl.','{a} sayısını {b} ile bölerek sonucu bul.','{b} eşit gruba ayır {a} sayısını.']}
O=['{f} dosyasında bulunan yazıları çıkar.','{f} içindeki metni OCR ile al.','{f} dosyasını okuyup metne dönüştür.','{f} belgesindeki yazıları aktar.']
N=['Selam, bugün işler nasıl?','{a} sayısını hatırlıyorum.','{f} dosyasını daha önce açmıştım.','{f} dosyasını okumaya gerek yok.']
Q=['{a} sayısını neyle bölmem gerektiğini söylemedim.','{a} sayısına bir miktar ekle.','Bir görseli OCR ile tara.','Metni çıkar ama dosya henüz belli değil.']
def make():
 rows,meta=smoke(); b,_=prior(); fresh=generate('fusion_final',F,O,N,Q,list(range(3001,3999,3)),['karton','ekran','kagit','form'],20,3907)
 assert not {r['template'] for r in fresh if r['labels'][0]<2}&{r['template'] for rs in b.values() for r in rs if r['labels'][0]<2}
 rows.update(single_final=[single(r) for r in fresh],pair_final=make_pairs(fresh,96,3910,['Hemen ardından','Sonraki iş olarak','Bir de']))
 seen=set()
 for k,rs in rows.items():
  assert not seen.intersection(r['text'] for r in rs) and len({r['text'] for r in rs})==len(rs);seen.update(r['text'] for r in rs);encode(rs)
  assert score(rs,[r['labels'] for r in rs])['accuracy']==1
  for r in rs:
   for a in decode(r['words'],r['labels']):
    if a[0]=='calculate':harness(a[1])
  meta[k]={'rows':len(rs),'kinds':dict(Counter(r['kind'] for r in rs)),'sha256':hashlib.sha256(json.dumps(rs,sort_keys=True,ensure_ascii=False).encode()).hexdigest()}
 return rows,meta

def detailed(rows,pred):
 result=score(rows,pred); groups=defaultdict(Counter)
 for r,p in zip(rows,pred):
  y=r['labels']; p=list(map(int,p)); gold=decode(r['words'],y); got=decode(r['words'],p)
  a=call(r['words'],p[:5]); b=call(r['words'],p[5:]); n=sum(p[i]<2 for i in (0,5)); expected=sum(y[i]<2 for i in (0,5));
  for key in ('all',r['kind'] if r['kind']!='single' else ('calculate','ocr','none','clarify')[y[0]]):
   z=groups[key]; z['total']+=1;z['first_slot_correct']+=int(a==gold[0]);z['second_slot_correct']+=int(b==(gold[1] if len(gold)==2 else ('none',)));z['extra_tool_intent']+=int(n>expected);z['missing_tool_intent']+=int(n<expected);z['invalid_sequence']+=int(got is None);z['second_stop']+=int(p[5]==2);z['first_intent_correct']+=int(p[0]==y[0]);z['second_intent_correct']+=int(p[5]==y[5]);z['exact']+=int(got==gold)
 result['slot_diagnostics']={k:dict(v) for k,v in groups.items()};return result
if __name__=='__main__':
 r,m=make(); print(json.dumps(m,ensure_ascii=False,indent=2));
 for rs in r.values():
  d=detailed(rs,[r['labels'] for r in rs]);assert d['slot_diagnostics']['all']['exact']==len(rs) and d['slot_diagnostics']['all']['extra_tool_intent']==0
