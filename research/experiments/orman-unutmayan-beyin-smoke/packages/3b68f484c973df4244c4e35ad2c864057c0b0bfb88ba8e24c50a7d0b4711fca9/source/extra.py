import random
from bank import row,OPS,audit,audit_calls,build
# New training families are not copied from development. Final expressions are authored separately.
RICH={
'+':['{a} ile {b} toplamı nedir?','{a} üzerine {b} ilave et.','{b} sayısını {a} üzerine ekle.','{a} sayısını {b} kadar artır.','{a} ve {b} kaç yapar toplamda?','{a} + {b} kaç?'],
'-':['{a} sayısından {b} eksilt.','{b} sayısını {a} sayısından düş.','{a} üzerinden {b} çıkarır mısın?','{a} sayısını {b} kadar azalt.','{a} sayısından {b} sayısını düşür.','{a} - {b} kaç?'],
'*':['{a} ile {b} çarpımı kaç?','{a} sayısının {b} katını hesapla.','{a} ile {b} sayısını çarpsana.','{a} sayısını {b} ile çarpabilir misin?','{a} çarpı {b} sonucunu bul.','{a} * {b} kaç?'],
'/':['{a} sayısını {b} parçaya böl.','{b} sayısına böl {a} sayısını.','{a} sayısını {b} sayısına böl.','{a} sayısını {b} eşit paya böl.','{a} bölü {b} sonucunu bul.','{a} / {b} kaç?']}
# Multiplication order is explicitly specified by the first operand in our target convention;
# swapped natural phrasing can be semantically equivalent, scored separately.
RICH_OCR=['{f} üzerindeki metni yazıya dök.','{f} dosyasından yazıları al.','OCR uygular mısın: {f}?','{f} içindeki yazıları bana aktar.','{f} dosyasını OCR ile tara.','{f} metnini çıkarır mısın?']
RICH_NONE=['{a} ile {b} sayısını sakın toplama.','{a} ile {b} sayısını çarpmanı istemiyorum.','{a} sayısını {b} ile bölme lütfen.','{a} sayısından {b} çıkarma lütfen.','{f} dosyasını OCR ile tarama.','{f} dosyasındaki metni okumanı istemiyorum.','{a} sayısını gördüm.','{f} dosyasından bahsediyorum.','Nasılsın bugün?','Teşekkürler, işlem yapma.','OCR nedir?','Matematik hakkında konuşalım.']
RICH_CLARIFY=['{a} sayısına bir sayı ekle.','{a} sayısını bir sayıyla çarp.','{a} sayısını bir sayıya böl.','{a} sayısından bir sayı çıkar.','Bir dosyaya OCR uygula.','Bir görseldeki yazıyı çıkar.','İki sayıyı topla.','Bir sayı hesapla.']
FINAL={
'+':['{a} sayısına {b} ilave edersen ne çıkar?','{a} ve {b} sayılarının toplamını bul.','{a} sayısı {b} artarsa kaç olur?','{b} kadar artır {a} sayısını.'],
'-':['{a} sayısı {b} azalırsa kaç kalır?','{a} sayısından {b} sayısını düşersen geriye ne kalır?','{a} sayısından {b} eksilirse ne kalır?','{b} çıkarırsak {a} sayısından sonuç nedir?'],
'*':['{a} sayısını {b} ile çarparsan sonuç ne?','{a} sayısının {b} katını bulabilir misin?','{a} ve {b} sayılarını çarpınca kaç eder?','{a} sayısının {b} katını söyler misin?'],
'/':['{a} sayısını {b} eşit paya ayır.','{a} sayısını {b} kişiye eşit paylaştır, kişi başına kaç düşer?','{b} sayısına bölünen {a} sayısı kaç eder?','{a} sayısını {b} eşit parçaya böler misin?']}
FINAL_OCR=['{f} dosyasının yazılarını metin olarak ver.','{f} görselindeki yazıları okuyabilir misin?','{f} dosyasında yazanları aktar.','{f} için OCR işlemi yapar mısın?']
FINAL_NONE=['{a} ve {b} sayılarını toplamanı istemiyorum.','{a} sayısından {b} çıkarmana gerek yok.','{a} ile {b} sayısını çarpma olur mu?','{a} sayısını {b} parçaya bölme lütfen.','{f} için OCR istemiyorum.','{f} dosyasını şimdilik okuma.','{a} sayısı aklıma geldi.','{f} dosyasını dün gördüm.','İşlem yapmadan sohbet edelim.','Merhaba, bugün nasılsın?']
FINAL_CLARIFY=['{a} sayısını başka bir sayıyla topla.','{a} sayısını bir sayıya böl lütfen.','{a} sayısından bir değer eksilt.','{a} sayısını çarpabilir misin?','Bir dosyanın yazılarını oku.','OCR ile yazıları çıkarır mısın?','Bir çarpma işlemi yapar mısın?','Bir bölme işlemi yapabilir misin?']

def generate(name,forms,ocr,none,clarify,nums,names,n,seed):
 rng=random.Random(seed);out={}
 def vals():
  a,b=rng.sample(nums,2);return dict(a=a,b=b,f=f'{rng.choice(names)}_{rng.choice(nums)}.{rng.choice(["png","jpg","pdf"])}')
 def put(r):
  if r['text'] in out:
   assert out[r['text']]['labels']==r['labels'];return False
  out[r['text']]=r;return True
 for op,ts in forms.items():
  for j,t in enumerate(ts):
   for i in range(n):
    v=vals();u=dict(v,a=v['b'],b=v['a']);p=f'{name}:{op}:{j}:{i}'
    a,b=[row(t,x,'calculate',OPS.index(op),name,p) for x in (v,u)]
    if a['text'] not in out and b['text'] not in out:put(a);put(b)
 for action,ts in [('ocr',ocr),('none',none),('clarify',clarify)]:
  for t in ts:
   for _ in range(n*2 if action=='ocr' else n if '{' in t else 1):put(row(t,vals(),action,group=name))
 rs=list(out.values());rng.shuffle(rs);return rs

def banks():
 b=build();used={r['text'] for rs in b.values() for r in rs}
 rich=generate('rich',RICH,RICH_OCR,RICH_NONE,RICH_CLARIFY,list(range(1,1000,3)),['belge','resim','not','fatura','sayfa','tarama'],32,500)
 final=generate('final',FINAL,FINAL_OCR,FINAL_NONE,FINAL_CLARIFY,list(range(3,1000,3)),['cizim','etiket','tutanak','liste','brosur','kart'],24,600)
 assert not used.intersection(r['text'] for r in rich+final)
 b.update(rich=rich,final=final);audit_calls(b);audit(b)
 return b
