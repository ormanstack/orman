"""New wording, same event families, not used in training or development."""
from speech_bank import *

def new_banks():
 sets={s:[] for s in 'ABC'};rng=random.Random(91827)
 for i in range(120):
  kind=i%10;old=make_episode('final',41000+i,kind,rng)['A'];r0,r1=old
  nums=lambda r:list(map(int,re.findall(r'\d+',r['expression'] or '')))
  a=nums(r0);b=nums(r1)
  if kind==0:
   x,y=a;v=b[0];forms=[(f'{x} liralık üründen {y} adet alınırsa toplam kaç lira ödenir?',f'{v} liralık toplamdan yüzde 10 indirim yapıldığında ödenecek tutar nedir?'),(f'{y} tane alacağım, tanesi {x} lira. Kaça gelir?',f'{v} liraya yüzde 10 indirim var, kaç öderim?'),(f'{y} tane alacağım, tanesi {x} lira. Kaça gelir?','İndirim de varmış yüzde 10, kaça gelir o zaman?')]
  elif kind==1:
   x,y=a;z=b[1];forms=[(f'{y} kişi {x} liralık hesabı paylaşacak. Her birine ne kadar düşer?',f'{x} liralık hesap {z} kişi arasında paylaşılırsa kişi başına kaç lira düşer?'),(f'{y} kişiyiz, {x} lira ödeyeceğiz. Bana ne düşüyor?',f'{x} lirayı {z} kişi ödeyeceğiz, bana kaç düşüyor?'),(f'{y} kişiyiz, {x} lira ödeyeceğiz. Bana ne düşüyor?',f'Bir dakika, {z} kişiyiz aslında.')]
  elif kind==2:
   x,y,z=a;v,w=b;forms=[(f'{x}, {y}, {z} değerlerini bir araya getirip toplamını hesapla.',f'{v} ile {w} toplamı nedir?'),(f'{x} var, {y} var, {z} da var. Toplam kaç?',f'{v} üzerine {w} daha eklersek kaç olur?'),(f'{x} var, {y} var, {z} da var. Toplam kaç?',f'{w} daha varmış, onu da ekle.')]
  elif kind==3:
   x,y=a;v=b[0];forms=[(f'{x} liralık bütçeden {y} lira harcanırsa geriye ne kadar para kalır?',f'{v} liranın iki eşit parçasından biri kaç liradır?'),(f'{x} vardı cebimde, {y} gitti. Ne kadar var şimdi?',f'{v} lirayı ikiye bölsek kaç eder?'),(f'{x} vardı cebimde, {y} gitti. Ne kadar var şimdi?','Peki yarısı ne ediyor?')]
  elif kind==4:
   x=a[0];v=b[1];forms=[(f'{x} liralık tutar için yüzde 18 oranında vergi tutarını bul.',f'{x} liralık ana tutara {v} liralık vergiyi ekle.'),(f'{x} liraya %18 KDV ne kadar gelir?',f'{x} lira artı {v} lira vergi, kaç eder?'),(f'{x} liraya %18 KDV ne kadar gelir?','Vergisiyle beraber kaç lira oluyor?')]
  elif kind==5: forms=[('Eklenen görüntüdeki metni çıkarabilir misin?','Teşekkürler.'),('Resmin yazısını alabilir miyiz?','Eyvallah.'),('Resmin yazısını alabilir miyiz?','Eyvallah.')]
  elif kind==6: forms=[('Ekli ses dosyasını metin olarak aktar.','Yeni eklenen kaydın deşifresini yap.'),('Bu kaydı dinleyemiyorum, yazısı lazım.','Yeni attığım kaydı da metne çevir.'),('Bu kaydı dinleyemiyorum, yazısı lazım.','Yeni attığımı da.')]
  elif kind==7:
   x,y=a if a else b;forms=[('İyi günler.',f'{x} liralık aylık ödemenin {y} aylık toplamı nedir?'),('Selamlar.',f'Ayda {x} gidiyor, {y} ayda ne gider?'),('Selamlar.',f'Ayda {x} gidiyor, {y} ayda ne gider?')]
  elif kind==8: forms=[('Görseli metne dönüştür.','Eklediğim görüntünün yazılarını çıkar.'),('Resmin yazısını al.','Şimdi attığım resmin yazısını al.'),('Resmin yazısını al.','Şimdi attım.')]
  else: forms=[('Teşekkürler.','İşlemden vazgeçtim.'),('Çok sağ ol.','Neyse, gerek yok.'),('Çok sağ ol.','Neyse, gerek yok.')]
  for s,us in zip('ABC',forms):
   hist=[]
   for j,(r,u) in enumerate(zip(old,us)):
    q=row(u,r['inventory'],hist if s=='C' else [],r['kind'],r['expression'], r['visible'].replace(r['value'],'@',1) if r['kind']=='calc' else r['visible'],{},f'new:{i}',j,s);q['wording']='new_family_wording';sets[s].append(q);hist.append((u,q['visible']))
 return {'new_'+s:rs for s,rs in sets.items()}
