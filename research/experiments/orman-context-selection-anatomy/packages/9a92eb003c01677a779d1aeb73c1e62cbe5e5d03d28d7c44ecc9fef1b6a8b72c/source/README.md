# Seçimin Anatomisi
Orman Research 0.9.19 / Lab API1. Core güncellemesi gerekmez. Önceki Anlam Köprüsü insan kaynakları ve etiketi değişmeden korunur. 117 eğitim, 3 tutulan belirsiz satır, 60 eski köprü teşhis sorusu, 32 eski doğal teşhis; bu sınavlar artık bağımsız doğrulama değildir. Doğal cevap üretimi veya araç çalıştırma değil, sıralı kaynak span seçimi. 3 seed × 4 kol; aynı karışık 117 ders örnekleme sırası, aynı atomik ön eğitim (seed başına bir kez) ve aynı replay. Önceki M kolunun mimarisi kontrol olarak korunur.

- M: mevcut 4 paralel slot + STOP.
- Q: her slotun sorgusu son sorunun sözcük temsilleri üzerinde ayrı soft attention ile güncellenir; STOP da bağlamı görür. Yeni ağırlık yok.
- R: önceki slotların kendi tahmin dağılımlarından alınan yumuşak span-key temsili öğrenilebilir feedback dönüşümü ile biriktirilir. STOP sıfır katkı; altın seçim veya teacher forcing yok. Ek 2304 parametre.
- A: Q+R. R ve A ek ağırlıkları aynı başlangıçta. Ortak ağırlıklar byte hash ile eşleştirilir. Bütün adaylar ve loss öncekiyle aynı; soru içinden seçimler de ayrıca ölçülür. Tekrar seçimi yasaklayan kural yok.

720 doğal adım +360 atomik replay, batch8, ortak 3×480 atomik pretrain. 12 koşu, 138240 gerçek örnek gösterimi (241920 mantıksal), eşit örnek bütçesi; eşit FLOP değil. 180/360/540/720 adım eski 32 + atomik ölçüm; köprü 60 yalnız final. Eğitim recall final. Teşhis: doğru adet, aynı span / aynı metin tekrarı, soru içinden span, top5 doğru slot kapsaması, altın adet oracle (yalnız değerlendirmede ilk n slotun STOP dışı argmax'ı; modelin ileri geçişi tekrar çalıştırılmaz). Oracle model başarısı sayılmaz. Yeni mekanizmalar başarı garantisi değil; üç seed ile sonuçların yönü ve büyüklüğü ölçülür. Başarılı olursa yeni bağımsız insan kaynaklı doğrulama gerekir.

Çalıştırma: Labs → Import → Start. Rapor `orman-context-selection-anatomy.json` (Export ile ZIP). Python unittest, kaynak derleme ve gerçek Core import/load kontrolleri yapılabilir. MLX testi Apple Silicon gerektirir.
