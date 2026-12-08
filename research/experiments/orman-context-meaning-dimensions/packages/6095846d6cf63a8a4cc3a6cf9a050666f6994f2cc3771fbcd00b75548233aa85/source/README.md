# Anlamın Boyutları
Orman Research 0.9.19 · Labs → Import → Start. Core değişmez. Anlamın Kapsamı raporundan 4 ölçülmüş bulgu dahil 96 Discoveries.

Önceki Q kolu fresh 10: 185/192; fresh 1–5: 0/768, oracle 762/768. PAIR aynı konuşmadaki soruları aynı mini-batch içinde eşlemiyordu. Bu Lab dilbilimcinin faktörlü seçim ve karşıt kayıp hipotezlerini 2×2 olarak sınar.

12 koşu = 4 kol × 3 seed. 2700 öğrenme + 1350 replay, her seed için ortak 3×480 atomik ön eğitim, batch 8. Toplam 423360 gerçek örnek gösterimi. Yaklaşık 20–35 dk (son deney 17:46; yeni sınav bankası ve ek hesaplama nedeniyle süre değişebilir).

- Q: önceki soru etkileşimli seçim başlığı; yeni ortak veri ve eşli batch.
- L: kaynak için kelime konumundan arındırılmış yerel karakter temsilleri ±2 öğrenilen pencere, soru için öğrenilen ağırlıklı havuz, çarpım etkileşimi. Soru kelimelerinin seçiminde Q başlığı korunur, okuma başlığı aynı.
- QC: Q + aynı konuşmadaki farklı hedefler için margin karşıt kaybı.
- LC: L + aynı karşıt kayıp.

Her sentetik batch dört aynı-bağlam soru çifti içerir; iki sorunun hedefleri farklı (1 ve 2). İnsan batch'lerinde karşıt kayıp maskelenir. Dört kol aynı başlangıç, veri, örnek sırası, replay ve parametre şekillerine sahiptir; aktif hesaplama farklıdır. Altın hedef sayısı veya ilişki kimliği olağan çıkarımda verilmez.

960 sentetik eğitim sorusu, 480 dünya (240 örtük, 240 açık ilişki metni; açık dünyaların 120'sinde bir nesne iki özellik taşır). 277 eski doğal eğitim örneği aynı, en fazla iki hedefli. 2688 bağımsız sentetik sınav sorusu/kol: dört eski tür örtük sınav (fresh,new_words,new_syntax,both; yeni dünyalar), açık ilişkili fresh ve yeni kelime sınavları (1,2,3,5,10 hedef), üç aynı dünya karşıt bankası (contrast, explicit_contrast, multi_property; 1,2,3,4 hedef). Multi_property 5 nesne × 2 farklı ilişki. Açık ilişki metninde 'Çanta fiyat 21' gibi sentetik ifadeler var, yapılandırılmış ilişki etiketi çıkarım girdisi değildir. Bu bankalar doğal Türkçe değildir. Eski doğal sınavlar tekrar kullanılan tanı bankalarıdır.

Rapor: kapsam TP/FP/FN, mikro F1 (seçilen kaynak ankrajları), tam sıralı kaynak seçimi, doğru ankrajla oracle okuma, oracle tekil soru ve dört karşıt sorunun birlikte doğruluğu, cevap sayısı, eski atomik beceriler. F1 kaynak ankrajlarıdır, ayrı bir öğrenilmiş nesne-özellik tablosu değildir. Tekil oracle açık özellik sorularında soru ankrajı kullanır; bu da tanısaldır. Sonraki araştırmalar: eksik bilgi, dışlama, olumsuzluk, gerçek Türkçe alt-sözcükler ve karışık sıralı nesne-özellik soruları; bu labda uygulanmadı. Dilbilimci yeni notunun özgün metni korunur; tek doğal örnek bankaya karıştırılmadı.

Core ana raporu: orman-context-meaning-dimensions.json. Ayrı JSON ve log: dimensions-blocks/<run-id>/. Koşu tamamlandıkça rapor yenilenir; ağırlık checkpoint'i değildir. MLX burada çalıştırılamadı.
