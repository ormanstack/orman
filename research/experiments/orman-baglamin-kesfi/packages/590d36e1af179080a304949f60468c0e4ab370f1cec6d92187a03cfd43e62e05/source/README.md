# Bağlamın Keşfi Vardiyası

## Merakımız
Bir ilişki her bağlamda geçerli değil. Bağlam kategorileri verilmeden, anonim gözlem özelliklerinin hangilerinin görevleri değiştirdiği öğrenilebilir mi? Öğrenilmiş ayrımı yeni ifadelerde kullanmak ve hatalı tahminleri düzeltmek mümkün mü?

## Deney
192 seed × 8 senaryo = 1.536 dünya; her dünyada 12 yöntem, 64 hedef görev tahmini ve 96 ilişki tahmini/yöntem. 18.432 yöntem sınavı. Aynı seed farklı senaryoları eşleştirmek için kullanılır, senaryolar bağımsız örneklem olarak havuzlanmaz. Dört anonim ikili gözlem özelliği, 16 bağlam, 6 görev, 12 çapa ifadesi ve 16 hedef ifade. Çapa ve hedef ifadeler ayrıdır. Hedef bağlamlar her dünyada 8 öğrenme, 4 soru, 4 test olarak ayrılır. Hedef test etiketleri öğreniciye verilmez; soru politikaları hedef bağlamların gözlem özelliklerini bilir. Doğrudan soru yanıtları yalnız soru havuzunda mevcuttur. Hedef ifadelerde öğrenme örneği sayısı ve soru bütçesi kollar arasında sabit.

### Zincir
1. Çapa ifadelerinden hangi anonim özelliklerin ortak görev ayrımlarını açıkladığını 22 aday bölümleme üzerinde marjinal olabilirlik ile öğren. Alternatif açıklamaları ağırlıklı olarak koru.
2. Çapadan öğrenilen model ağırlıklarını yeni ifadelerde kullan. Ham Hamming yakınlığı, her bağlamı ayrı tutma, hepsini birleştirme, tek en iyi bölümleme, eşit önsel, karıştırılmış bölümleme ve doğru bölümleme teşhisi ile karşılaştır. Aynı ifadelerin görev eşdeğerliğini yalnız aynı hedef bağlamda tahmin et.
3. Her hedef ifade için 2 soru: rastgele, soru entropisi, hedef tahminlerde beklenen entropi azalması ve aktarımsız ek gözlem. Hedefli yöntem aday cevabın olasılıklarını hesaplar; henüz seçilmemiş gerçek cevapları kullanmaz. Öncesi/sonrası yanlış→doğru ve doğru→yanlış sayılır.

### Koşullar
Tek özellik; iki özellik birleşimi; XOR; az gözlem; gürültü; ilk üç yanıltıcı gözlem; ifade düzeyinde istisnalar; aday aile dışında rastgele bölümleme. Son koşulda gerçek model aday bankasında yoktur; bu koşul özellikle aşırı güveni sınamak içindir.

## Önceden belirlenen ana karşılaştırmalar
- Tek özellik ve XOR: öğrenilmiş bölümleme / ham yakınlık, görev doğruluğu.
- İki özellik: öğrenilmiş / karıştırılmış bölümleme, görev doğruluğu.
- Yanıltıcı gözlem: hedefli soru / rastgele soru, görev doğruluğu.
- Az gözlem: hedefli soru / entropi sorusu, görev doğruluğu.
- İstisna: öğrenilmiş / bağlamsız, dengeli ilişki doğruluğu.

Her karşılaştırmada eşli seed farkı, 4.000 bootstrap örneğiyle %95 aralık; önceden belirlenen pratik eşik +3 yüzde puanı ve aralık altı >0. Diğer karşılaştırmalar keşifsel. Çoklu sınama düzeltmesi yoktur. İlişki testinde pozitif/negatif sayıları ayrı; iki sınıfı da içeren seed'ler eşli dengeli doğruluğa alınır. Rapor bütün tahmin olasılıklarını, test gerçeklerini, soru yanıtlarını, bağlam ağırlıklarını, seed'leri ve özetleri tutar. Ham kayıtlar kaynak kod ve seed ile yeniden üretilebilir. Brier görev güveni için ikili doğru/yanlış kalibrasyon skoru; ilişki için eşdeğerlik olasılığının skoru.

## Sınırlar
Doğal Türkçe değil. Gözlem özellikleri, görev kimlikleri ve aday görev listeleri hazır; bağlam kategorileri gizli. Aday bölümleme ailesi elle tanımlı; bağımsız yeni işlem keşfi değil. Soru adayları ve öğretmen cevapları sentetik. Hedefli yöntem test bağlamlarının etiketsiz özelliklerini bilir. Aday sınıf dışı dünyalarda model yanlı olabilir. İlişki olasılığı marjinal tahminlerin çarpımına dayanır; bağımsızlık yaklaşımıdır. Doğru bölümleme kolu üst sınır teşhisi, istisna durumlarında kusursuz değil. Öğrenici hiçbir gerçek Collect, Pool veya Brain verisini okumaz.

## Çalıştırma
Python + NumPy. `python -B run.py --self-test` (16 küçük dünya). `python -B run.py fresh --steps 3 --output report.json` (tam vardiya). Orman 0.9.43 Lab API 1.
