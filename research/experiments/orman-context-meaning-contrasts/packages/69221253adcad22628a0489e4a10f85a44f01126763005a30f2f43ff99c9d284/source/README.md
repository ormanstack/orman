# Anlamın Karşıtları
Orman Research 0.9.19+ · Labs → Import → Start. Core değişmez. Anlamın Boyutları raporundan 5 ölçülmüş bulgu dahil 101 Discoveries; yeni bulgular ELI5 alanlarını taşır.

ELI5: Öğrenci tanıdık biçimdeki toplu sorularda doğru bilgileri seçmeye başladı. Şimdi aynı konuşmada “yalnızca çantanın fiyatı” ve “çanta hariç fiyatları” gibi ters kapsamları öğrenebilir mi? Öğrenciye sabit Türkçe kuralı, ilişki kimliği veya hedef sayısı verilmez.

12 koşu = 4 kol × 3 seed. 2700 öğrenme + 1350 replay, her seed için ortak 3×480 atomik ön eğitim, batch 8. Toplam 423360 gerçek örnek gösterimi. Yaklaşık 25–40 dk; MLX gerçek süre değişebilir.
- L: önceki yerel kaynak × havuzlanmış soru başlığı (kontrol).
- LC: L + eşli margin karşıt kaybı.
- A: L + her kaynak konumunun soru kelimelerine öğrenilmiş çapraz dikkat ve bağlamsal değerleri kullanarak ek seçim skoru üretmesi.
- AC: A + aynı eşli kayıp.
Tüm kollar aynı parametre şekilleri, başlangıç, paired batch, replay ve örnek sayısı; aktif hesap eşit değildir. A, ayrı bir nesne-özellik tablosu değildir; yeni ek başlık yalnızca A/AC'de aktiftir. Sıralı kaynak ankrajı ve ortak okuma aynıdır.

480 eğitim dünyası, 960 sentetik soru; 240 eski toplu ilişki dünyası ve 240 yeni seçici dünya. Yeni çiftlerde 'yalnızca', 'hariç' veya grup isteği, 1–2 cevap; aynı dünya farklı soru. 277 eski insan eğitim örneği, en çok iki cevap; eğitim bankası doğal Türkçe iddiası taşımaz. Önceki 2688 kontrol sorusu yeni seed ile, ayrıca 1280 yeni seçici soru = 3968 sentetik sınav/koşu. 1,2,3,5,9 dışlama hedefi; yalnızca bir hedef; görülmemiş kelimeler, görülmemiş söylenişler, aynı dünyadaki iki karşıt sorunun ortak başarısı. Açık/örtük sentetik ilişki metinleri; tek özellikli yeni seçici dünya. Eski çoklu özellik ve toplu ilişki testleri ayrı. Her dünya ayrık. Sınav anında altın kapsam yok; oracle sadece tanı amacıyla. Kaynak sırası esas; soru sırasının serbest değişimi, olumsuzluk, belirtilmemiş bilgi, yeni güncelleme ve gerçek Türkçe ek mekanizması bu deneyde yok. Dışlama tek adlandırılmış nesneyle sınırlı. Reused human exams diagnostic, not fresh holdout. Equal examples, not equal active compute.

Rapor: exact ordered source accuracy, scope micro F1, oracle read, paired joint, count histogram, atomic retention. Core main report: orman-context-meaning-contrasts.json; independent block JSON/log under contrasts-blocks/<run-id>/. Checkpoint after each run, not weight checkpoint. MLX not available in packaging environment.
