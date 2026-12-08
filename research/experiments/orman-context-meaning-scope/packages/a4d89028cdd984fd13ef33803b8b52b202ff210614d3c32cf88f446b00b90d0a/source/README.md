# Anlamın Kapsamı
Orman Research 0.9.19 · Labs → Import → Start. Core değişmez. Gece vardiyası raporundaki 7 yeni ölçülmüş bulgu dahil toplam 92 Discoveries.

Gece vardiyasında grup okuyucusu doğru kaynak ankrajları verildiğinde 1/2/3/5 hedefte 766/768 doğruydu, fakat kendi seçimiyle 0/768; 10 hedefte 140/192. Bu Lab kapsam seçimini araştırır.

12 koşu: 4 kol × seed 42,43,44. 2.700 öğrenme + 1.350 replay adımı/kol, 480 × 3 atomik ön eğitim adımı/seed (ortak), batch 8. Gerçek toplam 423.360 örnek gösterimi. Gece hızından yaklaşık 20–35 dakika; donanım ve yeni yöntemlere göre değişir.

B: eski B başlığı (aynı parametre yapısında ek kapsam katmanı etkisiz). Q: sorunun öğrenilmiş havuz temsili ile her kelimenin etkileşimini doğrudan hedef başlığına ekler. U: Q ile aynı, yalnız dengeli pozitif/negatif kayıp yerine her kelime eşit ağırlıklı BCE. PAIR: Q ile aynı, aynı dünyaya iki farklı soru sorulan eğitim bankası; B/Q/U ile aynı ilişki-adedi dağılımı ve aynı ilk soru; ikinci soru PAIR'da aynı dünyadan, diğerlerinde ayrı dünyadan. PAIR eğitiminde bağlam tekrarı ve eşleştirme birlikte değişir, ayrıca bir tutarlılık kaybı yoktur. Dört kol yeni ortak veri bankası kullanır, B geceki mimariyi yeniden eğitir ama geceki veri dağılımı ve eğitim adımıyla birebir aynı koşu değildir.

480 eğitim vaka grubu, 960 soru, 1–2 hedef. 4 bağımsız sınav bölümü × 64 vaka grubu × 5 arite (1,2,3,5,10) + 64 yeni aynı-dünya karşıt sınavı × 4 soru (1,2,3,4 hedef): 1.536 temel sentetik soru/kol. Sınav dünyaları tüm kollar için aynı ve eğitimden ayrı. Karşıt sınavın bir dünyasındaki dört sorunun birlikte doğru olup olmadığı ayrıca raporlanır. Tahmin edilen cevap adedi histogramı, doğru hedef oracle, tekil soru oracle, eski doğal sınavlar ve atomik beceriler ayrıca ölçülür. Gold hedef veya doğru adet olağan çıkarımda kullanılmaz.

Sınırlar: 48 sözcük; 4 ilişki, tek ilişki türü başına grup sorguları; doğal cevap üretimi değil kaynak seçimi. Eski doğal sınavlar tekrar kullanılan tanı testleridir; sonuçlar yeni bağımsız doğal doğrulama sayılmaz. Ek katman ve farklı kayıp aynı örnek bütçesinde farklı hesaplama yapabilir. B/Q/U karşılaştırmaları aynı örnek sırası ve başlangıç ağırlıklarıyla yapılır. PAIR ayrı veri dünyaları kullanır, aynı örnek indeksi sırası. MLX koşuları bu ortamda çalıştırılmamıştır.

Core ana raporu: orman-context-meaning-scope.json. Ayrı JSON ve log: scope-blocks/<run-id>/. Koşu tamamlandıkça ana rapor yenilenir; ağırlık checkpoint'i değildir. Sonuçlar eski Lab'ları değiştirmez.
