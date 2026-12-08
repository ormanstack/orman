# Anlamın Esnekliği

320 koşu, 14.592.000 planlanan örnek gösterimi, 20 seed. Her koşu 4×300 güncelleme (Lab ilerlemesi 300 birime ölçeklenir). Dört bağlam, 8 işaret; ilişkinin sınıfı bağlamla tersine dönebilir, yön ayrı ipucu olarak verilir. Her bağlamda iki işaret eğitimden çıkarılır, her işaret tam bir bağlamda saklanır. Eğitim ve audit olay gürültüsü bağımsız; audit dağılım kayması içerir. Bilinen bağlam-işaret çiftleri ve yeni birleşimler ayrı değerlendirilir. Audit hiçbir seçim veya eğitime girmez.

Dört model: doğrusal; düz MLP (1204 parametre); hazır bağlam×işaret etkileşimli doğrusal; öğrenilen çarpım etkileşimli MLP (1156 parametre). Düz MLP ile öğrenilen etkileşim MLP yaklaşık parametre eşleşmeli, FLOP eşitliği yok. Hazır etkileşim mekanizma referansı, doğal dil kuralı değil.

Dört eğitim biçimi: baştan tüm bağlamlar (birlikte, sıralı öğrenme üst referansı); yalnız yeni bağlam; dengeli hatırlatma (aynı toplam gösterim); ek hatırlatma (aynı yeni gösterim + eski örnekler). İlk üçü 38.400, ek hatırlatma 67.200 gösterim/koşu. Tüm yöntemler aynı veri bankası; seed düzeyinde eşleştirilmiş başlangıç ve yeni örnek akışı. Hatırlatma eski örnekleri yalnız daha önce görülen bağlamlardan alır.

Sınırlamalar: Sentetik XOR benzeri ilişki; bağlam, belirteç ve yön kimlikleri hazır girdiler. Gerçek Türkçe, kaynak güveni, Grow gate veya üretim commit testi değil. Birlikte kolu tüm dersleri baştan görür; üst referans, canlı öğrenme değil. Dengeli hatırlatma toplam gösterimi eşitler fakat yeni gösterimi azaltır; ek hatırlatma yeni gösterimi eşitler fakat toplam hesap artar. Hazır etkileşim elle verilen çift özelliğidir; öğrenilen etkileşim mimarisinde çarpım yapısı tasarım yanlılığıdır. Parametreler yaklaşık eşit yalnız düz MLP/öğrenilen etkileşim; FLOP eşitliği yok. Görülmemiş çiftler bilinen bağlam ve belirteçlerin yeni birleşimidir; yeni sözcük/bağlam değil. Etiket kuralı deney üreticisinde hazır; dış kör sınav yok. Seedler sentetik görev ailesi içi tekrardır, bağımsız dil kanıtı değil.

Altı yazılım testi (split, etiket, bütçe, sonlu fark gradyan, parametre, kısa 16 koşu) çalıştırıldı. Tam eğitim burada yapılmadı. Collect ve canlı Grow değişmez.
