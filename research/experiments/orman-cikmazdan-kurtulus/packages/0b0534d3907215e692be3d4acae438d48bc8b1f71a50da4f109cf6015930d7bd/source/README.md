# Çıkmazdan Kurtuluş — kısa teşhis
Orman Lab Import → Start. API 1, Python 3 + numpy. `python run.py fresh --steps 21 --output orman-cikmazdan-kurtulus.json`. `--quick`: bağımsız geliştirme tohumu, 2 gece.

11 R3'te 20 gece kök öğrenemeyen sabit dünya ve 5 R3 drift sonrası kök revizyonu yapamayan dünya teşhis grubu; ayrıca R3'te kullanılmamış 4 sabit + 1 drift dünya ilk dış kontrol. 6 gece × 4 eşlenmiş kol; drift için tüm kollara ortak 10 gecelik değiştirilmemiş R3 ön koşusu. 186 dünya/gece ilerleme adımı, 564 öğrenme döngüsü (504 karşılaştırma + 60 ortak ön koşu). Drift kolları gece 11'de deneyci tarafından çatallanır; politikaya değişim etiketi, gerçek kök veya sınav gösterilmez. Bu tanısal tasarım sürekli çevrimiçi drift politikası kanıtı değildir.

- r3: aynı eski karar ve gözlem politikası; sadece tanı kaydı. Önceki R3 ham tahminleriyle birebir karşılaştırılır.
- memory: kök doğrulanana kadar kaynak/hücre başına en yeni kanıtı koru; doğrulanmış kökte yeni kök dönemindeki çelişki kanıtını ayrıca biriktir. Aynı kaynak tekrarları bağımsız tanık sayılmaz. Drift öncesi ortak kontrol noktası son üç gecenin geçmişiyle başlar; öncesindeki tarihsel kanıtlar geri yüklenmez. CUSUM değildir; eski ve yeni gerçek dönem kanıtları karışabilir.
- focus: kök yoksa veya iki biçimde doğrulanmış çelişkiler oluşursa, iki rakip kökün ayrıştığı hücreler, bağımsız ikinci kaynak ve az uzlaşılmış biçimler öncelikli. Sezgisel puanlama, tam BALD değil. Çelişki tespiti için sabit eşik, çıktı kabul eşikleri değişmez.
- both: iki değişiklik beraber.

Aynı tohumlar, kaynak erişimi, öğretmen ve gözlem bütçeleri; doğrulama ve sınav ayrık, sınav yalnız değerlendirmede. Kök doğruluğu, ilk doğru kök gecesi, kapı başarısızlık nedenleri, yanlış kök/istisna hataları, doğru/yanlış/çekimser ve eski bilgi kaybı raporlanır. Seçilmiş başarısız dünyalar ve 5 yeni dünya ayrı özetlenir. Yeni dünya sayısı istatistiksel güvenilirlik için yetersiz. Yerel istisna hatası çözümü bu deneyde değiştirilmez. Üretim Brain/DB etkilenmez. Uzun ana doğrulama veya Yüz Gece geçiş kararı değildir.
