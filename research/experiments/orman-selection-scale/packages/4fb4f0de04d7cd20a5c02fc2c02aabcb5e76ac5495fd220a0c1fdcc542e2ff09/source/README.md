# Seçimin Ölçeği · Smoke

A: sabit eşik, boş örnek yok. B: öğrenilen eşik, boş örnek yok. C: sabit eşik, %12,5 boş örnek. D: öğrenilen eşik, %12,5 boş örnek. 384 eğitim satırı, 72 bağımsız geliştirme, 640 bağımsız final satırı. 480 adım × 8 × 12 koşu. Aynı başlangıç ve örnek indeksleri seed başına. Geniş pencere + zor negatif + loop kapalı (I temeli).

Tüm hedefler metin sırasıyla kaynak kimliğine göre ölçülür. Gerçek çıkarımda bütün dolu tokenlar eşiklenir; oracle adayları ve sayısı yalnızca teşhis. Geliştirme eşiği -4..4 aralığında 0,25 aralıkla seçilir, final verisine bakılmaz. Kalibre edilmiş sıfır hedef sınavı zero-shot değildir; geliştirmede boş örnek görülmüştür. Yeni isim/renk ayrılır. 10 nesne 48 token sınırında; uzunluk ve konum genellemesi de etkili olabilir. Boş hedef burada eşleşen belirtilmiş renk yokluğu, bilinmeyen özellik mantığı değil. Noktalama sınırları henüz öğrenilmiyor. Canlı metrikler bağımsız geliştirme sınavından gelir. MLX eğitim Mac'te yapılacak.
