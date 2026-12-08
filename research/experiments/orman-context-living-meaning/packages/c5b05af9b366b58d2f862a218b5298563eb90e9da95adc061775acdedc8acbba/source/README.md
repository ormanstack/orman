# Yaşayan Anlam · Lab API 1
Orman Research 0.9.19: Labs → Import → Start. Core değişmez.

PL mimarisi bütün kollarda aynı. B kontrol, V soru kalıbı çeşitliliği, W sözcük çeşitliliği, VW ikisi birlikte. Üç seed, 12 koşu. Her koşuda 720 insan kaynaklı ders adımı ve 360 sentetik ders adımı; 540 atom replay adımı. Ön eğitim seed başına bir defa paylaşılır. Toplam 190080 gerçek örnek gösterimi. Sentetik dönüşümler sadece bankayı hazırlarken yapılır; model çıkarımında soru ayrıştırıcısı veya sözcük değiştirme kuralı yoktur.

Mevcut 240 eğitim bağlamı ve dört soru türü korunur; çeşitlilik kollarında bazı soru ve sözcük yüzeyleri değiştirilir. B önceki PL kolunun aynı veri ve programını kullanır. Eski sentetik sınavlar ve insan teşhisleri korunur. Ayrıca 96 ayrık sentetik bağlam, iki yeni soru kalıbı, 384 yeni soru. Sentetik sınav insan dilinde bağımsız doğrulama değildir; yeni sözcükler sentetik banka göre ayrık. Eşit örnek/çıktı bütçesi eşit token veya FLOP demek değildir. Bu Lab doğal cevap üretmez, kaynak değer seçer.

`python -m unittest discover -q` — 47 test, 2 MLX testi Apple Silicon gerektirir.
