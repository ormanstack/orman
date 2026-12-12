# Bilginin Köprüsü — Smoke 01

Orman 0.9.74 API 1. Import → Start. Apple Silicon MLX Metal; Brain salt okunur.

**Amaç:** Gece Vardiyası 03'te yüksek başarı gösteren rol modelinin gerçek ağırlıklarını yeni ifade biçimlerine aktarabilmek ve Pioneer'a gerçekten yeni, sentetik bilgiler öğretmek. Bir seed (83), teknik smoke; uzun bilimsel deney değildir.

- Transfer: aynı hedef tokenizer (895), aynı 60 adım ve örnekleme sırası; sıfırdan, sentetik rol checkpoint'i (token dizelerine göre giriş ve çıkış aktarımı) ve gerçek sohbet checkpoint'i. 40 yeni rol + 20 eski onaylı sohbet güncellemesi. Tüm rollerde yeni isimler ve fiiller; train/val/final kişi çiftleri ayrık, fiil ve soru şablonları da değişir. Karşıt çiftler iki yönde ölçülür. Önceki gerçek doğrulama seti yalnızca koruma tanısıdır; yeni bağımsız sohbet sınavı değildir.
- Pioneer: aynı gerçek başlangıçtan 24 hayali istasyon, rastgele renk ataması; 3 tur × 4 daha önce seçilmemiş olgu. Her tur 8 yeni bilgi ve 4 eski örnek güncellemesi. Rastgele grup ile altı grup arasından bir adım gerçek AdamW gölge kazancına göre seçim. Tanı ve final aynı olgunun farklı soru biçimleri; olgu seçimi için tanı etiketi kullanılır. Yeni olgu öğrenimi ve soru biçimi aktarımı, görülmemiş olguların keşfi değil. Aynı adım bütçesi, lookahead ek hesaplama kullanır.
- Final seçimi değiştirmez; hiçbir model otomatik onaylanmaz. Yeni ağırlıklar smoke raporuna yazılmaz; yalnızca hash ve ölçümler. Özel eski model ağırlıkları pakette olduğundan public Offload yapılmamalı. Onaysız Collect ve Dictionary kullanılmaz. Önceki dondurulmuş Brain kayıtları değişmişse güvenli hata verir.
- Linux NumPy referans kontrolleri ve gerçek uygulama paket yükleme kontrolü; gerçek Metal gradyanları Mac'te preflight ve smoke sırasında çalışır. Küçük örnek sayısı, tek seed ve 60 adım nedeniyle nihai bilimsel sonuç çıkarılmaz.
