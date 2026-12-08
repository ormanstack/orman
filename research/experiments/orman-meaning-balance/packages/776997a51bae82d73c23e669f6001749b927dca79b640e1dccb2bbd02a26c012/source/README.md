# Anlamın Dengesi Operasyonu · Smoke

Birleşik Bağ mimarisi, aynı başlangıç ağırlıkları ve örnek indeksleriyle dört koşulda eğitilir. İlk üç koşul aynı soruyu ve hedefi korur. Uzun Metin, Üç Bilgi ile aynı sayıda kelime kullanır; nötr ifadenin sözcük çeşitliliği aynı değildir. Üç Ders'te örneklerin üçte birindeki renk/konum sorusu aynı hedef sayısına sahip durum sorusuyla değiştirilir. Bu nedenle eşit toplam bütçede eski ders sayısı düşer. Eğitimde yalnız tekil sorular vardır. İkili ve üçlü sorular bağımsız sınavdır.

12 koşu, 3000 adım, 8 örnek/adım, 288000 örnek gösterimi. 576 dünya; ortak sınav grupları 72'şer soru. Gelişim 500 adımda bir, son sınav yalnız bitişte. Sabit sıfır eşik asıl sonuç; bağımsız geliştirme verisinden ayarlanan eşik ve hazır hedef sayısı sadece teşhis. Model sıfırdan başlar, önceki zincirin birebir tekrarı değildir. Yapay Türkçe; gerçek cihaz bağlantısı yok.

Core 0.9.26 Import → Start. Çıktı: orman-meaning-balance.json. MLX GPU gerektirir. Veri ve ölçüm testi: python -B -m unittest test_meaning_balance -v.
