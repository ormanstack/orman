# Bilginin Mahkemesi — Kusurlu Tanıklar

240 koşu (20 seed × 3 dünya × 4 hata oranı), her koşuda 2 hata yapısı × 4 politika; 1920 politika değerlendirmesi. 8 canlı adım/koşu. NumPy, CPU, süre sınırı yok.

Hipotezler: eşit 32 soru bütçesinde bilgi kazancı/rastgele seçim karşılaştırılır; tekrar edilen cevaplar bağımlı olduğunda bağımsızlık varsayımı fazla güven üretebilir; kural değişimi ile yanlış tanıklık ayrılabilir mi? Önceden sabitlenen %95 kabul/alarm kapısı. Değişim ve değişmeme senaryoları eşleştirilir, her biri 16 yeni soru alır. Sınav havuzu eğitim ve değişim sorularından ayrıdır.

Dünyalar: iki özellik paritesi, üç özellik çoğunluğu, altı varlıkta önce-gelme. Bilinen sonlu hipotez aileleri; serbest Türkçe soru üretimi yok. Verilen hata oranı %0/10/20/30. Bağımsız ya da tekrar sorularında ortak hataya eğilimli tanık (rho=.8). Korelasyonu hesaba katan politika gerçek rho'yu bilir; bu bilinmeyen güvenilirliğin öğrenilmesi değil. Değişim aşaması bağımsız hatalıdır. Sonuçlar sentetik, hesap maliyeti eşit değil.

İzleme: sorgu doğruluğu, kural seçimi, yanlış kesin kabul yok (tek koşu ikili değer; kabul oranıyla birlikte yorumlanmalı), değişim alarmı. Atomik JSON her tamamlanan koşudan sonra; durdurulan rapor korunur, otomatik devam yok.

Teknik kontrol: python run.py --self-test. Orman Import → Start.
