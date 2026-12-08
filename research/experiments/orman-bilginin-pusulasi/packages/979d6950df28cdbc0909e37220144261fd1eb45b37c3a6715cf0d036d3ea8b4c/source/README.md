# Bilginin Pusulası — Ne Bildiğimi Biliyor muyum?

Orman Research Lab API 1 / NumPy CPU. Süre sınırı yok. 20 final seed × 3 tanık hata oranı × 7 politika; her koşuda 6×48 = 288 kayıt, ayrıca 20 ayrı kalibrasyon seed. Aynı final kayıtları ve tanık cevabı bütün politikalar için eşleştirilir. 420 politika değerlendirmesi, 120960 politika-kayıt kararı. Kalibrasyon yalnız nominal %20 hata, aile içi örnekler. Testte %5, %20, %35 tanık hata oranı. Altı durum: sabit, hiç görülmemiş, bağlam bağımlı, zamanla değişen, her seferinde rastgele, model ailesi dışı bağlam×zaman kuralı.

## Protokol
Öğreniciye yalnız geçmiş gözlemler, gözlenen bağlam ve zaman verilir; durum etiketi, gizli bağlam, gerçek sonuç ve gelecek tanık cevabı seçimde kullanılmaz. Sabit tanık hata varsayımı %15; sağlam kol %5–45 arası ayrık hata hipotezlerini kanıta göre ağırlıklandırır. Rastgele sonuçlar hedef ve tanık için bağımsız çekilir. Politikalar: hep cevapla, havuzla/çekil, bağlam modeli, tam sabit hata modeli, sağlam model sorusuz, sağlam model aktif, aynı sayı ve türde sorguyu rastgele dağıtan sağlam kontrol. Bir kayıt için en çok bir soru. Yanlış cevap=5, çekilme=1,5, bağlamı öğrenme=0,5, tanık sorgusu=0,75. Seçim beklenen maliyeti en aza indirir. Final sonuçları ayar seçmek için kullanılmaz.

## Ölçümler ve sınırlar
Her durumda maliyet, kapsam, yanlış cevap, doğru cevap, soru türü, Brier. Conformal küme kapsaması, boyutu ve yanlış tekil tahminler ayrıca raporlanır; stratifiye örnekleme ve dağılım kayması nedeniyle garanti iddiası yok. Hedef: sağlam aktif kolun eşit soru maliyetli rastgele dağıtıma göre maliyet farkının seed bloklu eşleştirilmiş güven aralığı sıfırın altında olması; nominal ve kaymış koşullar ayrı raporlanır. Kapsama ve yanlış cevap birlikte değerlendirilir; yalnız susarak başarı ilan edilmez. Hipotezler, bağlam ve zaman eksenleri önceden tanımlı; doğal dil anlama, serbest hipotez üretme veya gerçek dünyada kaynak güvenilirliği kanıtı değil. Hesaplama bütçesi eşitlenmemiştir. Dört yeni ölçülmüş keşif önceki rapordan alınmıştır.

`python run.py --self-test` küçük yapay fixture kontrolü. Tam araştırma kullanıcı cihazında çalışır.
