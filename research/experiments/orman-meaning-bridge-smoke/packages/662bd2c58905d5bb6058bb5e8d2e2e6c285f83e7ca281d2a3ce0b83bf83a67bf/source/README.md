# Anlam Köprüsü · İlk Geçiş (Smoke)
Orman Core 0.9.28 Lab API 1. Import → Start. NumPy dışında bağımlılık yok; ağ, Collect, Grow, Brain veya model dosyalarına erişim yok. 358 önceki keşif kaydı değiştirilmeden taşınır.

## Merakımız
Yapay bir rol/olumsuzluk dünyasında öğrenilen yapı, küçük bir Türkçe görevine taşınır mı?

## Deneyimiz
İki çıkış: ilk/ikinci adı geçen kişi kaynak rolünde mi; eylem olumlu mu olumsuz mu? Yalnızca cümle girişi; hazır rol verilmez. Örn. `Ece'ye Deniz vermedi.` → ikinci kişi kaynak, olumsuz. Veri yazar tarafından üretilmiş dar şablonlar; doğal veri değil. Türkçe eğitiminde alıcı-önce + olumsuz birleşimi yok. Ayrı sınavlar: eğitimde olmayan kişi çifti, saklı birleşim, yeni adlar, yeni fiil, yeni ad+fiil. Saklı birleşim bankası hariç her sınav dört sınıfta dengeli ve tüm dört karşı-olgusal çeşidi doğru bilme ölçümü var. Saklı birleşim bankası tek sınıflı stres testidir; yalnız başına başarı sayılmaz.

5 kol × 3 seed. 800 manifest adımı, batch 32. Sıfırdan 400 Türkçe güncellemesi; doğru kavramsal ve karıştırılmış kavramsal 400 + 400; karışık 400 + 400 sırayla; eşit bütçeli Türkçe 800. İlk dört kol aynı sayıda Türkçe örnek gösterimi; son kol eşit toplam bütçe kontrolü. Karıştırılmış kol aynı yapay cümleleri aynı ortak sınıf dağılımıyla, permüte etiketlerle görür. Tüm kollar aynı mimari/seed başlangıcı. Ağırlıklar her koşuda bağımsız. Ardışık kollarda faz sınırında optimizer reset; karışık kol kesintisiz (sıra ve optimizer farkı ayrıştırılmamış). Scratch ilk yarı eğitim yapmaz, raporda gerçek güncelleme sayısı ayrı. Eğitim verisi dışı gerçek dil paneli yoktur.

## Bulgumuz
Smoke raporundan okunur. Exact, rol ve olumsuzluk ayrı; dört varyantın tümünün doğruluğu, sınıf bazında ölçüm, seed bazında fark ve veri hashleri kayıtlı. Ön eğitim eski Orman ağırlıklarının aktarımı değildir. Aynı veri üzerinde seed tekrarı bağımsız dil kanıtı değildir.

## Çıkarımımız
Bu bir altyapı ve dar hipotez denetimidir; güçlü sonuçlar dahi doğal Türkçe başarısı, model seçimi veya Brain kabulü sayılmaz.

## Sıradaki adım
Smoke raporu → dilbilimci incelemesi (doğallık, roller, karşı-örnekler) → bağımsız kilitli sınav ve karşı dengelenmiş saklı birleşimler. Collect ham arşivde kalır.
