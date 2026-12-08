# Anlamın Taşınması Operasyonu
Orman Core 0.9.28 / Lab API 1. Import → Start. NumPy dışında bağımlılık yok. Collect, Brain, Grow, ağ, eski model dosyası erişimi yok. 358 eski keşif + önceki smoke raporundan 2 yeni ölçülmüş bulgu.

## Merakımız
Kavramsal ön eğitimdeki avantaj çıkış katmanında mı, öğrenilen ara temsilde mi kalıyor? Saklanan birleşim değiştiğinde ve dış Türkçe cümlelere geçildiğinde avantaj devam ediyor mu?

## Deneyimiz
Aynı 512 boyutlu konumlu karakter n-gram hash girişi, 64 ReLU gizli birim, 2 ikili çıktı. Çıktılar ilk/ikinci kişi yapan ve olayın gerçekleşmesi; alıcı ikinci rolden türetilir, gerçek teslimat veya kaynak bağımsız ölçülmez. Önceki smoke ile aynı temel mimari fakat yeni isim bankaları, dört ayrı saklı rol-sıra/olumsuzluk birleşimi (her kat üç birleşimi eğitir, birini saklar). Her kat aynı kişi çifti ayrımını kullanır. 5 seed × 4 kat × 8 kol = 160 koşu; 800 manifest adımı, batch 32. Scratch 400 Türkçe adımı; eşit bütçe Türkçe 800; diğerleri 400 kavramsal + 400 Türkçe. Aynı seed ile aynı başlangıç, örnek akışları ve faz ortasında aynı optimizer reset. Karışık kollar doğru/permüte kavramsal etiketleri kullanır. Reset kolları 400. adımda çıktı ağırlığı ve bias'ı ilk seed başlangıcına döndürür, ara ağırlıkları korur; reset doğrulaması raporda. Karıştırma ortak etiket dağılımını korur. Temel karşılaştırmalar: doğru vs karışık aynı sıra, doğru reset vs karışık reset ve scratch, birlikte vs karışık birlikte, doğru vs eşit toplam bütçe Türkçe. Çıktı sıfırlama sonucu tek başına semantik temsil kanıtı değildir.

## Dış panel
Orijinal 48 cümle ve anahtar değişmeden saklanır. 26 dar görev (S01–18, S23–27, S31, S35–36); 4 borç-yazma olayı (S19–22, gerçek alıcı yerine yönelinen kişi) ve 5 özel biçim (S28–29, S32–34) ayrı rapor. 12 sınır örneği (S30, S37–43, S45–48) puanlanmaz; S44 çelişkili bağlam sebebiyle karantinada. S43 anlam belirsizliği içeren sınır örneğidir. Girdi yalnızca cümle; bağlamlar ve altın etiketler modele verilmez; bazı yorumlar bağlama dayandığından panel koşullu/bağlamsız pilot sayılır. Etiketler sadece değerlendirmede kişi anılma sırasına dönüştürülür. Paneldeki isimler ve fiiller yeni eğitim bankasından çıkarılmıştır. Danışman paneli eğitimden ayrı, fakat deney tasarımcısı tarafından görülmüş; nihai kör sınav değil. Dilbilimci görüşleri ikinci bağımsız uzman tarafından doğrulanmamış. Paneldeki farklı sayıda karşıt örnek içeren gruplar ayrı raporlanır; tam dengeli dörtlüler olarak yorumlanmaz. Yüzeysel kural: büyük harfle başlayan adaylar ve kesme işaretli yönelme eki; -mA+dI olumsuzluk işareti. Bağlamı veya anlamı çözmez; dar paneldeki tavan etkisi özellikle raporlanır. Sınır örneklerinde bu kuralın veya modelin kapsama başarısı ölçülmez.

## Bulgumuz
Her koşuda tam doğruluk, rol/olumsuzluk ayrı, dengeli kontrollü sınavlarda dört varyantın tümü, panelde tekil tahmin ve karşıt grup başarısı, kat/seed farkı, veri hashleri. Önceden belirlenmiş karşılaştırmalar raporda. Yerel paket geliştirme denetiminde 32 kısa koşu ve bir seed ile dört katın 32 tam koşusu tamamlandı; ana plan 160 koşudur. Aynı panelin tekrarları bağımsız yeni dil verisi değildir.

## Çıkarımımız
Sonuçlar kontrollü temsil aktarımını incelemek içindir; gerçek dil anlayışına veya Brain kabulüne ilişkin kanıt sayılmaz. Basit kuralı geçmek mevcut dar görevde tavan nedeniyle mümkün olmayabilir; bundan sonra kuralın doğal karşı-örneklerle sınanabildiği yeni bir rol dünyası gerekir.

## Sıradaki adım
Ana rapor denetimi → kaynak/yapan/alıcı/hedef ayrımı, olumsuzluk kapsamı ve çatı için yeni bağımsız küçük dünyalar → yeni dış panel. Collect ham arşivde kalır.
