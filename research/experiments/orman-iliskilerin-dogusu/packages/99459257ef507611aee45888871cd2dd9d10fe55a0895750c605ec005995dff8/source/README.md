# İlişkilerin Doğuşu Vardiyası

## Merakımız
Öğrenilen nesne profilleri yalnızca geçiş tahmini için değil, başka problemleri çözmeyi kolaylaştıran kısa ilişki şemaları için de kullanılabilir mi? Aynı hedefe ulaşan ama yan etkileri farklı olan eylemleri ayırabilir miyiz?

## Deneyimiz
128 seed × 8 koşul = 1.024 dünya; 8 yöntem = 8.192 yöntem sınavı. 16 çapa nesnesi ve 6 yeni hedef nesne; 8 anonim durum, 8 anonim eylem. Durumlar ve hedef eylem kimlikleri her dünyada yeniden adlandırılır. Dört gizli nesne tipi öğreniciye verilmez (oracle kontrolü hariç). Çapalarda tek ve iki adımlı gözlemler vardır; hedeflerde yalnızca altı tek adımlı gözlem (iki başlangıç eylemi ve rastgele seçilmiş bir başka eylem için ikişer durum). Hiçbir hedef iki adımlı gözlem eğitimde yoktur. Test tüm 36 sıralı hedef eylem çifti ve 8 başlangıç durumu üzerinde yapılır. Eşdeğerlik sınavı aynı eylemin kendisiyle eşitliğini hariç tutar.

## Öğrenme zinciri
1. Önceki vardiyanın dağılımsal ortalama-bağ gruplama yöntemini yeni dünyalarda çalıştır; gözlem seyrekliğine göre yeni sabit .20 eşik ve .05 yumuşatma. Grup sayısı hazır değildir. Gerçek öğrenilmiş üye kümeleri ve geçiş profilleri sonraki aşamaya verilir.
2. Çapalardaki iki adımlı izleri açıklayan kısa program adaylarını tara: hiçbir şey yapmama (kimlik) veya tek bir anonim eylem. Adayların gözlenen sonuçlarla beklenen uyuşmasını ölç; tek eyleme .02 maliyet; en az üç farklı durum ve dört gözlem, skor >= .73. Hiçbiri uygun değilse kısayol yok. Bu, basit bir açıklama uzunluğu cezasıdır, tam MDL hesabı değildir. Kütüphane girdileri, öğrenilmiş makro kodları ve skorları olarak kaydedilir.
3. Hedefin başlangıç gözlemleriyle grup ağırlıklarını hesapla, aynı sabit .35 yerel gözlem güncellemesini uygula. Öğrenilmiş kısayolları, varsa, kullanarak hedefin iki adımlı davranışını tahmin et. Kısayol yoksa bileşim ve gözlenen çapa çiftleri tablosunun eşit karışımına dön. Hedef çift gözlemleri hiçbir aşamada kullanılmaz.

## Kontroller
Global-composition: bütün çapalar tek havuz; individual-composition: en yakın tek çapa; learned-composition: öğrenilmiş gruplar üzerinden doğrudan bileşim; pair-table: öğrenilmiş grupların çift gözlemleri, görülmeyen durumda düzgün dağılım; hybrid: aynı veriyle çift tablosu ve bileşimin karışımı, kütüphanesiz ana kontrol; learned-library: öğrenilmiş makrolar; shuffled-library: aynı makro kapsaması ve makro değerlerinin grup içinde karıştırılması; oracle-library: yalnızca nesne tipi verilmiş tanısal model. Tüm kollar aynı gözlemlere erişir; yalnızca oracle ek gizli kategori bilgisine sahiptir. Karıştırma aynı makroların yoğun olduğu gruplarda etkisiz kalabilir. Kütüphane ve hibrit tek eylem eşitliği için aynı tahmini kullanır; o metrik kütüphane katkısı değil, nesne profili katkısı ölçer.

## Koşullar ve ölçümler
Temiz; seyrek çapa gözlemi; %20 rastgele sonuç gürültüsü; belirsiz başlangıç eylemleri; aynı hedef bileşeni ama farklı yan etkiler; koşullu geçişler; hedef nesneye özgü istisnalar; yeni nesne tipi. Tam durum dizisi tahmini, her başlangıçta geri döndüren çiftler, her başlangıçta aynı sonuç üreten farklı eylemler ve sadece hedef bileşeninde aynı olan ama tam durumları farklı eylemlerin yanlış eşdeğer sayılmaması ayrı ölçülür. Sonuncusunun gerçek hedef bileşeni yalnızca değerlendirmede kullanılır; eşdeğerlik öğrenicisine verilmez. Geri dönüş skoru her durumdaki kimlik olasılığının ortalaması (.85 eşik); eşdeğerlik skoru her durumdaki sonuç dağılımlarının iç çarpımının ortalaması (.70 eşik); bunlar tam kalibre edilmiş olasılık değildir.

## Önceden belirlenmiş ana karşılaştırmalar
Seyrek ve gürültülü koşullarda kütüphane/hibrit dizi doğruluğu; temiz koşulda kütüphane/karıştırılmış kütüphane dizi doğruluğu; seyrek koşulda kütüphane/hibrit geri dönüş dengeli doğruluğu; yan etkide kütüphane/global eşdeğerlik dengeli doğruluğu; belirsiz durumda kütüphane/tek çapa dizi doğruluğu. Eşli seed farkı >= 3 puan ve %95 bootstrap (2.000 tekrar) alt sınırı >0. Çoklu sınama düzeltmesi yok. İkili ölçümlerde her iki sınıfı olan dünyalar kullanılır. Ek karşılaştırmalar keşifseldir. Yan etki hataları ayrı raporlanır. Ham çapa gözlemleri seyrek [nesne, eylem/çift, başlangıç, sonuç, adet] satırlarıyla saklanır; çift sırası lexicographic product(range(2,8), repeat=2). Öğrenilmiş profiller, makrolar, güven skorları, hedef gözlemleri, gerçek sonuçlar ve tahminler raporda tutulur.

## Sınırlar
Yeni yapay dünyalar, önceki Lab algoritmasının yeni koşulda yeniden öğrenmesi; eski raporun ölçülmüş gruplarını doğrudan yüklemiyoruz. Yeni Lab içinde gerçek öğrenilmiş ara sonuç kullanılıyor. Durum/nesne/eylem kimliği, eşitlik ve bileşim, kısa program arama uzayı hazır. İlişki türlerinin tümünün kendiliğinden keşfi değil, somut kısa şemaların keşfi ölçülür. Tam durum eşitliği doğal dilde eş anlamlılık veya niyet değildir; geçici süreç, enerji maliyeti ve gerçek duyusal temsil yoktur. Gerçek Pool/Collect okunmaz. Tam koşu henüz çalıştırılmadı.

Python + NumPy: `python -B run.py --self-test`; tam koşu: `python -B run.py fresh --steps 3 --output report.json`.
