# Eylemlerin Anlamı Vardiyası

## Merakımız
Eylemler için görev etiketi yerine, başlangıç ve sonuç durumunu gözlemlerken ortak işlevsel nesne profilleri öğrenilebilir mi? Bu profiller yeni nesnelerde, görülmemiş eylemlerde ve iki adımlı işlemlerde işe yarar mı?

## Deney
128 seed × 8 koşul = 1.024 dünya; 9 yöntem = 9.216 yöntem sınavı. Her dünya 16 çapa nesnesi, 6 yeni nesne, 6 anonim eylem ve 8 anonim durum içerir. Gizli üretici 3 ikili durum boyutu kullanır, ancak öğrenici yalnızca rastgele yeniden adlandırılmış durum kimlikleri ve gözlemlenen geçişleri alır. Nesne türü ve görev kimliği verilmez (oracle hariç). Çapa nesneleri ile hedefler ayrıdır; hedef nesnelerde yalnızca eylem 0–1 için dört başlangıç gözlemi, soru kollarında eylem 2 için iki ek gözlem vardır. Hedef eylemler 3–5 hiçbir zaman eğitimde/soru havuzunda hedef nesneler için kullanılmaz. Çapa nesnelerinde bu eylemler gözlemlenebilir. Tamamen yeni eylemleri öğrenme değil, yeni nesnelere bilinen eylemleri aktarma sınavıdır.

## Öğrenme zinciri
1. Çapa geçiş tablolarından gözlemlenen koşulların örtüşmesinde dağılım uzaklığı ve ortalama bağ ile grupları keşfet. Grup sayısı hazır verilmez. Sabit .13 birleşme eşiği; .08 kategori yumuşatması. Grup tabloları gerçek gözlemlerin toplamından oluşur.
2. Hedef nesnenin dört gözlemiyle öğrenilmiş grupların ağırlıklarını güncelle. Eylem 2 için iki soru: rastgele veya grup ile cevap arasındaki karşılıklı bilgi. Soru seçimi gerçek yanıtı önceden kullanmaz. Başlangıç/sonuç durumundan held-out eylemleri öngör.
3. Aynı öğrenilmiş geçiş tablolarını iki adım boyunca kullanarak son durumu tahmin et. Aynı başlangıçta iki farklı eylemin aynı sonuca ulaşmasını ve iki farklı eylemin başlangıç durumuna döndürmesini öngör. Tek adım, iki adım, eşdeğerlik ve geri dönüş ayrı ölçülür. Aynı grup hipotezini iki adımda koruma ile her adımda marjinal dağılımı bağımsız kullanma karşılaştırılır.

## Kontroller
Global (tüm çapa gözlemleri), local (durum değişmez varsayımı; hedef eylemlerde gözlem yok), individual (en uygun tek çapa), learned (keşfedilen gruplar ve ağırlıklı hipotezler), permuted (öğrenilmiş grup ağırlığı ile geçiş profili eşlemesini karıştır), oracle (gizli çapa ve bilinen hedef türü; yeni tür için mevcut türlerden ağırlıklı tahmin), random-query, info-query, independent-chain. Karıştırma müdahalesi tek grup varsa etkisizdir. İki soru kolu aynı olası öğretmen yanıtlarını ve aynı bütçeyi kullanır. Oracle tanısaldır, mutlak üst sınır değildir.

## Koşullar
Temiz; az çapa gözlemi; rastgele gözlem gürültüsü; belirsiz başlangıç eylemleri; örtüşen işlevler; duruma bağlı önkoşullar; hedef nesneye özgü istisnalar; çapa aileleri dışında hedefler. Örtüşen işlevler, tam nesne profili aynı olmasa da kimi eylemlerin ortak sonuç vermesidir. Öğrenici bu vardiyada örtüşen bağımsız kavram üyeliklerini henüz temsil etmez; bu koşul mevcut yaklaşımın sınırını ölçer.

## Önceden belirlenen karşılaştırmalar
Temiz: learned/global ve learned/permuted (tek geçiş); gürültü: learned/individual (tek geçiş); belirsiz: learned/independent-chain (iki adım), info-query/random-query (tek geçiş); örtüşme: learned/global (eşdeğerlik); koşullu: learned/global (geri dönüş). Her karşılaştırmada eşli seed farkı, 4.000 bootstrap, %95 aralık; pratik eşik +3 puan ve alt sınır >0. Çoklu sınama düzeltmesi yok. İkili ilişkilerde dengeli doğruluk, her iki sınıfı içeren dünyalar eşli karşılaştırmada kullanılır. Tüm yöntemlerin ham sınıf tahminleri, ikili ilişki olasılıkları, gerçek hedefler, öğrenilmiş grup üyeleri/profilleri, çapa sayımları ve soru cevapları raporda saklanır.

## Sınırlar
Doğal Türkçe değil. Gözlem sınırları, nesne kimliği, eylem kimliği, durum kimliği ve eşitlik, grup oluşturma ve karşılaştırma işlemleri hazır. Gizli kategori üyeliği ve geçiş tabloları öğrenilir; ilişki türlerinin kendiliğinden keşfi henüz sınanmıyor. Aynı sonuç dilsel eş anlam, geri dönüş zıt anlam kanıtı değildir. Soru seçimi mevcut hipotezler üzerine bilgi kazancıdır, kendi dilsel sorusunu üretme değildir. Gürültünün kaynağını ayrı öğrenmez. Hiçbir kişisel veri okunmaz. Tam koşu henüz doğrulanmadı.

Python + NumPy: `python -B run.py --self-test`, tam koşu `python -B run.py fresh --steps 3 --output report.json`.
