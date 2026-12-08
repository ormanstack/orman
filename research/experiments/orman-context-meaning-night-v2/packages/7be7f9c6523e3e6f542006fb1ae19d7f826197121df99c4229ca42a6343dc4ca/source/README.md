# Gece Vardiyası · Anlamın On Bir Yolu
Orman Research 0.9.19 · Labs → Import → Start. Önceki sekiz bloklu paketin yerine bu paketi çalıştırın; farklı Lab ID kullanır. Core değişmez.

11 bağımsız blok, 2 kol × 3 seed = 66 koşu. Her blok 3 seed için kendi atomik ön eğitimini yapar, blok içi eşleşmiş kollar paylaşır. Önceki blok ağırlıkları veya sonuçları aktarılmaz. Her kol 10.800 öğrenme + 5.400 replay güncellemesi, batch 8; 33 × 1.440 atomik ön eğitim dahil 8.933.760 gerçek gösterim. Önceki 8 bloklu planın toplam bütçesine yakın; yaklaşık 5–8 saat hedefi, Mac'te doğrulanmadı. Yeni insan kolunda uzun diziler hesaplamayı artırabilir. Eşit örnek sayısı eşit hesaplama maliyeti değildir.

## Bağımsız bloklar
1. P/F: döngüye karşı soru hedeflerini belirleyip ortak okuyucuyla seçme.
2. F/H: insan cevaplarından zayıf hedef denetimi.
3. H/J: yerel ve bağlamsal hedef temsili.
4. H/H67: insan dersi oranı 1/3 veya 2/3.
5. H/VAR: ek soru kalıbı çeşitliliği.
6. H/REP: aynı yazılı değerin farklı kaynaklarda tekrarlanması.
7. H/TURN: bilgiyi üç ayrı kullanıcı mesajına dağıtma.
8. H/BURST: replay zamanlaması, aynı sayıda replay.
9. CTRL/PROP: aynı kontrollü dünyalarda iki farklı nesnenin niteliği yerine bir nesnenin iki farklı niteliğini sorgulama eğitimi. Her nesnenin iki niteliği var; hedef sözcüğü nitelik olarak işaretlenir. Sınavda ortak nesne ve değişen nitelik, açık/eksiltili, ters sıra ve yeni sözcükler. Açık faktörlü ayrı varlık/nitelik vektörleri henüz uygulanmadı.
10. CTRL/GROUP: aynı dünyalarda açık nesne isimleri yerine örtük grup isteği. Her iki kol aynı kaynak veya soru sözcüğüne odaklanabilen B başlığını kullanır. Modelin hangi kaynaklara odaklanacağı öğrenilir, çıkarımda grup modu, doğru adet veya hedef listesi verilmez. Bu ilk kontrollü grup deneyi tek ilişki türünü tüm uygun nesnelerden seçer; sayısal aralık, karmaşık üst kavramlar, ters grup sırası ve belirsiz kapsam çözülmüş sayılmaz.
11. CTRL/HUMAN: aynı G mimarisi, eşit gösterim bütçesi. CTRL yalnız önceki insan derslerinden 1–2 hedef; HUMAN insan gösterimlerinin yaklaşık yarısında yeni 25 kullanılabilir ders (2–10 hedef). Yeni ders havuzu dengeli biçimde tekrar edilerek örneklenir; kontrol ile fark veri bankası ve arite dağılımıdır, bunlar tek tek izole edilmez. Uzun insan hedeflerinde monoton soru-ankrajı marjinali DP ile hesaplanır; soru sözcüğü sayısı yetersizse yalnız döngü kaybı uygulanır. İnsan hedef konumları elle verilmez.

İlk 8 blok ve 11. blokta 480 eğitim bağlamı, 7 × 64 sınav bağlamı; 2.304 birincil soru/blok. 9–10. blokta 480 eğitim vaka grubu, 4 × 64 sınav vaka grubu; 1.280 birincil soru/blok (her arite ayrı dünya). Toplam 23.296 birincil sentetik soru; eşleşmiş sınavlar kol başına tekrar kullanılır. Tekil oracle, ters sıra (grup hariç), doğru hedef oracle ve atomik sınavlar ek teşhistir. 14 hedef yalnız tek ilişki türünde. Her blok aynı bankada kolları karşılaştırır. 1–2 hedef eğitimi → 3–14 sınavı iddiası HUMAN kolu için geçerli değildir.

Yeni dilbilimci metni `linguist_multi_source.txt` olarak aynen korunur. 32 eğitim/25 sınavdan 25/20 ana ölçüme alınır; 7 eğitim ve 5 sınav anlamsal belirsizlik veya 48 sözcük sınırı nedeniyle ayrılmıştır. Kaynak işaretleri cevap sırası gözetilerek etiketlendi, çıktı biçimi ile kaynak doğruluğu ayrı ölçülür. 20 yeni sınav satırının bazıları aynı anlam ailesindedir, bağımsız 20 aile değildir; eski bankalarla örtüşme kontrolü birebir konuşma bazındadır, sözcükler ortak olabilir. Yeni sınavlar hiçbir kolda eğitime alınmaz. Diğer insan sınavları tekrar kullanılan teşhislerdir. Arkadaşımızın dört mimari önerisinden faktörlü temsil, tam plan hizalama ve öğrenilen durma kapısı sonraki bağımsız araştırmalara bırakıldı. Bu Lab'ın başarıları serbest Türkçe üretimi veya kalıcı hafıza başarısı değildir.

## Kayıt
Her blok ayrı alt süreçte yürür. Ana rapor her kaydedilen koşudan sonra atomik olarak yenilenir; blok hatası ve çalıştırılamayan kollar kayıt altına alınır, sonraki bloğa geçilir. Her bloğun kendi JSON ve log dosyası ana raporun yanında `night-blocks/<çalışma-kimliği>/` dizinindedir. Core yalnız ana JSON'u otomatik arşivler; ana JSON bütün koşuları ve blok özetlerini içerir. Elle durdurmada son kayıtlar yerel diskte kalır. Checkpoint sonuç kaydıdır; model ağırlığı kaydı veya otomatik devam değildir. Yeni başlık ve uzun insan kaybı MLX üzerinde henüz doğrulanmadı.
