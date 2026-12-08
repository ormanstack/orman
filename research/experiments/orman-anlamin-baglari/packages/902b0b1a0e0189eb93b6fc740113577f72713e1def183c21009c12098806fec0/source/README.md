# Anlamın Bağları Vardiyası

**Merakımız:** Işıkları aç/yak gibi bağlama özgü görev eşdeğerliği örnekleri, belirsiz gözlemlerden edinilen bilgiyi güçlendirebilir mi? Aynı ilişki başka bağlamda geçerli olmayabilir.

## Deney
36 anonim ifade, 3 bağlam, 8 olası görev. Her seed yeni bir dünya oluşturur. 24 hedef ifade-bağlam düğümü az veya hiç doğrudan gözlem alır. Gözlemler üç aday görev içerir; gerçek görev eğitimde açıkça verilmez. Bazı gözlemler ve öğretmen cevapları hatalıdır. Görev, bağlam ve ifade kimlikleri hazırdır; sözcük biçimi veya gerçek Türkçe bu deneyde incelenmez.

1. Yerel olasılıkları öğren, gözlemlerden bağlamlar arası ortaklığın gücünü tahmin et. Tam birleştirme, yerel öğrenme ve karıştırılmış gözlemler kontrolleri.
2. 48 bağlama özgü eşdeğerlik/karşıt görev (eşit değil; dilsel zıt anlam değil) etiketiyle olasılıkları inanç yayılımı yoluyla güncelle. Aynı sayıda ek ham gözlem, aynı uçlara iki kat ham gözlem, etiket permütasyonu, bağlamsız yayma ve bağlamlar arası aktarım olmadan öğrenme karşılaştırmaları.
3. Öğrenilmiş olasılıklardan yeni ilişkiler öner; önceden ayrılmış aday çift havuzunda 12 öğretmen sorusunu dört turda seç. Entropi ile seçim ve rastgele seçim eşit bütçeli. Öğretmen yanıtları yalnız seçildiğinde kullanılır. Sorulmayan ve eğitimde olmayan bağımsız çiftler test edilir.

## Bilimsel denetim
- 128 eşli seed × 6 koşul (kararlı, bağlama bağlı, az gözlem, gürültü, dağılım kayması, birleşik zorluk) = 768 dünya; her dünyada 12 yöntem = 9.216 değerlendirme.
- Asıl testler: sparse koşulunda structured/extra-one; contextual koşulunda shifted grubunda structured/structured-global; combined koşulunda questions-active/questions-random; contextual koşulunda tutulmuş ilişkilerde structured/contextual. +3 yüzde puan ve eşli bootstrap alt sınırının sıfır üstünde olması pratik üstünlük ölçütü; bunun altında kalmak genel bir imkânsızlık kanıtı değildir.
- Ham tahminler, güvenler, eşdeğerlik olasılıkları, hedef grupları, gizli değerlendirme doğruları, seçilen sorular ve öğretmen yanıtları raporda. Deterministik seed ile dünya yeniden üretilebilir. Test çiftleri seçimi eğitim/query havuzundan ayrıdır. Test düğümleri zayıf gözlem içerebilir; bu, sıfırdan yeni kelime keşfi testi değildir.
- Test çiftleri değerlendirici tarafından dengelenmiştir; gerçek dünyadaki eşdeğerlik sıklığını temsil etmez. İlişki olasılığı düğüm marjinallerinin çarpımıdır; ortak posterior korelasyonlarını hesaba katmaz, kalibrasyonu ölçülmelidir. Testteki değişmiş bağlam grubunun tanımı değerlendiriciye özeldir. Sonuçlar gerçek dil başarısı değildir.
- Yapılandırılmış ve ham kayıtlar eşit bilgi bitine sahip değildir. Bağlamsız yayma kolu daha fazla kenar kullanabilir; yanlış genelleme politikasının etkisini ölçer. Ham kayıt ve yapılandırılmış kayıtların gerçek Collect maliyeti bilinmiyor.
- Soru havuzu, grafik biçimi, görev sayısı ve gözlem güvenilirliği önceden tanımlıdır. Doğal dilde soru üretimi kanıtlanmaz.
- Gerçek Collect/Pool/Brain okunmaz, değişmez. Yalnız NumPy ve standart Python, ağ erişimi yok.

## Çalıştırma
Orman Labs → Import. CLI: `python -B run.py fresh --steps 3 --output orman-anlamin-baglari.json`. Küçük kontrol: `python -B run.py --self-test`. Rapor 64 dünyada bir atomik kaydedilir ve tamamlanınca eşli karşılaştırmaları hesaplar. Tam koşu önceden çalıştırılmamıştır.
