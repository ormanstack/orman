# Anlamın Bileşimi · Smoke
Import → Start. Core API 1, NumPy + MLX; 15 koşu, 1200 adım, batch 8 (144.000 örnek gösterimi). 720 eğitim örneği/kol; 216 geliştirme ve 432 bağımsız sınav sorusu. Her koşu sıfırdan, üç eşlenmiş seed. Yeni mimari; gece vardiyasının birebir tekrarı değildir.

- Tek Bakış: havuzlanmış soru, rastgele negatifler.
- Karşıtsal Öğrenme: aynı mimari, ikili derslerde hedef sayısı eşit, her iki tek koşul çeldiricisi ve ikisi de yanlış tanık zorunlu.
- Sözcük Sözcük: aynı karşıtsal veri, öğrenilmiş sözcük kapıları ve çarpımsal yumuşak kesişim.
- Adım Adım: öğrenilmiş dikkat ve ara aday maskesi, ortak ağırlıklarla en çok beş adım. Ara denetim eklenir; adım sınırı sabit, özerk durma değil.
- İskele: Adım Adım ile aynı model ve dünya, ilk yarıda açık daraltma cümleleri, ikinci yarıda olağan veri.

Tüm kollarda aynı parametre tensörleri ve eğitimde ortak nesne/koşul yardımcı etiketleri; adımlı kollarda ek ara denetim. Bu nedenle karşıtsal vs Tek Bakış veri karşılaştırması; Sözcük Sözcük vs Karşıtsal mimari karşılaştırması; Adım Adım vs Sözcük Sözcük mimari + ek denetim karşılaştırması. İskele vs Adım Adım müfredat karşılaştırması. Model yalnızca karakter dizilerini ve soru bölgesini alır; altın eksen, aday, alt soru, hedef sayısı veya koşul sayısı inference girdisi değildir. Kaynak sözcükleri adaydır; doğru konumdan doğrudan kopya, önceki ayrı span okuyucu yok. Sentetik düzenli kaynak cümleleri, özellik sırası karışık. Eşleşme yalnızca kesişim; olumsuzluk/istisna/bağlaç kapsamı henüz yok. Doğal kalıplar elle yazılmış şablon, insan Collect sınavı değil. Beş koşulda boş örnek oranı %50, diğer gruplarda %33,3; boş baseline raporda. Hata türü etiketleri örtüşebilir. Eğitimde görülmeyen ikililer sorgu hedefi olarak ayrılır, metinde birlikte görülmesi yasaklanmaz. Yeni isimler ayrı; yeni renkler yok. Sabit sıfır logit eşiği. Geliştirme ve final dünyaları ayrık; final sonuçları model seçimine girmez.

Doğrulama: Python veri/decoder testleri, Core import ve CPU tensör uyarlaması üzerinde forward/backward. Gerçek MLX çalıştırılmadı. Yerel teknik pilot beş kolu ayrı ayrı kontrol eder, hata durumunda raporu korur. Rapor `orman-meaning-composition.json`; arayüzün ZIP export'u ile paylaşılabilir. Discoveries önceki 189 kaydı ve 7 ek kaydı içerir.
