# Ahraz — Sayıyı Gören (ana araştırma)

Orman Research API 1. Import → Start. 3 yöntem × 4 seed (42,73,113,197), 1000 adım, batch 32, toplam 384.000 örnek gösterimi.

- Temel / Sonucu Gören: orijinal 1680 eğitim girdisi.
- Çeşitli / Sonucu Gören: aynı 1680 + önceki smoke'ta tutulmuş anlatım ailelerinden yeni 1680 girdi.
- Çeşitli / Sonucu Görmeyen: aynı örnek dizisi ve başlangıç, fakat harness tarafından eklenen sonuç rakamları eğitimde ve üretimde sıfırla maskelenir. Gerçek sonuç yalnızca görünür yanıta gider. Sonuç uzunluğu korunur, gerçek işaret ve rakamlar saklanır. Bu kontrol uzunluk ipucunu korur.

Üretim sırasında gold ifade veya gold ek kullanılmaz. Model çağrıyı oluşturur, güvenli Fraction/AST harness sonucu döndürür, gerçek veya maskeli sonuç tokenları decoder geçmişine eklenir. Sonuç tokenlarının hedef kaybı maskelidir. Model devamı üretir. Doğru ifade ve görünür cevabın birebir eşleşmesi ortak metrik; ayrı sayısal sonuç ve ek puanları da vardır. Eşdeğer ama farklı yazılmış ifadeler exact-call metriğinde hata sayılabilir.

Yeni final: 840 farklı metin, 420 temel bankada bulunan anlatımlarla yeni değerler, 420 her iki eğitim bankasında olmayan anlatımlarla yeni değerler. Eski final tanısal olarak saklanmıştır; eski finalin bazı ifade aileleri çeşitli bankaya eklenmiştir. Dev (252) ve eski final (420) korunur. Tekil sayılar/sonuçlar tamamen ayrık değildir. Final tek bir sabit sentetik bankadır; bağımsız insan dil denetimi yapılmamıştır. Dört işlemde yedi ek sınıfı dengeli; yalnızca tam sayı gold sonuçlar, yüzde ve elma çıkarma problemleri. Aynı uzunluk ve işarette, farklı ek gerektiren sayı enjeksiyonuyla 560 karşı-olgusal ek çifti ölçülür. Bu tanı doğru çağrı başını zorla verir; gerçek kullanıcı cevabına sahte sonuç girilmez. Maskeli kontrolde iki bağlam özdeştir.

GPU üzerinde ana koşu denenmemiştir. Önceki smoke aynı model ve canlı harness mekanizmasını GPU'da doğrulamıştır. OCR, sohbet, çoklu çağrı, kesir/ondalık ve açık uçlu Türkçe henüz kapsam dışıdır. Model ağırlıkları bu deneyde dışarı aktarılmaz.
