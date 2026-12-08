# Ahraz — Canlı Söz (smoke)

Orman Research API 1, Import → Start. Tek koşu, seed 42, 800 adım, batch 32.

## Merakımız
Model cümlenin ortasında çağrı ürettikten sonra gerçek sayısal sonucu görüp kendi doğal Türkçe devamını yazabilir mi?

## Mekanizma
- İlk Söz'ün karakter/kelime encoder ve pointer decoder yapısı kullanılır. Yeni çıktı sözlüğü ile sıfırdan eğitilir; önceki ağırlıklar taşınmaz.
- Model `[calc]`, operand kopyaları, işlem işaretleri ve `[eq]` üretir. Harness yalnızca üretilen ifadeyi sınırlı AST ve Fraction ile hesaplar; dış işlem, eval veya dosya erişimi yoktur.
- Üretim `[eq]` anında durur. `[result]` + gerçek sonucun rakamları + `[/result]` modelin decoder geçmişine eklenir. Bir sonraki tahmin bu geçmişten yapılır. Cache kullanılmaz; decoder geçmişi yeniden işlenir.
- Kullanıcı metninde araç işaretleri ve ifade yerine sonuç görünür; devamındaki eki harness seçmez. Harness girdileri model hedef kaybında maskelenir.
- Yanlış, iç içe veya birden fazla çağrı; kapanmamış etiket; dışarıdan verilmesi gereken sonuç işaretinin modelce üretilmesi; bağlam bütçesi aşımı hata sayılır.

## Banka ve sınav
1680 eğitim, 252 geliştirme, 420 yeni final. Her split altı eşit gruptan oluşur: dört işlem, elma çıkarma problemi ve yüzde. Dört işlemde yedi farklı tamsayı ek biçimi dengelidir. Birleşik yüzde ifadesi `a*b/100` içerir. Bölme ve yüzde hedefleri tam sayıdır. Negatif sonuç mümkündür. Finalin her grubunun yarısı eğitimde olmayan ifade kalıplarıdır. Girdi dizileri ayrıdır; bütün tekil sayılar veya sonuçlar ayrık değildir. Eğitim örnekleri sentetiktir.

## Ölçüm
Canlı, serbest üretim: tam ifade, doğru sayısal sonuç, tam görünür cevap, geçersiz çağrı, EOS. Dört işlemde çağrı doğruysa ek başarısı ayrı. Ek tanısı: doğru çağrı başı verilerek gerçek sonuç ile aynı uzunlukta farklı ek gerektiren karşı-olgusal sonuç arasında modelin bir sonraki token tahmini ölçülür. Bu ikinci tanı canlı çağrı başarısı değildir ve sahte sonuç hiçbir gerçek kullanıcı cevabında kullanılmaz. Ek etiketleyici sadece veri üretimi/puanlama içindir.

## Kısıtlar
Tek tohum smoke. Sadece matematik, tek çağrı, tam sayı hedefleri, sınırlı cevap sözlüğü. OCR/sohbet korunması, çoklu çağrı, kesirlerin Türkçe ekleri ve geniş doğal dil kapsamı henüz sınanmaz. Hazır suffix kuralı inference'a verilmez. GPU ve bağımsız dil denetimi henüz yapılmadı.
