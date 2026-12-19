<!-- orman:index:start -->

# Discoveries

[Orman](../../README.md) · [Deneyler](../experiments/README.md) · [Bulgular](../discoveries/README.md) · [Araştırma günlüğü](../journal/README.md) · [Modeller](../models/README.md) · [Yol haritası](../roadmap/README.md)

Gözden geçirilmiş, ölçülmüş araştırma bulguları. Bunlar model terfisi veya bağımsız yeniden üretim kanıtı değildir.

[Kaynak Discoveries kaydı](../../research/discoveries/7750e52d4164cdf20d87d767ac41b5e2238a893f98020123ba4e8df5cfd5a1af/discoveries.json)

## Daha büyük beyin her zaman daha iyi değil

Bu küçük görevde modeli yaklaşık 47 kat büyütmek yeni birleşimleri daha iyi çözmesini sağlamadı.

**Kanıt:** 19.330 parametre: 121/144; 902.786 parametre: 118/144 aktarım çifti. Dört başlangıç.

**Sınırlama:** Yalnızca bu görev ve eğitim bütçesi; genişlik, katman ve hesap maliyeti de değişti.

**Deney:** Anlamın Peşinde · Micro 02

## Sınavın anlatım biçimi sonucu değiştirebilir

Aynı anlam ailesinin farklı cümle biçimleri çok farklı sonuçlar verdi.

**Kanıt:** α 0,03: istek aktarımı geliştirmede 0/36, finalde 36/36; doğrudan emir 34/36 ve 19/36.

**Sınırlama:** İki bankanın zorluğu eşit değil; genel Türkçe anlayışı kanıtlanmadı.

**Deney:** Anlamın Peşinde · Micro 02

## Dili daha iyi tahmin etmek, anlamı mutlaka daha iyi çözmek değil

Yardımcı dil hedefi karakter tahminini iyileştirdi; en düşük dil kaybı en iyi aktarımı vermedi.

**Kanıt:** α 0,03: 127/144; α 0,10: 122/144; yalnız karar: 122/144.

**Sınırlama:** Dört başlangıç; küçük farklar kesin üstünlük kanıtı değil.

**Deney:** Anlamın Peşinde · Micro 02

## Basit yöntemler güçlü bir kontrol

Aynı kelimeleri farklı sıraya koyan çiftlerde kelime torbası başarısız oldu, fakat şablonu bilen özel kural tüm çiftleri çözdü.

**Kanıt:** Kelime torbası 0/576; konumlu karakter n-gram 349/576; şablon kuralı 576/576 geliştirme çifti.

**Sınırlama:** Eski Micro 03 bankası; özel kural bağımsız öğrenici değil.

**Deney:** Micro 03 · Banka denetimi

## Yardımcı dil öğrenimi tek başına çözüm değil

Yardımcı dil hedefi bazı aktarım türlerinde fayda gösterdi ama en zor yeni anlatım + yeni birleşimde artış olmadı.

**Kanıt:** Orta model final %34,46; α 0,10 %36,34. Birleşik aktarım 145/576 → 127/576.

**Sınırlama:** Dört başlangıç ve kontrollü veri; farkın kesinliği gösterilmedi.

**Deney:** Anlamın Peşinde · Micro 03 v2

## Ezber ile genelleme farklı şeyler

Aynı dersleri daha uzun süre tekrarlamak eğitim bankasını kusursuz öğretti; yeni sorulardaki başarı çok az arttı.

**Kanıt:** α 0,03, 2.400 adım: eğitim %100, geliştirme %39,47. 600 adımda geliştirme %37,41.

**Sınırlama:** Dört başlangıç; bağımsız final yok. Bu eğitim düzeninde gözlenen sonuç.

**Deney:** Uzun Ders Denemesi

## Farklı anlatımlar yeni ifadeleri anlamaya yardım edebilir

Aynı sayıda dersle daha çeşitli anlatımlar, yeni ifade biçimlerine aktarımı artırdı; bilinen ifadelerde yeni birleşim başarısı düştü.

**Kanıt:** Yalnız karar: yeni anlatım %22,31 → %33,42; bilinen anlatım/yeni birleşim %68,75 → %57,47; genel %37,70 → %39,55.

**Sınırlama:** Dört başlangıç; geliştirme bankası, bağımsız final yok.

**Deney:** Binbir Anlatım Operasyonu

## Parçaları birlikte doğru bağlamak zor

Öğretilen örnekler neredeyse kusursuz öğrenildi; yeni cümlelerde bütün rollerin birlikte doğruluğu çok düşük kaldı.

**Kanıt:** Final eşit ağırlıklı karşıt çift başarısı: soldan sağa %3,44; iki yönlü %3,50.

**Sınırlama:** Dört başlangıç; iki yönlü dikkat belirgin avantaj göstermedi. Dil denetimi eksik, sınav bankaları eşit zorlukta değil.

**Deney:** Lego Çalıştayı

## Kelimelerin rollerini ayrı öğrenmek yararlı

BPE ve karışık eğitimde aynı encoder ile paylaşımlı kelime başlığı yeni birleşimleri daha iyi çözdü.

**Kanıt:** Final: bütünsel başlık %20,39; kelime başlığı %60,97. Dört başlangıç.

**Sınırlama:** Yalnız dar kim/kimi/kime görevi; kelime sınırları hazır, başlık yapısı ve etkin parametreler değişiyor.

**Deney:** Gece Vardiyası I — Türkçenin Şifresi

## Bilinen kelimeleri birleştirmek yeni köklere aktarmaktan farklı

En iyi ham metin kolu bilinen köklerin üç aktarım ekseninde kusursuz; yeni köklerde çok zayıf.

**Kanıt:** BPE/Kademeli/Kelime: 100/100/100/8,4/2,1 yüzde; eşit eksen ortalaması %62,09.

**Sınırlama:** Yeni kökler ve sentetik adlar ayrı tutulmuş olsa da banka bağımsız dil denetiminden geçmedi.

**Deney:** Gece Vardiyası I — Türkçenin Şifresi

## Öğretim sırasının etkisi modele bağlı

Kademeli öğretim BPE kelime kolunda az faydalı, harf kelime kolunda zararlı.

**Kanıt:** BPE %60,97 → %62,09; harf %48,56 → %29,05. Aynı örnek sayısı ve çokluğu.

**Sınırlama:** Tek müfredat ve dört başlangıç; her eğitim sırası için genellenemez.

**Deney:** Gece Vardiyası I — Türkçenin Şifresi

## Basit ek öğrenicisi hâlâ güçlü bir kontrol

Eğitimdeki kelime sonlarını sayan kontrol, sinir ağlarından daha iyi yeni kök aktarımı sağladı.

**Kanıt:** Final eşit eksen ortalaması %93,68; en iyi ham metin sinir ağı %62,09.

**Sınırlama:** Kontrol ilk üç kelimenin kişi olduğunu biliyor; olası rollerin permütasyonları arasında seçim yapıyor. Genel Türkçe çözümü değil.

**Deney:** Gece Vardiyası I — Türkçenin Şifresi

## Kelime içi konum yeni köklere aktarımı güçlendirdi

Harf tabanlı kelime odaklı model, kelime içi konumla daha iyi genelledi.

**Kanıt:** Final %68,07 → %95,42; aynı 80.140 tahsis edilmiş parametre, seed ve örnek sırası. Dört seed: %95,69 / %97,92 / %97,57 / %90,49.

**Sınırlama:** Dar durum eki–rol eşleşmesi; kelime sınırları hazır. Eşit örnek sayısı, FLOP eşitliği gösterilmedi.

**Deney:** Eklerin Sırrı — Yerini Unut

## Yeni köklerde başarı belirgin biçimde arttı

Kazanan harf modeli yeni kelime köklerinde de durum eklerinden rol çıkarabildi.

**Kanıt:** Beş final ekseni: %100 / %100 / %100 / %89,24 / %87,85.

**Sınırlama:** Bu bankada eklerin görevleri sabit; bağımsız dil denetimi yok.

**Deney:** Eklerin Sırrı — Yerini Unut

## İyi temsil az eğitimle yüksek başarı sağlayabilir

Kazanan yöntemin geliştirme başarısı 100 adımdan sonra çok az değişti.

**Kanıt:** Geliştirme 100 adım %93,04; 4000 adım %93,49. 32 örnek/adım.

**Sınırlama:** Ara adımlar finalde sınanmadı; genel eğitim süresi sonucu değil.

**Deney:** Eklerin Sırrı — Yerini Unut

## Basit ek öğrenicisi hâlâ güçlü

Eğitim verisinden öğrenilen son-harf kontrolü bu dar görevde sinir ağına üstün.

**Kanıt:** Final kontrol %100; en iyi sinir ağı %95,42.

**Sınırlama:** Kontrol üç rolün permütasyonu ve ilk üç kelimenin aday olduğunu biliyor.

**Deney:** Eklerin Sırrı — Yerini Unut

## Aynı kelime farklı görevler taşıdığında bağlam gerekli

Yalnızca hedef kelimeyi gören kol karşıt grupları çözemedi; bağlama erişen kollar çözdü.

**Kanıt:** Yakın %0, Uzak %69,79, Çift %74,31 final eşit eksen ortalaması; dört seed.

**Sınırlama:** Aynı yüzey biçimine farklı etiketler bilerek verilmiştir; hedef hazır işaretli. Genel dil başarısı değil.

**Deney:** Yakın Bak, Uzak Bak Çalıştayı

## Yerel ve genel dikkat birleşimi umut verici

Çift Göz Uzak Göz karşısında iki seed kazandı, iki seed berabere kaldı.

**Kanıt:** Final %74,31 karşı %69,79; yeni anlatım %62,50 karşı %56,25; ortak yeni kök/anlatım %62,50 karşı %53,13. N-gram kontrolü %71,53.

**Sınırlama:** Dört seed ve tek sentetik banka; fark kesin mimari üstünlük değil. Dikkat ve kelime konumu kullanımı birlikte değişiyor.

**Deney:** Yakın Bak, Uzak Bak Çalıştayı

## Sahiplik ipuçlarını doğru kişiye bağlamak zor

İki bağlamlı kol da belirsiz örneklerde dinleyiciyi gereksiz yere seçebildi.

**Kanıt:** Her iki kol: sahiplik üçlü grup %57,14; belirsiz etiket 128/224 doğru, 96/224 dinleyici tahmini. Onun/senin yanında içeren final belirsizlik şablonunda 0/64 doğru.

**Sınırlama:** Belirsizlik sınıfı seçimi ölçüldü, olasılık kalibrasyonu değil. Şablonlar bağımsız dil denetiminden geçmedi.

**Deney:** Yakın Bak, Uzak Bak Çalıştayı

## Bağlamlı görevde daha uzun tekrar genellemeyi artırmadı

Çift Göz geliştirme bankasında erken plato yaptı; eğitim grupları eksiksiz çözüldü.

**Kanıt:** 50 ve 1500 adımda geliştirme eşit eksen %64,58; dört seed sonunda eğitim 144/144 grup.

**Sınırlama:** Ara adımlarda final sınanmadı; veri çeşitliliği ve mimari etkisi ayrıştırılmadı.

**Deney:** Yakın Bak, Uzak Bak Çalıştayı

## Eski dersleri karıştırmak önceki performansı korudu

Karışık ve hatırlatan eğitim her iki mimaride ilk üç dersin eğitim gruplarını korudu.

**Kanıt:** Çift Göz saf kademeli %0 / %0,52 / %0; karışık ve hatırlatan %100 / %100 / %100. Bağ Avcısı saf %6,25 / %6,25 / %5,49; diğerleri %100. Dört seed, aynı örnek çokluğu.

**Sınırlama:** Eğitim örneklerinde ölçüldü; kalıcı hafıza veya görülmemiş eski görevler kanıtı değil.

**Deney:** Bağ Okulu — Hatırlayan Öğrenci

## Eski sınavda kusursuzluk yeni yapılara taşınmadı

Çift Göz karışık eğitimle dört başlangıçta eski bankayı kusursuz çözdü, yeni yapı bankasında zorlandı.

**Kanıt:** Eski %100, yeni %12,08 karşıt üçlü; yeni tekil doğruluk %49,61.

**Sınırlama:** Yeni aday liste sırası da değişti; metin sıralı değerlendirmede %29,67. Yeni şablonlar bağımsız dil denetiminden geçmedi.

**Deney:** Bağ Okulu — Hatırlayan Öğrenci

## Adaya özel ortak puanlayıcı yeni yapılarda daha başarılı

Bağ Avcısı karışık ve hatırlatan koşullarda Çift Göz’den daha yüksek yeni yapı puanı aldı.

**Kanıt:** Karışık %39,58 karşı %12,08; hatırlatan %37,67 karşı %12,25. Basit kontrol %40.

**Sınırlama:** Aktif çıktı başları farklı; tahsis edilmiş parametre eşitliği aktif hesap eşitliği değil. Kontroller ek dersleri görmedi. Dört seed.

**Deney:** Bağ Okulu — Hatırlayan Öğrenci

## Hatırlatan sıra saf kademeli sırayı aştı

Örnek sayısı ve çokluğu eşitken ders sırası öğrenmeyi ve önceki ders performansını değiştirdi.

**Kanıt:** Yeni final Çift Göz karışık %12,08, hatırlatan %12,25, saf %0; Bağ Avcısı %39,58 / %37,67 / %8.

**Sınırlama:** Hatırlatan sıra bazı ileri örnekleri erken de gösteriyor; karışık eğitime genel üstünlük kanıtlanmadı.

**Deney:** Bağ Okulu — Hatırlayan Öğrenci

## Donuk ön eğitimli çekirdek yeni sembollerde fayda sağladı

3000 adım ön eğitimli donuk çekirdek dört eşleştirilmiş başlangıçta rastgele donuk çekirdeği geçti.

**Kanıt:** Yeni final karşıt üçlü %45,83 ve %1,17; fark 44,66 yüzde puan. Dört seed.

**Sınırlama:** Aynı geçiş kuralları, yeni kod kitabı; farklı mantık veya dil aktarımı kanıtı değil.

**Deney:** Anahtarların Dansı — Sembol Köprüsü

## Ön eğitim yeni örneklerden öğrenmeyi hızlandırdı

Yeni dünyadaki erken geliştirme avantajı, son adımlarda küçüldü.

**Kanıt:** 160 adımda 3000 ön eğitimli donuk %44,01, sıfırdan serbest %1,82. 400 adımda %45,57 ve %39,84.

**Sınırlama:** Ön eğitim maliyeti hesaba katıldığında toplam hesap tasarrufu gösterilmedi.

**Deney:** Anahtarların Dansı — Sembol Köprüsü

## Kısmi kaynak başarısı aktarımı engellemedi

1500 ve 3000 adım ön eğitimden sonra kaynak eğitim grupları tam, kaynak final düşük; yine de donuk kontrolü aştılar.

**Kanıt:** Kaynak final %46,22 / %48,05; hedef final %44,66 / %45,83. Hiçbir kaynak geliştirme %90 olmadı.

**Sınırlama:** Aynı kural, değişen semboller. 1500 ve 3000 arasındaki küçük fark genel doz optimumunu kanıtlamaz.

**Deney:** Anahtarların Dansı — Sembol Köprüsü

## Daha uzun olay dizilerinde aktarım sınırlı

Yeni uzun dizilerde üçlü başarı düşük kaldı.

**Kanıt:** 3000 adım ön eğitimli donuk %16,54; sıfırdan serbest %15,23; rastgele donuk %0,39.

**Sınırlama:** Uzun dizi genellemesi yeterli değil; dört seed, aynı sentetik dünya.

**Deney:** Anahtarların Dansı — Sembol Köprüsü

## Az veriyle araç çağrısı öğrenilebilir, ancak matematik zor

İlk öğrenci bağımsız sınavda bazı araçları öğrendi; bu sonuç doğal sohbet yeteneği değildir.

**Kanıt:** Eğitim 41/91, bağımsız sınav 46/73.

**Sınırlama:** Tek başlangıç, sınırlı insan kaynaklı banka.

**Deney:** Grow · İlk Öğrenci

## Tekrar, yeni sorulara aktarımı artırmadı

240 adımdan 2400 adıma geçerken eğitim hatırlaması kusursuzlaştı; bağımsız sınav aynı kaldı.

**Kanıt:** 41/91 → 91/91 eğitim; 46/73 → 46/73 bağımsız sınav.

**Sınırlama:** Tek başlangıç; bağımsız sınav aynı, mimari ve veri sabit.

**Deney:** Grow · Sabırlı Öğrenci

## Anlam aileleri yeni örneklerde fayda gösterdi

Çeşitli insan kaynaklı örneklerle yeni sınav iyileşti, eski sınav ve eski derslerde gerileme oldu.

**Kanıt:** Yeni sınav 13/20 → 17/20; eski sınav 51/73 → 46/73 \(aileler\), 48/73 \(aile + transfer\).

**Sınırlama:** Tek başlangıç; yeni sınav yalnız 20 soru.

**Deney:** Grow · Anlam Aileleri

## Ders çeşitliliği matematik aktarımını güçlendirdi

Aynı bütçede eski dersler yerine karma aileler özellikle küçük modellerde daha başarılı.

**Kanıt:** 184 bin: 9/50 → 36/50; 603 bin: 13/50 → 35/50 yeni matematik.

**Sınırlama:** Beş başlangıç; yalnız 10 ayrı yeni matematik sorusu; veri bankaları farklı.

**Deney:** Grow · Gece Vardiyası

## Kapasiteyi artırmak tek başına yeterli değil

Karma aileler ile büyük modeller aynı adım bütçesinde küçük modellerin gerisinde kaldı.

**Kanıt:** Yeni matematik: 184 bin 36/50, 603 bin 35/50, 1,53 M 29/50, 5,66 M 15/50.

**Sınırlama:** Eşit adım, eşit hesap maliyeti değil; büyük modeller daha farklı optimizasyon isteyebilir.

**Deney:** Grow · Gece Vardiyası

## Eski deneyimlerin tekrarı unutmayı sınırladı

Kademeli eğitimde eski derslerin karıştırılması eski becerilerin korunmasına yardım etti.

**Kanıt:** 603 bin: tekrarsız 23/540 → çapa ile 538/540 eski ders; bağımsız sınav 140/365 → 239/365.

**Sınırlama:** Beş başlangıç; bu müfredat ve modelle sınırlı.

**Deney:** Grow · Gece Vardiyası

## Tek başına matematik, bağlamlı matematiğe taşınmadı

Bağlam içinde düzeltme ve önceki sonucu kullanma yeteneği zayıf kaldı.

**Kanıt:** 603 bin karma aileler: yeni matematik 35/50, konuşma içi matematik 1/20.

**Sınırlama:** Farklı sınav bankaları; dört bağlamlı matematik sorusu beş başlangıçta.

**Deney:** Grow · Gece Vardiyası

## Durum öğrenimi ezberi aşamadı

Üç modelin eğitim bankası 1200 adımda tamamen öğrenildi; yeni konuşmalarda yaklaşık %20 başarı korundu.

**Kanıt:** 2400 adım: A 36/160, B 28/160, C 36/160; eğitim A/B 395/395, C 390/395.

**Sınırlama:** 79 eğitim, 32 ayrı doğrulama; beş başlangıç; doğal cevap değil metin parçası seçimi.

**Deney:** Bağlamın Anatomisi I · Canlı Bilgi

## Güncelleme yeni alanlara taşınmadı

Üç model de kişi güncellemesi ve sayı kısmi güncellemesi transferinde başarısız oldu.

**Kanıt:** Her mimari için 0/20 kişi güncelleme ve 0/20 sayı kısmi güncelleme.

**Sınırlama:** Her ilişki dört ayrı soru × beş başlangıç.

**Deney:** Bağlamın Anatomisi I · Canlı Bilgi

## Bellek yuvaları kullanılıyor olmayabilir

Bellek okumasını sıfırlamak doğrulama başarısını belirgin değiştirmedi.

**Kanıt:** C açık 33/160, kapalı 34/160; D açık 32/160, kapalı 31/160.

**Sınırlama:** Diğer hesaplama yolları açık kaldı; sonuç belleğin genel olarak işe yaramadığını kanıtlamaz.

**Deney:** Bağlamın Anatomisi II · Canlı Bağlar

## Doğru cevap sayısı tek başına yeterli değil

Doğru sayıda seçim yapmaya zorlamak yalnız küçük iyileşme sağladı.

**Kanıt:** A 34→35, B 34→38, C 33→36, D 32→35 /160.

**Sınırlama:** Sınavda verilen doğru cevap sayısı yalnız tanısal müdahale, gerçek model başarısı değil.

**Deney:** Bağlamın Anatomisi II · Canlı Bağlar

## Dört mimari de aynı ezber sınırına takıldı

Soruya özel dikkat, dört bellek yuvası ve kapılı bellek belirgin genelleme üstünlüğü göstermedi.

**Kanıt:** Eğitim her model 395/395; doğrulama A/B 34/160, C 33/160, D 32/160.

**Sınırlama:** 32 ayrı doğrulama deneyimi, beş başlangıç; model büyüklükleri farklı.

**Deney:** Bağlamın Anatomisi II · Canlı Bağlar

## Tekil bağlama başarısı kestirme ile açıklanabilir

İlk aşamadaki yüksek skor tek başına nesne-değer hizalamasını kanıtlamıyor. İki ilişki olunca başarı düşüyor.

**Kanıt:** Tekil A/B 118/120; ayırma A 312/688, B 323/688.

**Sınırlama:** İki başlangıç, sentetik kısa şablonlar; tekil aşamada konum kestirmesi %100.

**Deney:** Bağlamın Anatomisi III · Anlamın Atomları

## Tekli güncelleme, seçici güncellemeden daha kolay

Soru odaklı model tekli güncellemede daha yüksek başarı gösterdi, birden çok bağın korunmasında zorlandı.

**Kanıt:** Tekli güncelleme B 384/468; koruma B 357/912; karşıt çift 25/568.

**Sınırlama:** İki başlangıç, farklı aşama ve sınav bankaları; tek başına mimari nedenini belirlemez.

**Deney:** Bağlamın Anatomisi III · Anlamın Atomları

## Öğrenilebilir hizalama ayırma başarısını yükseltti

Öğrenilebilir içerik hizalaması ve göreli konum ağırlıkları, soru odaklı kontrolü belirgin biçimde geçti.

**Kanıt:** B 493/1032; C 1031/1032; D 1028/1032. Parametreler B 68.688, C/D 71.384.

**Sınırlama:** 344 farklı sentetik soru × 3 başlangıç. Mimari değişikliği çok bileşenli; hangi alt bileşenin etkili olduğu ayrı sınanmadı.

**Deney:** Anlamın Atomları — Bağın Peşinde

## Yeni sözcüklerde bağlama genellemesi

C aynı kısa şablonlarda görülmemiş sözcükler ve kurmaca sözcüklerde başarılı oldu.

**Kanıt:** Yeni birleşim 576/576; yeni sözcük 360/360; kurmaca 95/96; karşıt çift 514/516.

**Sınırlama:** Şablonlar ortak; karşıt çiftler örtüşebilir. Gerçek doğal dil veya bağımsız sınav değil.

**Deney:** Anlamın Atomları — Bağın Peşinde

## Seçici güncelleme büyük ölçüde öğrenildi

Hizalama, güncellenen ile korunan bilgiyi ayırt etmeye katkı sağladı.

**Kanıt:** Koruma B 561/1368, C 1270/1368, D 1248/1368. C yeni birleşim 528/528; yeni sözcük 413/480; fiyat alanı transferi 224/240; kurmaca 105/120.

**Sınırlama:** 456 farklı soru × 3 başlangıç. Fiyat daha önceki aşamalarda görüldü; tamamen yeni alan değil, yeni ilişki-alan birleşimi.

**Deney:** Anlamın Atomları — Bağın Peşinde

## Yardımcı etiket zorunlu görünmüyor

C ek hizalama hedefi olmadan güçlü sonuç verdi; D tekli güncellemede daha iyi, C korumada daha iyi.

**Kanıt:** Güncelleme C 679/702, D 692/702; koruma C 1270/1368, D 1248/1368.

**Sınırlama:** Üç eşleşmiş başlangıç, farkın istatistiksel güvenilirliği belirlenmedi.

**Deney:** Anlamın Atomları — Bağın Peşinde

## Koruma eğitimi öncesi bile kısmi birleşim transferi

Ayırma ve tekli güncelleme derslerinden sonra koruma aşamasına ilk kez geçmeden önce C ve D önemli başarı gösterdi.

**Kanıt:** Önce B 453/1368, C 973/1368, D 1033/1368; sonra B 561, C 1270, D 1248. C son ayırma 1010/1032, güncelleme 678/702.

**Sınırlama:** Aynı sentetik şablon ailesi, üç ardışık öğrenme yolu. Önceki aşamalarda görülmeyen birleşim; bağımsız doğal dil kanıtı değil.

**Deney:** Anlamın Atomları — Bağın Peşinde

## Atomik ön eğitim doğal span seçiminde avantaj sağladı

P aynı hizalama mimarisinin sıfırdan eğitilen C kolunu iki kontrol noktasında geçti.

**Kanıt:** 240 adım B 13/96, C 17/96, P 25/96; 1200 adım B 15/96, C 16/96, P 23/96.

**Sınırlama:** 32 tekrar kullanılan doğal soru × 3 başlangıç; P daha fazla hesaplama ve sentetik ders aldı; bağımsız sınav değil.

**Deney:** Anlamın Atomları — Türkçeye Dönüş

## Alanlar arası transfer kısmen gerçekleşti

Ön eğitimli kol özellikle koruma ve gönderim birleşimlerinde daha iyi.

**Kanıt:** 1200 adım alanlar arası B 5/48 C 7/48 P 15/48; P koruma 8/12, gönderim 6/12, güncelleme 1/12, kısmi güncelleme 0/12.

**Sınırlama:** 16 farklı soru × 3 başlangıç; gerçek doğal yanıt üretimi ölçülmedi.

**Deney:** Anlamın Atomları — Türkçeye Dönüş

## Doğal derslerin tamamını ezberlemek genellemeyi çözmedi

Üç kol doğal eğitim bankasını tam öğrendi fakat yeni sorularda düşük başarı kaldı.

**Kanıt:** 1200 adım her kol 237/237 eğitim; P doğal teşhis 25/96→23/96.

**Sınırlama:** Atomik beceri korunumu ölçülmedi; azalma tek başına unutma kanıtı değil.

**Deney:** Anlamın Atomları — Türkçeye Dönüş

## Çoklu doğal değer seçimi çözülemedi

Tüm kolların son çoklu değer ve karşıt çift başarısı sıfır.

**Kanıt:** Her kol 0/21 çoklu değer, 0/12 karşıt çift \(1200 adım\).

**Sınırlama:** 7 çoklu soru ve 4 karşıt çift × 3 başlangıç; aday ve sıralı span başlığı ortak.

**Deney:** Anlamın Atomları — Türkçeye Dönüş

## Doğal eğitim atomik becerileri aşındırdı

Normal ince ayarda eski yetenekler geriledi.

**Kanıt:** Bağlama 1215→1005/1290; güncelleme 757→319/780; seçici güncelleme 1470→1032/1704.

**Sınırlama:** Üç başlangıç; ortak sentetik şablonlar ve tekrar kullanılan teşhis sınavları.

**Deney:** Anlamın Atomları — Öğrenileni Koru

## Dondurma becerileri korudu fakat doğal uyumu sınırladı

Donmuş atomun hash değeri ve üç atomik sınav skoru değişmedi.

**Kanıt:** Atomik 1233/1290, 756/780, 1488/1704 sabit; doğal 12/96, eğitim 102/237.

**Sınırlama:** Yalnız span başlığı eğitildi; farklı kısmi dondurma seçenekleri sınanmadı.

**Deney:** Anlamın Atomları — Öğrenileni Koru

## Eski derslerin tekrarı unutmayı azalttı

Tekrarlı kol atomik becerileri korudu ve doğal teşhis sınavında en yüksek skoru aldı.

**Kanıt:** R bağlama 1206→1265/1290; güncelleme 761→762/780; seçici güncelleme 1492→1529/1704; doğal R 23/96, P 19/96, F 12/96.

**Sınırlama:** R fazladan 600 adım aldı; aynı seed numaralarında ön eğitim hashleri farklı, nedensel etki tam ayrıştırılmadı.

**Deney:** Anlamın Atomları — Öğrenileni Koru

## Doğal çoklu değer seçimi hâlâ çözülemedi

Atomik beceri korunsa da doğal çoklu cevap seçimi başarısız.

**Kanıt:** P/F/R 0/21 \(her kol 7 soru × 3 başlangıç\); doğal eğitim sonunda P ve R 237/237.

**Sınırlama:** 32 eski doğal soru; doğal cevap üretimi değil, sıralı kaynak span seçimi.

**Deney:** Anlamın Atomları — Öğrenileni Koru

## Eş başlangıç ve eş ders bütçesi doğrulandı

R ve J her seed için aynı ön eğitim ve doğal başlık snapshotından başladı.

**Kanıt:** 6/6 koşu; 69.120 gerçek ders gösterimi.

**Sınırlama:** J ek kayıp hesabı içerir; FLOP bütçesi eşit değil.

**Deney:** Anlamın Atomları — Köprüye Hazırlık

## Ek kelime hedefi doğal seçimi sınırlı iyileştirdi

J küçük avantaj sağladı, uzayan eğitimde iki kol da geriledi.

**Kanıt:** 240 adım R 17/96, J 22/96; 480 adım R 15/96, J 18/96.

**Sınırlama:** 32 tekrar kullanılan soru × 3 başlangıç; bağımsız yeni sınav değil.

**Deney:** Anlamın Atomları — Köprüye Hazırlık

## Çoklu doğal bilgi seçimi çözülmedi

Her iki model de birden fazla değer seçimi sorularında başarısız.

**Kanıt:** R 0/21, J 0/21; eğitim hatırlama 79/79.

**Sınırlama:** 7 farklı çoklu soru × 3 başlangıç; doğal cevap üretimi ölçülmedi.

**Deney:** Anlamın Atomları — Köprüye Hazırlık

## Atomik yetenekler tekrar ile korundu

J özellikle bağlama ve seçici güncellemede güçlü sonuç verdi.

**Kanıt:** Bağlama ön %93,4, R %96,3, J %98,7; seçici güncelleme ön %88,3, R %89,3, J %93,2.

**Sınırlama:** Sentetik ortak şablonlar; doğal Türkçeye aktarım garantisi değil.

**Deney:** Anlamın Atomları — Köprüye Hazırlık

## Doğal köprü dersleri hatırlanıyor, genelleme sınırlı

Karışık yeni dersler yüksek eğitim hatırlaması sağladı ancak yeni doğal sorularda eski eğitim kontrolünü belirgin biçimde geçmedi.

**Kanıt:** M eğitim 342/351, yeni sınav 27/180; O 25/180; G 7/180. M seed 7,6,14/60; O 6,10,9/60.

**Sınırlama:** 60 farklı soru ×3 seed; eğitim ve sınav sözcük/şablon örtüşmesi var; O ve M ders içeriği ve çeşitliliği farklı; kaynak span seçimi, doğal cevap değil.

**Deney:** Anlam Köprüsü

## Çoklu seçimde küçük ilerleme, büyük açık

Yeni köprü dersleri ilk küçük doğal çoklu seçim başarısını gösterdi; yanlış değer seçimleri sürüyor.

**Kanıt:** Çoklu O0 M6 G4/114; karşıt çift O0 M3 G0/21. M 153 yanlış değerlendirmede 98 doğru sayıda değer; 31 yanlışta tekrar eden seçilmiş metin. M eksik değer 192/303, O216/303, G188/303.

**Sınırlama:** 38 çoklu soru ve 7 çift ×3; metin tekrarı aynı kaynak span demek değildir. Yanlış sayıda değer seçimi ve yanlış bilgi seçimi birlikte bulunabilir.

**Deney:** Anlam Köprüsü

## Kesintisiz blok öğretimi doğal hatırlamayı düşürdü

Aynı örnek çokluğu ve başlangıçla grup blokları, karışık sıraya göre daha düşük doğal hatırlama ve teşhis üretti.

**Kanıt:** G eğitim 113/351, M342/351; G eski sınav0/96, M24/96; G yeni7/180, M27/180. Atom replay iki kolda aynı.

**Sınırlama:** Bu tek blok sırası ve bütçe; doğal replay ayrı sınanmadı, bütün curriculum yöntemlerine genellenemez.

**Deney:** Anlam Köprüsü

## Atomik replay temel kombinasyonları korudu

Karışık doğal eğitimde atomik yeni kombinasyon becerileri büyük ölçüde korundu; bazı alt ölçümler değişti.

**Kanıt:** M aşama 2 yeni birleşim709→707/720, aşama4 480→472/480, aşama5 672→672/672; aşama5 yeni sözcük442→532/600, alan aktarımı260→247/288.

**Sınırlama:** Her alt ölçüm 3 seed; ön-son ek replay ve doğal eğitim birlikte etkili; replay olmayan kontrol bu deneyde yok.

**Deney:** Anlam Köprüsü

## Ayrı soru odağı eşleşmiş kontrolü geçti

Q üç seed boyunca M kontrolünden daha iyi; yeni parametre eklenmedi.

**Kanıt:** M 5/60,5/60,6/60; Q 10/60,9/60,8/60. Toplam 16/180 ve 27/180; her ikisi 89.916 parametre.

**Sınırlama:** 60 eski köprü sorusu ×3; bağımsız doğrulama değil. Önceki Anlam Köprüsü M de 27/180; araştırma geneli rekoru değil.

**Deney:** Seçimin Anatomisi

## Çoklu bilgi birleşimi çözülmedi

Ayrı odak ve seçim geri beslemesi ağırlıklı olarak tekil bilgide iyileşme gösterdi.

**Kanıt:** Tekil M9 Q19 R16 A20/66; çoklu M7 Q8 R6 A6/114; eğitim recall M349 Q351 R345 A351/351.

**Sınırlama:** 38 çoklu ve 22 tekil soru ×3. R/A 2304 ek parametre; sonuç bu geri besleme biçimine özgü.

**Deney:** Seçimin Anatomisi

## Doğru adet tek başına yeterli değil

Çoklu sorularda altın adet oracle teşhisi düşük kaldı.

**Kanıt:** Doğal çoklu M7 Q8 R6 A6/114; oracle M11 Q11 R9 A10/114. İlk 5 kapsama M146 Q133 R140 A135/237.

**Sınırlama:** Oracle yalnız ilk n slotun STOP dışı argmax; forward tekrar yapılmadı. Top5 altın slot kapsaması, ortak doğru çözüm garantisi değil.

**Deney:** Seçimin Anatomisi

## Q ile atomik beceriler korundu

Replay ile atomik kombinasyonlar yüksek kalırken bazı yeni sözcük ve alan testleri iyileşti.

**Kanıt:** Q bağlama 708→707/720; güncelleme 480→479/480; seçici 672→672/672; seçici yeni sözcük 461→507/600; alan 258→267/288.

**Sınırlama:** Üç seed, tekrar kullanılan kontrollü atomik sınavlar; replay olmayan yeni kontrol yok.

**Deney:** Seçimin Anatomisi

## Tekil öğretim tekil seçimi güçlü biçimde iyileştirdi

Tekil ve karışık dersler yeni bağlamlarda tekil seçimi büyük ölçüde öğrendi.

**Kanıt:** N74 S191 C9 B189/192; yeni bileşim N70 S191 C6 B191/192.

**Sınırlama:** Üç seed, sentetik iki varlık/iki özellik; doğal genelleme kanıtı değil.

**Deney:** Birleşimin Anatomisi

## Birleşik ders tek başına yeterli değil

Karışık öğretim en dengeli sonuç verdi, birleşik seçim düşük kaldı.

**Kanıt:** Yeni bağlam birleşik N8 S2 C24 B32/192; yeni bileşim N6 S1 C6 B11/192.

**Sınırlama:** Eşit giriş sayısı, hedef slot bütçesi farklı; üç seed.

**Deney:** Birleşimin Anatomisi

## Soru sırası değişince seçim çoğunlukla değişmedi

İki sırayı da doğru cevaplama tüm sentetik teşhislerde sıfır.

**Kanıt:** Yeni bağlam B93/96 çiftte aynı seçim dizisi; sırasız doğru B64/192, sıralı B32/192; iki sıra doğru 0/96.

**Sınırlama:** Aynı diziler boş/yanlış dizileri de içerir; sıra sorunun tek nedeni değildir.

**Deney:** Birleşimin Anatomisi

## Doğal dil aktarımı sınırlı kaldı

Sentetik birleşik öğretim doğal köprü sınavında büyük sıçrama oluşturmadı.

**Kanıt:** N23 S22 C26 B28/180.

**Sınırlama:** 60 tekrar kullanılan doğal soru ×3; bağımsız sınav değil.

**Deney:** Birleşimin Anatomisi

## Sıra ve hizalama birleşik seçimi geliştirdi

PL kontrollü birleşik seçimde Q kontrolünü belirgin geçti.

**Kanıt:** Yeni ayrık bağlam Q35 PL166/192; yeni ayrık çapraz birleşim Q5 PL164/192. Her iki sırayı doğru: Q0 PL73/96 ve Q0 PL74/96.

**Sınırlama:** Üç seed, sentetik ikili seçim; doğal dile veya üçlü seçimlere genellenemez.

**Deney:** Sıranın Anatomisi

## Göreli sıra tek başına yetersiz

Seçime özel hizalama tek başına iyileştirdi; göreli sıra ile birleştiğinde daha güçlü sonuç verdi.

**Kanıt:** Ayrık bağlam Q35 P29 L135 PL166 T167/192; ayrık çapraz birleşim Q5 P6 L111 PL164 T151/192.

**Sınırlama:** PL ile T farkı minibatch gruplama ve sıralamayı birlikte değiştiriyor; üstünlük kesin değil.

**Deney:** Sıranın Anatomisi

## Yeni soru kalıpları ve doğal dil açık kaldı

Kontrollü sıra başarısı doğal sorulara taşınmadı.

**Kanıt:** Yeni sözcük çoklu Q14 P10 L83 PL79 T82/192; yeni sözdizimi Q0 P0 L0 PL0 T9/192; doğal teşhis Q20 P21 L28 PL22 T18/180.

**Sınırlama:** Yeni sözcük ve sözdizimi yalnız sentetik eğitim bankasına göre ayrık; doğal sınav tekrar kullanıldı.

**Deney:** Sıranın Anatomisi

## PL ile atomik beceriler korundu

Atomik kombinasyonlar yüksek kaldı; alan aktarımı iyileşti.

**Kanıt:** PL bağlama 711→717/720; güncelleme 480→479/480; seçici 672→672/672; alan aktarımı 262→270/288.

**Sınırlama:** Üç seed, eski atomik sınavlar; replay olmayan yeni kontrol yok.

**Deney:** Sıranın Anatomisi

## Sözcük çeşitliliği yeni sözcüklerde yararlı

Birleşik soru ve sözcük çeşitliliği yeni kelimelerde kontrolü geçti.

**Kanıt:** B 65/192, V 63/192, W 82/192, VW 95/192.

**Sınırlama:** Sentetik kelime ayrımı; doğal Türkçe doğrulaması değil.

**Deney:** Yaşayan Anlam

## Yeni soru biçimleri hâlâ zayıf

Soru çeşitliliği bazı yeni kalıplarda fayda gösterdi ancak genelleme zayıf.

**Kanıt:** fresh\_language B0 V16 W1 VW2/288; V seed sonuçları 1,15,0. new\_syntax B4 V5 W0 VW4/192.

**Sınırlama:** Üç seed; V etkisi ağırlıklı tek seed. Aynı kontrollü dünya.

**Deney:** Yaşayan Anlam

## Çeşitlilik bilinen biçimlerde maliyet taşıdı

Kontrol yeni bağlam ve yeni bileşimde en yüksek birleşik başarıyı verdi.

**Kanıt:** new\_context B147 V136 W113 VW128/192; new\_composition B128 V112 W100 VW115/192.

**Sınırlama:** Eşit örnek bütçesi; eşit token ya da FLOP değil.

**Deney:** Yaşayan Anlam

## Doğal Türkçede belirgin sıçrama yok

Doğal köprü teşhisi düşük kaldı.

**Kanıt:** B28 V30 W32 VW27/180; çoklu B3 V1 W5 VW2/114.

**Sınırlama:** Tekrar kullanılan teşhis; bağımsız doğal sınav değil.

**Deney:** Yaşayan Anlam

## Soru çeşitliliği yeni kalıplara aktarımı artırdı

Geniş çeşitlilik, yeni soru kalıplarında birleştirme başarısını artırdı.

**Kanıt:** B 3, D 39, F 20, DF 42/192; tekil B99 D166 F98 DF153/192.

**Sınırlama:** 32 sentetik bağlam × iki sıra × üç seed; önceki sınav tekrar kullanıldı.

**Deney:** Sorunun Anatomisi

## Çeşitlilik eski birleştirme başarısını düşürdü

Geniş soru çeşitliliği eski soru biçimlerinde maliyet yarattı.

**Kanıt:** Yeni bağlam B171 D116 F166 DF122/192; yeni birleşim B160 D92 F149 DF106/192.

**Sınırlama:** Örnek bütçesi eşit; soru uzunluğu ve ifade dağılımı farklı; unutma nedeni izole edilmedi.

**Deney:** Sorunun Anatomisi

## Tamamen yeni anlatımlar hâlâ zor

Yardımcı odak bazı yeni anlatımlarda iyileşme sağladı, ancak sonuç düşük kaldı.

**Kanıt:** Fresh language B20 D12 F35 DF22/288; fresh language + words B17 D36 F20 DF33/288.

**Sınırlama:** 48 bağlam × iki sıra × üç seed; sentetik bankaya göre yeni, genel Türkçe doğrulaması değil.

**Deney:** Sorunun Anatomisi

## Doğal Türkçe sıçraması gerçekleşmedi

Doğal teşhis sınavında odak tek başına en yüksek toplamı aldı; çoklu seçim düşük.

**Kanıt:** B22 D22 F30 DF15/180; çoklu B2 D3 F4 DF0/114.

**Sınırlama:** 60 eski insan sorusu × üç seed, bağımsız sınav değil; F önceki çalışmalarda denenmiş sınavda ölçüldü.

**Deney:** Sorunun Anatomisi

## Dar anlatım tanıdık biçimlerde güçlü

Dar kontrol yeni bağlam ve bileşimde karışık öğretimi geçti.

**Kanıt:** Yeni bağlam B161 D123 M112 E124/192; yeni bileşim B162 D108 M104 E116/192.

**Sınırlama:** Üç seed, önceki sentetik sınavlar; eşli örnekleme önceki Lab’dan farklı.

**Deney:** Anlamın Eşleri

## Eşanlam tutarlılığı bazı birleşimlerde iyileşme sağladı

Aynı karışık veri ile simetrik KL, bazı tanıdık bileşim sınavlarında artış gösterdi.

**Kanıt:** M104→E116/192 yeni bileşim; fresh\_composition M98→E128/192; seed yeni bileşim M26,33,45 E32,26,58.

**Sınırlama:** Üç seed; her seed aynı yönde değil; eşit örnek, eşit hesap değil.

**Deney:** Anlamın Eşleri

## Tamamen yeni anlatımlar hâlâ zor

Tutarlılık kaybı yeni söz dizimini çözmedi.

**Kanıt:** new\_syntax B2 D8 M4 E2/192; equiv\_fresh B28 D8 M7 E12/288; equiv\_fresh\_words B16 D12 M12 E16/288.

**Sınırlama:** Yeni kalıplar sentetik bankaya göre ayrık; bağımsız insan doğrulaması değil.

**Deney:** Anlamın Eşleri

## Doğal çoklu bilgi genellemesi düşük kaldı

Toplam doğal puan hafif artarken çoklu seçim artmadı.

**Kanıt:** Doğal B20 D26 M28 E31/180; çoklu B3 D2 M6 E3/114.

**Sınırlama:** 60 eski doğal soru × üç seed; aynı test tekrar kullanıldı.

**Deney:** Anlamın Eşleri

## Geniş anlatım kolu farklı anlatımlarda ilerledi

V daha önce kullanılmayan sentetik soru biçimlerinde M kontrolünü geçti.

**Kanıt:** fresh\_language M33 X89 V139/288; fresh\_language\_words M20 X28 V88/288; synthesis\_fresh M58 V126/288.

**Sınırlama:** 48 bağlam × 2 soru × 3 seed; V-X ek anlatım çeşitliliğini ölçer, M-V birden fazla değişken içerir. Doğal dil genellemesi değil.

**Deney:** Anlamın Birliği

## Tutarlılık kayıplarının etkisi karışık

Aynı karışık veriyle tutarlılık bazı yeni anlatımları iyileştirdi, eski bileşimlerde her zaman avantaj sağlamadı.

**Kanıt:** new\_composition M188 E163 C192 X178/192; fresh\_language M33 E52 C76 X89/288.

**Sınırlama:** Üç seed, tekrar kullanılan sentetik sınavlar; eşit örnek ve slot bütçesi, eşit FLOP değil.

**Deney:** Anlamın Birliği

## İkiden üçe aktarım oluşmadı

Üç cevaplı kısa sentetik sorularda tüm kollar neredeyse sıfır kaldı.

**Kanıt:** Her kolda iki grup × 288; toplam 1/3456 \(X yeni sözcük grubunda 1/288\).

**Sınırlama:** Üçlüler sentetik eğitimde yoktu; doğal insan derslerinde bulunabilir. Modelin dört slotu \(STOP dahil\) var.

**Deney:** Anlamın Birliği

## Atomik beceriler korunurken doğal Türkçe sınırlı kaldı

V eski doğal teşhiste en yüksek toplama ulaştı, temel kombinasyonlar yüksek kaldı.

**Kanıt:** Köprü M32 V37/180, V çoklu 8/114; V atomik yeni kombinasyon 714/720, 478/480, 672/672.

**Sınırlama:** Eski insan sınavı tekrar kullanıldı; bağımsız doğrulama değil. Replay olmayan yeni kontrol yok.

**Deney:** Anlamın Birliği

## Üçlü öğretim üçlü seçim becerisini oluşturdu

Üçlü dersler olmadan üçlü cevaplar neredeyse sıfır; üçlü derslerle ilerleme var.

**Kanıt:** Yeni şablonlar, bilinen sözcük: M/W/V 0/288; MT 14/288, WT 63/288, VT 68/288. Yeni sözcükle M 2, W 1, V 0, MT 5, WT 18, VT 7/288.

**Sınırlama:** 48 bağlam × 2 soru × 3 seed/grup. Sentetik; üçlü kollar hem cevap sayısını hem gruplamayı değiştiriyor.

**Deney:** Anlamın Katmanları

## Üçlü öğretim ikili başarıyı düşürdü

Üçlü eğitim eklenirken bazı ikili beceriler geriledi.

**Kanıt:** Yeni bağlam birleşimleri M 182→MT 158, W 187→WT 119, V 179→VT 149/192. Yeni anlatım \(unity fresh\) M 104→65, W 209→98, V 132→153/288; son çift istisna.

**Sınırlama:** Eşit örnek ve slot bütçesi; üçlü dersler ikili derslerin yarısını değiştirdi. Unutma ile yetersiz ikili maruziyet ayrıştırılmadı.

**Deney:** Anlamın Katmanları

## Geniş anlatım tek başına güçlü bir kontrol

Yeni anlatım sınavında ek KL kayıpları olmadan geniş dersler daha güçlü sonuç verdi.

**Kanıt:** Yeni unity fresh ikili: M 104, W 209, V 132/288; yeni sözcükler M 63, W 77, V 44/288. W/V aynı eğitim verisi, farklı kayıp.

**Sınırlama:** Tek kayıp ağırlığı \(.25+.25\), üç seed; bütün tutarlılık hedefleri için genel sonuç değil.

**Deney:** Anlamın Katmanları

## Doğal Türkçe aktarımı henüz yükselmedi

Sentetik ilerlemeye rağmen tekrar kullanılan doğal sınavda hiçbir kol karışık kontrolü geçmedi.

**Kanıt:** M 34, W 26, V 28, MT 28, WT 30, VT 32/180. Atomik kombinasyonlar tüm kollarda bağlama ≥704/720, güncelleme 480/480, seçici güncelleme ≥669/672.

**Sınırlama:** 60 eski doğal soru ×3; bağımsız sınav değil. Atomik sınavlar da tekrar kullanılıyor.

**Deney:** Anlamın Katmanları

## Üçlü ders oranı üçlü seçimi artırdı

%50 üçlü batch yeni kalıplarda üçlü seçimi artırdı.

**Kanıt:** Yeni balance\_fresh üçlü W0 WF0 Q30 QF21 H64 HF74/288; yeni kelime W1 WF0 Q12 QF14 H29 HF33/288.

**Sınırlama:** Üç seed; sentetik kontrollü bankalar. Oran, gruplama ve cevap adedi birlikte değişiyor.

**Deney:** Anlamın Dengesi

## İkili ve üçlü beceriler arasında denge sorunu

En yüksek üçlü başarısı, en yüksek ikili başarıyla aynı kolda değil.

**Kanıt:** balance\_fresh ikili W114 WF154 Q134 QF128 H122 HF115/288; üçlü sırasıyla 0,0,30,21,64,74/288.

**Sınırlama:** Tek bir bankadaki sonuç; odak etkisi bütün gruplarda aynı değil.

**Deney:** Anlamın Dengesi

## Doğal Türkçe hâlâ düşük

Soru odağı ve üçlü öğretim doğal dil aktarımını çözmedi.

**Kanıt:** Eski 60 doğal soru ×3: W21 WF29 Q25 QF31 H23 HF25/180.

**Sınırlama:** Tekrar kullanılan doğal teşhis; bağımsız doğrulama değil.

**Deney:** Anlamın Dengesi

## Atomik kombinasyonlar korundu, yeni kelime aktarımı değişti

Bütün kollarda temel atomik kombinasyonlar yüksek kaldı; seçici güncelleme yeni kelime başarısı üçlü yoğun kollarında daha düşük.

**Kanıt:** Bağlama ≥715/720, güncelleme ≥479/480, seçici 672/672 tüm kollar. Seçici yeni kelime W522 WF530 Q522 QF503 H493 HF464/600.

**Sınırlama:** Tekrar kullanılan atomik sınavlar; replay olmayan kontrol yok.

**Deney:** Anlamın Dengesi

## Dağıtılmış kaynak öğretimi ikili seçimi iyileştirdi

T ve RT, yeni çok mesajlı sentetik bağlamlarda kontrolü geçti.

**Kanıt:** Bilinen kelime HF77 R27 T115 RT120/288; yeni kelime HF52 R10 T69 RT71/288.

**Sınırlama:** Eşleşmiş sentetik bağlamlar, üç seed; dönüşüm ek rol işaretleri ve onay cümlesi de içeriyor.

**Deney:** Konuşmanın Anatomisi

## Üçlü seçimde fayda daha sınırlı

Ters sıra ve dağıtılmış kaynak üçlü beceride her koşulda fayda vermedi.

**Kanıt:** Dağıtılmış bilinen HF26 R37 T36 RT30/288; yeni kelime HF6 R13 T21 RT12/288.

**Sınırlama:** En iyi kollar ölçüme göre değişiyor; aynı testler mimari seçimi için kullanıldı.

**Deney:** Konuşmanın Anatomisi

## Doğal Türkçe teşhisinde ilerleme görülmedi

Sentetik çok mesajlı kazanımlar insan sınavına taşınmadı.

**Kanıt:** HF36 R29 T25 RT24/180; 60 soru × 3 seed.

**Sınırlama:** Eski doğal teşhis tekrar kullanıldı; bağımsız yeni insan sınavı değil.

**Deney:** Konuşmanın Anatomisi

## Tek mesaj ve yeni anlatım başarısı korunmadı

Dağıtılmış öğretim çok mesajlı seçimi iyileştirirken bazı tek mesajlı ve yeni anlatımlı sınavlarda gerileme görüldü.

**Kanıt:** Yeni konuşma tek mesaj bilinen HF139 R94 T119 RT107/288; fresh\_language HF89 R38 T66 RT34/288.

**Sınırlama:** 3 seed; veri biçimleri ve öğretim frekansları değişti; nedensellik bu karşılaştırmayla sınırlı.

**Deney:** Konuşmanın Anatomisi

## İki insan bankasının karışımı eski dersleri korudu

Eski insan derslerini tekrar görmek hatırlamayı belirgin artırdı.

**Kanıt:** HF 52/237, T 50/237, H 231/237, HT 233/237 eski eğitim recall.

**Sınırlama:** 79 eski eğitim örneği ×3 seed; eğitim recall, bağımsız genelleme değil.

**Deney:** Yaşayan Türkçe · Hazırlık

## Doğal dile aktarım sınırlı kaldı

İnsan bankalarını karıştırmak bazı sonuçlarda faydalı ancak doğal genelleme düşük.

**Kanıt:** Eski köprü teşhisi HF27 T25 H34 HT31/180; çoklu HF4 T2 H2 HT6/114.

**Sınırlama:** 60 eski köprü sorusu ×3; bağımsız yeni insan sınavı değil; veri sıklığı da değişiyor.

**Deney:** Yaşayan Türkçe · Hazırlık

## Dağınık üçlü bilgi seçimi iyileşebiliyor

Bazı eğitim karışımları farklı mesajlardan üç bilgi seçiminde kontrolü geçti.

**Kanıt:** Bilinen sözcüklerle split triple HF39 T59 H66 HT44/288.

**Sınırlama:** 96 sentetik soru ×3; farklı faktörler birlikte avantaj göstermedi; aynı teşhis bankası.

**Deney:** Yaşayan Türkçe · Hazırlık

## Dağıtılmış sentetik öğretim ikili seçime katkı sağladı

Dağınık bağlamlarda iki bilginin seçimi T ve HT kollarında yükseldi.

**Kanıt:** Bilinen sözcüklerle split multi HF66 T113 H75 HT109/288.

**Sınırlama:** Önceden kullanılan sentetik teşhis; doğal dilde aynı etki doğrulanmadı.

**Deney:** Yaşayan Türkçe · Hazırlık

## Yeni insan dersleri öğrenildi

Yeni banka gösterimleri kaynak seçimi hatırlamasını artırdı.

**Kanıt:** H15 N25 230 N50 250 NS50 241/345.

**Sınırlama:** Eğitim recall; genelleme değil.

**Deney:** Yaşayan Türkçe · Anlamın Kaynağı

## Yeni doğal sınav düşük kaldı

Yeni dersler aktarımda küçük artış sağladı.

**Kanıt:** H3 N25 5 N50 8 NS50 8/171; eski köprü H30 N25 34 N50 32 NS50 24/180.

**Sınırlama:** 57 soru ×3; bağımsız doğrulama değil bundan sonraki deneyler için teşhis.

**Deney:** Yaşayan Türkçe · Anlamın Kaynağı

## Eski değer cezası avantaj göstermedi

NS50 genel yeni kaynak başarısında N50 ile eşit, eski köprüde daha düşük.

**Kanıt:** N50/NS50 8/171; ghost 38/81 ve 34/81; eski köprü 32/180 ve 24/180.

**Sınırlama:** Sadece açık stale span etiketleri; üç seed.

**Deney:** Yaşayan Türkçe · Anlamın Kaynağı

## Doğru adayların sıralaması sorunlu

N25 doğru kaynakları ilk beş adaya daha sık taşıdı ancak tam cevap düşük.

**Kanıt:** Top5 H175 N25 251 N50 224 NS50 238/378; oracle adet H4 N25 11 N50 12 NS50 14/171.

**Sınırlama:** Top5 her slot ayrı; birlikte doğru çözüm garantisi yok. Oracle teşhis.

**Deney:** Yaşayan Türkçe · Anlamın Kaynağı

## Span sınırı kaybı küçük aktarım artışı sağladı

B yeni doğal kaynak seçiminde en yüksek toplamı aldı.

**Kanıt:** N13 M7 B16 MB7/171; yeni eğitim recall N181 M213 B228 MB227/345.

**Sınırlama:** 57 yeniden kullanılan soru ×3; bağımsız doğrulama değil.

**Deney:** Yaşayan Türkçe · Kelimenin İzinde

## Soru adaylarını kaldırmak genel aktarımı artırmadı

Kaynak alanı kısıtı tek başına veya sınır kaybıyla daha düşük kaldı.

**Kanıt:** N13 M7 B16 MB7/171; eski köprü N40 M29 B28 MB32/180.

**Sınırlama:** Aday kısıtı öğrenilmiş davranış değil; aynı veri ve üç seed.

**Deney:** Yaşayan Türkçe · Kelimenin İzinde

## Doğru kaynakla biçim dönüşümü kısmen mümkün

Örnek tabanlı biçim probu kopyadan daha iyi oracle sonucu verdi.

**Kanıt:** 57 soruda copy32, suffix36, question37; ek dönüşümü gereken 25 soruda question11.

**Sınırlama:** Oracle doğru kaynakla çalışır; aynı eğitim bankası, seed bağımsızlığı yok; sinirsel üretici değil.

**Deney:** Yaşayan Türkçe · Kelimenin İzinde

## Biçim dönüşümünden önce kaynak seçimi gerekli

Doğal biçim tam eşleşmesi düşük kaldı.

**Kanıt:** Question biçim probu gerçek N9 M7 B13 MB5/171.

**Sınırlama:** Tam doğal cümle değil; bu biçim probuna özgü.

**Deney:** Yaşayan Türkçe · Kelimenin İzinde

## Paylaşılan adım tek başına uzunluk genellemesi sağlamadı

1–2 değer eğitiminde paylaşılan P/R/C adımları tanıdık renk sorularında başarılı ama 3–10 değerde durma sorunu sürdü.

**Kanıt:** Yeni bağlam tekil ve ikili P/R/C ayrı ayrı 192/192; üçlü P 2/192, R/C 0/192; beşli ve onlu her kol 0/192.

**Sınırlama:** Aynı özellikli sentetik renk dünyası, 64 bağlam × 3 seed. Sonuç bu adım ve STOP tasarımına özgü.

**Deney:** Anlamın Döngüsü

## Ayrı alt sorular uzunluk sorununu izole etti

Aynı bağlamdaki ayrı tekil sorular doğruyken birleşik soru çözülemiyor.

**Kanıt:** Yeni bağlam onlu P ayrı tekil joint 192/192, R 186/192, C 189/192; birleşik hepsi 0/192. Doğru adet P/R/C onlu 0/192.

**Sınırlama:** Oracle alt soruyu açık biçimde verir, doğru kaynak veya cevap vermez. Tek başına hangi mimari bileşenin hatalı olduğunu kanıtlamaz.

**Deney:** Anlamın Döngüsü

## Geri besleme ve kapsam uzunluğu çözmedi

Yumuşak önceki okuma ve soru kapsamı tek başına yeterli olmadı.

**Kanıt:** Yeni bağlam üçlü doğru adet P25, R0, C0/192. Yeni sözcük ikili P139, R110, C125/192. Yeni anlatım ikili P58, R73, C88/192.

**Sınırlama:** Üç seed; P/R/C eşit örnek bütçesi, farklı aktif hesaplama. Yeni sözcük ve anlatım bu bankaya göre.

**Deney:** Anlamın Döngüsü

## Atomik beceriler korunurken doğal aktarım düşük kaldı

Replay ile temel beceriler büyük ölçüde korunurken doğal kaynak seçimi sınırlı kaldı.

**Kanıt:** C dilbilimci 10/171, köprü 32/180, eski 20/93; C atomik yeni kombinasyon bağlama 705→718/720, güncelleme 480→480/480, seçici 672→669/672.

**Sınırlama:** Eski insan sınavları tekrar kullanıldı; yalnız kaynak seçimi, doğal cevap üretimi değil.

**Deney:** Anlamın Döngüsü

## Öğrenilen hedeflerle 1–2 isteğin ötesine genelleme

F/G, tanıdık renk soru kalıplarında 1–2 istekten 3/5/10 isteğe eksiksiz genelledi.

**Kanıt:** Yeni bağlam 3/5/10 için F ve G ayrı ayrı 192/192; P ayrı ayrı 0/192. F/G ters sıra da 192/192, her iki sıra birlikte 192/192.

**Sınırlama:** 64 bağlam × 3 seed; aynı renk ilişkisi, eşsiz değerler, 48 sözcük sınırı. F/G ek sentetik hedef etiketi ve aktif okuyucu kullanır; eşit örnek bütçesi, eşit denetim veya FLOP değil.

**Deney:** Anlamın Hedefleri

## Hedef konumu ve kaynak okuma ayrıştı

Yeni sözdiziminde doğru hedef konumu verilince kaynak okuyucu güçlü kaldı.

**Kanıt:** Yeni anlatım 10 istekte F tam 64/192, oracle hedef 190/192; G tam 96/192, oracle hedef 192/192. F/G hedef tam eşleşmesi sırasıyla 64 ve 96/192.

**Sınırlama:** Oracle yalnız doğru soru konumlarını verir; gerçek hedef tespiti değildir. İki yeni kalıp, seed ve kalıp etkisi yüksek.

**Deney:** Anlamın Hedefleri

## Yeni sözcükler ve uzunluk hâlâ zor

Tanıdık kalıpta yeni sözcüklerle de uzunluk genellemesi kısmen gerçekleşti, ancak zincirin tamamı zayıfladı.

**Kanıt:** Yeni sözcük F 1/2/3/5/10 istek 146/123/100/73/40 doğru /192; G 151/96/71/41/18. F onlu oracle hedef 63/192, hedef tam 88/192.

**Sınırlama:** Sözcük ayrımı bu bankaya göre; tüm tarihsel eğitim verisine göre değil. Uzun sorularda tam eşleşme ölçüsü serttir.

**Deney:** Anlamın Hedefleri

## Sentetik hedef eğitimi doğal dile kendiliğinden taşınmadı

Doğal dersler ortak döngü kaybına girdi, ancak yeni hedef başlığı doğal hedef denetimi almadı; doğal aktarım zayıf.

**Kanıt:** Dilbilimci sınavı P8/171, F0/171, G0/171; köprü P38/180, F11/180, G5/180. F atomik kombinasyon bağlama 711→713/720, güncelleme 480→480/480, seçici 672→672/672.

**Sınırlama:** Doğal sınavlar yeniden kullanıldı; doğal hedef konumu denetimi verilmedi. Sonuç, genel doğal dil yetersizliğinin tek bir sebebini kanıtlamaz.

**Deney:** Anlamın Hedefleri

## Dinamik hedef mekanizması dört ilişki türüne yayıldı

F tanıdık kontrollü dünyalarda 1–10 hedefi eksiksiz seçti.

**Kanıt:** F fresh 1/2/3/5/10: her biri 192/192. P 3/5/10: 0/192.

**Sınırlama:** Tek ilişki/nesne, dört tür; 64 dünya × 3 seed. Doğal Türkçe başarısı değildir.

**Deney:** Anlamın Alanları

## Aynı değerin farklı kaynakları ayırt edilebildi

F tekrarlanan değerlerin farklı kaynaklarını doğru sırada seçti.

**Kanıt:** F repeated 1/2/3/5/10: her biri 192/192.

**Sınırlama:** Kaynak konumuna göre ölçülen sentetik görev; aynı kaynakta birden çok istek veya doğal eş anlam değildir.

**Deney:** Anlamın Alanları

## Yeni kelimeler ve soru biçimleri genellemeyi sınırlıyor

J yeni kelimelerde daha iyi, F yeni soru kalıplarında daha iyi; her ikisi birlikte zor.

**Kanıt:** 10 hedef new\_words J16/192 F1/192; new\_syntax F92/192 J65/192; both J5/192 F3/192.

**Sınırlama:** Aynı eğitim bankası, üç seed. Kontrollü aileler; görülmemiş doğal anlatımlar değil.

**Deney:** Anlamın Alanları

## Doğal kaynak seçiminde dinamik hedef başlığı henüz avantaj sağlamadı

Doğal zayıf denetim F’ye göre yardımcı olsa da döngü kontrolünü geçmedi.

**Kanıt:** Linguist P7 F2 H4 J4/171; bridge P39 F12 H24 J24/180; old P24 F4 H9 J11/93.

**Sınırlama:** Tekrar kullanılan insan sınavları; 1–2 hedefli insan eğitimleri. Doğal biçim üretimi değil kaynak seçimi.

**Deney:** Anlamın Alanları

## 14 hedefe sıfır-atış bileşim

Hedef başlığı eğitimde 1–2 hedef görmesine karşın 14 hedefi birlikte seçebildi.

**Kanıt:** Blok 01 F fresh/repeated/distributed 10: 192/192; long 14: 192/192, P 0/192.

**Sınırlama:** 14 yalnız tek ilişki türü, 48 sözcük sınırı; STOP öğrenilmiş ayrı kapı değil, pozitif hedeflerin tükenmesi.

**Deney:** Gece Vardiyası · Anlamın On Bir Yolu

## Zayıf insan denetimi yeni sözcüklerde umut verici

İnsan cevaplarından hedef marjinali, sentetik yeni kelimelerde yardımcı oldu.

**Kanıt:** Blok 02 F→H new\_words 2: 56→103/192, 10: 0→33/192; 10 hedef seed dağılımı H=1,31,1; both 0→8/192.

**Sınırlama:** 10 hedef kazancı tek seed ağırlıklı, doğal yeni sınav iki kolda 0/60; sentetik hedef etiketleri de kullanılır.

**Deney:** Gece Vardiyası · Anlamın On Bir Yolu

## Aynı nesnenin iki niteliği için özel öğretim gerekli

Çoklu özellik eğitimi çift sorguda anlamlı fark yarattı; kaynak eşleme sınırı sürüyor.

**Kanıt:** Blok 09 CTRL→PROP fresh 2: 11→124/192; seed PROP 38,41,45; 3: 16→22/192; 5: 0→1/192; 10: 0→0/192.

**Sınırlama:** İki nitelik/nesne; ayrı faktörlü okuma anahtarı uygulanmadı; tanıdık sentetik biçimler.

**Deney:** Gece Vardiyası · Anlamın On Bir Yolu

## Grup kapsamı okuma başlığından ayrı darboğaz

Örtük grup başlığı çok sayıda doğru okuma yapabiliyor fakat yanlış kapsam seçiyor.

**Kanıt:** Blok 10 GROUP fresh 10: 140/192, CTRL 0; GROUP fresh 1,2,3,5 toplam 0/768, gold focus oracle 766/768; yanlış örneklerde sıklıkla 10 kaynak seçildi.

**Sınırlama:** Gold focus yalnız teşhis; 10 hedefte dünya tamamı aynı ilişkiye sahip, daha küçüklerde çeldiriciler var; kapsam türü tek ilişki.

**Deney:** Gece Vardiyası · Anlamın On Bir Yolu

## Doğal çoklu dersler henüz doğal genelleme sağlamıyor

Yeni insan dersleri kelime genellemesine yardımcı olurken doğal ve yeni sözdiziminde güvenilir kazanım göstermedi.

**Kanıt:** Blok 11 CTRL→HUMAN new\_words 2:59→118/192, 10:1→13/192; new\_syntax 10:120→55/192; yeni linguist her iki kol 0/60. En iyi yeni linguist 1/60 \(03 J ve 09 PROP ayrı ayrı\).

**Sınırlama:** HUMAN veri bankası ve arite dağılımını birlikte değiştirir; 20 farklı yeni sınav sorusunun üç seed ölçümü, 60 bağımsız soru değil.

**Deney:** Gece Vardiyası · Anlamın On Bir Yolu

## Ek replay ve veri varyasyonlarının sınırları

Dengeli replay düzeni korunmalı; ek eğitim varyasyonları her beceride yararlı değil.

**Kanıt:** Blok 08 H/BURST atomik 4 480/480, 5 672/672; fresh 10 192/192 vs 190/192. Blok 07 H/TURN new\_words 2 102 vs 38/192, distributed 10 191 vs 192/192. Blok 06 H/REP repeated 10 ikisi 192/192.

**Sınırlama:** Farklı bloklar farklı sentetik sınav bankaları; yalnız blok içi karşılaştırma doğrudan yapılabilir.

**Deney:** Gece Vardiyası · Anlamın On Bir Yolu

## Gece vardiyası eşleşmiş bağımsız koşular tamamlandı

11 blok 66 koşu teknik hata olmadan tamamlandı; aynı seed içindeki karşılaştırmalar ortak başlangıç ve ön eğitim hashlerine sahip.

**Kanıt:** 66/66, 0 başarısız, 8.933.760 gösterim, 21155.63 saniye; 11 blokta tüm eşleşmiş başlangıç ve atomik ön eğitim hashleri eşit.

**Sınırlama:** Eşit örnek sayısı eşit aktif hesaplama veya denetim türü değildir; rapor başarıları kaynak seçimi, doğal cevap üretimi değil.

**Deney:** Gece Vardiyası · Anlamın On Bir Yolu

## Soru etkileşimi kapsam seçiciliğini çözmedi

Q 10 hedefte güçlü, ancak karışık dünyada kapsamı seçemiyor.

**Kanıt:** Fresh 1/2/3/5: B,Q,U,PAIR ayrı ayrı 0/768; fresh 10 B157 Q185 U0 PAIR156/192; Q seed 60,61,64. New\_syntax 10 B119 Q166 U0 PAIR145/192.

**Sınırlama:** 10 hedefli dünyada bütün kaynaklar aynı ilişkide; yüksek doğruluk tek başına kapsam kanıtı değil.

**Deney:** Anlamın Kapsamı

## Doğru kaynak ankrajı verildiğinde okuma güçlü kaldı

Küçük toplu isteklerde kapsam başarısızlığı ile okuma ayrışıyor.

**Kanıt:** Fresh 1/2/3/5 Q oracle 192+189+192+189=762/768, olağan çıkarım 0/768. B oracle 765/768, U 765/768, PAIR 764/768.

**Sınırlama:** Oracle gerçek kullanımda yok; tanıdık sentetik biçim, doğal Türkçe sonucu değil.

**Deney:** Anlamın Kapsamı

## Bağımsız BCE ve bağlam tekrarı tek başına kapsamı düzeltmedi

U per-token BCE ve PAIR ortak dünya eğitimi yeterli değil.

**Kanıt:** Contrast dört sorunun aynı anda doğru olduğu dünya sayısı B/Q/U/PAIR 0/192; U fresh 10 0/192. PAIR fresh 1–5 0/768.

**Sınırlama:** PAIR aynı mini-batch içinde zorunlu eşleştirme veya karşılaştırmalı kayıp kullanmadı; bu öneri henüz sınanmadı.

**Deney:** Anlamın Kapsamı

## Atomik temel korundu, doğal yeni sınav ilerlemedi

12 koşu eksiksiz; doğal yeni linguist tüm kollarda başarısız.

**Kanıt:** 12/12, 423360 örnek, 1066.40 sn. Her kolda güncelleme 480/480 ve seçici güncelleme 672/672; yeni linguist her kolda 0/60; eski linguist her kolda 0/171.

**Sınırlama:** Tekrar kullanılan doğal testler; 20 yeni linguist sorusu × 3 seed. Kaynak seçimi, doğal cevap üretimi değil.

**Deney:** Anlamın Kapsamı

## Yerel kaynak ve soru temsillerinin ayrılması kapsam seçimini iyileştirdi

L, soru temsili ile kaynak çevresinin öğrenilebilir uyumluluğunu kullandı.

**Kanıt:** Fresh 1/2/3/5 Q 0/768, L 755/768, LC 750/768. L seed 42/43/44: 247/256,255/256,253/256. L kapsam tam 765/768.

**Sınırlama:** Tanıdık kontrollü grup soruları; yeni bağlamlar. Birden fazla mimari bileşen birlikte değişti; eşit örnek, eşit aktif hesap değil.

**Deney:** Anlamın Boyutları

## Aynı konuşmada farklı kapsamların seçimi gelişti

Ayrı yerel temsil aynı bağlama farklı grup sorularını destekledi.

**Kanıt:** Dört soru birlikte: contrast Q 0/192 L 89/192 LC 91/192; explicit\_contrast L 88/192; multi\_property L 62/192, LC 55/192.

**Sınırlama:** Sabit dört ilişki, sentetik dünya; çoklu özellik bankasında grup sorgusu, serbest karma nesne-özellik sırası değil.

**Deney:** Anlamın Boyutları

## Kapsam ve okuma ayrışıyor; yeni kelimeler ve sözdizimi sınırlı

L tanıdık kapsamda güçlü; uzun cevaplarda okuma ve yeni biçimlerde seçim zayıf.

**Kanıt:** Fresh L 10: 123/192 tam cevap, oracle 124/192, scope F1 yaklaşık 1. Explicit\_new\_words LC 1/2/3/5: 116/74/43/10 \(her biri 192\); fresh new\_words L 1:47/192; both L 1:5/192.

**Sınırlama:** Yeni kelime bankası kontrollü; doğal dil, yeni anlam türü veya sınırsız bağlam kanıtı değil.

**Deney:** Anlamın Boyutları

## Karşıt kayıp tek başına genel üstünlük göstermedi

LC bazı yeni kelime sonuçlarını artırdı; başka bankalarda L daha iyi.

**Kanıt:** Fresh 1–5 L 755/768 LC 750/768; new\_words 1 L 47/192 LC 73/192; new\_syntax 1 L 43/192 LC 17/192; multi\_property joint L 62/192 LC 55/192.

**Sınırlama:** Aynı bağlam mini-batch ve margin karşıt kaybı. Sonuçlar her sınav türü için ayrı, geniş üstünlük yok.

**Deney:** Anlamın Boyutları

## Atomik beceriler korundu; yeni doğal sınav çözülmedi

Tüm kollar seçici güncellemede tam başarıyı korudu; yeni insan sınavı sıfır.

**Kanıt:** 12/12 koşu, 423360 örnek, 1360.99 sn. Her kol güncelleme 480/480, seçici güncelleme 672/672. Yeni linguist her kol 0/60; L eski linguist 1/171, bridge 15/180, old 5/93.

**Sınırlama:** Tekrar kullanılan doğal tanı bankaları, 20 yeni linguist sorusu × 3 seed; doğal yanıt üretimi ölçülmedi.

**Deney:** Anlamın Boyutları

## Kaynak başına soru dikkati seçicilik ve dışlamayı iyileştirdi

A ile yeni seçici soru bankasında ilerleme, ancak düşük mutlak başarı.

**Kanıt:** Only L 0/192 A 43/192; exclude 5 L 0/192 A 41/192; exclude 9 L 0/192 A 23/192.

**Sınırlama:** Exclude 5 A seed 42/43/44: 0/8/33 doğru \(64’er\). Güçlü seed bağımlılığı; doğal genelleme yok.

**Deney:** Anlamın Karşıtları

## A tanıdık toplu kapsamı korudu; yeni anlatımda gerileme

A mevcut toplu isteklerde güçlü; yeni sözdiziminde L daha iyi.

**Kanıt:** Fresh 1–5 L 744/768 A 756/768; 10 L 145/192 A 162/192. New\_syntax 10 L 40/192 A 17/192.

**Sınırlama:** Karşılaştırma aynı bankada; alanlar ve sentetik anlatımlarla sınırlı.

**Deney:** Anlamın Karşıtları

## Yeni kelimelerde hem okuma hem seçim sorunlu

A doğru hedef verilince okumada ilerledi ancak kendi başına seçim zayıf.

**Kanıt:** New\_words 1 L 36/192 A 49/192 tam; oracle read L 117/192 A 148/192; A focus exact 52/192. Only A TP192 FP458 FN0.

**Sınırlama:** Oracle doğru kaynak hedef konumunu verir, doğal Türkçe tavanı değildir; skor ve normlar eski raporda yok.

**Deney:** Anlamın Karşıtları

## Doğal sınav ve karşıt kayıp genel üstünlük göstermedi

Tüm kollar yeni doğal sınavda sıfır; A/AC farklı bankalarda farklı sonuç.

**Kanıt:** 12/12 koşu; 423360 örnek; 1912.83 sn. Yeni linguist 0/60 her kol. Only AC 46/192, A 43/192; exclude 5 AC 21/192, A 41/192.

**Sınırlama:** 20 doğal soru × 3 seed; eski bankalar tekrar kullanıldı; kesin mimari üstünlük veya doğal konuşma başarısı değil.

**Deney:** Anlamın Karşıtları

## Yeniden eğitimde hem kapsam hem okuma kaybı

Öğrenci bazen doğru cevabı biliyor ama seçemiyor; çoğunlukla doğru hedefi ilk sıraya da koyamıyor.

**Kanıt:** Boyutlar L, fresh 191/192 tam, top1 192/192, oracle 192/192; new\_words 65/192 tam, top1 114/192, oracle 141/192. Yanlış hedef sayısı 98/192; 35/98 top1 doğru.

**Sınırlama:** Aynı eğitim protokolü, farklı ağırlık hashleri; tek hedefli kontrollü sınav.

**Deney:** Hatanın Anatomisi

## Açık ilişki bankasında hedef sıralaması güçlü

Fiyat veya renk açıkça yazıldığında model daha sık doğru hedefi ilk sıraya koyuyor, ancak kaynak seçimi hâlâ zor.

**Kanıt:** Boyutlar L new\_words 114/192 top1; explicit\_new\_words 183/192 top1, 79/192 tam, oracle 112/192.

**Sınırlama:** Farklı bağlam bankaları; doğrudan eşleştirilmiş neden-sonuç deneyi değil.

**Deney:** Hatanın Anatomisi

## Yeni kelimelerde marj daralması ve yanlış kaynak

Doğru ve yanlış adaylar arasındaki fark küçülüyor; okuma hataları harf hatası değil yanlış kaynak seçimidir.

**Kanıt:** Boyutlar L medyan kapsam marjı fresh 16.85, new\_words 3.59. 51/192 oracle hata, tamamı other\_source\_span. Ortalama local norm 10.90→10.02; projected match norm 14.03→13.13.

**Sınırlama:** Norm farkı nedensellik kanıtı değil. Kaynak pointer yanlış span seçiyor; harf üretmiyor.

**Deney:** Hatanın Anatomisi

## Sabit eşik tek başına yeterli değil

Bazı seçicilik sorularında doğru cevap üst sıralarda ama seçim hatalı; yeni kelimelerde sıralama da bozuluyor.

**Kanıt:** Boyutlar L new\_words sabit eşik taraması -2,-1,-.5,0,.5,1,2: 58,60,62,65,63,63,63/192; A contrasts only top1 118/192, tam 23/192; oracle 182/192.

**Sınırlama:** Eşik taraması test üzerinde tanısal; eşik seçimi veya genelleme iddiası yok.

**Deney:** Hatanın Anatomisi

## Eğitim sırası tekrarlandı, ağırlıklar birebir değil

Dokuz koşu tamamlandı; eski modellerin birebir aynısı olmadıklarından sonuçları bağımsız tekrar olarak değerlendiriyoruz.

**Kanıt:** 9/9 koşu; 360720 örnek; 1414.74 sn. Tüm schedule\_match true; initial/pretrain/final match false.

**Sınırlama:** Ağırlıklar önceki raporlarda bulunmuyor; kesin yeniden üretim değil.

**Deney:** Hatanın Anatomisi

## Harf eğitimi bazı yeni kelimelerde faydalı

Yardımcı karakter kaybı yeni kelimelerde bazı kapsam ve cevap sınavlarını iyileştirdi.

**Kanıt:** L 65/192 → E 73/192 \(1 hedef\); L 15/192 → E 29/192 \(3 hedef\); açık yeni kelime 77/192 → 106/192.

**Sınırlama:** Üç seed; tek hedefte her seed iyileşmedi; doğal sınavda kazanım yok.

**Deney:** Kelimenin Anatomisi

## Sondan hizalama tek başına yeterli değil

Sağdan karakter konumu yeni kelime genellemesini iyileştirmedi.

**Kanıt:** L 65/192, R 52/192, RE 49/192 yeni kelime tek hedef.

**Sınırlama:** Bir karakter konumu mimarisi; Türkçe ek öğreniminin tüm biçimlerini dışlamaz.

**Deney:** Kelimenin Anatomisi

## Karakter yeniden oluşturma zayıf

Yardımcı görevde bilinmeyen diziler tam olarak yeniden oluşturulamadı.

**Kanıt:** E 610/3048 karakter, 0/384 tam dizi; RE 611/3048 karakter, 0/384 tam dizi.

**Sınırlama:** Rastgele diziler; uzunluk veriliyor, doğal sözcük yazımı değil.

**Deney:** Kelimenin Anatomisi

## Karar eşiği taraması tek başına yeterli değil

Sabit eşik taraması yeni kelimelerde sınırlı kazanç gösterdi.

**Kanıt:** L 65/192 \(eşik 0\), taramadaki en iyi 66/192 \(eşik 1\); E 73/192 \(0\), taramadaki en iyi 73/192; E top1 129/192, oracle okuma 119/192.

**Sınırlama:** Sınav üzerinde tanısal tarama; eşik seçimi veya yeni bağımsız sınav değil.

**Deney:** Kelimenin Anatomisi

## Kontrollü kazanım korunuyor, doğal Türkçe çözülmedi

Harf yardımcı eğitimi kontrollü kapsamı korudu; yeni insan sınavında tüm kollar sıfır.

**Kanıt:** E fresh 1–5: 761/768; L 745/768; yeni linguist her kol 0/60. 12/12 tamamlandı, seed başına başlangıç atom/head hashleri eşleşti.

**Sınırlama:** Yeniden kullanılan insan sınavı tanısal; yeni doğal veri değil.

**Deney:** Kelimenin Anatomisi

## Karar eşiği tek hedefte sınırlı fayda sağladı

Karar eşiği tek hedefte sınırlı fayda sağladı

**Kanıt:** E 50/192, T 74/192; tanıdık 1–5 E 763/768, T 764/768.

**Sınırlama:** Üç başlangıç; yeniden eğitim; tek hedefli yeni kelime kontrollü.

**Deney:** Kararın Anatomisi

## Birleşik karar yöntemi çoklu yeni kelimelerde umut verici

Birleşik karar yöntemi çoklu yeni kelimelerde umut verici

**Kanıt:** E→NT: 3 hedef 14→32/192; 5 hedef 5→25/192; 10 hedef 1→14/192.

**Sınırlama:** NT beş hedef seed sonuçları 0,24,1/64; kazanım istikrarlı değil.

**Deney:** Kararın Anatomisi

## Okuma ve seçim birlikte sınırlıyor

Okuma ve seçim birlikte sınırlıyor

**Kanıt:** Yeni kelime tek hedef oracle E 104/192, NT 134/192; top1 E 119/192, NT 134/192; yanlış hedef sayısı E 95/192, NT 88/192.

**Sınırlama:** Oracle kaynak odaklarını verir; yeni doğal dil başarısı değil.

**Deney:** Kararın Anatomisi

## Dışlama için karar kalibrasyonu yeterli değil

Dışlama için karar kalibrasyonu yeterli değil

**Kanıt:** only: E 1/192, N/T/NT 0/192; exclude 5: E 2/192,N 1/192,T 0/192,NT 1/192.

**Sınırlama:** Ayrı bir dışlama mimarisi bu deneyde sınanmadı.

**Deney:** Kararın Anatomisi

## Kontrollü başarı sürüyor, doğal sınav çözülmedi

Kontrollü başarı sürüyor, doğal sınav çözülmedi

**Kanıt:** 12/12 tamamlandı, 527040 gösterim; her kol yeni linguist 0/60; her seed içinde başlangıç atom ve başlık hashleri eşleşti, tam başlangıç hashleri farklı.

**Sınırlama:** Bağımsız atom ön eğitimi sonrası tam ağırlıklar eşit değil; tekrar kullanılan doğal sınav.

**Deney:** Kararın Anatomisi

## Yalnızca hedef seçimini ve sıralamasını değiştirdi

D kolunda eşleşmiş aynı bağlamlarda yalnızca ifadesi, hem çoklu seçimleri azalttı hem doğru hedefin üst sıraya çıkmasını sağladı.

**Kanıt:** Normal/lütfen/yalnızca: çoklu seçim 141/142/60 /192; top1 165/167/190; tam doğru 50/49/131; oracle 191/191/192.

**Sınırlama:** 3 seed × 64 bağlam. Eğitimde only tek hedefliydi; genel seçicilik öğrenildiği veya yalnızca tek cevap kısayolu olduğu kanıtlanmadı.

**Deney:** Anlamın Alternatifleri

## Hedef seçimi ve kaynak okuma ayrışıyor

D kolu doğru odak verilince okumada çok daha başarılıydı.

**Kanıt:** D minimal normal: oracle 191/192, tam doğru 50/192, doğru odak 50/192.

**Sınırlama:** Oracle tanısal ve altın odak kullanır; gerçek inference başarısı değildir.

**Deney:** Anlamın Alternatifleri

## Aynı kaynak birden çok kez okunabiliyor

Bağımsız seçilen farklı konumlar aynı kaynak spanına işaret edebiliyor.

**Kanıt:** D, minimal\_focus-0-1: gold\_focus \[9\], selected\_focus \[9,22\], selected\_indices \[28,28\], beyaz iki kez.

**Sınırlama:** Tek somut örnek ve mevcut decoder davranışı. Otoregresif EOS hatası değil.

**Deney:** Anlamın Alternatifleri

## Dışlanan nesnenin seçilmesi önemli hata

S kolunda kompakt 5 hedefli dışlamada istenen hedeflerin çoğu seçiliyor ama yasak hedef de sıkça ekleniyor.

**Kanıt:** Dışlanan hedef 137/192; öncesindeki istenen hedefler 476/489, sonrasındakiler 461/471; tam 44/192.

**Sınırlama:** Farklı örneklerin gözlemsel dağılımı; konumun nedensel etkisi veya her bağlama genelleme kanıtlanmadı.

**Deney:** Anlamın Alternatifleri

## Son doğal Türkçe sınavında aktarım görülmedi

Dört kolun son doğal Türkçe sınavında tam kaynak başarısı sıfır kaldı.

**Kanıt:** Handover: son doğal Türkçe bankasında A/D/S/DS tümü 0 doğru.

**Sınırlama:** Bu ölçüm ilgili bankaya ve kaynak seçimi görevine özgü; genel Türkçe kapasitesi sonucu değildir.

**Deney:** Anlamın Alternatifleri

## Küçük dünya ve çift kanal birlikte otomatik iyileşme sağlamadı

Kompakt beş hedefli dışlamada tek kanallı küçük dünya en yüksek, çift kanallı küçük dünya en düşük tam başarıyı verdi.

**Kanıt:** A 9/192; D 24/192; S 44/192; DS 1/192.

**Sınırlama:** 3 seed, tek banka. Küçük dünya yarım eğitim setinde ilgisiz örnekleri azaltır; saf dünya büyüklüğü etkisi değildir.

**Deney:** Anlamın Alternatifleri

## Çok özellikli eğitim dünyaları önde

Dört kollu ana sınavda çok özellikli eğitim kolları tek özellikli kolları üç seed boyunca geçti.

**Kanıt:** A: 1205/2304; B: 1188/2304; C: 1674/2304; D: 1632/2304. Tek özellik %51,93; çok özellik %71,74.

**Sınırlama:** Tek özellikli dünyada dört, çok özellikli dünyada iki nesne var; saf özellik zenginliği etkisi belirlenmedi. Üç seed, tek deney bankası.

**Deney:** Anlamın Dünyası

## Doğal kaynak dili doğal sınavda avantaj sağladı

Çok özellikli doğal kaynaklı D kolu, doğal çok özellik sınavında C kolundan daha başarılı.

**Kanıt:** C 322/576; D 433/576. Ana karma sınavda C 1674/2304, D 1632/2304.

**Sınırlama:** Doğallık yalnızca kaynak cümlesinde değişti; günlük sohbet aktarımı kanıtlanmadı.

**Deney:** Anlamın Dünyası

## Yeni ad ve değerlere doğal kaynak aktarımı

D kolu doğal yeni sözcük sınavında C kolunu geçti.

**Kanıt:** C 186/576; D 315/576.

**Sınırlama:** Kontrollü yapay nesne ve değer adları, gerçek dünyadaki genel OOV anlama kanıtı değil.

**Deney:** Anlamın Dünyası

## Değişen bağlamda cevap değişimi güçlendi

Doğal karşıolgusal sınavda D, C kolundan daha iyi tam cevap verdi.

**Kanıt:** C 228/384; D 300/384.

**Sınırlama:** Sayılar tekil soru doğruluğudur, her iki karşıt dünya çiftini birlikte geçme oranı değildir.

**Deney:** Anlamın Dünyası

## Beş hedefli doğal sınavda ilerleme ama düşük başarı

Doğal beş hedefli sınavda D kolu C kolunu geçti; hâlâ çoğu soru yanlış.

**Kanıt:** C 23/192; D 58/192.

**Sınırlama:** Sabit metin sırası; 48 kelime sınırı nedeniyle rakip özellik sayısı kısıtlı.

**Deney:** Anlamın Dünyası

## İnsan yazımı sınavlara aktarım düşük

Dört kolun insan yazımı karma sınav sonuçları düşüktür.

**Kanıt:** A 16/504; B 16/504; C 24/504; D 17/504 \(linguist, bridge, old, new\_linguist\).

**Sınırlama:** İnsan bankaları önceki görevleri de içerir; kontrollü kaynak dili etkisini tek başına ölçmez.

**Deney:** Anlamın Dünyası

## Seçim mekanizması gereğinden fazla hedef seçiyor

Birleşimde 0/576 tam başarı; 458/576 soruda dört hedef çıktı. 683 doğru kaynak bulundu, 1498 yanlış kaynak eklendi.

**Kanıt:** Birleşimde 0/576 tam başarı; 458/576 soruda dört hedef çıktı. 683 doğru kaynak bulundu, 1498 yanlış kaynak eklendi.

**Sınırlama:** Dört lambalı kontrollü dünyalar; neden henüz kanıtlanmadı.

**Deney:** Anlamın Sınırları

## Hedefi gösterince okuma çalışıyor

Birleşim oracle okuma 684/684; yalnızca oracle okuma 1260/1260.

**Kanıt:** Birleşim oracle okuma 684/684; yalnızca oracle okuma 1260/1260.

**Sınırlama:** Oracle gerçek model başarısı değildir; hedef konumunu sınav verir. Yeni ev adlarında okuma da düşüktür \(941/3252\).

**Deney:** Anlamın Sınırları

## Eski dünyalara aktarım çöktü

Aynı beş eski sınav grubunda önceki deney 4447/9216; yeni deney 15/9216.

**Kanıt:** Aynı beş eski sınav grubunda önceki deney 4447/9216; yeni deney 15/9216.

**Sınırlama:** Yeni deney sıfırdan başlar; bu, devam eden modelde unutmanın kanıtı değildir. Ön eğitim hashleri de farklı.

**Deney:** Anlamın Sınırları

## Temel atomik okuma büyük ölçüde korunuyor

Son atomik sınavlar toplam 14692/15096.

**Kanıt:** Son atomik sınavlar toplam 14692/15096.

**Sınırlama:** Toplam mikro doğruluk; tek başına bileşik beceri kanıtı değil.

**Deney:** Anlamın Sınırları

## Eksik bilgi başarısı boş cevaplarla şişebiliyor

Eksik bilgi 150/576: 114 doğru boş cevap, 36 doğru dolu cevap; açık olumsuz bilgi 68/576: 66 boş, 2 dolu.

**Kanıt:** Eksik bilgi 150/576: 114 doğru boş cevap, 36 doğru dolu cevap; açık olumsuz bilgi 68/576: 66 boş, 2 dolu.

**Sınırlama:** Boş cevap ile gerçekten eksik bilgili nesneyi seçmek ayrı ölçülmeli.

**Deney:** Anlamın Sınırları

## Ev adlarına aktarım henüz yok

Ev isimli sanal sınav 1/1728; oracle 941/3252.

**Kanıt:** Ev isimli sanal sınav 1/1728; oracle 941/3252.

**Sınırlama:** Hiçbir gerçek cihaza erişilmedi. Kişisel adlar yayın öncesi çıkarılmalı.

**Deney:** Anlamın Sınırları

## İleri pencere sınırlı iyileşme sağladı

Ana sınav A 47/480; B 75/480; C ve D 0/480.

**Kanıt:** Ana sınav A 47/480; B 75/480; C ve D 0/480.

**Sınırlama:** Tek seed ve kısa eğitim; neden ayrıştırılmadı.

**Deney:** Seçim Operasyonu · Smoke

## Eğitim örnekleri dahi öğrenilemedi

Tanıdık 64 soruda A 2, B 3, C 0, D 0 doğru.

**Kanıt:** Tanıdık 64 soruda A 2, B 3, C 0, D 0 doğru.

**Sınırlama:** Tanıdık altküme; bağımsız genelleme ölçümü değil.

**Deney:** Seçim Operasyonu · Smoke

## Dört adayın tamamını seçme eğilimi

A 62/64, B 40/64, C ve D 64/64 probda dört çıktı seçti.

**Kanıt:** A 62/64, B 40/64, C ve D 64/64 probda dört çıktı seçti.

**Sınırlama:** Çıktı sayısı tek başına doğru kimlikleri kanıtlamaz.

**Deney:** Seçim Operasyonu · Smoke

## Boş cevap grupları başarıyı taşıdı

A missing 47/48; B missing 30/48, unknown 45/48. Ana sınavda only, exclude, combine bütün kollarda 0/48.

**Kanıt:** A missing 47/48; B missing 30/48, unknown 45/48. Ana sınavda only, exclude, combine bütün kollarda 0/48.

**Sınırlama:** Bu gruplar boş ve boş olmayan cevapları içerir; doğru cevapların hepsi boş değildir.

**Deney:** Seçim Operasyonu · Smoke

## Geniş pencere ve zor negatif birlikte öğrenmeyi açtı

Uzak renk bilgisinde eski E ve sadece zor negatif F 12/24, sadece geniş pencere G 16/24, birlikte H 24/24 tam cevap.

**Kanıt:** Uzak renk bilgisinde eski E ve sadece zor negatif F 12/24, sadece geniş pencere G 16/24, birlikte H 24/24 tam cevap.

**Sınırlama:** Sekiz örnekli, üç seed, sıfırdan eğitim; doğal dil genellemesi kanıtlanmadı.

**Deney:** Seçimin Temeli · Smoke

## Yardımcı kayıp olmadan da öğrenebiliyor

H ve I eğitim 24/24; yeni adlar H 77/144, I 99/144; yeni ad ve renkler H 4/144, I 38/144.

**Kanıt:** H ve I eğitim 24/24; yeni adlar H 77/144, I 99/144; yeni ad ve renkler H 4/144, I 38/144.

**Sınırlama:** H–I karşılaştırması bu küçük dünyaya özgü; diğer görevlerde yardımcı kaybın etkisi ölçülmedi.

**Deney:** Seçimin Temeli · Smoke

## Doğru sıralama doğru seçimi garanti etmiyor

H yeni ad ve renkler: ortalama aday sıralama başarısı %83,3, tam cevap 4/144 \(%2,8\).

**Kanıt:** H yeni ad ve renkler: ortalama aday sıralama başarısı %83,3, tam cevap 4/144 \(%2,8\).

**Sınırlama:** Sıralama oracle adayları kullanır; eşik, yanlış ek hedefler ve okuma etkileri ayrıca ayrıştırılmalı.

**Deney:** Seçimin Temeli · Smoke

## Eğitim ezberi anlam kanıtı değil

Dengeli ters etiket kontrolü K eğitim 24/24, yeni adlarda 30/144; aday sıralaması %50.

**Kanıt:** Dengeli ters etiket kontrolü K eğitim 24/24, yeni adlarda 30/144; aday sıralaması %50.

**Sınırlama:** Ters etiketler dört bağlamdan ikisinde çevrildi; bağımsız rastgele etiket testi değil.

**Deney:** Seçimin Temeli · Smoke

## Yeni renkler hâlâ zor

I eğitim 24/24, yeni adlar 99/144, yeni ad ve renkler 38/144.

**Kanıt:** I eğitim 24/24, yeni adlar 99/144, yeni ad ve renkler 38/144.

**Sınırlama:** Sınavda yeni ad ve renk birlikte değişiyor; tek başına renk etkisi bu raporda ayrıştırılmadı.

**Deney:** Seçimin Temeli · Smoke

## Sabit eşik güçlü bir başlangıç

Sabit Eşik 1331/1920; Akıllı Eşik 1018/1920; Boşluk Eğitimi 1322/1920; Akıllı Eşik + Boşluk 1342/1920.

**Kanıt:** Sabit Eşik 1331/1920; Akıllı Eşik 1018/1920; Boşluk Eğitimi 1322/1920; Akıllı Eşik + Boşluk 1342/1920.

**Sınırlama:** Üç seed, kontrollü sabit sözdizimi, sıfırdan eğitim; günlük dile aktarım kanıtı değil. Öğrenilen eşik tek başına avantaj göstermedi.

**Deney:** Seçimin Ölçeği · Smoke

## İki hedeften dokuz hedefe

Akıllı Eşik + Boşluk: 5 hedef 151/240, 9 hedef 156/240; eğitimde en çok 2 hedef.

**Kanıt:** Akıllı Eşik + Boşluk: 5 hedef 151/240, 9 hedef 156/240; eğitimde en çok 2 hedef.

**Sınırlama:** Üç seed, kontrollü sabit sözdizimi, sıfırdan eğitim; günlük dile aktarım kanıtı değil. Uzun bağlam ve yeni mutlak konumlar da değişiyor.

**Deney:** Seçimin Ölçeği · Smoke

## Boş hedef eğitimi yardımcı olabilir

Sabit eşik: boş hedef eğitimi yok 338/480, var 396/480; akıllı eşik: yok 347/480, var 367/480.

**Kanıt:** Sabit eşik: boş hedef eğitimi yok 338/480, var 396/480; akıllı eşik: yok 347/480, var 367/480.

**Sınırlama:** Üç seed, kontrollü sabit sözdizimi, sıfırdan eğitim; günlük dile aktarım kanıtı değil. Boş küme, bilinmeyen bilgi mantığı değildir.

**Deney:** Seçimin Ölçeği · Smoke

## Yeni isimler yeni renklerden kolay

Akıllı Eşik + Boşluk: bilinen 401/480, yeni isim 390/480, yeni renk 274/480, ikisi yeni 277/480.

**Kanıt:** Akıllı Eşik + Boşluk: bilinen 401/480, yeni isim 390/480, yeni renk 274/480, ikisi yeni 277/480.

**Sınırlama:** Üç seed, kontrollü sabit sözdizimi, sıfırdan eğitim; günlük dile aktarım kanıtı değil. Yalnızca bu sözcük kümeleri ve şablon için.

**Deney:** Seçimin Ölçeği · Smoke

## Akıllı eşik tek başına yeterli değil

Boş örneksiz sabit eşik 1331/1920, dinamik eşik 1018/1920; boş örnekli kollar 1322/1920 ve 1342/1920.

**Kanıt:** Boş örneksiz sabit eşik 1331/1920, dinamik eşik 1018/1920; boş örnekli kollar 1322/1920 ve 1342/1920.

**Sınırlama:** Üç seed, kontrollü sabit sözdizimi, sıfırdan eğitim; günlük dile aktarım kanıtı değil. Etkileşim var; üç seed ile genel mimari üstünlüğü iddia edilemez.

**Deney:** Seçimin Ölçeği · Smoke

## Sabit pencere bu deneyde önde

Sınır koymayan yerel pencere diğer üç yöntemi geçti.

**Kanıt:** Sabit 641/1152 \(%55,64\), nokta 256/1152 \(%22,22\), öğrenilen 304/1152 \(%26,39\), hazır 285/1152 \(%24,74\). 3 seed, 12 koşu.

**Sınırlama:** Tek veri ailesi, 480 adım; yalnızca yerel kanal müdahalesi. Sınır öğreniminin genel olarak işe yaramadığını kanıtlamaz.

**Deney:** Anlam Sınırlarını Keşfetmek

## Sınırlar eğitim başarısını da düşürdü

Sınır kullanan yöntemler tanıdık eğitim örneklerinde de geride kaldı.

**Kanıt:** Sabit 114/192, nokta 66/192, öğrenilen 67/192, hazır 66/192.

**Sınırlama:** Eğitimden 64 örnek/seed; tam eğitim bankası değil.

**Deney:** Anlam Sınırlarını Keşfetmek

## Kapılar uzak bilgiyi zayıflatabiliyor

Öğrenilen kapıların çarpımı, nesneden renk sözcüğüne giden yerel sinyali azaltmış.

**Kanıt:** Bilinen noktalı sınavda yol çarpımı seed 42: 0,485; 43: 0,373; 44: 0,873. Aynı seedlerde genel doğru oranları %14,58, %7,55, %57,03.

**Sınırlama:** Gözlenen ilişki nedensellik kanıtı değildir; ortak bağlamsal kanal kapıyı aşabilir.

**Deney:** Anlam Sınırlarını Keşfetmek

## Hazır sınır tek başına çözüm değil

İki cümleye bölünen bilginin doğru sınırı verilse bile öğrenme başarısı yükselmedi.

**Kanıt:** Bilinen iki cümleli sınav: sabit 70/96, nokta 18/96, öğrenilen 36/96, hazır 28/96.

**Sınırlama:** Yapay kontrollü cümleler; hazır sınır yalnız yerel pencere için. Büyük/küçük harf de değişiyor.

**Deney:** Anlam Sınırlarını Keşfetmek

## Yeni renkler hâlâ zor

Sabit pencere, yeni renk adlarına aktarımda da sınırlı kaldı.

**Kanıt:** Sabit bilinen normal 72/96, yeni renk normal 36/96; öğrenilen yeni renk normal 20/96.

**Sınırlama:** Yeni renkler ayrı dünya örneklerinde test edildi; karşıolgusal tek kelime müdahalesi değil.

**Deney:** Anlam Sınırlarını Keşfetmek

## Yeni dersler eski bilgiyi silebiliyor

Birleşik Bağ aynı ağırlıklardan yeni konuma geçince renk başarısını büyük ölçüde kaybetti.

**Kanıt:** 3 seed, her grup 192 soru: çeşitlilik sonrası renk 188/192 \(%97,92\), yalnız konum sonrası 25/192 \(%13,02\); konum 192/192. Ebeveyn ağırlık hash eşleşmeleri doğrulandı.

**Sınırlama:** Sentetik dünya; optimizer her aşamada sıfırlandı; yalnız iki ilişki.

**Deney:** Anlam Bağları · Gece Vardiyası

## Tekrar eski bilgiyi koruyor

Eski renk örneklerini yeni konum örnekleriyle karıştırmak iki beceriyi birlikte korudu.

**Kanıt:** Birleşik Bağ tekrar kolu renk 185/192 \(%96,35\), konum 191/192 \(%99,48\); yalnız yeni ders kolu renk 25/192.

**Sınırlama:** Toplam adım eşit, tekrar kolunda yeni örnek bütçesi yarı yarıya azaldı; en iyi tekrar oranı bilinmiyor.

**Deney:** Anlam Bağları · Gece Vardiyası

## Doğrudan bağ tek başına yetersiz

Sabit yerel pencereyi bütünüyle kaldıran doğrudan bağ, birlikte kullanılan yöntemden çok geride kaldı.

**Kanıt:** Tekrar kolunda doğrudan bağ renk 21/192, konum 27/192; birleşik bağ 185/192 ve 191/192.

**Sınırlama:** Aktif yol ve optimizasyon farklı; bütün dikkat mekanizmaları hakkında sonuç değil.

**Deney:** Anlam Bağları · Gece Vardiyası

## Tekil bilgi birleşik soruya yetmiyor

Ayrı renk ve konum becerileri yüksek olsa bile eğitimde görülmeyen birleşik soru başarısı düşük kaldı.

**Kanıt:** Birleşik Bağ tekrar kolunda renk 185/192, konum 191/192, birleşik 10/192 \(%5,21\). Yakın Bakış birleşik 12/192 \(%6,25\).

**Sınırlama:** Birleşik soru kalıpları eğitimde yoktu; soru biçimi ile mantıksal birleştirme etkileri ayrıştırılmadı.

**Deney:** Anlam Bağları · Gece Vardiyası

## Tekrar yeni kelimelere aktarımı tam korumadı

Yeni isim ve renklerin birlikte yer aldığı grupta tekrar kolu, çeşitlilik aşamasından daha düşük kaldı.

**Kanıt:** Birleşik Bağ: çeşitlilik 71/192 \(%36,98\), tekrar 42/192 \(%21,88\); yalnız yeni ders 23/192 \(%11,98\).

**Sınırlama:** Üç seed, yapay kelime ve cümleler; düşüşün nedeni bu deneyde izole edilmedi.

**Deney:** Anlam Bağları · Gece Vardiyası

## Üç özellikli dünyada seçim yeniden zorlaştı

Tekil ve karışık ders kolları genel sınavda boş yanıt taban çizgisinin altında kaldı.

**Kanıt:** Tekil 37/1296 \(%2,85\), karışık 182/1296 \(%14,04\); boş yanıt 432/1296 \(%33,33\). 3 seed/kol.

**Sınırlama:** Sıfırdan 1000 adım; önceki zincirden farklı dünya, veri ve bütçe. Nedensel karşılaştırma değil.

**Deney:** Bilgileri Birleştirme Çalıştayı

## Okuma iyi, seçim zayıf

Doğru kaynak konumu hazır verilince okuyucu doğru adı çıkarabildi.

**Kanıt:** Her iki kolda ayrı ayrı oracle read 1296/1296.

**Sınırlama:** Hazır kaynak konumu teşhis; modelin bağımsız seçtiği anlamına gelmez.

**Deney:** Bilgileri Birleştirme Çalıştayı

## Dört nesneyi birden seçme geri döndü

Tekil ders kolu sıkça dört konum seçti.

**Kanıt:** Tekil 839/1296 \(%64,74\) dört konum seçti.

**Sınırlama:** Seçilen dört konumun tamamı doğru nesne çapası olmak zorunda değil; hedef sayısı 0–2.

**Deney:** Bilgileri Birleştirme Çalıştayı

## Hazır alt sorular tek başına yetmedi

Tahminlerin kesişimi düşük başarıyı düzeltemedi.

**Kanıt:** Tekil 92/1296 \(%7,10\), karışık 202/1296 \(%15,59\) rehberli sonuç.

**Sınırlama:** Alt sorular deney tarafından verildi; bağımsız parçalama değil.

**Deney:** Bilgileri Birleştirme Çalıştayı

## Tekil beceri doğrulanmadan birleşim ölçülemez

Tekil sınavda da başarı düşük kaldı.

**Kanıt:** Tekil ders 18/216 \(%8,33\), karışık ders 28/216 \(%12,96\).

**Sınırlama:** Yalnız bu veri ve eğitim bütçesi için; mantıksal birleştirme yeteneği izole edilmedi.

**Deney:** Bilgileri Birleştirme Çalıştayı

## Uzunluk tek başına engel olmadı

Nötr kelimelerle uzatılan metin daha başarılı oldu.

**Kanıt:** İki Bilgi 557/1080 \(%51,57\); Uzun Metin 698/1080 \(%64,63\).

**Sınırlama:** Üç başlangıç, beş ortak sınav grubu; nötr kelimeler sözcük çeşitliliğini eşitlemez.

**Deney:** Anlamın Dengesi Operasyonu

## Üçüncü özellik seçim başarısını düşürdü

Aynı uzunlukta anlamlı üçüncü özellik nötr uzatmadan daha düşük başarı verdi.

**Kanıt:** Üç Bilgi 465/1080 \(%43,06\); Uzun Metin 698/1080 \(%64,63\).

**Sınırlama:** Bu veri ve modelde; temsil girişiminin doğrudan kanıtı değil.

**Deney:** Anlamın Dengesi Operasyonu

## Üç ders dengeli öğrenilmedi

Konum iyi, renk ve durum zayıf kaldı.

**Kanıt:** Üç Ders: konum 201/216, renk 65/216, durum 62/216.

**Sınırlama:** Toplam bütçe eşit; eski derslerin gösterimi azaldı.

**Deney:** Anlamın Dengesi Operasyonu

## Başlangıç ağırlıkları etkili

İki Bilgi ve Üç Bilgi yöntemlerinde tohumlar arasında büyük fark var.

**Kanıt:** İki Bilgi %17,22–76,39; Üç Bilgi %19,17–63,06.

**Sınırlama:** Üç tohum; tek başına kararlı üstünlük veya mekanizma kanıtı değil.

**Deney:** Anlamın Dengesi Operasyonu

## Üçlü sorular henüz çözülmedi

Üç dersli model üç bilgiyi birleştirmede zayıf kaldı.

**Kanıt:** Üç Ders üçlü 65/216 \(%30,09\); tekil renk 65/216, durum 62/216.

**Sınırlama:** Tekil başarı zayıf; bağımsız mantıksal bileştirme izole edilmedi.

**Deney:** Anlamın Dengesi Operasyonu

## Ayrı odalar daha iyi seçiyor

Hazır ders türüyle ayrılmış uyumluluk alanları ortak alana göre daha başarılı.

**Kanıt:** Ayrı 918/1512, ortak 607/1512; her üç seed’de ayrı üstün \(345/205, 305/209, 268/193\).

**Sınırlama:** Hazır eksen türü çıkarımda veriliyor; aktif kapasite farklı, yalnız uyumluluk katmanı ayrılıyor; kontrollü dil.

**Deney:** Anlamın Odaları Çalıştayı

## Renk ve yeni isimlerde ayrım faydalı

Ayrı odalar renk ve yeni nesne isimlerinde ilerleme sağladı.

**Kanıt:** Renk 162/216 vs 77/216; yeni isim 162/216 vs 76/216; yeni renk 101/216 vs 48/216.

**Sınırlama:** Aynı şablon ailesi; hazır eksen türü veriliyor. Yeni renk başarısı sınırlı.

**Deney:** Anlamın Odaları Çalıştayı

## Serbest yönlendirme henüz yeterli değil

Öğrenilen yönlendirme ortalamada ortak odadan az farklı; renk ve durum bazen aynı odaya gidiyor.

**Kanıt:** Akıllı 620/1512 vs ortak 607/1512; seed 42 ve 44 renk/durum argmax dağılımı tamamen oda 3.

**Sınırlama:** Oda numaraları seed’ler arasında hizalı değil; seçilen oda temsili tek başına açıklamaz.

**Deney:** Anlamın Odaları Çalıştayı

## Bilgileri birleştirme hâlâ zor

Ayrım tekil bilgileri iyileştirdi, birleşik sorulardaki başarı sınırlı kaldı.

**Kanıt:** Ayrı ikili 83/216, üçlü 86/216; ortak ikili 74/216, üçlü 65/216.

**Sınırlama:** Ağırlıklı toplam mantıksal VE değildir; yalnız tekil eğitim, 3 seed; boş hedef baz çizgisi 1/3.

**Deney:** Anlamın Odaları Çalıştayı

## Okuma değil seçim darboğazı

Doğru kaynak hazır gösterildiğinde okuma çok güçlü.

**Kanıt:** Ortak 1509/1512, ayrı 1511/1512, akıllı 1510/1512 doğru kaynak okuma.

**Sınırlama:** Hazır doğru kaynak yalnız teşhis; seçme veya bağımsız genelleme ölçümü değildir.

**Deney:** Anlamın Odaları Çalıştayı

## Doğru odayı seçmek yetmiyor

Hazır yönlendirme ortak ve öğretilen yönlendirmeyi geçti.

**Kanıt:** Ortak 542/1512; hazır 946/1512; öğretilen 572/1512.

**Sınırlama:** Hazır yön altın eksen etiketini alıyor; modelin kendi başına başarısı değil. Üç başlangıç, sentetik dünya.

**Deney:** Grow Temelleri

## İki koşuldan üçe

İkili dersler üç koşula aktarımı artırdı.

**Kanıt:** Hazır yön tekil ders: ikili 94/216, üçlü 71/216; ikili ders: ikili 176/216, üçlü 163/216; eksik odaklı üçlü 203/216.

**Sınırlama:** Üçlü eğitimde yok; doğru oda dışarıdan verildi. Değer ikilileri özel tutulmadı; doğal Türkçe kanıtı değil.

**Deney:** Grow Temelleri

## Az tekrar bile unutmayı azaltıyor

Eski dersleri tekrar etmek renk ve konumu korudu.

**Kanıt:** 0%: renk 69/216, konum 58/216, durum 216/216; 12.5%: renk 192/216, konum 194/216, durum 216/216; 25%: renk 190/216, konum 216/216, durum 216/216; 50%: renk 216/216, konum 216/216, durum 216/216

**Sınırlama:** Hazır yön, aynı toplam eğitim bütçesi, daha az yeni ders; optimum oran kanıtlanmadı.

**Deney:** Grow Temelleri

## Eksik odaklı ders seçimi

Geliştirme sınavındaki eksiklere göre ders seçmek ortalamada üstün.

**Kanıt:** Hazır eşit 1265/1512, eksik 1397/1512; öğretilen eşit 1025/1512, eksik 1102/1512.

**Sınırlama:** Üç başlangıcın tümünde üstün değil; hazır geliştirme soruları, tamamen otonom değil.

**Deney:** Grow Temelleri

## Gerçek ağırlık aktarımı

Zincirin aşamalarında aynı model ağırlıklarından devam edildi.

**Kanıt:** 48/48 üst aşama hash eşleşmesi; 72/72 tamamlandı; 5.184.000 örnek gösterimi.

**Sınırlama:** Optimizer sıfırlandı; rapor checkpoint hash kayıtlarını içerir, ağırlık dosyaları ZIP içinde değil.

**Deney:** Grow Temelleri

## Model çoğunlukla tek koşulu uyguluyor

Birleşik sorularda 163/192 tahmin tek koşulun hedef kümesine eşit.

**Kanıt:** 115 renk, 48 konum, 10 kesişim, 8 boş, 3 birleşim, 8 diğer. Orijinal banka aynı seed ile yeniden üretildi, soru ve bağlam eşleşti; picked pozisyonları karşılaştırıldı.

**Sınırlama:** Dört tanıklı nesneli, tek hedefli kontrollü sınav; hata türü nedensellik kanıtı değil.

**Deney:** Anlam Bağları

## Sözcükleri ayrı değerlendirmek öne geçti

Sözcük Sözcük diğer dört yöntemden daha fazla doğru cevap verdi.

**Kanıt:** 9 grup × 48 soru × 3 seed: Tek Bakış 58/1296, Karşıtsal 89/1296, Sözcük Sözcük 245/1296, Adım Adım 80/1296, İskele 74/1296.

**Sınırlama:** Tüm yöntemlerin mutlak başarısı düşük; yeni mimari, sentetik kaynak; göreli üstünlük tek başına genelleme değil.

**Deney:** Anlamın Bileşimi Operasyonu

## Boş cevap kontrolü olmadan genelleme ölçülmez

Beş koşulda en iyi yöntem bile sürekli boş cevap veren kontrolü aşamadı.

**Kanıt:** Sözcük Sözcük üç/dört/beş koşul: 24/144, 35/144, 63/144; boş kontrol 48/144, 48/144, 72/144. Boş olmayan beş koşul sorusunda 1/72 doğru.

**Sınırlama:** Yalnızca bu deney dağılımı; eşit boş ve dolu alt grup ayrı raporlanmalı.

**Deney:** Anlamın Bileşimi Operasyonu

## Yeni doğal kalıplara aktarım hâlâ zayıf

Sözcük Sözcük doğal kalıp sınavında diğerlerini geçti ancak boş cevap kontrolünü aşamadı.

**Kanıt:** Doğal grup: 41/144; boş kontrol 48/144; dolu sorularda 8/96.

**Sınırlama:** Elle yazılmış yeni kalıplar, gerçek insan Collect verisi değil.

**Deney:** Anlamın Bileşimi Operasyonu

## Doğru dersler kabul edildi

Beş doğru dersin beşi kabul edildi; boş, eski ve bozucu derslerin hiçbiri kabul edilmedi.

**Kanıt:** 25 koşu: doğru 5/5, eski 0/5, boş 0/5, bozucu 0/5.

**Sınırlama:** 483 parametreli sentetik model, beş seed; bağımsız fork, çok turlu sistem değil.

**Deney:** Güven Operasyonu

## Rastgele etiket performans kapısını geçebilir

Başarı artışı bir dersin etiketlerinin güvenilir olduğunu tek başına kanıtlamaz.

**Kanıt:** Rastgele etiket 2/5 kabul; denetim kuralı da 2/5 ancak yalnızca bir seed ortak \(11\).

**Sınırlama:** Eski ders replay içeriyor; gerçek etiket öğrenimi kanıtlanmadı; sonlu örnek varyansı ve ortak temsil etkisi mümkün.

**Deney:** Güven Operasyonu

## Zararlı öğrenmede eski model korunabildi

Bozucu dersler eski becerileri bozdu, reddedilince önceki ağırlıklar korundu.

**Kanıt:** Bozucu 0/5 kabul; 25/25 parent\_unchanged ve seçilen hash tutarlılığı.

**Sınırlama:** Tek seferlik fork; gecikmeli unutma, depolama çökmesi ve çok turlu rollback sınanmadı.

**Deney:** Güven Operasyonu

## Sadece en zayıf dersi seçmek verimsiz kaldı

En düşük başarıya odaklanmak görünür veriden çözülemeyen derslere fazla zaman harcadı.

**Kanıt:** Eksik Odaklı 104/200; Dengeli Merak 41/200 tur; göreli azalma %60,58.

**Sınırlama:** Yedi sentetik görev ve beş seed; gerçek dilde genelleme ölçülmedi.

**Deney:** Merak Operasyonu

## Merak odaklı seçim yeni derslerde umut verici

Dengeli Merak ortalama en yüksek başarıyı aldı, ancak eşit dağılıma farkı küçük.

**Kanıt:** Audit: Rastgele %76,76; Eşit %78,05; Eksik Odaklı %64,13; Meraklı %78,52; Dengeli %78,74.

**Sınırlama:** Beş seed; istatistiksel üstünlük gösterilmedi; sabit bütçe ve ortak replay.

**Deney:** Merak Operasyonu

## Merak sırasında eski bilgiler büyük ölçüde korundu

Dengeli Merak eski görevlerde yüksek doğruluğu korudu.

**Kanıt:** Dengeli Merak audit eski görev ortalaması %98,48.

**Sınırlama:** İki eski görev, sabit replay; dinamik tekrar araştırılmadı.

**Deney:** Merak Operasyonu

## Çözülemeyen dersler de kabul edilebildi

Başarı eşiği tek başına güvenilir öğrenme kaynağı garantisi vermedi.

**Kanıt:** Toplam 5 görünür girdiden öngörülemeyen görev kabulü; 124/1000 toplam kabul.

**Sınırlama:** Sonlu örneklerde rastlantı veya ortak temsil etkisi; kaynak doğrulaması yok.

**Deney:** Merak Operasyonu

## Çok turlu model kimliği zinciri tutarlı

Kabul ve ret sonrasında doğru model kimliği seçildi.

**Kanıt:** 25 koşu, 1000 işlemde parent ve committed hash zinciri doğrulandı.

**Sınırlama:** Rapor kayıtları doğrulandı; disk çökmesi, gerçek kalıcı model ve gecikmeli rollback denenmedi.

**Deney:** Merak Operasyonu

## Bağımsız kaynak kontrolü teşhisi iyileştirdi

Kaynak denetimi, hatalı etiketleri ayırmaya yardım etti.

**Kanıt:** Kaynaklı 59/80, diğer dört yöntem ayrı ayrı 39/80; 20/20 kaynak çelişkisi.

**Sınırlama:** Bağımsız doğru etiket hazır; gerçek Türkçede doğrulama ölçülmedi.

**Deney:** Teşhis Operasyonu

## Kısa denemeler öğrenilebilir dersleri kaçırdı

Öğrenilebilir 40 görevin 21’i kısa teşhiste ertelendi.

**Kanıt:** Kaynaklı teşhis 19/40 öğrenilebilir, 20/20 görünür girdiden çözülemeyen görevde çekimser.

**Sınırlama:** Sentetik görev ve sabit eşikler; öğrenilebilirlik referans sınıfı üreticiye ait.

**Deney:** Teşhis Operasyonu

## Daha uzun çalışma bazı görevlerde ilerleme sağladı

Çarpım ve üçlü etkileşim uzun eğitimle kısmen gelişti.

**Kanıt:** Audit: çarpım %50,41 → %53,83; üçlü %49,84 → %54,92; zayıf sinyal %63,12 → %63,05.

**Sınırlama:** On seed, 16/96 adım; başarı güçlü değil, kapasite ve optimizasyon ayrıştırılmadı.

**Deney:** Teşhis Operasyonu

## Teşhis denemeleri ana modeli değiştirmedi

Kısa ve uzun denemeler geçici kopyalarda yapıldı.

**Kanıt:** 80/80 base\_unchanged; 491.520 eğitim örneği.

**Sınırlama:** Rapor kimliği denetimi; kalıcı disk işlemi ve gerçek modelde çökme testi yok.

**Deney:** Teşhis Operasyonu

## Aynı doğruluk farklı hataları gizleyebilir

Kaynak kontrolü olmayan dört yöntemin genel doğrulukları eşit olsa da bazı yanlış kararları farklıydı.

**Kanıt:** Tek Skor hatalı kaynaklardan 15/20, diğer üç kaynak kontrolsüz yöntem 10/20 için öğrenme kanıtı verdi; dört yöntem 39/80 doğru.

**Sınırlama:** Sentetik ve ortak prob; maliyet ve farklı eşiklerin genellemesi ölçülmedi.

**Deney:** Teşhis Operasyonu

## Bağlamsal tekrar eski bilgiyi daha iyi korudu

Farklı anlatımlarla tekrar, klasik tekrardan daha iyi sonuç verdi.

**Kanıt:** Eski komutlar: %91,67 bağlamsal, %81,94 klasik, %48,61 tekrarsız; altı seedin tamamında bağlamsal &gt; klasik.

**Sınırlama:** Elle hazırlanmış ek kalıplar; küçük kontrollü sınav, doğal Türkçe değil.

**Deney:** Hatırlama Operasyonu

## İlişkisel tekrar yeni ifadeleri öğretti

Tekrar sırasında görülen eş anlamlı ifadeler yeni cümlelerde tanındı.

**Kanıt:** İlişkisel 133/144 \(%92,36\), klasik 72/144 \(%50\).

**Sınırlama:** İlişkisel kol ek sözcük gördü; görev kimliği hazır.

**Deney:** Hatırlama Operasyonu

## Görülmemiş sözcüklerde genelleme yok

Yeni öğretilen eş anlamlıları bilmek, hiç gösterilmemiş eş anlamlıları anlamayı sağlamadı.

**Kanıt:** İlişkisel ve klasik %50; tekrarsız %53,47.

**Sınırlama:** Küçük ikili sınıflama; tüm Türkçeye genellenemez.

**Deney:** Hatırlama Operasyonu

## Çapraz tekrar eski görevde geride kaldı

Farklı görev biçimleriyle tekrar bu kurulumda klasik tekrarı geçmedi.

**Kanıt:** Çapraz %68,75, klasik %81,94, akıllı %81,94 eski görev doğruluğu.

**Sınırlama:** Çapraz kol eski yön görevini yarı sıklıkta gördü; görev biçimi ve doz ayrıştırılmadı.

**Deney:** Hatırlama Operasyonu

## Tekrar yeni ders bütçesini değiştiriyor

Eski dersleri korumak ile yeni derslere ayrılan örnek sayısı birlikte değerlendirilmeli.

**Kanıt:** Yeni görev ortalaması tekrarsız %93,52, klasik %92,01, bağlamsal %91,20, ilişkisel %90,16.

**Sınırlama:** Eşit toplam bütçe; tekrarsız daha çok yeni örnek gördü, anlamlılık testi yok.

**Deney:** Hatırlama Operasyonu

## Basit ilerleme seçimi önde

Hipotez defteri daha basit ilerleme yöntemini aşmadı.

**Kanıt:** İlerleme %78,6849; defter %77,9297.

**Sınırlama:** Beş başlangıç; sentetik görevler, farkın istatistiksel anlamlılığı ölçülmedi.

**Deney:** Hipotez Operasyonu

## Kazanım tahmini henüz güvenilir değil

Defterin tahmini sıfır değişim varsayımından daha hatalıydı.

**Kanıt:** Ortalama mutlak hata 7,9752 puan; sıfır değişim 4,1758 puan.

**Sınırlama:** Geliştirme panelindeki aday değişimleri; 200 defter turu.

**Deney:** Hipotez Operasyonu

## Kaynak denetimi rastgele etiketleri engelledi

Başarı artışı tek başına kaynak doğruluğu değildir.

**Kanıt:** 131 kaynak reddi; 2 performans kapısını geçtiği halde reddedildi.

**Sınırlama:** Kaynak tipi sentetik metadata ile biliniyor; gerçek Türkçede doğrulama değil.

**Deney:** Hipotez Operasyonu

## Gizli bilgi dersleri hâlâ kabul edilebildi

Sınav kapısı tek başına çözülemez görevleri ayırmadı.

**Kanıt:** 2 gizli bilgi girişimi kabul edildi.

**Sınırlama:** Etiket görünür girdiden bağımsız; sonlu örneklerde tesadüfi kazanç mümkün.

**Deney:** Hipotez Operasyonu

## Öğrenme işlem zinciri tutarlı

Kabul veya ret her turda doğru kayıtlı model kimliğine bağlandı.

**Kanıt:** 800 tur; 93 kabul; tüm karar ve ardışık kimlik zincirleri tutarlı.

**Sınırlama:** Rapor kimlikleri kontrol edildi; disk üzerinde üretim modeli geri alma testi değil.

**Deney:** Hipotez Operasyonu

## Bütünleşik Grow küçük farkla önde

Bütünleşik Grow ortalamada %80,18; basit yöntemler yakın.

**Kanıt:** 32 koşu; eşit %79,79, ilerleme %79,93, kazanım %79,96, bütünleşik %80,18.

**Sınırlama:** Sentetik görevler, birden fazla değişiklik, belirgin üstünlük gösterilmedi.

**Deney:** Grow Bütünleşme Operasyonu

## Eski bilgiler korundu

Bütünleşik Grow eski bilgileri %98,52 doğrulukta korudu.

**Kanıt:** Başlangıç %98,86; final %98,52.

**Sınırlama:** Sentetik görevler, diğer kollar da yüksek.

**Deney:** Grow Bütünleşme Operasyonu

## Yeni kazanımlar korundu

Bütünleşik Grow 32 kazanımın tamamını altı puan sınırında korudu.

**Kanıt:** Diğer kollar 28/28,31/31,31/31; bütünleşik 32/32.

**Sınırlama:** Kazanım eşiğine ulaşan görevler; bütün görevler değil.

**Deney:** Grow Bütünleşme Operasyonu

## Kaynak denetimi işe yaradı

Hatalı kaynaklı 702 girişimden hiçbiri kabul edilmedi; gizli bilgi görevlerinden 7 kabul var.

**Kanıt:** 32 koşu, 5760 girişim; 577 kabul.

**Sınırlama:** Kaynak doğruluğu sentetik metadata ile verilmiş.

**Deney:** Grow Bütünleşme Operasyonu

## Öğrenme döngüsü tamamlandı

32 koşu, üç dalga ve 5.760 girişim tamamlandı.

**Kanıt:** 59.392.000 örnek gösterimi, 187,13 saniye, 12.556 parametre.

**Sınırlama:** Gerçek Türkçe veya üretim Grow değil.

**Deney:** Grow Bütünleşme Operasyonu

## Ders sırası tek başına yetmedi

Dört yöntem birbirine çok yakın kaldı.

**Kanıt:** 64/64 koşu, 115200 gösterim; yakın anlatım Serbest 55,00%, Sıralı 55,21%, İlişkisel 55,42%, Meraklı 55,28%.

**Sınırlama:** Tek hash MLP ve kontrollü şablonlar; anlam öğrenmenin imkansızlığı değil.

**Deney:** Varlıkların Dünyası

## Daha fazla senaryo tek başına yetmedi

5 ile 50 senaryo/aile arasında tutarlı genelleme artışı yok.

**Kanıt:** Yakın 54,93/55,24/55,94/54,79%; yeni kök 50,46/50,46/49,07/49,36% \(5/10/20/50\).

**Sınırlama:** Sabit 1800 gösterim/koşu; tekrar oranı değişti.

**Deney:** Varlıkların Dünyası

## Yeni köklerde çiftler zor

Yeni köklerde tekil doğruluk yaklaşık yarı; iki yönü birden doğru bilmek çok daha düşük.

**Kanıt:** Yöntem bazında yeni kök 49,42/50,41/49,71/49,83%; çift 6,60/7,64/6,83/6,71%.

**Sınırlama:** İki seçenekli kontrollü çıkarım; çift ölçümü bağımsız iki yazı-tura ile doğrudan kıyaslanmamalı.

**Deney:** Varlıkların Dünyası

## Uç parçalar yeni anlatımlara yardım etti

50 senaryo/aile bütçesinde Uç Parçalar Düz Temsil’i dört başlangıçta da geçti.

**Kanıt:** Taze panel Düz 212/432=%49,07; Uç Parçalar 277/432=%64,12; Sözcük Bağı 262/432=%60,65; Yönlü Bağ 252/432=%58,33.

**Sınırlama:** 4 başlangıç, hash MLP; yeni doğal insan değerlendirmesi değil.

**Deney:** Anlamın Temsili

## Eklerde kazanım sınırlı

Uç Parçalar alt-üst kavram ve parça-bütünde daha iyi, eklerde küçük fark.

**Kanıt:** 50 senaryo: alt-üst %48,61→66,67; parça-bütün %48,61→71,53; ekler %50→54,17.

**Sınırlama:** Uç parçalar gerçek morfolojik ayrıştırma değildir.

**Deney:** Anlamın Temsili

## Tekil doğruluk birleşik doğruluğu garanti etmiyor

Taze ve ters örneklerde dört cevabı birlikte doğru bilmek zor.

**Kanıt:** 50 senaryo Uç Parçalar dört yön %29,63, Sözcük Bağı %31,02; Düz %0.

**Sınırlama:** Kontrollü ikili çıkarım; dört yanıt aynı olguya bağlıdır.

**Deney:** Anlamın Temsili

## Az veride temsil kazanımı sınırlı

Uç Parçalar taze sınavda küçük bütçede belirgin artış göstermedi.

**Kanıt:** 5 senaryo: Düz %50,93, Uç Parçalar %52,78; 20 senaryo: %49,77 ve %53,01; 50 senaryo: %49,07 ve %64,12.

**Sınırlama:** Aynı gösterim bütçesi; tekrar oranı farklı; dört seed.

**Deney:** Anlamın Temsili

## Eklerin geniş sınaması tamamlandı

Üç temsil iki model boyutu ve üç bütçede sınandı.

**Kanıt:** 144 koşu; 5,529,600 gösterim; 20.97 saniye.

**Sınırlama:** Kontrollü üretici; hedef sözcük işaretli.

**Deney:** Eklerin Dünyası

## Uç temsili yeni köklere taşınıyor

Sıralı Uçlar uydurma köklerde Düz Karakter’i geçti.

**Kanıt:** 32 senaryo / 128 genişlik: Düz %83,85, Uç %94,92, Sıralı %95,57.

**Sınırlama:** Hedef işaretli; düzenli ek biçimleri, yapay cümleler.

**Deney:** Eklerin Dünyası

## Daha çok özgün örnek her zaman daha iyi değildi

Sabit gösterim bütçesinde 32 senaryo 96 senaryoyu geçti.

**Kanıt:** 128 genişlik: Sıralı 8=%80,14, 32=%95,57, 96=%94,34.

**Sınırlama:** Toplam gösterim sabit; tekrar sıklığı ve özgün örnek sayısı birlikte değişiyor.

**Deney:** Eklerin Dünyası

## Yeni gerçek köklerde de kazanım

Sıralı Uçlar yeni gerçek köklerde Düz Karakter’i geçti.

**Kanıt:** 32/128: Düz %79,49, Sıralı %93,42.

**Sınırlama:** Doğal konuşma değil; seçilmiş düzenli kökler ve şablonlar.

**Deney:** Eklerin Dünyası

## Kazanım farklı başlangıçlarda tekrarlandı

32 senaryo bütçesinde Sıralı Uçlar iki genişlikte Düz Karakter’i geçti.

**Kanıt:** 16/16 eşleştirilmiş başlangıç-genişlik karşılaştırması.

**Sınırlama:** Tek sentetik dünya; bağımsız doğal veri yok.

**Deney:** Eklerin Dünyası

## Eklerin işlevleri bağlama ihtiyaç duyuyor

Tek Sözcük dengeli sınavda %25; Düz Cümle yeni uydurma köklerde %100.

**Kanıt:** 96/128 bütçesinde 8 başlangıç; 192/192 koşu, 9.216.000 gösterim.

**Sınırlama:** Kontrollü dört işlev; hedef biçimi tek, sözcüksel ipuçları mevcut.

**Deney:** Eklerin Sınırları

## Yeni kökü tanımak yeni anlatımı tanımak değil

Düz Cümle yeni kökte %100, uzak anlatımda %67,58.

**Kanıt:** 96/128, 8 başlangıç; uzak uydurma kök paneli.

**Sınırlama:** Uzak panel yeni şablon ve bazı yeni ipuçları; gerçek sohbet değil.

**Deney:** Eklerin Sınırları

## Neden ilişkisi uzak ifadelerde zayıf

Düz Cümle uzak uydurma kökte neden %4,69; karşılaştırma %100.

**Kanıt:** 96/128: kaynak %71,875; neden %4,6875; karşılaştırma %100; miktar %93,75.

**Sınırlama:** Sınıf başına 128 karar; yapay şablonlar, neden ipucu değişimine bağlı olabilir.

**Deney:** Eklerin Sınırları

## Hedefi işaretlemek her zaman üstün değil

96/128 yeni kök sınavında işaretli cümle Düz Cümle’nin gerisinde.

**Kanıt:** Düz %100, işaretli %94,40; uzak anlatım düz %67,58, işaretli %67,77.

**Sınırlama:** Temsiller değişiyor; hedef tespitinin bağımsız ölçümü değil.

**Deney:** Eklerin Sınırları

## Yeni olaylar kolay, yeni anlatımlar zor

Model yeni olayları tanıdı ama ilişkiyi yeni ifade biçiminde tanımakta zorlandı.

**Kanıt:** Yeni olay: klasik %99,24, bağ %99,15, karşıtlı %99,13. Uzak anlatım: 1212/2304, 1237/2304, 1213/2304.

**Sınırlama:** Kontrollü üç ilişki, hazır etiketler, 48 koşu/yöntem; uzak panel 48 soru/koşu. Gerçek Türkçe veya bağımsız doğal söylem testi değil.

**Deney:** Anlamın Özü

## Anlam bağının kazanımı küçük

Aynı etiketli anlatımları yakınlaştırmak uzak sınavda sınırlı kazanım sağladı.

**Kanıt:** Klasik %52,60; Anlam Bağı %53,69; Karşıtlı Anlam Bağı %52,65. Üstünlük kesinleştirilmedi.

**Sınırlama:** Kontrollü üç ilişki, hazır etiketler, 48 koşu/yöntem; uzak panel 48 soru/koşu. Gerçek Türkçe veya bağımsız doğal söylem testi değil.

**Deney:** Anlamın Özü

## Zaman sırası neden ile karışıyor

Yeni anlatımda zaman sırası ilişkisi özellikle zayıf.

**Kanıt:** Anlam Bağı: neden 406/768, zaman 96/768, koşul 735/768. Ekmek bitti. Peşinden markete gittim: 48/48 neden tahmini.

**Sınırlama:** Kontrollü üç ilişki, hazır etiketler, 48 koşu/yöntem; uzak panel 48 soru/koşu. Gerçek Türkçe veya bağımsız doğal söylem testi değil.

**Deney:** Anlamın Özü

## Karşıt bağ tek başına yetmedi

Aynı olayların farklı ilişkilerini gizli temsilde ayırmak uzak anlatım başarısını artırmadı.

**Kanıt:** Karşıtlı Anlam Bağı 1213/2304, klasik 1212/2304; 144 koşu, 5.184.000 gösterim, 24,17 sn.

**Sınırlama:** Kontrollü üç ilişki, hazır etiketler, 48 koşu/yöntem; uzak panel 48 soru/koşu. Gerçek Türkçe veya bağımsız doğal söylem testi değil.

**Deney:** Anlamın Özü

## Uzak anlatımda sınırlı genelleme

Düz %65.66, eşli %67.91.

**Kanıt:** 432 koşu; aynı sıralı temsil eşli ve klasik karşılaştırması 8 kazanım / 99 eşit / 1 kayıp.

**Sınırlama:** Aynı az sayıdaki şablon; koşul kipi ile etiket karışıyor; doğal sohbet değil.

**Deney:** Anlamın Dayanıklılığı / Teşhis

## Ters anlatımda sıralı temsil geriliyor

Düz %50.95, sıralı %44.86.

**Kanıt:** Aynı eğitim ve denetim panelleri, 108 koşu/kol.

**Sınırlama:** Mutlak konumun nedensel etkisi henüz ayrıştırılmadı.

**Deney:** Anlamın Dayanıklılığı / Teşhis

## Kontrollü harf değişimine dayanıklılık

Eşli temiz %95.50, hatalı %95.21.

**Kanıt:** 108 eşli koşu, tek yapay yer değiştirme.

**Sınırlama:** Gerçek Collect hataları değil; etiket kısayolu mevcut.

**Deney:** Anlamın Dayanıklılığı / Teşhis

## Kip ve ilişki etiketi karışıyor

Eski üreticide koşul sonuçları f, neden/zaman sonuçları y kullanır. Bu yüzden koşul başarısı tek başına anlam öğrenme kanıtı değil.

**Kanıt:** world.py ve legacy\_world.py TRAIN/FAR/REVERSE/MINIMAL/ROBUST şablonları; Coder bağımsız denetimi.

**Sınırlama:** Kod düzeyinde şablon bulgusu; kip sınıflandırıcısı henüz çalıştırılmadı.

**Deney:** Anlamın Dayanıklılığı / Teşhis

## Kip probunda şablon örtüşmesi

1-NN kip probunda %98,15; uzak anlatımda %59,20 \(NT %45,83\).

**Kanıt:** 60 koşuluk teşhis raporu, 6 baseline ortalaması; probe.py ve legacy\_world.py aynı anlatım kalıplarını kullanıyor.

**Sınırlama:** Kip probu kip ile ilişkiyi bağımsız olarak sınamaz. Eski sonuçlar tanı, kör sınav değil.

**Deney:** Geçmiş Denetimi · Öğrenmenin Kanıtı

## Eşli marj erken sönüyor

6 eşli koşunun tamamında 100. adım ve sonraki kayıt noktalarında marj aktifliği 0.

**Kanıt:** run.curve.pre\_update.margin\_active; adımlar 100, 200, 500, 2500.

**Sınırlama:** Yalnız kaydedilen adımlar; bütün eğitim adımları ölçülmedi. Başka temsil kayıplarını çürütmez.

**Deney:** Geçmiş Denetimi · Öğrenmenin Kanıtı

## Eski üç kol yeniden üretildi

18 referans kontrolü geçti.

**Kanıt:** r0\_valid=true, r0\_checked=18; plain/ordered/matched tahmin, başlangıç ve sıra kontrolleri.

**Sınırlama:** Diğer yedi kol için eski referans yok. Bilimsel genelleme değil, yeniden üretim kontrolü.

**Deney:** Geçmiş Denetimi · Öğrenmenin Kanıtı

## Eski kabul kapısı rastgele dersi geçirebiliyor

Rastgele etiket 2/5 kabul; seed 11: 140/512→279/512, seed 23: 167/512→223/512.

**Kanıt:** Grow Güven ham raporundaki gate\_before, gate\_after, decision.

**Sınırlama:** Kapı ebeveyne göre farkı ölçüyor, şans ve eşit hesaplı yeniden eğitim nullunu ölçmüyor. Sentetik görev C.

**Deney:** Geçmiş Denetimi · Öğrenmenin Kanıtı

## Hazır kaynak bayrağı gerçek doğrulama değil

Hipotezde source\_verified=t\!=5; bütünleşmede source=t\!=10.

**Kanıt:** hypothesis\_run.py ve integration\_run.py kabul koşulları doğrudan görev kimliği kullanır.

**Sınırlama:** Bu kontrollü deney koşulu; gerçek kaynağın doğruluğunu çıkaran mekanizma yok.

**Deney:** Geçmiş Denetimi · Öğrenmenin Kanıtı

## Kanıta dayalı kapı doğru dersi korudu

Doğru ders eski ve yeni kapıda 60/60 kabul.

**Kanıt:** 60 bağımsız sentetik ebeveyn; yeni kapıda hedef audit ortalaması %98,20.

**Sınırlama:** Gerçek Türkçe ve kaynak denetimi değil; sentetik üretici güvenilir sınav etiketi sağlar.

**Deney:** Öğrenmenin Kanıtı

İlgili ham kayıt: [Manifest](../../research/experiments/orman-grow-evidence-gate/reports/927d10da0fba2fb1001acef2b6a0b0ba684ef40d95faed76d818b3af553fe78e/manifest.json)

## Rastgele etiket kabulü azaldı

Rastgele 19/60 → 0/60; karıştırılmış 31/60 → 3/60.

**Kanıt:** Rastgele kabul oranının tek taraflı %95 üst sınırı %4,87; karıştırılmış %12,42.

**Sınırlama:** Karıştırılmış veri tesadüfen sinyal taşıyabilir; kabul oranı kaynak güvenilirliği ölçüsü değil.

**Deney:** Öğrenmenin Kanıtı

İlgili ham kayıt: [Manifest](../../research/experiments/orman-grow-evidence-gate/reports/927d10da0fba2fb1001acef2b6a0b0ba684ef40d95faed76d818b3af553fe78e/manifest.json)

## Eski bilgiyi bozan ders reddedildi

Bozucu ve ters dersler iki kapıda da 0/60 kabul.

**Kanıt:** Bozucu ders audit hedef başarısı ortalama %98,40 olmasına rağmen eski bilgi şartını karşılamadı.

**Sınırlama:** İkili sentetik görevler; sürekli ve ardışık Grow sınanmadı.

**Deney:** Öğrenmenin Kanıtı

İlgili ham kayıt: [Manifest](../../research/experiments/orman-grow-evidence-gate/reports/927d10da0fba2fb1001acef2b6a0b0ba684ef40d95faed76d818b3af553fe78e/manifest.json)

## Gürültülü ders öğrenme sağlayabilir

%30 gürültülü ders yeni kapıda 59/60 kabul.

**Kanıt:** Hedef audit ortalaması %87,96.

**Sınırlama:** Başarı, etiketlerin veya kaynakların tümünün güvenilirliğini kanıtlamaz.

**Deney:** Öğrenmenin Kanıtı

İlgili ham kayıt: [Manifest](../../research/experiments/orman-grow-evidence-gate/reports/927d10da0fba2fb1001acef2b6a0b0ba684ef40d95faed76d818b3af553fe78e/manifest.json)

## Bağımsız sentetik denetim kabul kararlarını destekledi

Kabul edilen adaylarda audit kuralı ihlali 0.

**Kanıt:** 840 koşu; 7.603.200 gösterim; gate ve audit farklı üretim akışları.

**Sınırlama:** Sekiz yeniden eğitim null sonlu; audit dış kör değil; tekrar eden kabul kararlarında hata birikimi ölçülmedi.

**Deney:** Öğrenmenin Kanıtı

İlgili ham kayıt: [Manifest](../../research/experiments/orman-grow-evidence-gate/reports/927d10da0fba2fb1001acef2b6a0b0ba684ef40d95faed76d818b3af553fe78e/manifest.json)

## Tanıdık ifadeleri basit referans çözüyor

Yeni olay / tanıdık ifade ilişki doğruluğu MLP sıralı %98,04; 1-NN sıralı %100.

**Kanıt:** 24 denetim olayı, 5 tanıdık ifade ailesi, 10 başlangıç; ilişki+yön 1-NN %99,90.

**Sınırlama:** Şablonlar tanıdık; anlam soyutlaması kanıtı değil.

**Deney:** Anlamın Kanıtı

## Yeni ifade aktarımı kanıtlanmadı

MLP sıralı yeni ifade ilişki doğruluğu %52,16; yeniden eğitim null %95 yüzdelik %54,71.

**Kanıt:** 40 gerçek + 200 permütasyonla yeniden eğitim; MLP sıralı kolunda 50 null; 24 olay, iki yeni ifade ailesi.

**Sınırlama:** Yüzdelik bireysel null dağılımı, ortalama fark için resmi anlamlılık testi değildir. İki ifade ailesine koşullu, bağımsız uzman paneli yok.

**Deney:** Anlamın Kanıtı

## İlişki ve yön birlikte daha zor

MLP sıralı yeni ifadede birleşik doğruluk %45,08, yön %67,06, tüm olay varyantları birlikte %0.

**Kanıt:** 10 başlangıç, 384 yeni ifade cümlesi; yön birinci %29,17, ikinci %60,99 \(birleşik\).

**Sınırlama:** Yön ve ilişki birleşik dört sınıf; doğal konuşma değil.

**Deney:** Anlamın Kanıtı

## Geliştirme ve yeni ifade paneli farklı güçlükte

MLP sıralı dev\_new ilişki %85,78; audit\_new %52,16.

**Kanıt:** Dev tek yeni ifade ailesi, audit iki farklı yeni aile.

**Sınırlama:** Farkın nedeni ifade aileleri veya olaylar olabilir; tek başına mekanizma teşhisi değil.

**Deney:** Anlamın Kanıtı

## Sınav sonuçlarını ifade ailesine koşullu yorumla

Kip/yön dengesi, sahne içi karıştırılmış etiket null ve basit referans mevcut; dış kör sınav yok.

**Kanıt:** 240/240 koşu, 3.072.000 gösterim, 14,83 saniye.

**Sınırlama:** Doğal Türkçe ve bağımsız uzman etiketi doğrulanmadı; mimari başarısızlığı kesinleşmedi.

**Deney:** Anlamın Kanıtı

## Az örnekten ifade tanıma

Bir öğretim grubuyla yeni olaylarda ilişki doğruluğu yüksek.

**Kanıt:** Köprü %99,10; sıfırdan %98,63; en yakın komşu %91,64.

**Sınırlama:** Her grup 8 cümle; dört kontrollü ifade ailesi; bağımsız kör sınav yok.

**Deney:** Aktarımın Kanıtı

İlgili ham kayıt: [Manifest](../../research/experiments/orman-living-transfer-proof/reports/5c15ccd784c9071c35aca8a4798170a878fec77da749a65b19290bba0cfdac20/manifest.json)

## Bağlaç referansı tavan başarısında

Soyut aktarım bu sınavda kanıtlanmadı.

**Kanıt:** k=1,3,4,10 sözlük ilişki doğruluğu %100.

**Sınırlama:** Sözlük altın öğretim belirteçlerinden yararlanır; aynı şablonlarda değerlendirme.

**Deney:** Aktarımın Kanıtı

İlgili ham kayıt: [Manifest](../../research/experiments/orman-living-transfer-proof/reports/5c15ccd784c9071c35aca8a4798170a878fec77da749a65b19290bba0cfdac20/manifest.json)

## Yeni ders eski yönlü bilgiyi zayıflatabilir

Köprü öğrenmesinde eski birleşik ilişki/yön performansı geriledi.

**Kanıt:** k=0 %83,55; k=10 %78,14; fark −5,41 puan.

**Sınırlama:** Sabit sentetik eski ifade paneli; sözlük genişlemesi normalizasyonu değiştirebilir.

**Deney:** Aktarımın Kanıtı

İlgili ham kayıt: [Manifest](../../research/experiments/orman-living-transfer-proof/reports/5c15ccd784c9071c35aca8a4798170a878fec77da749a65b19290bba0cfdac20/manifest.json)

## Ön eğitimin küçük avantajı

k=10 ilişki doğruluğu köprü %100, sıfırdan %97,81.

**Kanıt:** Dört aile ve 10 seed ortalaması.

**Sınırlama:** Toplam eğitim bütçeleri eşit değil; mekanizma veya soyut aktarım kanıtı değil.

**Deney:** Aktarımın Kanıtı

İlgili ham kayıt: [Manifest](../../research/experiments/orman-living-transfer-proof/reports/5c15ccd784c9071c35aca8a4798170a878fec77da749a65b19290bba0cfdac20/manifest.json)

## Yeni giriş satırları eski performansı korudu

Dondurma kolu eski bilgi doğruluğunu korudu, yeni şablonları tanıdı.

**Kanıt:** 970 koşu; 79/80 kabul; ortalama eski fark k=1 −0,016pp, k=10 −0,008pp; yeni ortak doğruluk %98,09 ve %99,28.

**Sınırlama:** Aynı şablonlar; bağlaç sözlüğü %100; parametre yalıtımı soyut anlam aktarımı değildir.

**Deney:** Öğrenmenin Sürekliliği

İlgili ham kayıt: [Manifest](../../research/experiments/orman-living-continuity/reports/0ce71616da307a0bbf095741c69ccc302773f3ea21407ac538e26e81f2da6c93/manifest.json)

## Tam güncelleme eski başarıyı düşürdü

Tam güncelleme yeni şablonları öğrenirken eski başarıyı düşürdü.

**Kanıt:** k=1 −3,898pp; k=10 −4,188pp; 3/80 kabul.

**Sınırlama:** Kontrollü iki ilişki ve tekrar kullanılan panel; gerçek dil genellemesi değil.

**Deney:** Öğrenmenin Sürekliliği

İlgili ham kayıt: [Manifest](../../research/experiments/orman-living-continuity/reports/0ce71616da307a0bbf095741c69ccc302773f3ea21407ac538e26e81f2da6c93/manifest.json)

## Kabul sınavı eski gerilemeyi her zaman yakalamadı

Kabul edilen 203 adaydan ikisi son denetimde 3pp sınırını aştı.

**Kanıt:** 3+42+79+79=203 kabul; özet accepted\_audit\_old\_regression\_gt\_3pp toplamı 2.

**Sınırlama:** 16 olay kümesi; aynı şablonlar; bağımsız yeni kaynak ve seri commit yok.

**Deney:** Öğrenmenin Sürekliliği

İlgili ham kayıt: [Manifest](../../research/experiments/orman-living-continuity/reports/0ce71616da307a0bbf095741c69ccc302773f3ea21407ac538e26e81f2da6c93/manifest.json)

## Tek yönlü ders ters yöne aktarılmadı

Doğru eğitilmiş ebeveyn, yeni ifadelerin öğretilmeyen yönünde başarısız oldu.

**Kanıt:** İki aile × 20 seed: öğretilen yön %100, öğretilmeyen yön %0; karışık ebeveyn %0,137; eğitimsiz %0,215.

**Sınırlama:** İki ifade ailesi, kontrollü yapay anlatım; genel öğrenme imkânsızlığı çıkarılamaz.

**Deney:** Öğrenmenin Kaynağı

İlgili ham kayıt: [Manifest](../../research/experiments/orman-living-asymmetric-transfer-20261207-173930-0278469a/reports/b21ce09e993a674a03ca0ac83afa32e43f6cca07bf144f996063ac8746ac388a/manifest.json)

## Yeni özellik eğitimi birleşik beceriyi bastırdı

Eski satırlar dondurulsa bile yeni bağlamdaki eski yön başarısı kayboldu.

**Kanıt:** Doğru ebeveynin yeni panelde ters yön ortak doğruluğu köprü öncesi %57,46, sonrası %0.

**Sınırlama:** Yeni ifadelerdeki ön başarı; doğrudan eski bilgi kaybı değil; iki aileye koşullu.

**Deney:** Öğrenmenin Kaynağı

İlgili ham kayıt: [Manifest](../../research/experiments/orman-living-asymmetric-transfer-20261207-173930-0278469a/reports/b21ce09e993a674a03ca0ac83afa32e43f6cca07bf144f996063ac8746ac388a/manifest.json)

## Konum kuralı ters yön sınavını çözdü

Belirtecin sonda olup olmadığına dayalı referans iki yönü doğru sınıflandırdı.

**Kanıt:** İki ailede marker\_end\_rule ortak doğruluk ve ters yön %100; belirteç sözlüğü ortak %50.

**Sınırlama:** Elle kurulan teşhis kuralı; gerçek doğal Türkçeye genellenemez.

**Deney:** Öğrenmenin Kaynağı

İlgili ham kayıt: [Manifest](../../research/experiments/orman-living-asymmetric-transfer-20261207-173930-0278469a/reports/b21ce09e993a674a03ca0ac83afa32e43f6cca07bf144f996063ac8746ac388a/manifest.json)

## Eski panel başarısı birleşik genellemeden farklı

Yeni ağırlıklar eski paneli korurken ters yönde genelleme başarısız; tam güncelleme eski paneli bozdu.

**Kanıt:** Dondurma eski ortak doğruluk farkı ortalama +0,098pp; tam güncelleme −34,57pp.

**Sınırlama:** Tek yön köprüsü, sabit eski panel; kalıcı seri güncellemeler sınanmadı.

**Deney:** Öğrenmenin Kaynağı

İlgili ham kayıt: [Manifest](../../research/experiments/orman-living-asymmetric-transfer-20261207-173930-0278469a/reports/b21ce09e993a674a03ca0ac83afa32e43f6cca07bf144f996063ac8746ac388a/manifest.json)

## Sentetik zincirde gerçek dosya işlemleri doğrulandı

Her kabulde disk snapshot değişti, redde korundu.

**Kanıt:** 240/240 işlem doğrulandı; 2160/2160 aday eğitiminde aktif ebeveyn değişmedi; 112 commit.

**Sınırlama:** Geçici Lab dizini; üretim Grow, güç kesintisi, eşzamanlı işlem ve çökmeden devam sınanmadı.

**Deney:** Öğrenmenin Zinciri

İlgili ham kayıt: [Manifest](../../research/experiments/orman-grow-learning-chain-20261207-175212-ba9cdcd8/reports/2977143504d9428e58dd793c1973f696433194eedd964a9e52517f4edb56899a/manifest.json)

## Uyumlu dersler kabul edildi, bağlamsal çatışmalar öğrenilemedi

Doğru adayların uyumlu ders kabulü tam/hatırlatma 40/40, dondurma 32/40; üç yöntemde çatışmalı doğru ders kabulü 0/40.

**Kanıt:** Çatışmalı doğru aday audit ortalaması tam %100, hatırlatma %65,97, dondurma %2,51.

**Sınırlama:** Sentetik bağlam ve yön kimlikleri hazır; hatırlatma ek bütçe; kapı sonucu tek başına mimari yetersizlik kanıtı değil.

**Deney:** Öğrenmenin Zinciri

İlgili ham kayıt: [Manifest](../../research/experiments/orman-grow-learning-chain-20261207-175212-ba9cdcd8/reports/2977143504d9428e58dd793c1973f696433194eedd964a9e52517f4edb56899a/manifest.json)

## Kabul edilen zincirlerde denetlenen eski bilgiler korundu

Kabul edilen 112 güncellemenin hiçbirinde ayrı audit eski aile gerilemesi 3 puanı aşmadı.

**Kanıt:** Üç yöntemin audit\_regressions toplamı 0; mean\_base\_delta her yöntemde 0.

**Sınırlama:** Aynı üreticinin sentetik panelleri ve ortak seedler; doğal dil, çoklu karar hata garantisi veya gerçek kaynak güvenliği değil.

**Deney:** Öğrenmenin Zinciri

İlgili ham kayıt: [Manifest](../../research/experiments/orman-grow-learning-chain-20261207-175212-ba9cdcd8/reports/2977143504d9428e58dd793c1973f696433194eedd964a9e52517f4edb56899a/manifest.json)

## Zincir kapısı karıştırılmış adayları tamamen dışlamadı

Karıştırılmış adaylar 3 kez kabul şartını sağladı, hiçbiri seçilmedi.

**Kanıt:** Tam 0/80, hatırlatma 1/80, dondurma 2/80; null leave-one-out 31/960.

**Sınırlama:** Adaylar ve nullar aynı ebeveynleri paylaşır; bağımsız hata oranı güvencesi yok. Null leave-one-out seçime dahil değil.

**Deney:** Öğrenmenin Zinciri

İlgili ham kayıt: [Manifest](../../research/experiments/orman-grow-learning-chain-20261207-175212-ba9cdcd8/reports/2977143504d9428e58dd793c1973f696433194eedd964a9e52517f4edb56899a/manifest.json)

## Eksik ders de faydalı model üretebilir

Seçilen 112 güncellemenin 44 tanesi tek yön gösteren kısmi derslerden geldi.

**Kanıt:** Tam 17, hatırlatma 17, dondurma 10 kısmi aday seçildi; gürültülü dersler 106 kez kabul şartını sağladı ve 10 tanesi seçildi \(dondurma\). Toplam 58 doğru, 44 kısmi, 10 gürültülü commit.

**Sınırlama:** Kabul performans ölçümüdür, veri doğruluğunu veya kullanıcının onayını kanıtlamaz.

**Deney:** Öğrenmenin Zinciri

İlgili ham kayıt: [Manifest](../../research/experiments/orman-grow-learning-chain-20261207-175212-ba9cdcd8/reports/2977143504d9428e58dd793c1973f696433194eedd964a9e52517f4edb56899a/manifest.json)

## Öğrenilen etkileşim yeni çiftlere genellendi

Dengeli hatırlatmada 20/20 başlangıçta bilinen ve saklı çiftlerde tam başarı.

**Kanıt:** Öğrenilen etkileşim: bilinen=1, saklı=1; 1156 parametre; düz MLP saklı=0.849755859375, 1204 parametre.

**Sınırlama:** Hazır rol kimlikleri, dört bağlam ve XOR benzeri sentetik kural; gerçek dil kanıtı değil.

**Deney:** Anlamın Esnekliği

İlgili ham kayıt: [Manifest](../../research/experiments/orman-living-context-flex/reports/9488b4922bab7914682e1e96169caa1de9155061073bd5ff4890fa95e6e2b152/manifest.json)

## Hatırlatma etkileşimli modelin başarısını artırdı

Sıralı öğrenmeye göre dengeli hatırlatma hem eski hem yeni çiftlerde daha güçlü.

**Kanıt:** Öğrenilen etkileşim saklı: sıralı 0.73789, dengeli 1.00000, birlikte 0.99927.

**Sınırlama:** Toplam örnek bütçesi eşit; yeni örnek maruziyeti farklı; tek sentetik kural.

**Deney:** Anlamın Esnekliği

İlgili ham kayıt: [Manifest](../../research/experiments/orman-living-context-flex/reports/9488b4922bab7914682e1e96169caa1de9155061073bd5ff4890fa95e6e2b152/manifest.json)

## Etkileşimli hatırlatmada eski çift kaybı gözlenmedi

Dengeli hatırlatma kolunda en kötü ölçülen eski bağlam kaybı sıfır.

**Kanıt:** 20 başlangıç; en kötü retention=0, ortalama=0.00026041666666666666.

**Sınırlama:** Yalnız görülen çiftlerin sabit sentetik denetimi; ardışık Grow kabulü değil.

**Deney:** Anlamın Esnekliği

İlgili ham kayıt: [Manifest](../../research/experiments/orman-living-context-flex/reports/9488b4922bab7914682e1e96169caa1de9155061073bd5ff4890fa95e6e2b152/manifest.json)

## Hazır çift özelliği tek başına genelleme sağlamadı

Elle çift özelliği veren doğrusal kol saklı çiftlerde düşük başarı gösterdi.

**Kanıt:** Dengeli hatırlatma saklı çift doğruluğu 0.03120; doğrusal 0.00679.

**Sınırlama:** Şansın altı olabilir; eğitimde saklanan çiftlerin dağılımı ve XOR yapısı etkili. Evrensel mimari sıralaması değil.

**Deney:** Anlamın Esnekliği

İlgili ham kayıt: [Manifest](../../research/experiments/orman-living-context-flex/reports/9488b4922bab7914682e1e96169caa1de9155061073bd5ff4890fa95e6e2b152/manifest.json)

## Üçlü ilişkilerde ikili başarı tekrarlanmadı

Daha karmaşık dünyada yeni üçlüler düşük başarıda kaldı.

**Kanıt:** Dengeli hatırlatma: yerel 0.537109375, işaretli 0.5225 civarı, öğrenilen dikkat 0.40673828125, torba 0.4146 civarı.

**Sınırlama:** Sentetik XOR; rol, istisna, bütçe ve ders akışı birlikte değişti; neden ayrıştırılmadı.

**Deney:** Etkileşimin Kanıtı

İlgili ham kayıt: [Manifest](../../research/experiments/orman-living-interaction-proof/reports/68110ceed1e8faf3cc0f4e9a1374d84250957d1f07a5d448252a06e13bad7083/manifest.json)

## Hazır rol tek başına üçlü öğrenimi çözmedi

Birlikte eğitimde hazır rol kolu da saklı üçlülerde düşük kaldı.

**Kanıt:** 12 dünya: oracle-joint görülen=0.6467211174, saklı=0.4143880208, istisna=0.826171875.

**Sınırlama:** 1440 SGD adımı; daha uzun eğitim ve genel MLP ayrı sınanmalı.

**Deney:** Etkileşimin Kanıtı

İlgili ham kayıt: [Manifest](../../research/experiments/orman-living-interaction-proof/reports/68110ceed1e8faf3cc0f4e9a1374d84250957d1f07a5d448252a06e13bad7083/manifest.json)

## Yön başarısı hazır girdi işaretine dayanıyor

Yön puanı bağımsız yapısal yön bağlama kanıtı değildir.

**Kanıt:** Dört mimaride yön doğruluğu 1.0; run.py bank\(\) yönü ayrı token \(12,13\) olarak üretir.

**Sınırlama:** Sentetik yön biti; gerçek cümle rolü çıkarılmaz.

**Deney:** Etkileşimin Kanıtı

İlgili ham kayıt: [Manifest](../../research/experiments/orman-living-interaction-proof/reports/68110ceed1e8faf3cc0f4e9a1374d84250957d1f07a5d448252a06e13bad7083/manifest.json)

## Kural biçimi bilinen referans saklı üçlüleri çözdü

Önceki ek matematiksel teşhis görevin çözülebilir olduğunu gösterdi.

**Kanıt:** 12/12 dünya: tekil en iyi dengeli XOR hipotezi; 8 eğitim istisnası, saklı doğruluk 1.0.

**Sınırlama:** Referans doğru rolleri ve XOR ailesini önceden bilir; genel öğrenme değildir.

**Deney:** Etkileşimin Kanıtı

İlgili ham kayıt: [Manifest](../../research/experiments/orman-living-interaction-proof/reports/68110ceed1e8faf3cc0f4e9a1374d84250957d1f07a5d448252a06e13bad7083/manifest.json)

## Öğrenilen rol ipuçları sentetik dünyada işe yaradı

Öğrenilen rol ipuçları sentetik dünyada işe yaradı

**Kanıt:** Adam, 64 genişlik: XOR %92,81, asimetrik %97,92; torba %47,30 ve %58,40.

**Sınırlama:** 12 dünya, rol belirteci görünür, önceki token özelliği hazır; işaretsiz doğal dil değil.

**Deney:** Öğrenmenin Basamakları

İlgili ham kayıt: [Manifest](../../research/experiments/orman-learning-ladder/reports/81699ea5391afeaa4f613e1bfea1b1bc3b9c3a0356e8c6d1e0207d99f47e12dd/manifest.json)

## İstisnalar genel kuralı zayıflattı

İstisnalar genel kuralı zayıflattı

**Kanıt:** 8 istisnada öğrenilen rol XOR %92,81→%63,02; asimetrik %97,92→%83,33. İstisnalar %100.

**Sınırlama:** Rastgele eğitim hücresi istisnası; doğal dil istisnası değil.

**Deney:** Öğrenmenin Basamakları

İlgili ham kayıt: [Manifest](../../research/experiments/orman-learning-ladder/reports/81699ea5391afeaa4f613e1bfea1b1bc3b9c3a0356e8c6d1e0207d99f47e12dd/manifest.json)

## Hatırlatma sıralı unutmayı azalttı

Hatırlatma sıralı unutmayı azalttı

**Kanıt:** Öğrenilen rol XOR: sıralı %39,88, dengeli %72,66, birlikte %92,81; dengeli eski faz ortalama kaybı 0.

**Sınırlama:** Faz sınırları hazır; eski faz sınavı aynı hücreleri yeni dizilimlerde ölçüyor.

**Deney:** Öğrenmenin Basamakları

İlgili ham kayıt: [Manifest](../../research/experiments/orman-learning-ladder/reports/81699ea5391afeaa4f613e1bfea1b1bc3b9c3a0356e8c6d1e0207d99f47e12dd/manifest.json)

## Ön eğitim yeni bileşimlere katkı verdi

Ön eğitim yeni bileşimlere katkı verdi

**Kanıt:** XOR doğru ebeveyn %67,01, karışık %44,44, rastgele %43,75; asimetrik %81,60 / %56,94 / %60,76.

**Sınırlama:** Hazır roller, tek yeni bağlam köprüsü, rastgele ebeveyn daha az toplam eğitim; karışık ebeveyn eşit bütçeli.

**Deney:** Öğrenmenin Basamakları

İlgili ham kayıt: [Manifest](../../research/experiments/orman-learning-ladder/reports/81699ea5391afeaa4f613e1bfea1b1bc3b9c3a0356e8c6d1e0207d99f47e12dd/manifest.json)

## Ampirik null kapısı kaynak güvenini çözmedi

Ampirik null kapısı kaynak güvenini çözmedi

**Kanıt:** 200 dünyada doğru 200, karışık 15, kısmen ters 10, %30 gürültü 177 kabul; ters ve bozucu 0. 39 null.

**Sınırlama:** Kaynak doğruluğu değil sentetik sınav performansı; ortak ebeveynli null kayıtları bağımsız değil.

**Deney:** Öğrenmenin Basamakları

İlgili ham kayıt: [Manifest](../../research/experiments/orman-learning-ladder/reports/81699ea5391afeaa4f613e1bfea1b1bc3b9c3a0356e8c6d1e0207d99f47e12dd/manifest.json)

## Rastgele istisnalar genel kuralı bozdu

Rastgele istisnalar genel kuralı bozdu

**Kanıt:** Normal eğitim XOR saklı 0/2/8/16 istisna: %95,83 / 86,30 / 67,51 / 48,60; asimetrik %96,19 / 93,16 / 85,03 / 74,12. 12 dünya.

**Sınırlama:** Rastgele eğitim hücreleri ters çevrildi; gerçek dilde bağlamsal istisna değil.

**Deney:** Anlamın İstisnaları

İlgili ham kayıt: [Manifest](../../research/experiments/orman-living-exception-proof/reports/a190fab3d5c3ba034b8c1992f33fe85d217e194301d7bbe6ad3289f3bddfdea8/manifest.json)

## Görülen istisnalar öğrenildi

Görülen istisnalar öğrenildi

**Kanıt:** Normal yöntemde 2, 8, 16 istisna için iki kuralda da istisna ortalaması %100.

**Sınırlama:** Aynı eğitim hücreleri, farklı token sırası. Yeni istisna genellemesi değil.

**Deney:** Anlamın İstisnaları

İlgili ham kayıt: [Manifest](../../research/experiments/orman-living-exception-proof/reports/a190fab3d5c3ba034b8c1992f33fe85d217e194301d7bbe6ad3289f3bddfdea8/manifest.json)

## Dayanıklı kayıp belirgin çözüm olmadı

Dayanıklı kayıp belirgin çözüm olmadı

**Kanıt:** XOR 8 istisna normal/dayanıklı/aşamalı %67,51 / 61,39 / 67,55; 16 istisna %48,60 / 46,09 / 48,21. Asimetrik 8 istisnada dayanıklı %85,90, normal %85,03.

**Sınırlama:** Bu iki kayıp stratejisi ve sabit hiperparametrelerde; tüm dayanıklı öğrenme yöntemleri için sonuç değil.

**Deney:** Anlamın İstisnaları

İlgili ham kayıt: [Manifest](../../research/experiments/orman-living-exception-proof/reports/a190fab3d5c3ba034b8c1992f33fe85d217e194301d7bbe6ad3289f3bddfdea8/manifest.json)

## Hücre hafızası saklı bilgiyi geliştirmedi

Hücre hafızası saklı bilgiyi geliştirmedi

**Kanıt:** 288/288 koşuda saklı doğruluk ek hafızayla birebir aynı.

**Sınırlama:** Hazır eğitim hücre kimliği kullanan tanısal kontrol; saklı hücrelere erişim yok. Yeni bağlamsal istisnalar sınanmadı.

**Deney:** Anlamın İstisnaları

İlgili ham kayıt: [Manifest](../../research/experiments/orman-living-exception-proof/reports/a190fab3d5c3ba034b8c1992f33fe85d217e194301d7bbe6ad3289f3bddfdea8/manifest.json)

## Bağlamsal istisna rastgele sapmadan daha iyi genellendi

Bağlamsal istisna rastgele sapmadan daha iyi genellendi

**Kanıt:** Bağlamlı model: XOR %84,24 / %50,59; gate %95,90 / %72,07 \(yapısal / rastgele\), 12 dünya.

**Sınırlama:** Sentetik görünür bağlam işareti, gerçek Türkçe değil.

**Deney:** Bilginin Ayrımı

İlgili ham kayıt: [Manifest](../../research/experiments/orman-living-knowledge-distinction/reports/b8df86658f7abded5ab2822788c93cf4537ff66dcd9f20de4b3328a84e3d35f3/manifest.json)

## Kopya kanıt yanlış bilgiyi destekleyebiliyor

Kopya kanıt yanlış bilgiyi destekleyebiliyor

**Kanıt:** Yapısal ve gerçek taban dünyasında seçilen adayların tartışmalı audit doğruluğu güvenilir kanıtta %79,09, kopyada %9,44; seçilen sayıları 16/24 ve 18/24.

**Sınırlama:** Seçilmiş alt gruplar farklı; simüle edilen kanıtlar, gerçek kaynak güveni ölçülmedi.

**Deney:** Bilginin Ayrımı

İlgili ham kayıt: [Manifest](../../research/experiments/orman-living-knowledge-distinction/reports/b8df86658f7abded5ab2822788c93cf4537ff66dcd9f20de4b3328a84e3d35f3/manifest.json)

## Kanıt yokluğunda ve karıştırılmış kanıtta çekimserlik

Kanıt yokluğunda ve karıştırılmış kanıtta çekimserlik

**Kanıt:** Eksik ve karıştırılmış kanıt koşullarının her birinde 96/96 çekimser.

**Sınırlama:** Sabit kapı eşiğinin sonucu; öğrenilmiş yetenek değil.

**Deney:** Bilginin Ayrımı

İlgili ham kayıt: [Manifest](../../research/experiments/orman-living-knowledge-distinction/reports/b8df86658f7abded5ab2822788c93cf4537ff66dcd9f20de4b3328a84e3d35f3/manifest.json)

## Eş gözlemler doğruluğu tek başına belirlemiyor

Eş gözlemler doğruluğu tek başına belirlemiyor

**Kanıt:** 48 eş aday çiftinde aynı gözlem için iki gerçek dünya; 96 tamamlanan eğitim, 384 eş karar.

**Sınırlama:** Dünyalar yapay olarak eşleştirildi; kararlar bağımsız eğitim koşusu değil.

**Deney:** Bilginin Ayrımı

İlgili ham kayıt: [Manifest](../../research/experiments/orman-living-knowledge-distinction/reports/b8df86658f7abded5ab2822788c93cf4537ff66dcd9f20de4b3328a84e3d35f3/manifest.json)

## Doğrulanmış köken kopya selini sınırladı

Doğrulanmış köken kopya selini sınırladı

**Kanıt:** Gizlenmiş kopyalarda 1200/1200 yanlış kabul, doğrulanmış köken ile 1/1200; doğru kabul 927/1200.

**Sınırlama:** Köken hazır verildi; gerçek köken keşfi yok.

**Deney:** Kanıtın Kökeni

İlgili ham kayıt: [Manifest](../../research/experiments/orman-evidence-provenance/reports/cfe945d0061b4e6c86c8bf2f61f497d9253c27679db46dd9ef2a8e56fb376cde/manifest.json)

## Ortak hata bağımsız görünen kaynakları yanıltıyor

Ortak hata bağımsız görünen kaynakları yanıltıyor

**Kanıt:** Ortak hata senaryosunda dört yöntem de 1200/1200 yanlış iddiayı kabul etti.

**Sınırlama:** Ortak hatanın gözlenmediği sentetik senaryo.

**Deney:** Kanıtın Kökeni

İlgili ham kayıt: [Manifest](../../research/experiments/orman-evidence-provenance/reports/cfe945d0061b4e6c86c8bf2f61f497d9253c27679db46dd9ef2a8e56fb376cde/manifest.json)

## Geçmiş güvenilirlik güven kaymasını çözmedi

Geçmiş güvenilirlik güven kaymasını çözmedi

**Kanıt:** Geçmiş yeterlilikli kapı drift senaryosunda 202/1200 yanlış kabul; köken kapısı 200/1200.

**Sınırlama:** Sabit geçmiş yeterlilik eşiği; gerçek kaynaklar yok.

**Deney:** Kanıtın Kökeni

İlgili ham kayıt: [Manifest](../../research/experiments/orman-evidence-provenance/reports/cfe945d0061b4e6c86c8bf2f61f497d9253c27679db46dd9ef2a8e56fb376cde/manifest.json)

## Kanıt eksikliğinde çekimserlik

Kanıt eksikliğinde çekimserlik

**Kanıt:** Doğrulanmamış, çelişkili ve eksik kanıtta köken kapısı tüm kararları erteledi.

**Sınırlama:** Doğru iddialar da ertelendi; çekimserlik kuralı önceden verildi.

**Deney:** Kanıtın Kökeni

İlgili ham kayıt: [Manifest](../../research/experiments/orman-evidence-provenance/reports/cfe945d0061b4e6c86c8bf2f61f497d9253c27679db46dd9ef2a8e56fb376cde/manifest.json)

## Alternatif dayanakları koruyan yeniden değerlendirme

Alternatif dayanakları koruyan yeniden değerlendirme

**Kanıt:** Dayanak odaklı yöntem 3240/4320 olayda tam doğru durum; withdrawal, alternative, diamond, restoration ve version\_change senaryolarında tüm olaylar doğru.

**Sınırlama:** Destek grafiği ve doğrulanmış bildirimler hazır; gerçek dil ilişkileri ve üretim Brain sınanmadı.

**Deney:** Bilginin Ömrü

İlgili ham kayıt: [Manifest](../../research/experiments/orman-knowledge-lifecycle/reports/94e415da6594b9a74acae8dddb5cb3f743e7707c17cf20ffc24fd683633c6e4b/manifest.json)

## Zincirleme karantina gereksiz bilgi kaybı oluşturdu

Zincirleme karantina gereksiz bilgi kaybı oluşturdu

**Kanıt:** Alternatif senaryosunda cascade\_latch 6993 geçerli kaydı pasifleştirdi; support\_aware 0.

**Sınırlama:** Olay ve kayıt sayıları bağımsız gözlem değildir; sentetik AND/OR grafik.

**Deney:** Bilginin Ömrü

İlgili ham kayıt: [Manifest](../../research/experiments/orman-knowledge-lifecycle/reports/94e415da6594b9a74acae8dddb5cb3f743e7707c17cf20ffc24fd683633c6e4b/manifest.json)

## Gizli ortak hata dayanak takibiyle bulunamadı

Gizli ortak hata dayanak takibiyle bulunamadı

**Kanıt:** Shared\_error senaryosunda support\_aware 10892 geçersiz aktif kayıt, 360/720 tam doğru olay.

**Sınırlama:** Hata bildirimi gelmeden gizli gerçeklik karar vericiye görünmez.

**Deney:** Bilginin Ömrü

İlgili ham kayıt: [Manifest](../../research/experiments/orman-knowledge-lifecycle/reports/94e415da6594b9a74acae8dddb5cb3f743e7707c17cf20ffc24fd683633c6e4b/manifest.json)

## Belirsizlikte geçici doğru bilgi kaybı

Belirsizlikte geçici doğru bilgi kaybı

**Kanıt:** Unknown\_cause senaryosunda support\_aware 3416 geçerli pasif kayıt, false\_alarm senaryosunda 8069; iki senaryoda da 360/720 tam doğru olay.

**Sınırlama:** Karantina geçici ve simülasyon düzeyinde; model ağırlıklarından silme sınanmadı.

**Deney:** Bilginin Ömrü

İlgili ham kayıt: [Manifest](../../research/experiments/orman-knowledge-lifecycle/reports/94e415da6594b9a74acae8dddb5cb3f743e7707c17cf20ffc24fd683633c6e4b/manifest.json)

## Köksüz döngü kanıt sayılmaz

Köksüz döngü kanıt sayılmaz

**Kanıt:** Self\_loop ve mutual\_loop senaryolarının her birinde basit çoğunluk 480/480 yanlış; grounded\_majority 480/480 çekimser.

**Sınırlama:** Gerçek köken ve bağlantılar hazır verildi.

**Deney:** Bilginin Soy Ağacı

İlgili ham kayıt: [Manifest](../../research/experiments/orman-knowledge-lineage/reports/a0fcc3b1362337aaf5edc4f93228fdf3c4b2baec46ae37fda6ec30448bcf0e4b/manifest.json)

## Kopya kimlikleri bağımsız kanıt değildir

Kopya kimlikleri bağımsız kanıt değildir

**Kanıt:** Copy\_flood ve declared\_alias senaryolarının her birinde basit çoğunluk 480/480 yanlış, grounded\_majority 480/480 doğru.

**Sınırlama:** Kopya kökenleri biliniyor; gerçek tespit sınanmadı.

**Deney:** Bilginin Soy Ağacı

İlgili ham kayıt: [Manifest](../../research/experiments/orman-knowledge-lineage/reports/a0fcc3b1362337aaf5edc4f93228fdf3c4b2baec46ae37fda6ec30448bcf0e4b/manifest.json)

## Katı kabul yanlış kararları azaltmadı

Katı kabul yanlış kararları azaltmadı

**Kanıt:** 7680 olayda grounded\_majority 5280 doğru, 960 yanlış, 1440 çekimser; grounded\_strict 2400 doğru, 960 yanlış, 4320 çekimser.

**Sınırlama:** Sabit senaryolar ve eşikler; genel üstünlük kanıtı değil.

**Deney:** Bilginin Soy Ağacı

İlgili ham kayıt: [Manifest](../../research/experiments/orman-knowledge-lineage/reports/a0fcc3b1362337aaf5edc4f93228fdf3c4b2baec46ae37fda6ec30448bcf0e4b/manifest.json)

## Köken takibi ortak yanılgıyı çözmez

Köken takibi ortak yanılgıyı çözmez

**Kanıt:** Shared\_error: iki köken yöntemi de 480/480 yanlış; indistinguishable: aynı gözlemlerde her biri 480 doğru ve 480 yanlış karar.

**Sınırlama:** Gizli gerçek karar vericiye görünmez; bağımsız ek kanıt gerekir.

**Deney:** Bilginin Soy Ağacı

İlgili ham kayıt: [Manifest](../../research/experiments/orman-knowledge-lineage/reports/a0fcc3b1362337aaf5edc4f93228fdf3c4b2baec46ae37fda6ec30448bcf0e4b/manifest.json)

## Dolaylı sorular tek adımlı hedef merakından kaçabilir

Dolaylı sorular tek adımlı hedef merakından kaçabilir

**Kanıt:** Dolaylı senaryoda genel merak 456/480 doğru, rastgele 217/480, iki hedef odaklı yöntem 0/480 doğru.

**Sınırlama:** Sentetik sekiz hipotez ve hazır soru/cevap kanalları; güven ve köken hazır. Doğal dil ve gerçek kaynak doğrulaması değil.

**Deney:** Doğru Sorunun Peşinde

İlgili ham kayıt: [Manifest](../../research/experiments/orman-dream-question-selection/reports/e0f974a38e70940ff3eef91d79bb9de0414054e980a121c640b825b7bc33ebf1/manifest.json)

## Hedef merakı soru sayısını azaltır

Hedef merakı soru sayısını azaltır

**Kanıt:** Ortalama soru genel merak 2.50, hedef merakı 1.6766; doğru karar 2276/3840 ve 2233/3840.

**Sınırlama:** Sentetik sekiz hipotez ve hazır soru/cevap kanalları; güven ve köken hazır. Doğal dil ve gerçek kaynak doğrulaması değil.

**Deney:** Doğru Sorunun Peşinde

İlgili ham kayıt: [Manifest](../../research/experiments/orman-dream-question-selection/reports/e0f974a38e70940ff3eef91d79bb9de0414054e980a121c640b825b7bc33ebf1/manifest.json)

## Soru seçimi ortak yanılgıyı çözmez

Soru seçimi ortak yanılgıyı çözmez

**Kanıt:** Ortak hata senaryosunda üç akıllı yöntem 480/480 yanlış karar verdi.

**Sınırlama:** Sentetik sekiz hipotez ve hazır soru/cevap kanalları; güven ve köken hazır. Doğal dil ve gerçek kaynak doğrulaması değil.

**Deney:** Doğru Sorunun Peşinde

İlgili ham kayıt: [Manifest](../../research/experiments/orman-dream-question-selection/reports/e0f974a38e70940ff3eef91d79bb9de0414054e980a121c640b825b7bc33ebf1/manifest.json)

## Ayırt edilemeyen durumda karar ertelenebilir

Ayırt edilemeyen durumda karar ertelenebilir

**Kanıt:** Unidentifiable senaryosunda dört yöntem de 480/480 çekimser kaldı, fakat üçer soru sordu.

**Sınırlama:** Sentetik sekiz hipotez ve hazır soru/cevap kanalları; güven ve köken hazır. Doğal dil ve gerçek kaynak doğrulaması değil.

**Deney:** Doğru Sorunun Peşinde

İlgili ham kayıt: [Manifest](../../research/experiments/orman-dream-question-selection/reports/e0f974a38e70940ff3eef91d79bb9de0414054e980a121c640b825b7bc33ebf1/manifest.json)

## Soru zinciri daha az soruyla daha çok doğru karar verdi

Soru zinciri daha az soruyla daha çok doğru karar verdi

**Kanıt:** Sabit zincir 2674/3840 doğru, 523 yanlış, ortalama 1.3477 soru; genel merak 2285 doğru, 533 yanlış, 2.5 soru.

**Sınırlama:** Sentetik sekiz hipotez, hazır soru/cevap eşlemesi, kaynak ve güven bilgisi; doğal Türkçe soru üretimi veya kaynak doğrulaması kanıtlanmadı. Aynı senaryo aileleri ve bağımlı tekrarlar.

**Deney:** Merakın Zinciri

İlgili ham kayıt: [Manifest](../../research/experiments/orman-dream-question-chain/reports/b745a08103452285f79c72ea21b19115f62d8ee85a033c5da0b0568289ae1572/manifest.json)

## Dolaylı bilgi için soru zinciri yararlı

Dolaylı bilgi için soru zinciri yararlı

**Kanıt:** Dolaylı senaryoda sabit ve uyarlanan zincir 449/480 doğru, hedef merakı 0/480; genel merak 459/480.

**Sınırlama:** Sentetik sekiz hipotez, hazır soru/cevap eşlemesi, kaynak ve güven bilgisi; doğal Türkçe soru üretimi veya kaynak doğrulaması kanıtlanmadı. Aynı senaryo aileleri ve bağımlı tekrarlar.

**Deney:** Merakın Zinciri

İlgili ham kayıt: [Manifest](../../research/experiments/orman-dream-question-chain/reports/b745a08103452285f79c72ea21b19115f62d8ee85a033c5da0b0568289ae1572/manifest.json)

## Uyarlanan zincir doğruluk üstünlüğü göstermedi

Uyarlanan zincir doğruluk üstünlüğü göstermedi

**Kanıt:** İki zincir de 2674 doğru, 523 yanlış, 643 çekimser; soru sayısı eşit. Ortalama maliyet sabit 2.4453, uyarlanan 2.4401.

**Sınırlama:** Sentetik sekiz hipotez, hazır soru/cevap eşlemesi, kaynak ve güven bilgisi; doğal Türkçe soru üretimi veya kaynak doğrulaması kanıtlanmadı. Aynı senaryo aileleri ve bağımlı tekrarlar.

**Deney:** Merakın Zinciri

İlgili ham kayıt: [Manifest](../../research/experiments/orman-dream-question-chain/reports/b745a08103452285f79c72ea21b19115f62d8ee85a033c5da0b0568289ae1572/manifest.json)

## Zincir ortak yanılgıyı çözmedi

Zincir ortak yanılgıyı çözmedi

**Kanıt:** Ortak hata senaryosu dört yöntem için 480/480 yanlış. Ayırt edilemeyen durumda iki zincir 480/480 çekimser ve sıfır soru.

**Sınırlama:** Sentetik sekiz hipotez, hazır soru/cevap eşlemesi, kaynak ve güven bilgisi; doğal Türkçe soru üretimi veya kaynak doğrulaması kanıtlanmadı. Aynı senaryo aileleri ve bağımlı tekrarlar.

**Deney:** Merakın Zinciri

İlgili ham kayıt: [Manifest](../../research/experiments/orman-dream-question-chain/reports/b745a08103452285f79c72ea21b19115f62d8ee85a033c5da0b0568289ae1572/manifest.json)

## Kelime sırası ve karakter özellikleri gerçek Collect verisinde yararlı

Kelime sırası ve karakter özellikleri gerçek Collect verisinde yararlı

**Kanıt:** 15 koşu/kol: bag 290/4416 \(%6,57\), ordered 407/4416 \(%9,22\), ordered\_char 524/4416 \(%11,87\); ordered\_char beş katın tamamında ordered ortalamasını geçti.

**Sınırlama:** 374 ham Collect kaydı, tek kullanıcı ağırlıklı veri; yaklaşık kopya grupları, 5 kat ve 3 seed bağımsız veri setleri değil. Maskeli kelime tahmini anlamsal anlama sınavı değildir; kör dış panel yok.

**Deney:** Gece Vardiyası · Gerçek Türkçeye İlk Adım

## Basit bağlam tabanı güçlü rakip

Basit bağlam tabanı güçlü rakip

**Kanıt:** Context backoff 172/1472 \(%11,68\); ordered\_char 524/4416 \(%11,87\), yalnız +0,18 yüzde puan. Bilinen hedeflerde sırasıyla 172/639 ve 524/1917. Üstünlük istatistiksel olarak gösterilmedi.

**Sınırlama:** 374 ham Collect kaydı, tek kullanıcı ağırlıklı veri; yaklaşık kopya grupları, 5 kat ve 3 seed bağımsız veri setleri değil. Maskeli kelime tahmini anlamsal anlama sınavı değildir; kör dış panel yok.

**Deney:** Gece Vardiyası · Gerçek Türkçeye İlk Adım

## Kelime sözlüğü kapsamı önemli darboğaz

Kelime sözlüğü kapsamı önemli darboğaz

**Kanıt:** 1472 saklı hedefin 833 tanesi \(%56,59\) ilgili eğitim katının en sık 256 kelimesinden oluşan sözlüğünde yok. Bunların tümünün eğitimde hiç görülmediği iddia edilmez; sözlük sınırı da etkili olabilir.

**Sınırlama:** 374 ham Collect kaydı, tek kullanıcı ağırlıklı veri; yaklaşık kopya grupları, 5 kat ve 3 seed bağımsız veri setleri değil. Maskeli kelime tahmini anlamsal anlama sınavı değildir; kör dış panel yok.

**Deney:** Gece Vardiyası · Gerçek Türkçeye İlk Adım

## Etiket karıştırma kontrolünde performans çöktü

Etiket karıştırma kontrolünde performans çöktü

**Kanıt:** Shuffled 23/4416 \(%0,52\), gerçek ordered 407/4416 \(%9,22\). Karıştırılan kelime sırası değil, eğitim hedef etiketleri.

**Sınırlama:** 374 ham Collect kaydı, tek kullanıcı ağırlıklı veri; yaklaşık kopya grupları, 5 kat ve 3 seed bağımsız veri setleri değil. Maskeli kelime tahmini anlamsal anlama sınavı değildir; kör dış panel yok.

**Deney:** Gece Vardiyası · Gerçek Türkçeye İlk Adım

## Sohbet ve Dream henüz pilot

Sohbet ve Dream henüz pilot

**Kanıt:** 6 sohbet kaydından 12 saklı yanıt, 0 birebir eşleşme ve 0 eğitimde aynı cevap; 2 katta hiç saklı yanıt yok. 9 yerel doğrulanmamış soru adayı; brain\_writes=0, questions\_approved=0.

**Sınırlama:** 374 ham Collect kaydı, tek kullanıcı ağırlıklı veri; yaklaşık kopya grupları, 5 kat ve 3 seed bağımsız veri setleri değil. Maskeli kelime tahmini anlamsal anlama sınavı değildir; kör dış panel yok.

**Deney:** Gece Vardiyası · Gerçek Türkçeye İlk Adım

## Kontrollü birleşimde kavramsal eğitim sinyali

Kavramsal ve Türkçe örneklerin birlikte verilmesi, saklı sıra+olumsuzluk birleşiminde güçlü bir sinyal üretti; aktarımın mekanizması henüz kanıtlanmadı.

**Kanıt:** 15/15 koşu. Saklı birleşim: yalnız Türkçe ve iki kat Türkçe %0, karışık etiketli ön eğitim %57,94, doğru ön eğitim %90,48, birlikte %100.

**Sınırlama:** 3 seed, aynı kontrollü şablonlar ve tek saklı birleşim; ortak çıktı başlıkları, bağımsız doğal panel yok; eski ağırlık aktarımı değil. Seed tekrarı bağımsız dil örneği değildir.

**Deney:** Anlam Köprüsü · İlk Geçiş

İlgili ham kayıt: [Manifest](../../research/experiments/orman-meaning-bridge-smoke/reports/134de50526a2d7b712e5f07622c91368adcf639e0a5a861a4917ae908013eab3/manifest.json)

## Yeni fiiller aktarımı sınırlıyor

Yeni isimlere aktarım ile yeni fiillere aktarım farklı sonuçlar verdi. Yeni isim+fiil birleşiminde tutarlılık düşük.

**Kanıt:** Birlikte öğrenme: yeni isimler %95,4; yeni fiiller %70,2; yeni isim+fiil %69,7; yalnız Türkçe yeni fiil %67,3. Birlikte öğrenme yeni isim+fiil karşıt dörtlülerinin yaklaşık %12,2’sinde tüm varyantları doğru bildi.

**Sınırlama:** 3 seed, aynı kontrollü şablonlar ve tek saklı birleşim; ortak çıktı başlıkları, bağımsız doğal panel yok; eski ağırlık aktarımı değil. Seed tekrarı bağımsız dil örneği değildir.

**Deney:** Anlam Köprüsü · İlk Geçiş

İlgili ham kayıt: [Manifest](../../research/experiments/orman-meaning-bridge-smoke/reports/134de50526a2d7b712e5f07622c91368adcf639e0a5a861a4917ae908013eab3/manifest.json)

## Kontrollü bileşimde yüksek aktarım, karıştırılmış kontrol de katkı sağlıyor

Kavramsal örneklerle ortak çıktı uzayında birlikte eğitim saklı sıra/kutupluluk bileşiminde yüksek başarı sağladı; eşit bütçeli metin ve karıştırılmış etiket kontrollerini geçti.

**Kanıt:** 160/160 koşu; 8 kol × 4 saklı koşul × 5 seed; 3.840.000 örnek gösterimi. Composition mean exact: scratch %9,286; text\_budget\_matched %7,619; concept\_first %87,679; shuffled\_first %75,893; mixed %98,988; shuffled\_mixed %62,917. Mixed−shuffled\_mixed +36,071 yüzde puanı \(17 galibiyet, 3 beraberlik/20 eşleşme\); mixed−text\_budget\_matched +91,369 puan \(20/20 galibiyet\).

**Sınırlama:** Saklı koşullar aynı dar şablon ailesi ve iki ortak çıktı başlığı üzerinde; kavramsal veride tüm kombinasyonlar mevcut. Karıştırılmış kontrol de yüksek sonuç verdiğinden semantik soyutlama tek açıklama değildir; seed tekrarları bağımsız dil örneklemi değildir.

**Deney:** Anlamın Taşınması Operasyonu

İlgili ham kayıt: [Manifest](../../research/experiments/orman-meaning-transfer/reports/d7c3e333d60a9e61a30415a7638327dd60bdc675950b4a1b86babe6fccd94ad0/manifest.json)

## Çıktı başlığını sıfırlamak kontrollü aktarım avantajını azaltıyor

Kavramsal ön eğitimden sonra çıktı başlıklarının yeniden başlatılması saklı birleşim performansını keskin biçimde düşürdü; sıfırlanmış doğru ön eğitim yine de sıfırdan eğitimden daha yüksek ortalama verdi.

**Kanıt:** Composition mean exact: concept\_first %87,679; concept\_reset %26,310; shuffled\_reset %13,690; scratch %9,286. Eşleşmiş concept\_first−concept\_reset +61,369 yüzde puanı \(20/20 galibiyet\); concept\_reset−scratch +17,024 puan \(14 galibiyet, 4 beraberlik, 2 kayıp\).

**Sınırlama:** Başlık sıfırlaması optimizasyon dinamiklerini de değiştirir; kalan farkın doğrudan soyut anlam temsili olduğu veya düşüşün yalnızca çıktı ezberi olduğu kanıtlanmaz.

**Deney:** Anlamın Taşınması Operasyonu

İlgili ham kayıt: [Manifest](../../research/experiments/orman-meaning-transfer/reports/d7c3e333d60a9e61a30415a7638327dd60bdc675950b4a1b86babe6fccd94ad0/manifest.json)

## Kontrollü kazanım dış Türkçe panelinde yeniden üretilmedi

Doğru kavramsal ön eğitim ve birlikte eğitim, bağımsız yazılmış dar dış panelde yalnız Türkçe veya karıştırılmış kontrolleri ortalamada geçmedi. Yeni fiil ve birleşik isim+fiil testlerinde de düzenli avantaj görülmedi.

**Kanıt:** Panel\_primary 26 sabit cümle: scratch %47,500; text\_budget\_matched %49,038; concept\_first %43,269; shuffled\_first %49,423; concept\_reset %44,423; mixed %45,769; shuffled\_mixed %49,038. Mixed−text\_budget\_matched −3,269 puan \(8 galibiyet, 4 beraberlik, 8 kayıp/20\). New\_verb: mixed %61,071; text\_budget\_matched %73,214; combined: mixed %59,417; text\_budget\_matched %59,958.

**Sınırlama:** Panel tasarımcı tarafından görüldü, model eğitimine girmedi; küçük, bazı isimler eğitimde görüldü, bağlamlar modele verilmedi, ikinci bağımsız insan doğrulaması yok. 20 tekrar aynı 26 örneği ölçer; geniş doğal dil genellemesi hakkında kesin hüküm verilemez.

**Deney:** Anlamın Taşınması Operasyonu

İlgili ham kayıt: [Manifest](../../research/experiments/orman-meaning-transfer/reports/d7c3e333d60a9e61a30415a7638327dd60bdc675950b4a1b86babe6fccd94ad0/manifest.json)

## Dar dış panelde biçimsel kural tavanı

Basit biçimsel kural dar rol/kutupluluk testini eksiksiz çözdü; bu panel tek başına derin anlam öğrenmeyi ayırt edemiyor.

**Kanıt:** Kurallı kontrol panel\_primary 26/26, 9/9 grup tam; panel\_debt 4/4; panel\_special 3/5. 48 orijinal örnek: 26 primary, 4 debt, 5 special, 12 boundary, 1 quarantine \(S44\). Collect reads/writes ve Brain writes = 0.

**Sınırlama:** Kural dar şema için tasarlandı, genel anlam çözümleyici değil. Sınır örnekleri iki çıktı başlığıyla ifade edilemiyor; puan dışı. Dış panel bağımsız yazılmış olsa da kör, nihai test değil. Kontrollü dünyaların genel olarak zararlı olduğu bu sonuçla kanıtlanmaz.

**Deney:** Anlamın Taşınması Operasyonu

İlgili ham kayıt: [Manifest](../../research/experiments/orman-meaning-transfer/reports/d7c3e333d60a9e61a30415a7638327dd60bdc675950b4a1b86babe6fccd94ad0/manifest.json)

## İkili geri bildirimle gerçek gözlemler: digits

Soru seçimi ve öğrenilmiş uzaklık ağırlıkları, gerçek gözlemlerde basit uzaklık ve karıştırılmış kontrol ile karşılaştırıldı.

**Kanıt:** 3 seed \(9201–9203\), 5 yöntem, her biri 128 sorgu, 15/15 koşu; balanced accuracy \(seed ortalaması\), random: 16=66.52%, 32=68.62%, 64=76.86%, 128=77.36%; uncertainty: 16=66.52%, 32=70.78%, 64=76.99%, 128=77.06%; diversity: 16=66.52%, 32=64.70%, 64=64.01%, 128=63.84%; distance: 16=68.45%, 32=77.17%, 64=76.73%, 128=76.45%; shuffled: 16=52.93%, 32=48.11%, 64=53.41%, 128=47.98%. Kaynak veri: scikit-learn 1.8.0 load\_digits SHA256 2d3596e0e00ce7ec0923b2f4cb35b280565a9738f3d0a6c90a2f48b325fcb667.

**Sınırlama:** Gerçek ölçümler, ancak aynı/farklı sınıf ilişkisi araştırmacı tarafından seçildi; özellik farkı ve soru biçimi hazır. Etiketler yalnız sorgulanan çiftlere oracle geri bildirimi verir; test etiketleri değerlendirme içindir. Sınıf keşfi, doğal dil anlama, nedensellik veya otonom soru üretimi kanıtı değildir. Seed tekrarları aynı iki veri kümesinde; yazar/üretim partisi kimliği yok; yalnız örnek/aynı özellik ayrımı. Sınıf dengesi ağırlığı sorgulanan örneklerden; aktif örnekleme dağılımı değiştirir, olasılıklar kalibre kabul edilmez. Test sonuçları sorgu seçimine geri verilmez. Yerel smoke; Mac tekrarı yok; farklı alanlarda aynı yöntem sıfırdan fit edildi, ağırlık aktarımı ölçülmedi. Model seçimi yapılmadı.

**Deney:** Merakın İlk Adımı

İlgili ham kayıt: [Manifest](../../research/experiments/orman-experience-discovery/reports/d7dc2212b0d4006c0f8056f01598b9d9a42b524dbf81220a4b4a8b9737447da6/manifest.json)

## İkili geri bildirimle gerçek gözlemler: wine

Soru seçimi ve öğrenilmiş uzaklık ağırlıkları, gerçek gözlemlerde basit uzaklık ve karıştırılmış kontrol ile karşılaştırıldı.

**Kanıt:** 3 seed \(9201–9203\), 5 yöntem, her biri 128 sorgu, 15/15 koşu; balanced accuracy \(seed ortalaması\), random: 16=75.69%, 32=76.74%, 64=84.43%, 128=85.25%; uncertainty: 16=75.69%, 32=82.01%, 64=85.90%, 128=86.59%; diversity: 16=75.69%, 32=80.74%, 64=82.99%, 128=83.95%; distance: 16=82.06%, 32=81.70%, 64=81.92%, 128=81.49%; shuffled: 16=45.21%, 32=49.59%, 64=53.27%, 128=55.57%. Kaynak veri: scikit-learn 1.8.0 load\_wine SHA256 5fe68f6207ab0a5396730915b70c0213630f8f71c6c12a06d679da82e4765f38.

**Sınırlama:** Gerçek ölçümler, ancak aynı/farklı sınıf ilişkisi araştırmacı tarafından seçildi; özellik farkı ve soru biçimi hazır. Etiketler yalnız sorgulanan çiftlere oracle geri bildirimi verir; test etiketleri değerlendirme içindir. Sınıf keşfi, doğal dil anlama, nedensellik veya otonom soru üretimi kanıtı değildir. Seed tekrarları aynı iki veri kümesinde; yazar/üretim partisi kimliği yok; yalnız örnek/aynı özellik ayrımı. Sınıf dengesi ağırlığı sorgulanan örneklerden; aktif örnekleme dağılımı değiştirir, olasılıklar kalibre kabul edilmez. Test sonuçları sorgu seçimine geri verilmez. Yerel smoke; Mac tekrarı yok; farklı alanlarda aynı yöntem sıfırdan fit edildi, ağırlık aktarımı ölçülmedi. Model seçimi yapılmadı.

**Deney:** Merakın İlk Adımı

İlgili ham kayıt: [Manifest](../../research/experiments/orman-experience-discovery/reports/d7dc2212b0d4006c0f8056f01598b9d9a42b524dbf81220a4b4a8b9737447da6/manifest.json)

## İkili geri bildirim: Mac tekrar doğrulaması \(digits\)

Yerel smoke sonuçları aynı veri ve seed ile kullanıcı ortamında tekrarlandı; akıllı soru seçimi rastgele kola tutarlı üstünlük göstermedi.

**Kanıt:** 30/30 toplam koşu, 3840 sorgu; bu alanda 15 koşu/1920 sorgu. Yerel raporla tüm sorgu kayıtları, veri/split hashleri, checkpoint TP/TN/exact sayıları ve balanced accuracy özetleri eşit; süre ve kayan nokta farkları mevcut. random: 16=66.5150%, 32=68.6191%, 64=76.8621%, 128=77.3644%; uncertainty: 16=66.5150%, 32=70.7809%, 64=76.9870%, 128=77.0623%; diversity: 16=66.5150%, 32=64.7002%, 64=64.0138%, 128=63.8449%; distance: 16=68.4542%, 32=77.1666%, 64=76.7262%, 128=76.4525%; shuffled: 16=52.9263%, 32=48.1149%, 64=53.4065%, 128=47.9776%.

**Sınırlama:** Gerçek ölçümler, ancak aynı/farklı sınıf ilişkisi araştırmacı tarafından seçildi; özellik farkı ve soru biçimi hazır. Etiketler yalnız sorgulanan çiftlere oracle geri bildirimi verir; test etiketleri değerlendirme içindir. Sınıf keşfi, doğal dil anlama, nedensellik veya otonom soru üretimi kanıtı değildir. Seed tekrarları aynı iki veri kümesinde; yazar/üretim partisi kimliği yok; yalnız örnek/aynı özellik ayrımı. Sınıf dengesi ağırlığı sorgulanan örneklerden; aktif örnekleme dağılımı değiştirir, olasılıklar kalibre kabul edilmez. Test sonuçları sorgu seçimine geri verilmez. Aynı veri ve seed ile teknik tekrar, bağımsız bilimsel replikasyon değildir; üç seed ile üstünlük iddiası yok.

**Deney:** Merakın İlk Adımı

İlgili ham kayıt: [Manifest](../../research/experiments/orman-experience-discovery/reports/62841c4581a9cf90d2dfe0c8fa44ab962c98db2088bc98a7c378547c7b166b89/manifest.json)

## İkili geri bildirim: Mac tekrar doğrulaması \(wine\)

Yerel smoke sonuçları aynı veri ve seed ile kullanıcı ortamında tekrarlandı; akıllı soru seçimi rastgele kola tutarlı üstünlük göstermedi.

**Kanıt:** 30/30 toplam koşu, 3840 sorgu; bu alanda 15 koşu/1920 sorgu. Yerel raporla tüm sorgu kayıtları, veri/split hashleri, checkpoint TP/TN/exact sayıları ve balanced accuracy özetleri eşit; süre ve kayan nokta farkları mevcut. random: 16=75.6880%, 32=76.7411%, 64=84.4252%, 128=85.2486%; uncertainty: 16=75.6880%, 32=82.0092%, 64=85.8955%, 128=86.5907%; diversity: 16=75.6880%, 32=80.7379%, 64=82.9907%, 128=83.9506%; distance: 16=82.0596%, 32=81.7026%, 64=81.9239%, 128=81.4863%; shuffled: 16=45.2136%, 32=49.5857%, 64=53.2680%, 128=55.5749%.

**Sınırlama:** Gerçek ölçümler, ancak aynı/farklı sınıf ilişkisi araştırmacı tarafından seçildi; özellik farkı ve soru biçimi hazır. Etiketler yalnız sorgulanan çiftlere oracle geri bildirimi verir; test etiketleri değerlendirme içindir. Sınıf keşfi, doğal dil anlama, nedensellik veya otonom soru üretimi kanıtı değildir. Seed tekrarları aynı iki veri kümesinde; yazar/üretim partisi kimliği yok; yalnız örnek/aynı özellik ayrımı. Sınıf dengesi ağırlığı sorgulanan örneklerden; aktif örnekleme dağılımı değiştirir, olasılıklar kalibre kabul edilmez. Test sonuçları sorgu seçimine geri verilmez. Aynı veri ve seed ile teknik tekrar, bağımsız bilimsel replikasyon değildir; üç seed ile üstünlük iddiası yok.

**Deney:** Merakın İlk Adımı

İlgili ham kayıt: [Manifest](../../research/experiments/orman-experience-discovery/reports/62841c4581a9cf90d2dfe0c8fa44ab962c98db2088bc98a7c378547c7b166b89/manifest.json)

## Aynı/farklı ilişkisinin sınıf dışı aktarımı: known

Yerel smoke: yedi sınıf üzerinden 128 çift sorgusuyla fit; üç sınıf tamamen saklı. Öğrenilmiş fark ağırlıkları ile tek ortalama uzaklık kıyaslandı.

**Kanıt:** 30/30 koşu, 6 seed \(9301–9306\), 3840 sorgu, her split/seed 6000 test çifti; random: 16=72.1563%, 32=73.2526%, 64=76.0085%, 128=78.5127%; uncertainty: 16=72.1563%, 32=75.6985%, 64=76.1494%, 128=77.6915%; diversity: 16=72.1563%, 32=72.6738%, 64=73.5481%, 128=75.0842%; distance: 16=76.2760%, 32=76.2558%, 64=76.1483%, 128=75.7642%; shuffled: 16=55.6827%, 32=52.3167%, 64=47.8807%, 128=49.1600%. Sınıf ayrımı, test etiketi izolasyonu, sorgu bütçesi ve metrik tutarlılığı 4 test ile kontrol edildi.

**Sınırlama:** Tek gerçek veri kümesi: el yazısı rakamlar. Oracle aynı/farklı sınıf ilişkisini tanımlar, özellikler hazır. Ayrım sınıf ve örnek bazında; yazar kimliği yok. Yeni sınıflar testte vardır, ancak semantik görev ve veri alanı aynıdır. Sınıf keşfi, dil anlama, alanlar arası aktarım veya bağımsız soru üretimi ölçülmez. Seed ve sınıf bölmeleri aynı veri kaynağından, bağımsız veri kümeleri değildir. Test etiketleri split ve puanlama için kullanılır; sorgu ve fit için kullanılmaz. Sorgu adedi eşit, hesaplama adımları eşit değildir. Yerel smoke; Mac tekrarı yok. Farklar betimsel, istatistiksel üstünlük kanıtı değil.

**Deney:** Öğrenmenin Yolculuğu

İlgili ham kayıt: [Manifest](../../research/experiments/orman-relation-transfer/reports/04c750114bfc33e8db236b3aa4b0cbf9a83c6d03ad954df61c0cf28e235da38f/manifest.json)

## Aynı/farklı ilişkisinin sınıf dışı aktarımı: unseen\_classes

Yerel smoke: yedi sınıf üzerinden 128 çift sorgusuyla fit; üç sınıf tamamen saklı. Öğrenilmiş fark ağırlıkları ile tek ortalama uzaklık kıyaslandı.

**Kanıt:** 30/30 koşu, 6 seed \(9301–9306\), 3840 sorgu, her split/seed 6000 test çifti; random: 16=68.3454%, 32=69.1464%, 64=72.6534%, 128=74.9878%; uncertainty: 16=68.3454%, 32=71.7566%, 64=70.2562%, 128=70.4242%; diversity: 16=68.3454%, 32=68.0846%, 64=69.2057%, 128=72.1845%; distance: 16=73.8677%, 32=73.5385%, 64=73.2510%, 128=72.8711%; shuffled: 16=54.1320%, 32=46.2307%, 64=49.4465%, 128=48.9481%. Sınıf ayrımı, test etiketi izolasyonu, sorgu bütçesi ve metrik tutarlılığı 4 test ile kontrol edildi.

**Sınırlama:** Tek gerçek veri kümesi: el yazısı rakamlar. Oracle aynı/farklı sınıf ilişkisini tanımlar, özellikler hazır. Ayrım sınıf ve örnek bazında; yazar kimliği yok. Yeni sınıflar testte vardır, ancak semantik görev ve veri alanı aynıdır. Sınıf keşfi, dil anlama, alanlar arası aktarım veya bağımsız soru üretimi ölçülmez. Seed ve sınıf bölmeleri aynı veri kaynağından, bağımsız veri kümeleri değildir. Test etiketleri split ve puanlama için kullanılır; sorgu ve fit için kullanılmaz. Sorgu adedi eşit, hesaplama adımları eşit değildir. Yerel smoke; Mac tekrarı yok. Farklar betimsel, istatistiksel üstünlük kanıtı değil.

**Deney:** Öğrenmenin Yolculuğu

İlgili ham kayıt: [Manifest](../../research/experiments/orman-relation-transfer/reports/04c750114bfc33e8db236b3aa4b0cbf9a83c6d03ad954df61c0cf28e235da38f/manifest.json)

## Aynı/farklı aktarımı Mac tekrarı: known

Önceki yerel smoke Mac üzerinde tekrarlandı; sorgular ve ölçümler eşleşti.

**Kanıt:** Mac 30/30, 6 seed, 3840 sorgu; yerel raporla sorgu dizileri ve doğruluk ölçümleri birebir aynı; Brier değerlerinde kayan nokta farkı \(tolerans 1e-10\). random: 16=72.1563% \(n=6\), 32=73.2526% \(n=6\), 64=76.0085% \(n=6\), 128=78.5127% \(n=6\); uncertainty: 16=72.1563% \(n=6\), 32=75.6985% \(n=6\), 64=76.1494% \(n=6\), 128=77.6915% \(n=6\); diversity: 16=72.1563% \(n=6\), 32=72.6738% \(n=6\), 64=73.5481% \(n=6\), 128=75.0842% \(n=6\); distance: 16=76.2760% \(n=6\), 32=76.2558% \(n=6\), 64=76.1483% \(n=6\), 128=75.7642% \(n=6\); shuffled: 16=55.6827% \(n=6\), 32=52.3167% \(n=6\), 64=47.8807% \(n=6\), 128=49.1600% \(n=6\)

**Sınırlama:** Tek gerçek veri kümesi: el yazısı rakamlar. Oracle aynı/farklı sınıf ilişkisini tanımlar, özellikler hazır. Ayrım sınıf ve örnek bazında; yazar kimliği yok. Yeni sınıflar testte vardır, ancak semantik görev ve veri alanı aynıdır. Sınıf keşfi, dil anlama, alanlar arası aktarım veya bağımsız soru üretimi ölçülmez. Seed ve sınıf bölmeleri aynı veri kaynağından, bağımsız veri kümeleri değildir. Test etiketleri split ve puanlama için kullanılır; sorgu ve fit için kullanılmaz. Sorgu adedi eşit, hesaplama adımları eşit değildir. Aynı veri ve seed ile tekrar; bağımsız kanıt değil. Betimsel farklar istatistiksel üstünlük göstermez.

**Deney:** Öğrenmenin Yolculuğu

İlgili ham kayıt: [Manifest](../../research/experiments/orman-relation-transfer/reports/de21812969dd8c25406702b8d3826c847286af563f34ed27f9632f156d36fac5/manifest.json)

## Aynı/farklı aktarımı Mac tekrarı: unseen\_classes

Önceki yerel smoke Mac üzerinde tekrarlandı; sorgular ve ölçümler eşleşti.

**Kanıt:** Mac 30/30, 6 seed, 3840 sorgu; yerel raporla sorgu dizileri ve doğruluk ölçümleri birebir aynı; Brier değerlerinde kayan nokta farkı \(tolerans 1e-10\). random: 16=68.3454% \(n=6\), 32=69.1464% \(n=6\), 64=72.6534% \(n=6\), 128=74.9878% \(n=6\); uncertainty: 16=68.3454% \(n=6\), 32=71.7566% \(n=6\), 64=70.2562% \(n=6\), 128=70.4242% \(n=6\); diversity: 16=68.3454% \(n=6\), 32=68.0846% \(n=6\), 64=69.2057% \(n=6\), 128=72.1845% \(n=6\); distance: 16=73.8677% \(n=6\), 32=73.5385% \(n=6\), 64=73.2510% \(n=6\), 128=72.8711% \(n=6\); shuffled: 16=54.1320% \(n=6\), 32=46.2307% \(n=6\), 64=49.4465% \(n=6\), 128=48.9481% \(n=6\)

**Sınırlama:** Tek gerçek veri kümesi: el yazısı rakamlar. Oracle aynı/farklı sınıf ilişkisini tanımlar, özellikler hazır. Ayrım sınıf ve örnek bazında; yazar kimliği yok. Yeni sınıflar testte vardır, ancak semantik görev ve veri alanı aynıdır. Sınıf keşfi, dil anlama, alanlar arası aktarım veya bağımsız soru üretimi ölçülmez. Seed ve sınıf bölmeleri aynı veri kaynağından, bağımsız veri kümeleri değildir. Test etiketleri split ve puanlama için kullanılır; sorgu ve fit için kullanılmaz. Sorgu adedi eşit, hesaplama adımları eşit değildir. Aynı veri ve seed ile tekrar; bağımsız kanıt değil. Betimsel farklar istatistiksel üstünlük göstermez.

**Deney:** Öğrenmenin Yolculuğu

İlgili ham kayıt: [Manifest](../../research/experiments/orman-relation-transfer/reports/de21812969dd8c25406702b8d3826c847286af563f34ed27f9632f156d36fac5/manifest.json)

## Güvenilir çapa sayısı ve etiketsiz yayılım: digits

Graf yayılımı dört bütçede de en yakın çapayı betimsel olarak geçti \(+1.12–2.66 puan\).

**Kanıt:** Mac 96/96; bu alan 48 koşu, 3 seed. Dengeli doğruluk. nearest: 1=58.3019% \(seedler: 49.7792/59.4187/65.7078\), 2=66.6100% \(seedler: 57.7653/65.3521/76.7127\), 4=80.9497% \(seedler: 81.2897/80.7293/80.8300\), 8=86.6789% \(seedler: 87.7435/88.2433/84.0500\); centroid: 1=58.3019% \(seedler: 49.7792/59.4187/65.7078\), 2=62.2226% \(seedler: 57.8302/51.8774/76.9602\), 4=73.8420% \(seedler: 75.6557/73.0538/72.8164\), 8=81.1277% \(seedler: 81.4841/78.7526/83.1462\); propagation: 1=59.4258% \(seedler: 55.3028/58.0170/64.9576\), 2=68.7845% \(seedler: 66.0970/66.8731/73.3834\), 4=83.6072% \(seedler: 83.2328/82.3105/85.2783\), 8=88.8675% \(seedler: 89.6061/89.1781/87.8185\); shuffled\_propagation: 1=0.5594% \(seedler: 0.5028/0.1724/1.0028\), 2=0.6742% \(seedler: 0.8418/0.1724/1.0085\), 4=0.6196% \(seedler: 1.1836/0.1667/0.5085\), 8=0.4501% \(seedler: 0.5085/0.3334/0.5085\); 96 confusion matrix, tahmin ve paket veri etiketleriyle yeniden hesaplandı; kaynak hash ve pool/test ayrımı doğrulandı.

**Sınırlama:** Gerçek ölçüm veri kümeleri; kategori isimleri, kategori sayısı ve örnek seçimi oracle ile verilir. Sınıf başına eşit etiket bütçesi, hesaplama bütçeleri farklı. Graf yalnız havuz verisiyle kurulur; sınav graf dışında. Aynı veri kaynakları önceki deneylerde kullanıldı, bağımsız yeni alanlar değil. Yazar/parti kimliği yok. Üç seed betimsel; semantik sözlük, yeni kategori keşfi, doğal dil veya nedensellik ölçülmez. Karıştırılmış kontrol tüm anchor sınıflarını döngüsel yanlış etiketler. Yöntemler arasında çıkarımsal üstünlük testi yapılmadı.

**Deney:** Bilginin Çekirdeği

İlgili ham kayıt: [Manifest](../../research/experiments/orman-dictionary-anchors/reports/f771c64b1c4e1ef5b4fa1ab768715d9c34823fa1bea8fec20de7e44bdea3a2e3/manifest.json)

## Güvenilir çapa sayısı ve etiketsiz yayılım: wine

Graf yayılımı az çapa ile en yakın örnekten zayıf, 8 çapada sınıf merkezinden zayıf; yarar alan ve bütçeye bağlı.

**Kanıt:** Mac 96/96; bu alan 48 koşu, 3 seed. Dengeli doğruluk. nearest: 1=87.5763% \(seedler: 83.7529/84.7731/94.2029\), 2=89.2290% \(seedler: 85.5072/86.5275/95.6522\), 4=91.6857% \(seedler: 86.9565/92.4485/95.6522\), 8=94.5843% \(seedler: 92.7536/92.4485/98.5507\); centroid: 1=87.5763% \(seedler: 83.7529/84.7731/94.2029\), 2=91.1613% \(seedler: 91.3043/87.9767/94.2029\), 4=92.5502% \(seedler: 91.3043/90.6941/95.6522\), 8=97.3811% \(seedler: 98.5507/95.0420/98.5507\); propagation: 1=76.3587% \(seedler: 66.6667/81.1594/81.2500\), 2=85.5072% \(seedler: 68.1159/91.3043/97.1014\), 4=92.2705% \(seedler: 89.8551/89.8551/97.1014\), 8=95.6522% \(seedler: 95.6522/94.2029/97.1014\); shuffled\_propagation: 1=12.5302% \(seedler: 4.3478/14.4928/18.7500\), 2=10.6280% \(seedler: 24.6377/5.7971/1.4493\), 4=3.8647% \(seedler: 4.3478/5.7971/1.4493\), 8=1.9324% \(seedler: 1.4493/2.8986/1.4493\); 96 confusion matrix, tahmin ve paket veri etiketleriyle yeniden hesaplandı; kaynak hash ve pool/test ayrımı doğrulandı.

**Sınırlama:** Gerçek ölçüm veri kümeleri; kategori isimleri, kategori sayısı ve örnek seçimi oracle ile verilir. Sınıf başına eşit etiket bütçesi, hesaplama bütçeleri farklı. Graf yalnız havuz verisiyle kurulur; sınav graf dışında. Aynı veri kaynakları önceki deneylerde kullanıldı, bağımsız yeni alanlar değil. Yazar/parti kimliği yok. Üç seed betimsel; semantik sözlük, yeni kategori keşfi, doğal dil veya nedensellik ölçülmez. Karıştırılmış kontrol tüm anchor sınıflarını döngüsel yanlış etiketler. Yöntemler arasında çıkarımsal üstünlük testi yapılmadı.

**Deney:** Bilginin Çekirdeği

İlgili ham kayıt: [Manifest](../../research/experiments/orman-dictionary-anchors/reports/f771c64b1c4e1ef5b4fa1ab768715d9c34823fa1bea8fec20de7e44bdea3a2e3/manifest.json)

## Çapa deneyinin rapor bütünlüğü ve negatif kontrolü

96 koşunun tümü tamamlandı; rapor tahminlerinden yeniden hesaplanan confusion matrix ve dengeli doğruluk eşleşti. Yanlış çapa eşlemesi sınıflandırma başarısını düşürdü.

**Kanıt:** 96/96, failed\_runs=0, collect\_reads=collect\_writes=brain\_writes=0 \(rapor beyanı\); iki kaynak dosyanın SHA256 değeri ve altı split için pool/test indeks ayrımı doğrulandı; döngüsel yanlış etiket yayılımı digits %0.45–0.67, wine %1.93–12.53 \(bütçe ortalamaları\).

**Sınırlama:** Döngüsel etiket permütasyonu sistematik olarak yanlış sınıf isimleri verir; şans düzeyi kontrolü veya tüm gürültü türlerine dayanıklılık testi değildir. Eğitim yeniden çalıştırılmadı. Rapor erişim sayaçları bağımsız sistem denetimi değildir.

**Deney:** Bilginin Çekirdeği

İlgili ham kayıt: [Manifest](../../research/experiments/orman-dictionary-anchors/reports/f771c64b1c4e1ef5b4fa1ab768715d9c34823fa1bea8fec20de7e44bdea3a2e3/manifest.json)

## Soru stratejisinin saklı sınıflarda etkisi

32 etiket sorgusu sonunda margin digits üzerinde, novelty wine üzerinde en yüksek başlangıçta saklı sınıf makro doğruluğuna ulaştı; iki veri alanında tek bir strateji üstün değil.

**Kanıt:** 5 seed/kol; digits random/novelty/margin/mixed initial\_hidden\_macro %57.6/30.3/81.1/78.5; wine %84.2/89.2/86.6/84.7. Digits margin, novelty ve mixed 2/2 saklı etiketi tüm seedlerde buldu; random ortalama 1.8/2. Wine tüm kollar 1/1 buldu.

**Sınırlama:** Hazır özellikler, oracle tarafından seçilmiş başlangıç çapaları ve oracle etiketleri kullanıldı. Yeni kategori icadı veya doğal anlam öğrenme ölçülmedi. Seed ortalamaları betimsel; bağımsız dış veri ve istatistiksel üstünlük testi yok.

**Deney:** Bilinmeyenin Kapısı

İlgili ham kayıt: [Manifest](../../research/experiments/orman-open-dictionary/reports/dcee51b004230f201b37a8442441f4574f2faab3763a8493e68edcfb6c8811f4/manifest.json)

## Başlangıçta bilinmeyeni reddetme başarısı alana bağlı

Sabit uzaklık eşiğiyle saklı sınıfları bilinmeyen olarak tanıma duyarlılığı veri alanlarına göre değişiyor; yanlış reddetme de mevcut.

**Kanıt:** 0 sorgu: digits unknown\_recall %28.94, known\_false\_rejection %8.68; wine %67.8 ve %14.2 \(5 seed ortalaması\). Eşik başlangıç çapalarının sınıf içi en yakın komşu uzaklığının %90 yüzdeliği.

**Sınırlama:** Eşik kalibre olasılık değildir; keşfedilmemiş sınıf kalmadığında unknown\_recall tanımsızdır. Son sorgu noktası ortalamaları farklı sayıda seed içerebilir.

**Deney:** Bilinmeyenin Kapısı

İlgili ham kayıt: [Manifest](../../research/experiments/orman-open-dictionary/reports/dcee51b004230f201b37a8442441f4574f2faab3763a8493e68edcfb6c8811f4/manifest.json)

## Bilinmeyenin Kapısı rapor ve bölme denetimi

40 koşu tamamlandı; rapordaki özet ortalamaları koşu metriklerinden yeniden hesaplanarak eşleşti; pool/test indeksleri kesişmiyor.

**Kanıt:** 40/40 complete, 0 failed; 2 alan x 5 seed x 4 kol; 32 sorgu/koşu, 1280 toplam sorgu bütçesi. 10 veri bölmesinde pool/test kesişimi yok. collect\_reads=collect\_writes=brain\_writes=0 \(rapor beyanı\).

**Sınırlama:** Model yeniden çalıştırılmadı; ham tahminlerden metriklerin tamamı yeniden hesaplanmadı. Erişim sayaçları bağımsız sistem denetimi değildir.

**Deney:** Bilinmeyenin Kapısı

İlgili ham kayıt: [Manifest](../../research/experiments/orman-open-dictionary/reports/dcee51b004230f201b37a8442441f4574f2faab3763a8493e68edcfb6c8811f4/manifest.json)

## Az etiketli öğrenicide mimari üstünlüğü alan bağımlı

Lineer model digits ve wine makro doğruluğunda; prototip iris makro doğruluğunda en yüksek ortalamaya sahip. MLP hiçbir alanda en yüksek ortalama değil.

**Kanıt:** digits: linear macro=0.852160, accuracy=0.852394, mlp macro=0.847530, accuracy=0.847324, prototype macro=0.832946, accuracy=0.832676; wine: linear macro=0.983069, accuracy=0.982353, mlp macro=0.966138, accuracy=0.964706, prototype macro=0.962722, accuracy=0.958824; iris: linear macro=0.857037, accuracy=0.857241, mlp macro=0.877037, accuracy=0.878161, prototype macro=0.917037, accuracy=0.918851

**Sınırlama:** 8 etiket/sınıf; hazır sayısal özellikler; lineer ve 32 gizli birimli MLP aynı güncelleme sayısı, parametre sayısı farklı. Prototip gradyans kullanmaz. Beş seed/alan; belirsizlik için ham seed değerleri raporda. İstatistiksel üstünlük iddiası yok.

**Deney:** Öğrenmenin Beş Yolu

İlgili ham kayıt: [Manifest](../../research/experiments/orman-five-learning-studies/reports/d8b1e7d9203ddaede42c07f4699eea6ef4caf204b774975458f61e9f757b3736/manifest.json)

## Denoising encoder ham özelliği tutarlı biçimde geçmedi

Denoising encoder rastgele encoder ortalamasını üç alanda geçti; ham özellik kontrolünü yalnız digits alanında geçti.

**Kanıt:** digits: raw macro=0.966270, random\_encoder macro=0.941429, denoising\_encoder macro=0.971984; wine: raw macro=0.985714, random\_encoder macro=0.935714, denoising\_encoder macro=0.950000; iris: raw macro=0.855556, random\_encoder macro=0.816667, denoising\_encoder macro=0.835556

**Sınırlama:** Ön eğitim yalnız bilinen sınıfların etiketsiz eğitim gözlemleri; saklı sınıflardan yalnız 4 etiketli çapa/sınıf. Rastgele encoder aynı mimari; ham özellik kontrolü. Bu dil veya alanlar arası aktarım değildir. Beş seed/alan; yakın farklar anlamlılık kanıtı değildir.

**Deney:** Öğrenmenin Beş Yolu

İlgili ham kayıt: [Manifest](../../research/experiments/orman-five-learning-studies/reports/d8b1e7d9203ddaede42c07f4699eea6ef4caf204b774975458f61e9f757b3736/manifest.json)

## Etiket hatasını azaltmak doğruluğu garanti etmedi

Tekrar ve filtreleme, seçili etiketlerde hata sayısını azaltıyor; ancak tekrarın benzersiz örnek maliyeti var. Filtre digits makro skorunu düşürdü, iris üzerinde yakın sonuç verdi.

**Kanıt:** digits: clean\_reference macro=0.877469, selected\_label\_errors=0.000000, label\_budget=180.000000, unique\_queries=180.000000, removed=0.000000, noisy\_distinct macro=0.856343, selected\_label\_errors=35.200000, label\_budget=180.000000, unique\_queries=180.000000, removed=0.000000, noisy\_repeat macro=0.812690, selected\_label\_errors=4.200000, label\_budget=180.000000, unique\_queries=60.000000, removed=0.000000, noisy\_filter macro=0.851397, selected\_label\_errors=4.000000, label\_budget=180.000000, unique\_queries=180.000000, removed=38.000000; wine: clean\_reference macro=0.974892, selected\_label\_errors=0.000000, label\_budget=54.000000, unique\_queries=54.000000, removed=0.000000, noisy\_distinct macro=0.961905, selected\_label\_errors=9.800000, label\_budget=54.000000, unique\_queries=54.000000, removed=0.000000, noisy\_repeat macro=0.966667, selected\_label\_errors=2.000000, label\_budget=54.000000, unique\_queries=18.000000, removed=0.000000, noisy\_filter macro=0.966667, selected\_label\_errors=2.400000, label\_budget=54.000000, unique\_queries=54.000000, removed=8.200000; iris: clean\_reference macro=0.891111, selected\_label\_errors=0.000000, label\_budget=54.000000, unique\_queries=54.000000, removed=0.000000, noisy\_distinct macro=0.872593, selected\_label\_errors=9.800000, label\_budget=54.000000, unique\_queries=54.000000, removed=0.000000, noisy\_repeat macro=0.808148, selected\_label\_errors=2.000000, label\_budget=54.000000, unique\_queries=18.000000, removed=0.000000, noisy\_filter macro=0.871111, selected\_label\_errors=3.200000, label\_budget=54.000000, unique\_queries=54.000000, removed=7.600000

**Sınırlama:** Bağımsız yapay %20 etiket hatası; her tekrar yeni oracle yanıtı, gerçek insan hataları korelasyonlu olabilir. Aynı etiket sorgu bütçesi, farklı benzersiz örnek sayısı; clean\_reference hatasız tavan, eşit koşul değil. Hata sayıları farklı seçili örnek sayılarından etkilenir. Bağımsız insan doğrulaması ölçülmedi.

**Deney:** Öğrenmenin Beş Yolu

İlgili ham kayıt: [Manifest](../../research/experiments/orman-five-learning-studies/reports/d8b1e7d9203ddaede42c07f4699eea6ef4caf204b774975458f61e9f757b3736/manifest.json)

## Sınırlı replay unutmayı üç alanda azalttı

Eski sınıf makro doğruluğundaki düşüş replay ile digits 36.01→24.07, wine 16.44→9.22, iris 50.00→32.56 yüzde puana indi. Unutma tamamen çözülmedi.

**Kanıt:** digits: sequential forgetting=0.360065, old\_before=0.935670, old\_after=0.575605, new\_after=0.985784, replay forgetting=0.240658, old\_before=0.935670, old\_after=0.695012, new\_after=0.982843, joint\_reference forgetting=-0.034516, old\_before=0.902012, old\_after=0.936528, new\_after=0.917488; wine: sequential forgetting=0.164430, old\_before=0.985714, old\_after=0.821284, new\_after=1.000000, replay forgetting=0.092208, old\_before=0.985714, old\_after=0.893506, new\_after=1.000000, joint\_reference forgetting=-0.016234, old\_before=0.960390, old\_after=0.976623, new\_after=1.000000; iris: sequential forgetting=0.500000, old\_before=0.990000, old\_after=0.490000, new\_after=1.000000, replay forgetting=0.325556, old\_before=0.990000, old\_after=0.664444, new\_after=0.960000, joint\_reference forgetting=-0.010000, old\_before=0.950000, old\_after=0.960000, new\_after=0.897778

**Sınırlama:** Sınıflar iki dalga; çıktı sözlüğü önceden tanımlı. Replay eski sınıflardan 4 örnek/sınıf saklar. Joint\_reference ilk andan her iki dalgayı görür, nedensel çevrimiçi rakip değildir. 160 güncelleme, 32 örnek/güncelleme. Beş seed/alan; joint\_reference çevrimiçi yöntem değil.

**Deney:** Öğrenmenin Beş Yolu

İlgili ham kayıt: [Manifest](../../research/experiments/orman-five-learning-studies/reports/d8b1e7d9203ddaede42c07f4699eea6ef4caf204b774975458f61e9f757b3736/manifest.json)

## Bilinmeyen sınıfı reddetme yöntemi alan bağımlı

Distance reject wine ve iris üzerinde, margin reject digits üzerinde daha yüksek bilinmeyen yakalama ortalaması verdi; bilinen sınıflarda yanlış ret oluştu.

**Kanıt:** digits: always\_answer unknown\_recall=0.000000, known\_false\_rejection=0.000000, coverage=1.000000, accepted\_accuracy=0.690141, distance\_reject unknown\_recall=0.239575, known\_false\_rejection=0.102689, coverage=0.869859, accepted\_accuracy=0.727854, margin\_reject unknown\_recall=0.317991, known\_false\_rejection=0.117458, coverage=0.842817, accepted\_accuracy=0.763246; wine: always\_answer unknown\_recall=0.000000, known\_false\_rejection=0.000000, coverage=1.000000, accepted\_accuracy=0.664706, distance\_reject unknown\_recall=0.896825, known\_false\_rejection=0.081391, coverage=0.670588, accepted\_accuracy=0.939959, margin\_reject unknown\_recall=0.656566, known\_false\_rejection=0.105391, coverage=0.723529, accepted\_accuracy=0.864747; iris: always\_answer unknown\_recall=0.000000, known\_false\_rejection=0.000000, coverage=1.000000, accepted\_accuracy=0.646437, distance\_reject unknown\_recall=0.715556, known\_false\_rejection=0.101053, coverage=0.694253, accepted\_accuracy=0.859371, margin\_reject unknown\_recall=0.433333, known\_false\_rejection=0.121053, coverage=0.775172, accepted\_accuracy=0.763778

**Sınırlama:** Bilinen sınıf eğitim verisinden prototip; yalnız bilinen geliştirme örneklerinden %90 kabul hedefi. Gerçek bilinmeyen sınıf testte; kalibrasyon doğrulanmış olasılık değildir. Beş seed/alan; aynı veri kümesindeki tekrarlar dış doğrulama değildir.

**Deney:** Öğrenmenin Beş Yolu

İlgili ham kayıt: [Manifest](../../research/experiments/orman-five-learning-studies/reports/d8b1e7d9203ddaede42c07f4699eea6ef4caf204b774975458f61e9f757b3736/manifest.json)

## Beş araştırma raporunun ham tahmin ve bölme denetimi

240 koşu tamamlandı; ana skorların tamamı ham tahminlerden yeniden hesaplandı ve raporla eşleşti. 15 bölmede train/validation/test indeksleri kesişmiyor.

**Kanıt:** 240 benzersiz study/domain/seed/arm; 0 failed; 240/240 exact, accuracy ve macro yeniden hesaplandı; özet mean değerleri seed\_values ile eşleşti; collect\_reads=collect\_writes=brain\_writes=0 rapor beyanı.

**Sınırlama:** Eğitim yeniden çalıştırılmadı; diğer alt metrikler tam bağımsız yeniden hesaplanmadı. Sayaçlar bağımsız sistem erişim denetimi değildir.

**Deney:** Öğrenmenin Beş Yolu

İlgili ham kayıt: [Manifest](../../research/experiments/orman-five-learning-studies/reports/d8b1e7d9203ddaede42c07f4699eea6ef4caf204b774975458f61e9f757b3736/manifest.json)

## Az etiketin etkisi veri alanına göre değişiyor

1→16 çapa/sınıf çoğu alanda artış; iris için 4 çapa sonrası artış yok.

**Kanıt:** digits: n1 59.47%, n4 79.56%, n16 88.08%; wine: n1 81.70%, n4 93.68%, n16 98.10%; iris: n1 73.26%, n4 91.04%, n16 89.93%; breast: n1 75.59%, n4 88.77%, n16 91.25%

**Sınırlama:** Dengeli oracle çapaları, prototip sınıflandırıcı, en fazla 16 etiket/sınıf. Sınıf sayısı baştan biliniyor; rastgele seçimin tek iç içe sırası her seed için sabit.

**Deney:** Öğrenmenin On Adımı

İlgili ham kayıt: [Manifest](../../research/experiments/orman-ten-learning-studies/reports/a8f40b67b326bcf1296dd1e4ad210112709cc9182194b22bea856fd459e94fe7/manifest.json)

## Kapasite artışı evrensel üstünlük sağlamadı

En iyi ortalama model alanlara göre değişti; lineer model iris ve breast alanında önde.

**Kanıt:** digits: linear 87.90%, h8 82.54%, h32 87.21%, h128 88.82%; wine: linear 96.40%, h8 99.52%, h32 97.62%, h128 98.10%; iris: linear 92.67%, h8 88.30%, h32 90.44%, h128 91.70%; breast: linear 91.05%, h8 89.08%, h32 90.02%, h128 88.30%

**Sınırlama:** Aynı 8 çapa/sınıf ve aynı 160 SGD güncellemesi; parametre sayısı ve hesaplama maliyeti farklıdır. Mimari sonucu yalnız bu görevlerle sınırlıdır.

**Deney:** Öğrenmenin On Adımı

İlgili ham kayıt: [Manifest](../../research/experiments/orman-ten-learning-studies/reports/a8f40b67b326bcf1296dd1e4ad210112709cc9182194b22bea856fd459e94fe7/manifest.json)

## Ölçekleme veri türüne bağlı

Standart ölçek wine ve breast için yararlı; ham temsil digits ve iris için daha iyi.

**Kanıt:** digits: raw 88.18%, standard 85.52%, robust 66.52%; wine: raw 75.68%, standard 98.57%, robust 97.14%; iris: raw 94.59%, standard 89.85%, robust 85.19%; breast: raw 84.49%, standard 89.45%, robust 87.36%

**Sınırlama:** Aynı 8 çapa/sınıf; ölçek parametreleri yalnız çapalarla hesaplanır. Ham değerler farklı birimlerden etkilenebilir.

**Deney:** Öğrenmenin On Adımı

İlgili ham kayıt: [Manifest](../../research/experiments/orman-ten-learning-studies/reports/a8f40b67b326bcf1296dd1e4ad210112709cc9182194b22bea856fd459e94fe7/manifest.json)

## Belirsizliğe göre sorgu dört alanda ortalamada önde

24 sorgu sonunda belirsizlik rastgeleyi dört alanda geçti; önceki ilişki sorgusu deneyinden farklı görev.

**Kanıt:** digits: random 79.52%, uncertain 81.10%, diverse 74.13%; wine: random 95.27%, uncertain 97.83%, diverse 93.11%; iris: random 92.52%, uncertain 94.67%, diverse 89.78%; breast: random 88.44%, uncertain 94.02%, diverse 85.44%

**Sınırlama:** Başlangıçta 2 oracle çapa/sınıf, sonra 24 gerçek sorgu; aday havuzda gerçek etiket sorgu anına dek kullanılmaz. Ölçek ilk çapalardan. Sınıfların ilk çapalarla temsil edilmesi gerçek açık dünya değildir.

**Deney:** Öğrenmenin On Adımı

İlgili ham kayıt: [Manifest](../../research/experiments/orman-ten-learning-studies/reports/a8f40b67b326bcf1296dd1e4ad210112709cc9182194b22bea856fd459e94fe7/manifest.json)

## Bağımsız kaynak tekrarları etiket hata oranını azaltıyor

Ayrı kaynaklarla tekrar aynı kaynak tekrarına göre daha az hata; benzersiz örnekler dört alanda en iyi makro ortalamayı verdi.

**Kanıt:** digits: distinct 86.20%, same\_source 74.65%, cross\_source 81.16%; wine: distinct 96.67%, same\_source 91.99%, cross\_source 92.34%; iris: distinct 92.00%, same\_source 89.26%, cross\_source 87.19%; breast: distinct 88.08%, same\_source 73.57%, cross\_source 86.87%; hata sayısı \(aynı kaynak/çapraz\): \[\('digits', 13.0, 5.0\), \('wine', 4.0, 2.0\), \('iris', 4.0, 2.0\), \('breast', 3.0, 1.0\)\]

**Sınırlama:** Her kaynakta örnek başına sabit %20 hata olasılığı; aynı kaynağın tekrar cevabı deterministik ve korelasyonlu, farklı kaynaklar bağımsız simüle edilir. Eşit sorgu bütçesi, farklı benzersiz örnek sayısı. İnsan kaynakları ölçülmez.

**Deney:** Öğrenmenin On Adımı

İlgili ham kayıt: [Manifest](../../research/experiments/orman-ten-learning-studies/reports/a8f40b67b326bcf1296dd1e4ad210112709cc9182194b22bea856fd459e94fe7/manifest.json)

## Komşu uyuşmazlığı hatalı etiketleri önceliklendirebiliyor

12 doğrulamada rastgeleye göre daha fazla etiket hatası giderildi; test doğruluğu her alanda artmadı.

**Kanıt:** \[\('digits', 35.4, 27.4, 26.2\), \('wine', 9.4, 1.2, 0.6\), \('iris', 9.4, 1.0, 0.6\), \('breast', 5.0, 0.2, 0.0\)\]; makro: digits: random 86.48%, disagreement 86.44%; wine: random 97.49%, disagreement 97.97%; iris: random 89.19%, disagreement 91.11%; breast: random 91.11%, disagreement 90.73%

**Sınırlama:** Başlangıç etiketlerinin %20 olasılıkla bozulduğu yapay senaryo. 12 kusursuz ikinci kaynak sorgusu; oracle\_reference hatalı örnekleri önceden bilir, erişilebilir yöntem değil. Düzeltmeler yalnız deney verisinde.

**Deney:** Öğrenmenin On Adımı

İlgili ham kayıt: [Manifest](../../research/experiments/orman-ten-learning-studies/reports/a8f40b67b326bcf1296dd1e4ad210112709cc9182194b22bea856fd459e94fe7/manifest.json)

## Replay belleği arttıkça unutma azalıyor

16 eski örnek/sınıf, sıfır replay kontrolüne göre dört alanda daha az unutma.

**Kanıt:** digits: m0 29.64%, m4 15.59%, m16 6.68%; wine: m0 6.43%, m4 4.29%, m16 1.43%; iris: m0 50.00%, m4 32.44%, m16 6.00%; breast: m0 29.33%, m4 28.77%, m16 21.97%

**Sınırlama:** İki sınıf dalgası, 80+80 SGD adımı; aynı eski ve yeni havuzlar, farklı replay bellek boyutu. Sınıf sözlüğü önceden bilinir. Eski ve yeni doğruluk ayrı ölçülür.

**Deney:** Öğrenmenin On Adımı

İlgili ham kayıt: [Manifest](../../research/experiments/orman-ten-learning-studies/reports/a8f40b67b326bcf1296dd1e4ad210112709cc9182194b22bea856fd459e94fe7/manifest.json)

## Eski örneğe ağırlık vermek yeni öğrenme ile takas oluşturuyor

Eski örnek ağırlığı unutmayı azaltır; özellikle iris alanında yeni sınıf başarısı düşer.

**Kanıt:** digits: natural 15.59%, balanced 7.79%, old\_heavy 4.65%; wine: natural 4.29%, balanced 3.57%, old\_heavy 3.57%; iris: natural 32.44%, balanced 12.33%, old\_heavy 5.11%; breast: natural 28.77%, balanced 23.78%, old\_heavy 21.81%; yeni: digits: natural 97.68%, balanced 97.12%, old\_heavy 94.18%; wine: natural 100.00%, balanced 100.00%, old\_heavy 100.00%; iris: natural 100.00%, balanced 96.00%, old\_heavy 88.00%; breast: natural 99.52%, balanced 98.10%, old\_heavy 97.14%

**Sınırlama:** 4 örnek/eski sınıf sabit bellek. İkinci dalgada batch başına doğal, %50 veya %75 eski örnek; aynı güncelleme sayısı. Eski/yeni sınıf sayıları eşit olmayabilir.

**Deney:** Öğrenmenin On Adımı

İlgili ham kayıt: [Manifest](../../research/experiments/orman-ten-learning-studies/reports/a8f40b67b326bcf1296dd1e4ad210112709cc9182194b22bea856fd459e94fe7/manifest.json)

## Bilinmeyeni tanıma henüz güvenilir değil

En iyi bilinmeyen yakalama oranı digits %39, wine %94.5, iris %62; ortak kazanan yok.

**Kanıt:** digits: distance 23.30%, margin 39.04%, combined 26.21%; wine: distance 94.55%, margin 74.55%, combined 85.45%; iris: distance 52.00%, margin 48.00%, combined 62.00%; bilinen yanlış reddi: digits: distance 10.81%, margin 11.16%, combined 10.67%; wine: distance 16.52%, margin 14.78%, combined 13.04%; iris: distance 9.21%, margin 13.26%, combined 5.11%

**Sınırlama:** Yalnız bilinen sınıflar eğitim ve kalibrasyonda. Risk eşiği bilinen validation üzerinde %90 kabul hedefiyle seçilir. Combined iki riskin ampirik yüzdeliklerinin maksimumudur; ayrı bir dış doğrulama değildir. İki sınıflı veri hariç.

**Deney:** Öğrenmenin On Adımı

İlgili ham kayıt: [Manifest](../../research/experiments/orman-ten-learning-studies/reports/a8f40b67b326bcf1296dd1e4ad210112709cc9182194b22bea856fd459e94fe7/manifest.json)

## Sıcaklık kalibrasyonu her alanda genellenmedi

NLL üç alanda azalırken wine alanında arttı; sınıf tahminleri aynı kaldı.

**Kanıt:** \[\('digits', 0.5166927833968129, 0.4548354687786394, 0.11855977513479614, 0.03207682546690492\), \('wine', 0.11940803653074719, 0.13281753249008887, 0.05744384424868585, 0.05833789339936246\), \('iris', 0.19725986230419917, 0.17238148500020256, 0.09938338142154517, 0.058794592593054085\), \('breast', 0.1927163838254498, 0.17595350227018947, 0.038931942384748536, 0.03702212312973591\)\]

**Sınırlama:** 8 etiket/sınıf ile eğitilen aynı 32 gizli birimli model; temperature yalnız validation NLL ile seçilir. ECE 10 eşit genişlikli aralık; küçük örneklerde oynak. Açık dünya güveni ölçülmez.

**Deney:** Öğrenmenin On Adımı

İlgili ham kayıt: [Manifest](../../research/experiments/orman-ten-learning-studies/reports/a8f40b67b326bcf1296dd1e4ad210112709cc9182194b22bea856fd459e94fe7/manifest.json)

## On araştırma raporunun ham skor denetimi

665 koşu ve 20 veri bölmesi doğrulandı. Raporun ana metrikleri yeniden hesaplandı.

**Kanıt:** 665/665 accuracy, exact ve macro yeniden hesaplandı; 20 bölmede indeks kesişimi yok ve paket veri hash eşleşiyor; özet değerleri ham koşularla eşleşiyor; collect\_reads=0, collect\_writes=0, brain\_writes=0; süre 58.65 s.

**Sınırlama:** Eğitim tekrar çalıştırılmadı; alt metriklerin tamamı ham girdilerden bağımsız yeniden üretilmedi. Erişim sayaçları rapor beyanıdır. Aynı benchmarklara tekrar dönüldüğü için dış doğrulama değildir.

**Deney:** Öğrenmenin On Adımı

İlgili ham kayıt: [Manifest](../../research/experiments/orman-ten-learning-studies/reports/a8f40b67b326bcf1296dd1e4ad210112709cc9182194b22bea856fd459e94fe7/manifest.json)

## Bütünleşik doğrulama sorgu hatalarını azalttı

Belirsizlik sorgusu ve komşu uyuşmazlığı doğrulaması rastgele yönteme kıyasla daha az kalan hatalı sorgu etiketi üretti.

**Kanıt:** Dört veri kümesi, 5 seed/kol: random 4.75, uncertain 4.10, verify 1.55, bounded 1.35 kalan hata/koşu \(iki dalga toplamı\). Verify vs uncertain 4/4 alanda daha az hata; 8 doğrulama sorgusu her kolda.

**Sınırlama:** Hata sayısı budamadan önce ölçülür; örnek seçimi farklıdır, %20 bağımsız simüle gürültü ve kusursuz doğrulayıcı. Gerçek kullanıcı güvenilirliği ölçülmedi.

**Deney:** Öğrenmenin Bütünleşmesi

İlgili ham kayıt: [Manifest](../../research/experiments/orman-integrated-learning/reports/a757eab62d847fe5d40d65a57eab1b26883f0cbb091e322c9e7f1ec049c81ecb/manifest.json)

## Bütünleşik adayda eski kayıtların korunması kritik

Eski örnekler kaldırıldığında eski sınıf başarısı çöktü.

**Kanıt:** Unutma \(önceki dalga macro eksi son eski sınıf macro\) bounded 13.42 puan; no\_replay 90.62 puan. Bounded son macro %82.78, no\_replay %32.11; ortalama son kayıt 26.9 ve 10.0.

**Sınırlama:** No\_replay sınıf örneklerini tamamen silen sert kontrol; model parametrelerinde sürekli öğrenme veya alternatif bellek biçimleri ölçülmedi.

**Deney:** Öğrenmenin Bütünleşmesi

İlgili ham kayıt: [Manifest](../../research/experiments/orman-integrated-learning/reports/a757eab62d847fe5d40d65a57eab1b26883f0cbb091e322c9e7f1ec049c81ecb/manifest.json)

## Bilinmeyen sınıf reddi yetersiz ve alana bağımlı

Belirsizlik sorgusu bilinmeyen reddini artırdı fakat yaklaşık yarısı hâlâ kabul edildi.

**Kanıt:** Ortalama unknown recall random %23.48, uncertain %50.94, verify %50.22, bounded %48.77; known false rejection sırasıyla %11.88, %10.55, %9.24, %10.20. Verify alan bazında digits %36.0, wine %58.6, iris %28.0, breast %78.3.

**Sınırlama:** Eşik yalnız bilinen doğrulama örneklerinden %90 kabul hedefiyle seçildi; bilinmeyenler benchmark içi saklı sınıflardır, dış dünya güvenliği değildir.

**Deney:** Öğrenmenin Bütünleşmesi

İlgili ham kayıt: [Manifest](../../research/experiments/orman-integrated-learning/reports/a757eab62d847fe5d40d65a57eab1b26883f0cbb091e322c9e7f1ec049c81ecb/manifest.json)

## Bütünleşik yöntem evrensel üstünlük sağlamadı

Doğrulama ve belirsizlik bazı alanlarda faydalı, birinde zarar verdi.

**Kanıt:** Macro random %82.01, uncertain %83.49, verify %84.42, bounded %82.78, linear %80.68. Verify-random: digits +10.1, wine +3.1, iris +4.5, breast -8.2 yüzde puan. Bounded ortalama 26.9 kayıt vs verify 41.0.

**Sınırlama:** Tekrarlanan dört benchmark, 5 seed, eşit sorgu sayısı fakat farklı örnekler; güven aralığı veya bağımsız dış doğrulama yok. Linear seçim ve reddi prototip mesafesiyle yapar.

**Deney:** Öğrenmenin Bütünleşmesi

İlgili ham kayıt: [Manifest](../../research/experiments/orman-integrated-learning/reports/a757eab62d847fe5d40d65a57eab1b26883f0cbb091e322c9e7f1ec049c81ecb/manifest.json)

## Bütünleşme raporu ham sonuç denetimi

120 koşu ve 20 veri bölmesi doğrulandı.

**Kanıt:** Paket veri SHA-256 eşleşti, train/dev/test indeksleri ayrık ve bütün; sorgular train içinde, doğrulananlar sorgu altkümesi, dalga ana truth paket etiketleriyle eşleşti. Tüm dalga/alt sınav exact, accuracy, macro ham tahminlerden yeniden hesaplandı; unutma ve özet ortalamaları eşleşti. 120/120; erişim sayaçları 0.

**Sınırlama:** Eğitim yeniden çalıştırılmadı; sorgu seçimi ve güven skorları bağımsız yeniden üretilmedi; erişim sayaçları rapor beyanıdır.

**Deney:** Öğrenmenin Bütünleşmesi

İlgili ham kayıt: [Manifest](../../research/experiments/orman-integrated-learning/reports/a757eab62d847fe5d40d65a57eab1b26883f0cbb091e322c9e7f1ec049c81ecb/manifest.json)

## Metinde az örnekli prototipler sinir ağı adaylarını geçti

Karakter ve karma prototip 4/8/16 çapa koşullarında önde.

**Kanıt:** 5 seed ortalama macro \(%\): word 43.62/56.51/61.96, char 62.00/71.39/75.86, hybrid 59.56/70.90/76.58, linear 38.31/41.96/43.93, MLP 31.66/32.04/31.70, shuffled 7.92/8.29/8.51. Parametre sayıları sırasıyla 6144,6144,12288,12300,33196,12288.

**Sınırlama:** MASSIVE tr-TR 12 bilinen niyet; fixed hashing; MLP/linear 100 güncelleme ve belirli hiperparametreler, genel sinir ağı yetersizliği çıkarılamaz; test daha önce kullanılmadı ancak bundan sonra tanısal.

**Deney:** Metne İlk Adım

İlgili ham kayıt: [Manifest](../../research/experiments/orman-text-mini/reports/04bea5e5809abfd03a152cd5fe036581faad2419d63bbcffa98a680658ad0434/manifest.json)

## Metinde bilinmeyen reddi çok düşük

Bilinen niyetlerdeki ilerleme bilinmeyeni güvenilir tanımaya dönüşmedi.

**Kanıt:** 16 çapa char unknown recall %22.85, known false rejection %11.30; hybrid %22.08/%9.97. 4 çapa hybrid %17.72/%11.48; 8 çapa hybrid %19.38/%10.21.

**Sınırlama:** Eşik yalnız bilinen dev skorlarının alt %10 dilimi, saklı niyetler aynı veri kümesinden; dış dünya güvenliği değil.

**Deney:** Metne İlk Adım

İlgili ham kayıt: [Manifest](../../research/experiments/orman-text-mini/reports/04bea5e5809abfd03a152cd5fe036581faad2419d63bbcffa98a680658ad0434/manifest.json)

## Metin raporunun ölçüm ve veri bölmesi denetimi

90/90 tamamlandı; özetler ve rapor içi ayrımlar doğrulandı.

**Kanıt:** Ham known/open exact, macro, unknown recall ve false rejection yeniden hesaplandı; 5 seed train anchor/dev/test ID ayrımları, 90 koşu ve özet ortalamaları eşleşti. MASSIVE tr hash 7823b94a69fd1f249e06b3535e33dcf113ad0bb9493439bc2c9131552ac0ef29; rapor 10890/1888/2791 train/dev/test, 952 elenen kayıt bildiriyor.

**Sınırlama:** Kamu arşivi bağımsız indirilmedi; kaynak hash ve etiketler rapor beyanı, eğitim yeniden çalıştırılmadı; yakın tekrarlar kalabilir.

**Deney:** Metne İlk Adım

İlgili ham kayıt: [Manifest](../../research/experiments/orman-text-mini/reports/04bea5e5809abfd03a152cd5fe036581faad2419d63bbcffa98a680658ad0434/manifest.json)

## Ayrı bilinmeyen geliştirme kategorileriyle öğrenilen ret

Öğrenilmiş ret ve mutlak benzerlik, margin yönteminden daha güçlü bilinmeyen reddi sağladı.

**Kanıt:** 16 çapa/sınıf, 5 seed: char margin/similarity/learned unknown recall 0.2203/0.3139/0.3368; hybrid 0.2063/0.3383/0.3453. Char learned AUROC 0.7936, hybrid learned 0.7900. Her koşulun geliştirme ve final bilinmeyen niyetleri ayrı.

**Sınırlama:** MASSIVE-tr yeniden kullanıldı. Learned reject ilave etiketli surrogate geliştirme verisi kullanır, eşit bilgi bütçesi değil. Gerçek sohbet, tool güvenliği ve yeni niyet keşfi sınanmadı.

**Deney:** Bilginin Sınırı

İlgili ham kayıt: [Manifest](../../research/experiments/orman-text-boundary/reports/f13418d4091423dd895f28243d7909619d50038665c03492c4ef9744fce336e0/manifest.json)

## Ret mekanizması bilinen ve bilinmeyen arasındaki maliyet

Ret iyileşmesine rağmen bilinmeyenlerin çoğu kabul ediliyor.

**Kanıt:** 16 çapa/sınıf: char learned macro 0.7439, known false rejection 0.0820, known correct accept 0.6938, unknown recall 0.3368. Hybrid learned sırasıyla 0.7403/0.0876/0.6815/0.3453. Known-dev %90 kabul hedefi; 5 seed ortalamaları.

**Sınırlama:** En iyi değerler farklı yöntemlere ait; gerçek dağılımda hata oranı bilinmiyor. Eşik güvenlik garantisi veya kalibre olasılık değil.

**Deney:** Bilginin Sınırı

İlgili ham kayıt: [Manifest](../../research/experiments/orman-text-boundary/reports/f13418d4091423dd895f28243d7909619d50038665c03492c4ef9744fce336e0/manifest.json)

## Ret raporunun ham tahmin ve ayrım denetimi

60/60 koşu tamamlandı; temel metrikler ve rapor içi veri ayrımları doğrulandı.

**Kanıt:** 60 koşu için exact, unknown recall, known false rejection ve known correct accept ham tahminlerden yeniden hesaplandı; 5 split için fit/calibration/surrogate/test ID kesişimleri ve saklı/surrogate sınıf ayrımı kontrol edildi. Kaynak Türkçe SHA256 7823b94a69fd1f249e06b3535e33dcf113ad0bb9493439bc2c9131552ac0ef29.

**Sınırlama:** Arşiv yeniden indirilmedi ve eğitim yeniden çalıştırılmadı; rapor içi denetim, bağımsız kaynak doğrulaması değil.

**Deney:** Bilginin Sınırı

İlgili ham kayıt: [Manifest](../../research/experiments/orman-text-boundary/reports/f13418d4091423dd895f28243d7909619d50038665c03492c4ef9744fce336e0/manifest.json)

## Gece vardiyası ham tahmin ve ayrım denetimi

120/120 koşu tamamlandı; rapor içi temel ölçümler ve bölmeler doğrulandı.

**Kanıt:** 120 koşunun final ve 2/4/8/16 çapa exact/accuracy değerleri ham tahminlerden; öğrenilmiş koşuların tüm checkpoint exact değerleri ham tahminlerden denetlendi. 12 seed/kaynak bölmesinde base train/dev, target dev/test, proxy dev, hidden test, OOS, query ve anchors ID kümeleri ayrık; base/target/proxy/hidden sınıfları ayrık. Süre 1718.86275 sn; 0 hata.

**Sınırlama:** Kaynak yeniden indirilmedi, eğitim tekrarlanmadı; rapor içi denetim bağımsız doğrulama değildir.

**Deney:** Gece Vardiyası · İlk Mini Öğrenici

İlgili ham kayıt: [Manifest](../../research/experiments/orman-night-mini/reports/1b1fda780e2b7a5381e6e8162a56f34c84cfccf1a5c58f784fd10f9c70502f4a/manifest.json)

## Ham karakter temsili yeni kategorilerde güçlü kontrol

Öğrenilmiş temsil, yeni Türkçe kategorileri tanımada ham karakter kontrolünü geçemedi.

**Kanıt:** 6 seed, 16 çapa/sınıf, macro doğruluk: MASSIVE-tr raw\_char 0.7569, raw\_hybrid 0.7469, supervised 128/256/512 0.5994/0.6330/0.6720; pair\_512 0.5375. CLINC-en raw\_char 0.8767, supervised\_512 0.8716.

**Sınırlama:** Etiketli tek niyet; farklı maliyet, ham kontrol eğitim yapmıyor. MASSIVE yeniden kullanıldı. İngilizce karşılaştırma dil etkisini tek başına kanıtlamaz.

**Deney:** Gece Vardiyası · İlk Mini Öğrenici

İlgili ham kayıt: [Manifest](../../research/experiments/orman-night-mini/reports/1b1fda780e2b7a5381e6e8162a56f34c84cfccf1a5c58f784fd10f9c70502f4a/manifest.json)

## Uzun ön eğitim yeni kategori aktarımını otomatik iyileştirmiyor

Türkçe denetimli temsilin hedef geliştirme puanı ilerleyen adımlarda düşebiliyor.

**Kanıt:** 6 seed, 8 çapa/sınıf hedef dev macro: supervised\_512 1000/4000/8000/16000 adım 0.6442/0.6399/0.6328/0.6286; supervised\_256 0.6110/0.6017/0.5991/0.5838.

**Sınırlama:** Aynı hedef dev ölçümleri tanısal; bağımsız proxy checkpoint seçimi henüz sınanmadı. Final test checkpoint seçimi için kullanılamaz.

**Deney:** Gece Vardiyası · İlk Mini Öğrenici

İlgili ham kayıt: [Manifest](../../research/experiments/orman-night-mini/reports/1b1fda780e2b7a5381e6e8162a56f34c84cfccf1a5c58f784fd10f9c70502f4a/manifest.json)

## Çift benzerliği ve kategori aktarımı farklı sonuçlar veriyor

Öğrenilmiş temsil çiftleri sıralamada iyileşirken prototip sınıflandırmada zayıflayabiliyor.

**Kanıt:** Türkçe 6 seed ortalaması: raw\_char çift AUROC 0.7233, supervised\_512 0.7519; 16 çapa macro 0.7569 ve 0.6720. Düşük ham benzerlik alt kümesi macro 0.7424 ve 0.6536.

**Sınırlama:** AUROC örneklenmiş aynı/farklı niyet çiftleri; genel anlamsal benzerlik değil. Düşük hash benzerliği paraphrase bağımsızlığı kanıtlamaz.

**Deney:** Gece Vardiyası · İlk Mini Öğrenici

İlgili ham kayıt: [Manifest](../../research/experiments/orman-night-mini/reports/1b1fda780e2b7a5381e6e8162a56f34c84cfccf1a5c58f784fd10f9c70502f4a/manifest.json)

## Öğrenilmiş temsil bilinmeyen reddini güvenilir hale getirmedi

Bilinmeyen niyetlerin çoğu kabul edilmeye devam ediyor.

**Kanıt:** Türkçe 6 seed, similarity eşiği bilinen dev %90 kabul hedefi: raw\_char hidden recall 0.3143, known false rejection 0.0968; raw\_hybrid 0.3841/0.0986; supervised\_512 0.3233/0.1231.

**Sınırlama:** Farklı yanlış ret maliyetleri; gerçek dünya dağılımı ve güvenli araç çalıştırma sınanmamıştır.

**Deney:** Gece Vardiyası · İlk Mini Öğrenici

İlgili ham kayıt: [Manifest](../../research/experiments/orman-night-mini/reports/1b1fda780e2b7a5381e6e8162a56f34c84cfccf1a5c58f784fd10f9c70502f4a/manifest.json)

## Gece II 120 koşu tamamlandı

Gece II 120 koşu tamamlandı

**Kanıt:** 120/120 koşu; 0 başarısız; 6486,815 sn; rapor sayaçları Collect okuma/yazma ve Brain yazma 0.

**Sınırlama:** Rapor sayaçları kendi beyanı; işletim sistemi izleme ile bağımsız doğrulanmadı.

**Deney:** Gece Vardiyası II · Öğrenmenin Sınırları

İlgili ham kayıt: [Manifest](../../research/experiments/orman-night-mini-2/reports/b7b5626114c502e7d73cf6564d945c837c19ad10e13e7123a9196f6fc520ef68/manifest.json)

## Karma temsil küçük bir artış gösterdi

Karma temsil küçük bir artış gösterdi

**Kanıt:** 12 eşleşen seed, 16 etiket/sınıf makro: ham karakter 0.7643, referans 0.7125, proxy seçilmiş füzyon 0.7728; 10/12 seed artış.

**Sınırlama:** Aynı MASSIVE-tr korpusu; örtüşen sınıflar; artış 0.85 puan, bağımsız doğrulama yok.

**Deney:** Gece Vardiyası II · Öğrenmenin Sınırları

İlgili ham kayıt: [Manifest](../../research/experiments/orman-night-mini-2/reports/b7b5626114c502e7d73cf6564d945c837c19ad10e13e7123a9196f6fc520ef68/manifest.json)

## Etiket yumuşatma uzun eğitimde düşüşü azalttı

Etiket yumuşatma uzun eğitimde düşüşü azalttı

**Kanıt:** 12 seed makro: referans seçilmiş 0.7125, son 0.6363; smoothing 0.7257, son 0.7040. Referansta 6/12, smoothing 8/12 checkpoint 250 seçildi.

**Sınırlama:** Proxy seçimi, farklı seed sınıfları; genel dil yeteneği değil.

**Deney:** Gece Vardiyası II · Öğrenmenin Sınırları

İlgili ham kayıt: [Manifest](../../research/experiments/orman-night-mini-2/reports/b7b5626114c502e7d73cf6564d945c837c19ad10e13e7123a9196f6fc520ef68/manifest.json)

## Ağırlık adaptasyonu yeni bilgiye yardım etti ancak eskisini korumak zor

Ağırlık adaptasyonu yeni bilgiye yardım etti ancak eskisini korumak zor

**Kanıt:** Referans 12 seed eski/yeni makro: frozen 0.7500/0.4226; new-only 0.7318/0.5252; replay 0.7255/0.5555. Combined frozen 0.7449/0.4570; replay 0.7421/0.5545.

**Sınırlama:** Replay daha fazla eski örnek görür; eşit hesap değil; tek adaptasyon, gerçek uzun süreli hafıza değil.

**Deney:** Gece Vardiyası II · Öğrenmenin Sınırları

İlgili ham kayıt: [Manifest](../../research/experiments/orman-night-mini-2/reports/b7b5626114c502e7d73cf6564d945c837c19ad10e13e7123a9196f6fc520ef68/manifest.json)

## Bilinmeyen reddi hâlâ zayıf

Bilinmeyen reddi hâlâ zayıf

**Kanıt:** 12 seed similarity: raw char bilinmeyen ret 0.3241, bilinen yanlış ret 0.1011; referans 0.3384/0.1020; smoothing 0.3248/0.0995.

**Sınırlama:** Hedef bilinen dev kalibrasyonu; gerçek dünya araç güvenliği değil.

**Deney:** Gece Vardiyası II · Öğrenmenin Sınırları

İlgili ham kayıt: [Manifest](../../research/experiments/orman-night-mini-2/reports/b7b5626114c502e7d73cf6564d945c837c19ad10e13e7123a9196f6fc520ef68/manifest.json)

## Gece III kısmi aktarım ölçümleri

İlk 36 tamamlanan koşuda ham karakter karşılaştırması güçlü kaldı; episodik öğrenme henüz üstünlük göstermedi.

**Kanıt:** random raw\_char: 3 koşu, %79.40; random raw\_hybrid: 3 koşu, %79.00; random supervised: 3 koşu, %70.57; random supervised\_smooth: 3 koşu, %73.99; random episode4: 2 koşu, %73.62; random episode8: 2 koşu, %71.78; random alternating: 2 koşu, %73.62; random shuffled\_episode4: 2 koşu, %73.62; family raw\_char: 2 koşu, %66.61; family raw\_hybrid: 2 koşu, %68.87; family supervised: 2 koşu, %64.64; family supervised\_smooth: 2 koşu, %64.24; family episode4: 2 koşu, %63.68; family episode8: 2 koşu, %63.05; family alternating: 2 koşu, %63.13; family shuffled\_episode4: 2 koşu, %63.04

**Sınırlama:** 160 planlanan koşunun 36 tanesi; dengesiz ve az başlangıç, kesin sıralama veya bağımsız genelleme kanıtı değil.

**Deney:** Gece Vardiyası III · kısmi rapor

İlgili ham kayıt: [Manifest](../../research/experiments/orman-night-mini-3/reports/a4e947eaa728f0f874459b5c7ce35a70ec2c3e6432705504be80832de7465a10/manifest.json)

## 192 koşu ve ana tahmin kayıtları tutarlı

Rapor tamamlandı; ana tahmin sayıları tekrar sayıldı.

**Kanıt:** 192/192 complete, 192 farklı fingerprint; 192 ana metrics kaydında truth/predictions uzunluğu ve exact doğru. 21543,08 s; Collect/Brain yazımı 0 olarak raporlandı.

**Sınırlama:** Bu kontrol ana tahminleri kapsar; çalışma ortamının bağımsız yeniden üretimi veya bütün alt metriklerin denetimi değildir.

**Deney:** Sabah Vardiyası · Öğrenmenin Anatomisi

İlgili ham kayıt: [Manifest](../../research/experiments/orman-sabah-anatomi/reports/a8f65381dc839d9537147856eb3d3d2bfc000e859431f4c5a8a91e20ff0e0309/manifest.json)

## Uzun standart eğitimde temsil daraldı

Etkin boyut ve doğrusal geri kazanılabilirlik düştü, tanh doyumu yükseldi.

**Kanıt:** 12 reference koşusu, 0→64000 adım: PR 154,64→56,65; doyum %6,70→%72,56; reconstruction\_r2\_kt 0,32159→0,00692; proxy\_macro %69,91→%61,09.

**Sınırlama:** Proxy ölçümü final değildir. Doğrusal decoder kaybı tersinmez anlamsal bilgi kaybı veya tek başına Neural Collapse kanıtı değildir.

**Deney:** Sabah Vardiyası · Öğrenmenin Anatomisi

İlgili ham kayıt: [Manifest](../../research/experiments/orman-sabah-anatomi/reports/a8f65381dc839d9537147856eb3d3d2bfc000e859431f4c5a8a91e20ff0e0309/manifest.json)

## Okuma değişiklikleri seçim kapısını geçmedi

Donmuş temsilde okuma değişimi sınırlı iyileşme verdi.

**Kanıt:** 12 koşuda whitening +0,385 yüzde puan, 6/12 galibiyet; center, pre\_center, ridge de kapıyı geçmedi; cosine korundu.

**Sınırlama:** Bu yöntem ve ayarlarla sınırlı; başka okuyucuların yararsız olduğunu göstermez.

**Deney:** Sabah Vardiyası · Öğrenmenin Anatomisi

İlgili ham kayıt: [Manifest](../../research/experiments/orman-sabah-anatomi/reports/a8f65381dc839d9537147856eb3d3d2bfc000e859431f4c5a8a91e20ff0e0309/manifest.json)

## Varyans koruma yeni kategori başarısını artırdı fakat eski başarı düştü

Keşif amaçlı seçilen aday finalde ham temsili geçmedi.

**Kanıt:** 12 taze final seed: standart macro %68,38; varyans %70,43; ham karakter %74,32. Eski kategoriler %73,50→%69,27. Tarama aşamasında hiçbir amaç kapıyı geçmedi.

**Sınırlama:** Aynı MASSIVE korpusu; ağın girdi özellikleri ham karakter kontrolüyle özdeş değil. Varyans koruma genel kazanan değildir.

**Deney:** Sabah Vardiyası · Öğrenmenin Anatomisi

İlgili ham kayıt: [Manifest](../../research/experiments/orman-sabah-anatomi/reports/a8f65381dc839d9537147856eb3d3d2bfc000e859431f4c5a8a91e20ff0e0309/manifest.json)

## HDC geliştirmede güçlü bir eğitim dışı karşılaştırma

HDC, eğitilen adayların üzerinde ama ham karakterin altında kaldı.

**Kanıt:** 12 dev seed, 16 destek: HDC macro %73,15, ham karakter %74,02; standart %66,72.

**Sınırlama:** HDC ayrı finalde sınanmadı; kalıcı öğrenme veya bileşimsellik kanıtı değil.

**Deney:** Sabah Vardiyası · Öğrenmenin Anatomisi

İlgili ham kayıt: [Manifest](../../research/experiments/orman-sabah-anatomi/reports/a8f65381dc839d9537147856eb3d3d2bfc000e859431f4c5a8a91e20ff0e0309/manifest.json)

## Özellik damıtma replay ile eski bilgiyi daha iyi korudu

Eski kategori artışı küçük yeni kategori maliyetiyle birlikte görüldü.

**Kanıt:** 12 safety koşusu son dalga macro: replay eski %60,71 / yeni %62,92; distill eski %65,11 / yeni %62,01; frozen eski %68,95 / yeni %50,25.

**Sınırlama:** Geliştirme aşaması; etiketli örnek bankası kaldırılmadı; bağımsız kalıcılaştırma doğrulaması yok.

**Deney:** Sabah Vardiyası · Öğrenmenin Anatomisi

İlgili ham kayıt: [Manifest](../../research/experiments/orman-sabah-anatomi/reports/a8f65381dc839d9537147856eb3d3d2bfc000e859431f4c5a8a91e20ff0e0309/manifest.json)

## Belirsizliğe dayalı kanıt kullanımı rastgele dağılımı geçti

Daha az destek örneğiyle sabit 16 desteğe yaklaşıldı.

**Kanıt:** 12 safety koşusu macro: adaptif %67,58, eşit maliyetli rastgele %63,55, sabit 16 %69,01. Ortalama 12,21 destek/sınıf.

**Sınırlama:** Maliyet destek sayısıdır, gecikme veya muhakeme adımı değil; bağımsız final doğrulaması yok.

**Deney:** Sabah Vardiyası · Öğrenmenin Anatomisi

İlgili ham kayıt: [Manifest](../../research/experiments/orman-sabah-anatomi/reports/a8f65381dc839d9537147856eb3d3d2bfc000e859431f4c5a8a91e20ff0e0309/manifest.json)

## Şüpheli etiketi seçmek rastgele kontrolden daha verimli

Yapay yanlış etiketlerde oracle denetimi daha fazla hatayı düzeltti.

**Kanıt:** 12 safety koşusu, 24 kontrol hakkı: kalan hata ortalaması none 34,42, random 29,17, suspicious 20,25.

**Sınırlama:** Doğru etiketi bilen kusursuz oracle ve sentetik gürültü; gerçek kaynak güveni veya doğrulayıcı yeteneği ölçülmedi.

**Deney:** Sabah Vardiyası · Öğrenmenin Anatomisi

İlgili ham kayıt: [Manifest](../../research/experiments/orman-sabah-anatomi/reports/a8f65381dc839d9537147856eb3d3d2bfc000e859431f4c5a8a91e20ff0e0309/manifest.json)

## Kelime başı güçlü, küçük dil sınavları ayırt edici değil

İlk dört karakter çoğu niyet sınıflandırma başarısını korudu.

**Kanıt:** 12 dev seed macro: full %74,02, prefix4 %72,56, suffix4 %62,91; sabit sentetik ham char probes 40/40, 80/80, 48/48.

**Sınırlama:** İlk dört karakter morfolojik kök değildir; aynı sentetik panel tekrarlandı, bağımsız dilbilimsel doğrulama yok.

**Deney:** Sabah Vardiyası · Öğrenmenin Anatomisi

İlgili ham kayıt: [Manifest](../../research/experiments/orman-sabah-anatomi/reports/a8f65381dc839d9537147856eb3d3d2bfc000e859431f4c5a8a91e20ff0e0309/manifest.json)

## Mahalanobis bilinmeyen reddinde üstünlük göstermedi

Geliştirme aşamasında üç ret skorundan en yüksek ortalama AUROC benzerlikteydi.

**Kanıt:** 12 safety koşusu mean AUROC: similarity 0,7045, margin 0,6776, mahalanobis 0,6109.

**Sınırlama:** Bu veri, kovaryans ve eşik protokolüyle sınırlı; bağımsız finalde ret yönteminin üstünlüğü doğrulanmadı.

**Deney:** Sabah Vardiyası · Öğrenmenin Anatomisi

İlgili ham kayıt: [Manifest](../../research/experiments/orman-sabah-anatomi/reports/a8f65381dc839d9537147856eb3d3d2bfc000e859431f4c5a8a91e20ff0e0309/manifest.json)

## Dört sınav dünyasının kayıtları tutarlı

30 koşunun tekil ve karşıt çift sayıları kayıtlı tahminlerden yeniden hesaplandı.

**Kanıt:** 30/30 koşu; 120 dünya kaydında tekil ve çift doğru sayısı tutarlı. Hazır kural kontrolü her dünyada 192/192 çift.

**Sınırlama:** Kural kontrolü üretici yapısını biliyor; öğrenme kanıtı değil. Sentetik geliştirme sınavı.

**Deney:** Anlamın Kanıtı · Smoke

İlgili ham kayıt: [Manifest](../../research/experiments/orman-anlam-kaniti-smoke/reports/30e5bdf6aba1ccf1020bcca10fe179d019cddfd55bea62d6671917ccad493d23/manifest.json)

## Sırasız temsil olay sırasını ayırt edemiyor

Aynı olayların farklı sıraları ham karakter ve kelime torbasında çakıştı.

**Kanıt:** 192/192 karşıt çiftte tam temsil çakışması; iki sırasız yöntem 0/192 çift. Konumlu karakter 21/192.

**Sınırlama:** Sadece mevcut kodlama ve şablonlar için; sıralı öğrenme başarısı ölçülmedi.

**Deney:** Anlamın Kanıtı · Smoke

İlgili ham kayıt: [Manifest](../../research/experiments/orman-anlam-kaniti-smoke/reports/30e5bdf6aba1ccf1020bcca10fe179d019cddfd55bea62d6671917ccad493d23/manifest.json)

## Olumsuzluk ve çoğul sınavlarında yüzey ipuçları sürüyor

Karakter kontrolü bazı dünyalarda çiftleri çözebiliyor.

**Kanıt:** Ham karakter: rol 27/192, sıra 0/192, kapsam 97/192, çoğul 72/192. Konumlu: 38/192, 21/192, 108/192, 74/192.

**Sınırlama:** 6 başlangıç, aynı üretici; genelleme veya anlamayı tek başına kanıtlamaz.

**Deney:** Anlamın Kanıtı · Smoke

İlgili ham kayıt: [Manifest](../../research/experiments/orman-anlam-kaniti-smoke/reports/30e5bdf6aba1ccf1020bcca10fe179d019cddfd55bea62d6671917ccad493d23/manifest.json)

## Konumlu kodlama karşıt çiftleri daha iyi ayırıyor

Konumlu yöntemler ham prototipten daha çok karşıt çifti doğru cevapladı.

**Kanıt:** Final çift başarısı: ham 68/768; konumlu prototip 270/768; HDC 264/768; ridge 271/768.

**Sınırlama:** Tekil doğruluk yaklaşık %49–53; çift artışı tek başına anlama değil. 6 seed; sentetik veri.

**Deney:** Öğrenicilerin Karşılaşması

İlgili ham kayıt: [Manifest](../../research/experiments/orman-ogreniciler-karsilasmasi/reports/a91cd56ca8f983c95ef075dfb28acf98b418393f5a69b8dd3e36f2885c0dee3e/manifest.json)

## Küçük sıralı öğreniciler bu sınavı çözemedi

Bu eğitim bütçesinde ağlar konumlu kontrolleri geçemedi.

**Kanıt:** Final çift başarısı: sıralı ağ 139/768; durum-operatör 65/768; konumlu prototip 270/768.

**Sınırlama:** 120 adım ×24 örnek, tek aday mimari; durum-operatör ailesinin genel reddi değil.

**Deney:** Öğrenicilerin Karşılaşması

İlgili ham kayıt: [Manifest](../../research/experiments/orman-ogreniciler-karsilasmasi/reports/a91cd56ca8f983c95ef075dfb28acf98b418393f5a69b8dd3e36f2885c0dee3e/manifest.json)

## Karşıt çift başarısı tekil doğrulukla birlikte okunmalı

Çift artışına karşın tekil doğru oranları şans düzeyine yakın.

**Kanıt:** Altı yöntemin final tekil doğruluğu %49,41–52,86; çift doğruluğu %8,46–35,29.

**Sınırlama:** Dengeli iki seçenekli sentetik soru; bağımlı çift tahminleri; yeni doğal korpus değil.

**Deney:** Öğrenicilerin Karşılaşması

İlgili ham kayıt: [Manifest](../../research/experiments/orman-ogreniciler-karsilasmasi/reports/a91cd56ca8f983c95ef075dfb28acf98b418393f5a69b8dd3e36f2885c0dee3e/manifest.json)

## Bağ kapasitesi boyuta ve kod korelasyonuna bağlı

128 ilişki aynı toplam vektörde saklandığında yüksek boyut yardımcı oluyor, ilişkili kodlar başarıyı düşürüyor.

**Kanıt:** 12 seed, 256 aday: bağımsız 256/1024/4096 boyut 130/1536, 774/1536, 1533/1536; ilişkili 70/1536, 351/1536, 1294/1536.

**Sınırlama:** Yapay bipolar kodlar, %25 ortak koordinat; Türkçe n-gram korelasyonunun ölçümü değil.

**Deney:** İlişkilerin Matematiği

İlgili ham kayıt: [Manifest](../../research/experiments/orman-iliskilerin-matematigi/reports/70f01a911cbf97a9d2d184fe717f438a6af8470b0222a8b72b45e1f586a4e62b/manifest.json)

## Açık rol bağlama sentetik rol terslemeyi çözüyor

Verilen rol kodlarıyla doğru varlık geri bulunuyor.

**Kanıt:** 24 koşuda doğru rol karşıt çift 3072/3072; her çift iki soru içeriyor.

**Sınırlama:** Rol kimlikleri ve aday varlıklar önceden verilmiş; metinden rol keşfi değil.

**Deney:** İlişkilerin Matematiği

İlgili ham kayıt: [Manifest](../../research/experiments/orman-iliskilerin-matematigi/reports/70f01a911cbf97a9d2d184fe717f438a6af8470b0222a8b72b45e1f586a4e62b/manifest.json)

## Adayı bulmak dönüşümü tam öğrenmek değildir

Gürültülü tek örnekten doğru adayı bulma çok yüksek olsa da dönüşüm bitleri hatalı kalabiliyor.

**Kanıt:** Bağımsız kod, %30 bit gürültüsü, K=1: aday 1536/1536; dönüşüm bit doğruluğu ortalama %69,95.

**Sınırlama:** Doğru çıktı aday sözlüğünde bulunuyor. Bit gürültüsü insan etiketi hatası değil; dönüşüm biçimi verilmiş.

**Deney:** İlişkilerin Matematiği

İlgili ham kayıt: [Manifest](../../research/experiments/orman-iliskilerin-matematigi/reports/70f01a911cbf97a9d2d184fe717f438a6af8470b0222a8b72b45e1f586a4e62b/manifest.json)

## Verilen kural ailesinde az örnekle dönüşüm öğreniliyor

Otomatik aile seçimi temiz dünyalarda 32 destekle üç ailede de %100 tam çıktı üretti; en yakın örnek kontrolü %0.

**Kanıt:** 240 koşu; 20 seed, 3 boyut, 4 gürültü düzeyi. Temiz 32 örnek: üç aile %100; %20 gürültüde 64 örnek: yeniden sıralama tam çıktı %38,27, aday %97,24.

**Sınırlama:** Yapay bipolar dönüşümler, hazır hipotez aileleri; doğal dil veya açık uçlu kural keşfi değil.

**Deney:** Öğrenmenin Kalıcılığı — Kuralların Vardiyası

İlgili ham kayıt: [Manifest](../../research/experiments/orman-kalicilik-kurallar/reports/4d9ed279462c8aeb04fe95cffb67191f815e39fcf744ceb25b74873e83f6715a/manifest.json)

## Öğrenilmiş dönüşümler yeni sıralarda uygulanabiliyor

Temiz veride seçilen kuralların yeni bileşimleri üç dünyada da %100 tam çıktı verdi.

**Kanıt:** %20 gürültüde bileşim: işaret %98,13, kaydırma %100, yeniden sıralama %16,94.

**Sınırlama:** Kural kimlikleri ve uygulanma sırası dışarıdan veriliyor; işaret dönüşümleri değişmeli olduğundan sıra testi ayırt edici değil.

**Deney:** Öğrenmenin Kalıcılığı — Kuralların Vardiyası

İlgili ham kayıt: [Manifest](../../research/experiments/orman-kalicilik-kurallar/reports/4d9ed279462c8aeb04fe95cffb67191f815e39fcf744ceb25b74873e83f6715a/manifest.json)

## Örnek olmadan saklanan parametreler tahmini koruyor

Otomatik seçilmiş dönüşümlerin 2880/2880 yeniden açma işleminde tahminler bit özdeş.

**Kanıt:** Kural yükü ortalama 448 bayt; destek yükü 19114,67 bayt; oran 42,67.

**Sınırlama:** Dosya biçimi ve çalışma zamanı ek yükü hariç. Yanlış kurallar da korunuyor; gerçek dağıtım veya sinir ağı ağırlığı testi değil.

**Deney:** Öğrenmenin Kalıcılığı — Kuralların Vardiyası

İlgili ham kayıt: [Manifest](../../research/experiments/orman-kalicilik-kurallar/reports/4d9ed279462c8aeb04fe95cffb67191f815e39fcf744ceb25b74873e83f6715a/manifest.json)

## Ayrı kural bölmeleri girişimden koruyor

Dördüncü dalgada ayrı bölmeler %85,16; FIFO2 %42,50; ortak bütün örnek %1,91; yalnız yeni %21,20.

**Kanıt:** Seçilen yöntem, 240 koşu × 3 boyut × 4 kural × 128 sorgu = 368640 sorgu/kol.

**Sınırlama:** Bellek bütçesi ve kural kimliği erişimi eşit değil; ayrı bölmeler doğru kural ID ile çağrılıyor.

**Deney:** Öğrenmenin Kalıcılığı — Kuralların Vardiyası

İlgili ham kayıt: [Manifest](../../research/experiments/orman-kalicilik-kurallar/reports/4d9ed279462c8aeb04fe95cffb67191f815e39fcf744ceb25b74873e83f6715a/manifest.json)

## Tekrarlanan tanık hatası bağımsız kanıt değildir

Korelasyonlu hatanın hesaba katılması, kör tekrarın yol açtığı doğruluk kaybını azaltıyor.

**Kanıt:** 240 koşu, 20 seed × 3 dünya × 4 hata oranı; her koşuda iki hata yapısı ve dört politika. %20 hata, rho=0,8, 32 sorgu: rastgele benzersiz %95,30; aktif benzersiz %99,14; bağımsızlık varsayımıyla tekrar %86,83; korelasyonu bilen tekrar %98,57. Her kol 60 eşleştirilmiş dünya-seed ölçümü; eşit sorgu bütçesi. Seed bloklu eşleştirilmiş bootstrap \(10.000 tekrar; üç dünya ortalaması, 20 blok\): aware−naive +11,73 pp \[%95 GA +7,91; +15,53\]; aware−active −0,57 pp \[−2,60; +1,07\].

**Sınırlama:** Tanık hata oranı tüm kollara, korelasyon parametresi yalnız aware kola verildi. Sonuçlar sentetik sonlu hipotez aileleriyle sınırlı. rho=0,8 karışım parametresi; gözlenen çift hata korelasyonu doğrudan 0,8 olmak zorunda değil. Hesaplama bütçesi eşit değil.

**Deney:** Bilginin Mahkemesi — Kusurlu Tanıklar

İlgili ham kayıt: [Manifest](../../research/experiments/orman-bilginin-mahkemesi/reports/3b67a785e02686f6d3c14398150aff2d1c1b5d7481f67ee83fb9c430f91ff533/manifest.json)

## Benzersiz soru seçimi gürültü düzeyine bağlı olarak faydalı

Aktif benzersiz sorgu orta hata oranında güçlü, yüksek hata oranında her zaman üstün değil.

**Kanıt:** %20 bağımsız hata: aktif benzersiz %98,04, rastgele %92,98. %30 rho=0,8: aktif %81,48, rastgele %83,01, korelasyonu bilen tekrar %87,08. Her karşılaştırma 60 dünya-seed; 32 sorgu/kol. %20 bağımsız hata aktif−rastgele +5,06 pp \[%95 GA +1,32; +8,85\]; %30 rho=0,8 aktif−rastgele −1,53 pp \[−6,06; +2,64\]. Seed bloklu bootstrap, 10.000 tekrar. Üç dünya aynı seed bloğunda ortalandı.

**Sınırlama:** Hazır 128 adaylık havuzdan seçme; kendi sorusunu üretme değil. Öğretmenin hata oranı biliniyor. Yeni dünyalara genelleme ölçülmedi.

**Deney:** Bilginin Mahkemesi — Kusurlu Tanıklar

İlgili ham kayıt: [Manifest](../../research/experiments/orman-bilginin-mahkemesi/reports/3b67a785e02686f6d3c14398150aff2d1c1b5d7481f67ee83fb9c430f91ff533/manifest.json)

## Değişim şüphesi eski kanıtı körlemesine biriktirmekten daha faydalı

Değişim modeli gerçekten değişen kurallarda eski bilgiye takılı kalmayı azaltıyor, fakat değişimi güvenilir biçimde her zaman yakalamıyor.

**Kanıt:** 1920 değişen ve 1920 değişmeyen koşul-politika ölçümü. 0,95 alarm eşiği: değişenlerin %61,72, değişmeyenlerin %0 alarmı. Değişen kuralda son sorgu doğruluğu: donuk %54,44, baştan öğrenme %89,25, biriktirme %61,64, değişim karışımı %86,56. Sabit durumda sırasıyla %94,33, %88,08, %97,12, %95,95. %20 hata düzeyinde değişim alarmı %53,33; %30 düzeyinde %2,29.

**Sınırlama:** Sabit eşit değişim önseli, bağımsız ikinci dönem hataları, 16 yeni sorgu. Bilinen sonlu aileden bir başka kural seçiliyor. Bağlamsal istisna/gerçek dünya kaynak güveni ölçülmedi; 1920 sonuç bağımsız seed değildir.

**Deney:** Bilginin Mahkemesi — Kusurlu Tanıklar

İlgili ham kayıt: [Manifest](../../research/experiments/orman-bilginin-mahkemesi/reports/3b67a785e02686f6d3c14398150aff2d1c1b5d7481f67ee83fb9c430f91ff533/manifest.json)

## Yüksek güven eşiğinin kapsaması gürültüde azalıyor

Yanlış kesin kabul az olsa da yüksek hata oranında çoğu kural kabul edilmiyor.

**Kanıt:** %30 hata, rho=0,8, 32 sorgu: rastgele 1/60 kabul; aktif benzersiz 12/60; kör tekrar 1/60; korelasyon bilen 12/60. Bu dört kolda yanlış kabul 0; doğru kural bulma sırasıyla %53,33, %50, %41,67, %66,67.

**Sınırlama:** 0,95 posterior eşiği kalibre edilmiş seçici risk garantisi değildir; gerçek hipotez aile içinde, hata oranı biliniyor. Düşük kapsama nedeniyle sıfır yanlış kabul tek başına başarı sayılmaz.

**Deney:** Bilginin Mahkemesi — Kusurlu Tanıklar

İlgili ham kayıt: [Manifest](../../research/experiments/orman-bilginin-mahkemesi/reports/3b67a785e02686f6d3c14398150aff2d1c1b5d7481f67ee83fb9c430f91ff533/manifest.json)

## Susma kararı hatayı azaltıyor ama cevap kapsamı sınırlı

Robust aktif politika yanlış cevap riskini düşürdü, fakat soruların çoğunu yanıtsız bıraktı.

**Kanıt:** 60 koşu \(20 seed × 3 tanık hata oranı\), 17.280 vaka/politika. Hep cevapla: kapsam %100, verilen cevaplarda hata %48,19, ortalama maliyet 2,40943. Robust aktif: kapsam %42,78, verilen cevaplarda hata %15,04, maliyet 1,20830. Robust sorgusuz: kapsam %37,14, risk %16,00, maliyet 1,24013. Tüm özet sayımlar, maliyet denklemi ve tür alt toplamları yeniden denetlendi.

**Sınırlama:** Sentetik kayıt dünyası, altı eşit ağırlıklı durum. Hipotez ailesi ve bağlam/zaman eksenleri veriliyor. Maliyetler tasarım varsayımı. Düşük risk düşük kapsamdan ayrı okunmalı; gerçek dilde güvenlik kanıtı değil.

**Deney:** Bilginin Pusulası — Ne Bildiğimi Biliyor muyum?

İlgili ham kayıt: [Manifest](../../research/experiments/orman-bilginin-pusulasi/reports/cf61ce146f810be3c9947204cd582231713d2d53c19c60a65e2002322e43b768/manifest.json)

## Eşit sorgu sayısında hedefli bağlam sorusu daha faydalı

Aktif politika aynı sorgu sayısındaki rastgele dağılımdan daha düşük karar maliyeti elde etti.

**Kanıt:** Robust aktif 975 bağlam sorusu, 0 doğrulama sorusu; eşleştirilmiş rastgele kontrol de 975 soru. Vaka başına maliyet 1,20830 vs 1,26143; fark −0,053125 \[%95 GA −0,05822; −0,04783\]. Sorgusuz kola fark −0,03183 \[−0,03640; −0,02720\]. 20 seed bloğunda 3 hata oranı ortalaması, 10.000 bootstrap. Aktif risk %15,04, rastgele %16,01; kapsam %42,78 vs %38,14.

**Sınırlama:** Rastgele kontrol toplam sorgu türü sayılarını eşler, vaka türlerini değil \(eski README/config ifadesinin aksine\). Aktif politika hiç doğrulama sorusu seçmedi; doğrulama başarısı çıkarılamaz. Hesaplama maliyeti eşit değil.

**Deney:** Bilginin Pusulası — Ne Bildiğimi Biliyor muyum?

İlgili ham kayıt: [Manifest](../../research/experiments/orman-bilginin-pusulasi/reports/cf61ce146f810be3c9947204cd582231713d2d53c19c60a65e2002322e43b768/manifest.json)

## Kalibre edilmiş tahmin kümesi yeni kural ailesinde güvenilir değil

Dağılım kaymasında kapsama azaldı, tek etiketli tahminlerin hatası yükseldi.

**Kanıt:** Nominal %20 hata kalibrasyonu, hedef kapsama %90, eşik 0,550231. Üç hata düzeyi birleştirildiğinde aile içi kapsama %89,09; tek etiketli kümelerde hata %18,93. Aile dışı kapsama %64,69; tek etiketli kümelerde hata %68,53. Kalibrasyon ve test başlangıçları ayrık.

**Sınırlama:** Toplam kapsama ile yalnız cevap verilen örneklerdeki hata farklı ölçülerdir. Farklı hata düzeyleri ve aile dışı kayma için standart conformal garanti iddia edilmiyor. Sonuç sentetik dağılımla sınırlı.

**Deney:** Bilginin Pusulası — Ne Bildiğimi Biliyor muyum?

İlgili ham kayıt: [Manifest](../../research/experiments/orman-bilginin-pusulasi/reports/cf61ce146f810be3c9947204cd582231713d2d53c19c60a65e2002322e43b768/manifest.json)

## Gelecekteki faydayı seçmek rastgele gürültüye harcanan soruları azaltıyor

EVI, tahmin entropisi ve rastgele politikadan daha az gürültü sorguladı.

**Kanıt:** Önceden belirlenen 32 sorgu noktasında EVI gürültü %12,97, entropi %32,24, rastgele %25,34. Eşleştirilmiş farklar −19,27 puan \[%95 GA −23,88; −14,53\] ve −12,37 \[−15,86; −8,54\]. 64 sorguda EVI %10,30, entropi %38,79. 2.880 checkpoint tahmin sayımı yeniden doğrulandı.

**Sınırlama:** 120 sentetik dünya \(20 seed × 3 aile × 2 hata oranı\); son özellik birleşimleri sorgu ve proxy dışında. Ortak 102 kural ve 12 kanal ataması, bilinen hata oranı, hazır aday panelleri; eşit sorgu sayısı, eşit işlem/bellek değil. Seed bloklu %95 yüzdelik bootstrap, 10.000 yeniden örnekleme; çoklu karşılaştırma düzeltmesi yok, gerçek dil veya bağımsız korpus doğrulaması değil.

**Deney:** Merakın Tuzakları — Öğrenmeye Değer mi?

İlgili ham kayıt: [Manifest](../../research/experiments/orman-merakin-tuzaklari/reports/cbf76bd219918fe6d698c5ea86754731f20033cbbc2ade11d221318b3a14fff2/manifest.json)

## Fayda odaklı sorgu rastgele seçime göre yeni birleşimleri daha iyi öğretiyor

EVI avantajı 32 sorguda rastgeleye karşı pozitif; entropiye karşı belirsiz.

**Kanıt:** 32 sorguda EVI %87,29, entropi %84,30, rastgele %83,05; EVI−rastgele +4,25 \[%95 GA +0,42; +8,15\], EVI−entropi +3,00 \[−1,12; +7,08\]. 64 sorguda EVI %95,89, entropi %90,16, rastgele %91,28; farklar +5,73 \[1,95;9,48\] ve +4,61 \[2,42;6,95\].

**Sınırlama:** 120 sentetik dünya \(20 seed × 3 aile × 2 hata oranı\); son özellik birleşimleri sorgu ve proxy dışında. Ortak 102 kural ve 12 kanal ataması, bilinen hata oranı, hazır aday panelleri; eşit sorgu sayısı, eşit işlem/bellek değil. Seed bloklu %95 yüzdelik bootstrap, 10.000 yeniden örnekleme; çoklu karşılaştırma düzeltmesi yok, gerçek dil veya bağımsız korpus doğrulaması değil. Yalnız gerçek kural kanallarında doğruluk ölçülür.

**Deney:** Merakın Tuzakları — Öğrenmeye Değer mi?

İlgili ham kayıt: [Manifest](../../research/experiments/orman-merakin-tuzaklari/reports/cbf76bd219918fe6d698c5ea86754731f20033cbbc2ade11d221318b3a14fff2/manifest.json)

## Kural ile kaynak türünü birlikte araştırmak farklı bir bilgi maliyeti yaratıyor

Joint EIG daha fazla gürültü sorgulasa da EVI ile benzer final doğruluğu aldı.

**Kanıt:** 64 sorguda joint EIG %97,32, EVI %95,89; fark +1,43 \[%95 GA −1,02; +3,91\]. Gürültü sorgusu %22,02 vs %10,30; fark +11,72 \[8,82;14,86\]. 32 sorguda joint EIG − rastgele doğruluk +5,94 \[2,63;9,27\]. Kural kimliği 64 sorguda joint %94,17, EVI %91,67.

**Sınırlama:** 120 sentetik dünya \(20 seed × 3 aile × 2 hata oranı\); son özellik birleşimleri sorgu ve proxy dışında. Ortak 102 kural ve 12 kanal ataması, bilinen hata oranı, hazır aday panelleri; eşit sorgu sayısı, eşit işlem/bellek değil. Seed bloklu %95 yüzdelik bootstrap, 10.000 yeniden örnekleme; çoklu karşılaştırma düzeltmesi yok, gerçek dil veya bağımsız korpus doğrulaması değil. Kaynak türü araştırması için gürültü ve istisna sorguları faydalı olabilir; harcanan gürültü oranı tek başına kalite ölçütü değil.

**Deney:** Merakın Tuzakları — Öğrenmeye Değer mi?

İlgili ham kayıt: [Manifest](../../research/experiments/orman-merakin-tuzaklari/reports/cbf76bd219918fe6d698c5ea86754731f20033cbbc2ade11d221318b3a14fff2/manifest.json)

## Kısıttan soru üretimi rastgeleden iyi; hazır havuz üstünlüğü belirsiz

16 sorguda kurucu EIG, rastgele seçimi geçti fakat hazır aday EIG karşısında güven aralığı sıfırı içerdi.

**Kanıt:** 16 sorguda kurucu %92,17, havuz %90,91, rastgele %86,50. Kurucu−rastgele +5,67 puan \[%95 GA +4,09; +7,23\], kurucu−havuz +1,26 \[−0,58; +3,06\]. 64 sorguda kurucu %94,68, havuz %95,21; fark −0,54 \[−1,50; +0,40\]. 3.840 checkpoint doğruluk ve sınıf bazlı sayımları rapor tahminlerinden yeniden hesaplandı, uyuşmazlık yok.

**Sınırlama:** 160 yapay dünya \(20 seed × 4 kural ailesi × 2 hata oranı\); 512 çift pariteli sorgu girdisi, 512 tek pariteli sınav girdisi. Özellik şeması ve hipotez grameri hazır; bilinen bağımsız tanık hata oranı. Eşit sorgu ve aday değerlendirme sayısı, eşit hesap/bellek veya benzersiz aday sayısı değil. %95 GA seed bloklu 10.000 yüzdelik bootstrap, çoklu karşılaştırma düzeltmesi yok. Keşifsel, doğal dil veya bağımsız korpus kanıtı değil.

**Deney:** Kendi Sorusunu Kur — Rakip Kurallar

İlgili ham kayıt: [Manifest](../../research/experiments/orman-kendi-sorusunu-kur/reports/36c73ef0603ff93ee30fd72fcf10f611668c768ccb837f2eb7b672dbb9c71003/manifest.json)

## Hazır hipotez kütüphanesini genişletmek tahminleri iyileştiriyor

Sürpriz tetikli genişleme, sabit kütüphaneden daha iyi sonuç verdi; geniş kütüphane başlangıçtan açıkken daha da iyi sonuç görüldü.

**Kanıt:** 64 sorguda kurucu genişleme %97,20, sabit kurucu %94,68; +2,52 puan \[%95 GA +1,76; +3,32\]. Baştan geniş kurucu %99,32; genişlemeli kurucuya +2,12 \[1,48; 2,79\]. and3 dünyasında kurucu genişleme tam MAP kural eşleşmesi %60, sabit %0, baştan geniş %100. Genişleme 86/160 dünyada tetiklendi; başlangıç kütüphanesinde hedef bulunan xor2/and2 dünyalarında 40/80 tetiklenme.

**Sınırlama:** 160 yapay dünya \(20 seed × 4 kural ailesi × 2 hata oranı\); 512 çift pariteli sorgu girdisi, 512 tek pariteli sınav girdisi. Özellik şeması ve hipotez grameri hazır; bilinen bağımsız tanık hata oranı. Eşit sorgu ve aday değerlendirme sayısı, eşit hesap/bellek veya benzersiz aday sayısı değil. %95 GA seed bloklu 10.000 yüzdelik bootstrap, çoklu karşılaştırma düzeltmesi yok. Keşifsel, doğal dil veya bağımsız korpus kanıtı değil. Genişletme önceden yazılmış kütüphane açılmasıdır; yüklem icadı değildir. Tetikleyici kalibre edilmemiştir.

**Deney:** Kendi Sorusunu Kur — Rakip Kurallar

İlgili ham kayıt: [Manifest](../../research/experiments/orman-kendi-sorusunu-kur/reports/36c73ef0603ff93ee30fd72fcf10f611668c768ccb837f2eb7b672dbb9c71003/manifest.json)

## Hipotez uzayı dışındaki kuralda yüksek doğruluk gerçek kural keşfi değil

and4 hedefi her iki hazır kütüphanede de bulunmadığı için yüksek tahmin başarısı tam kural eşleşmesi sağlamadı.

**Kanıt:** 40 and4 dünyasında 64 sorgu sonrası baştan geniş kurucu doğruluk %97,27, dengeli doğruluk %86,73, tam MAP kural eşleşmesi 0/40. Kurucu genişleme %92,39, dengeli %85,48, tam MAP 0/40. Her altı politikanın tam MAP eşleşmesi 0/40.

**Sınırlama:** 160 yapay dünya \(20 seed × 4 kural ailesi × 2 hata oranı\); 512 çift pariteli sorgu girdisi, 512 tek pariteli sınav girdisi. Özellik şeması ve hipotez grameri hazır; bilinen bağımsız tanık hata oranı. Eşit sorgu ve aday değerlendirme sayısı, eşit hesap/bellek veya benzersiz aday sayısı değil. %95 GA seed bloklu 10.000 yüzdelik bootstrap, çoklu karşılaştırma düzeltmesi yok. Keşifsel, doğal dil veya bağımsız korpus kanıtı değil. Sınıf dengesizliği nedeniyle ham doğruluk yanıltıcı olabilir. Tam MAP eşleşmesi test girdilerindeki MAP hipotez tahminlerinin eşitliğidir; posterior ortalamasının doğruluğundan farklıdır.

**Deney:** Kendi Sorusunu Kur — Rakip Kurallar

İlgili ham kayıt: [Manifest](../../research/experiments/orman-kendi-sorusunu-kur/reports/36c73ef0603ff93ee30fd72fcf10f611668c768ccb837f2eb7b672dbb9c71003/manifest.json)

## Yapı belirsizliğini bütünleştirmek güncel tahmini iyileştirdi

Beş değişim ailesini olasılıksal olarak karşılaştıran adaptive yöntem, tek aileye kısıtlı kontrolleri geçti.

**Kanıt:** Final güncel doğruluk adaptive %98,16, recent %77,74, stable %81,67, context %88,39, time %85,84, source %86,51, known\_structure %98,89. Adaptive−recent +20,43 puan \[%95 GA 18,88;22,15\]; adaptive−context +9,78 \[8,31;11,22\]; adaptive−known\_structure −0,73 \[−1,33;−0,20\]. 5.760 checkpoint güncel/geçmiş/bağlam0 doğru sayıları kayıtlı tahminlerden tekrar hesaplandı, uyuşmazlık yok.

**Sınırlama:** 240 yapay dünya: 24 seed × 5 değişim ailesi × 2 bilinen bağımsız gürültü oranı. 24 hazır Boole kuralı ve 12 hazır yapı; zaman, bağlam ve kaynak kimliği gözlenir, kaynak 0 görev gereği referans. Gerçek kural ve değişim noktası yalnız değerlendiricide \(known\_structure kontrolü hariç\). Çift parite gözlem, tek parite test; eşit akış fakat eşit işlem/bellek yok. Test aynı süreçte; doğal dil, bilinmeyen kaynak güvenilirliği veya açık uçlu yapı keşfi kanıtı değil. Keşifsel, %95 GA 10.000 seed bloklu yüzdelik bootstrap, çoklu karşılaştırma düzeltmesi yok.

**Deney:** Yanlışını Düzelt — Bilgi Ne Zaman Değişir?

İlgili ham kayıt: [Manifest](../../research/experiments/orman-yanlisini-duzelt/reports/c63c3746b4ea8dc9c8d1800b8694eeb537781092c70cae34108110b470bbc3c0/manifest.json)

## Geçmiş koşullara göre tahmin saklama güncel bilgiyi korumayla uyumlu

Yapı karışımı geçmiş durumların doğruluğunu son gözleme göre yeniden yazma kontrolünden daha iyi korudu.

**Kanıt:** Final geçmiş doğruluğu adaptive %99,11, frozen %82,88, recent %68,70, stable %85,83, known\_structure %99,32. Adaptive−recent +30,41 puan \[%95 GA 28,95;31,95\]. Zaman değişimi dünyasında adaptive güncel/geçmiş %95,38/%97,92, recent %92,15/%48,47. Yerel değişimde adaptive %97,27/%99,48.

**Sınırlama:** 240 yapay dünya: 24 seed × 5 değişim ailesi × 2 bilinen bağımsız gürültü oranı. 24 hazır Boole kuralı ve 12 hazır yapı; zaman, bağlam ve kaynak kimliği gözlenir, kaynak 0 görev gereği referans. Gerçek kural ve değişim noktası yalnız değerlendiricide \(known\_structure kontrolü hariç\). Çift parite gözlem, tek parite test; eşit akış fakat eşit işlem/bellek yok. Test aynı süreçte; doğal dil, bilinmeyen kaynak güvenilirliği veya açık uçlu yapı keşfi kanıtı değil. Keşifsel, %95 GA 10.000 seed bloklu yüzdelik bootstrap, çoklu karşılaştırma düzeltmesi yok. Geçmiş tahminler tüm birikmiş gözlemlerle yeniden hesaplanır; bağımsız kalıcılaştırma veya geçmişte verilmiş cevabın aynen saklanması ölçülmedi.

**Deney:** Yanlışını Düzelt — Bilgi Ne Zaman Değişir?

İlgili ham kayıt: [Manifest](../../research/experiments/orman-yanlisini-duzelt/reports/c63c3746b4ea8dc9c8d1800b8694eeb537781092c70cae34108110b470bbc3c0/manifest.json)

## Değişim ailesini tanıma bilinen gürültü oranında yüksek

Adaptive MAP aile seçimi 232/240 dünyada doğru; yüksek gürültüde hata görüldü.

**Kanıt:** %5 gürültü: 120/120 yapı ailesi doğru, güncel doğruluk %100. %20: 112/120, güncel %96,33. Aile bazında stable 47/48, context 48/48, time 45/48, local 45/48, source 47/48. Aile eşleşmesi tam değişim noktası ve kural eşleşmesi değildir.

**Sınırlama:** 240 yapay dünya: 24 seed × 5 değişim ailesi × 2 bilinen bağımsız gürültü oranı. 24 hazır Boole kuralı ve 12 hazır yapı; zaman, bağlam ve kaynak kimliği gözlenir, kaynak 0 görev gereği referans. Gerçek kural ve değişim noktası yalnız değerlendiricide \(known\_structure kontrolü hariç\). Çift parite gözlem, tek parite test; eşit akış fakat eşit işlem/bellek yok. Test aynı süreçte; doğal dil, bilinmeyen kaynak güvenilirliği veya açık uçlu yapı keşfi kanıtı değil. Keşifsel, %95 GA 10.000 seed bloklu yüzdelik bootstrap, çoklu karşılaştırma düzeltmesi yok.

**Deney:** Yanlışını Düzelt — Bilgi Ne Zaman Değişir?

İlgili ham kayıt: [Manifest](../../research/experiments/orman-yanlisini-duzelt/reports/c63c3746b4ea8dc9c8d1800b8694eeb537781092c70cae34108110b470bbc3c0/manifest.json)

## İlişkili görevlerde eski yapı yeni öğrenmeyi hızlandırdı

Özellik çifti posteriorunu aktarmak, ilişkili görevlerde az hedef örneğiyle daha iyi tahmin sağladı.

**Kanıt:** 8 hedef etiketi: pair\_transfer %88,074, fresh %73,254, random\_transfer %81,189, entropy\_transfer %88,782. Pair−fresh +14,819 puan \[%95 GA 12,317;17,493\]; pair−random +6,885 \[2,930;11,219\]; pair−entropy −0,708 \[−3,687;2,185\]. 32 etikette pair %95,789, fresh %93,896. 4608 checkpoint doğru sayısı kayıtlı tahminlerle yeniden hesaplandı; uyuşmazlık yok.

**Sınırlama:** 128 sentetik dünya: 32 seed × 2 ilişkili/ilişkisiz durum × 2 bilinen bağımsız gürültü oranı \(%5/%20\). Hazır iki özellikli Boole kural ailesi, açık görev sınırları. Kaynak 3×8 etiket; hedef tüm yöntemlerde aynı örnekler. Hedefe yalnız 28 boyutlu özellik çifti prioru aktarılır, ham kaynak örnekleri verilmez. Fresh kaynak etiket maliyetini ödemez. Eşit hedef etiketi eşit toplam maliyet değildir. Çift parite eğitim, tek parite sınav; doğal dil veya bağımsız veri kümesi değil. %95 GA 10.000 seed bloklu yüzdelik bootstrap, iki gürültü düzeyi seed içinde ortalanmış, çoklu karşılaştırma düzeltmesi yok. Aktarım ilişkisi öğreniciye açıkça verilmez ancak zorunlu aktarım varsayar; sonuçlar bu gramerle sınırlı.

**Deney:** Geleceğe Yatırım — Merakın Mirası

İlgili ham kayıt: [Manifest](../../research/experiments/orman-gelecege-yatirim/reports/e051402ca27f80b8cd7e3f8844b721af813f8823d9b1bc543894fefd61063ece/manifest.json)

## İlişkisiz görevde güçlü eski prior negatif aktarım oluşturdu

Kaynak ve hedef özellik çiftleri ayrıkken eski prioru doğrudan kullanmak yeni görevi bozdu.

**Kanıt:** 8 etiket: pair %63,416, fresh %73,975, random\_transfer %66,345; pair−fresh −10,559 puan \[%95 GA −14,722;−6,897\]; pair−random −2,930 \[−5,151;−0,916\]. 32 etiket: pair %84,900, fresh %96,167. Yarı uniform prior 8 etikette %72,668 ve 32 etikette %95,667; ilişkili dünyada 8 etiket %85,315. Bu sabit yumuşatma, öğrenilmiş görev ilişkisi kapısı değildir.

**Sınırlama:** 128 sentetik dünya: 32 seed × 2 ilişkili/ilişkisiz durum × 2 bilinen bağımsız gürültü oranı \(%5/%20\). Hazır iki özellikli Boole kural ailesi, açık görev sınırları. Kaynak 3×8 etiket; hedef tüm yöntemlerde aynı örnekler. Hedefe yalnız 28 boyutlu özellik çifti prioru aktarılır, ham kaynak örnekleri verilmez. Fresh kaynak etiket maliyetini ödemez. Eşit hedef etiketi eşit toplam maliyet değildir. Çift parite eğitim, tek parite sınav; doğal dil veya bağımsız veri kümesi değil. %95 GA 10.000 seed bloklu yüzdelik bootstrap, iki gürültü düzeyi seed içinde ortalanmış, çoklu karşılaştırma düzeltmesi yok. Aktarım ilişkisi öğreniciye açıkça verilmez ancak zorunlu aktarım varsayar; sonuçlar bu gramerle sınırlı.

**Deney:** Geleceğe Yatırım — Merakın Mirası

İlgili ham kayıt: [Manifest](../../research/experiments/orman-gelecege-yatirim/reports/e051402ca27f80b8cd7e3f8844b721af813f8823d9b1bc543894fefd61063ece/manifest.json)

## Yapıya yönelik soru seçimi rastgele seçimi geçti fakat entropiyi geçmedi

Kaynak görevlerinde ortak özellik çiftine bilgi kazancı odaklı sorgulama aktarımı rastgele sorgudan iyileştirdi; sıradan entropi seçimine karşı üstünlük gösterilmedi.

**Kanıt:** İlişkili hedefte 8 etiket: pair %88,074, entropy %88,782, random %81,189; pair−entropy −0,708 puan \[%95 GA −3,687;2,185\]. İlişkisiz hedefte pair %63,416, entropy %63,940. 32 etikette ilişkili pair %95,789, entropy %97,192. Her kaynak politikası 24 etiket kullanır; kaynak örnekleri hedefe aktarılmaz.

**Sınırlama:** 128 sentetik dünya: 32 seed × 2 ilişkili/ilişkisiz durum × 2 bilinen bağımsız gürültü oranı \(%5/%20\). Hazır iki özellikli Boole kural ailesi, açık görev sınırları. Kaynak 3×8 etiket; hedef tüm yöntemlerde aynı örnekler. Hedefe yalnız 28 boyutlu özellik çifti prioru aktarılır, ham kaynak örnekleri verilmez. Fresh kaynak etiket maliyetini ödemez. Eşit hedef etiketi eşit toplam maliyet değildir. Çift parite eğitim, tek parite sınav; doğal dil veya bağımsız veri kümesi değil. %95 GA 10.000 seed bloklu yüzdelik bootstrap, iki gürültü düzeyi seed içinde ortalanmış, çoklu karşılaştırma düzeltmesi yok. Aktarım ilişkisi öğreniciye açıkça verilmez ancak zorunlu aktarım varsayar; sonuçlar bu gramerle sınırlı.

**Deney:** Geleceğe Yatırım — Merakın Mirası

İlgili ham kayıt: [Manifest](../../research/experiments/orman-gelecege-yatirim/reports/e051402ca27f80b8cd7e3f8844b721af813f8823d9b1bc543894fefd61063ece/manifest.json)

## İlişkili bilgi 8 sorguda aktarımı iyileştirdi

İlişkili dünyalarda sabit karışım prioru ve zorunlu eski prior, aynı aktif sorgu ve kaynak kestirimi koşulunda fresh prioru geçti.

**Kanıt:** 8 sorguda fresh-active-infer %71,228; forced-active-infer %89,844; mixture-active-infer %82,349. Mixture−fresh +11,121 puan \[%95 GA +5,383;+17,151\]; forced−fresh +18,616 \[+11,499;+25,745\]; mixture−forced −7,495 \[−15,576;+0,403\]. 32 sorguda mixture %99,097, fresh %91,724; fark +7,373 \[+4,626;+10,327\].

**Sınırlama:** 128 sentetik dünya, 32 eşlenmiş seed × iki ilişki türü × iki kaynak gürültüsü rejimi; iki özellikli hazır Boole kural ailesi, görev sınırları açık. Kaynak güveni modelinde ayrık oran ızgarası biliniyor; iki kaynak koşullu bağımsız ve aynı kaynak-girdi tekrarı yok. 50/50 karışım sabit, öğrenilmiş bağlam kapısı değil. Etiket bütçesi eşit, toplam işlem maliyeti eşit değil. Tek parite test, çift parite sorgu; doğal dil değil. 10.000 seed bloklu yüzdelik bootstrap, iki rejim seed içinde ortalandı; çoklu karşılaştırma düzeltmesi yok. 6144 checkpoint doğru sayısı ham tahminlerle yeniden hesaplandı; uyuşmazlık yok.

**Deney:** Bütünleşme — Bilginin Yolculuğu

İlgili ham kayıt: [Manifest](../../research/experiments/orman-epistemik-butunlesme/reports/2fd97dd33d50fef3c714b05b8ec892bc28db7345d67dc50c566984fb51a003d8/manifest.json)

## Sabit karışım negatif aktarımı azalttı, ortadan kaldırmadı

İlişkisiz kaynakta sabit uniform/aktarılmış prior karışımı zorunlu aktarımı iyileştirdi, fakat erken öğrenmede sıfırdan öğrenmeye göre zarar devam etti.

**Kanıt:** 8 sorguda fresh-active-infer %74,194, forced %60,132, mixture %68,066. Mixture−forced +7,935 \[%95 GA +5,200;+10,815\]; mixture−fresh −6,128 \[−9,204;−2,929\]. 32 sorguda fresh %92,188, forced %60,706, mixture %90,881. Mixture−forced +30,176 \[+25,842;+34,607\]; mixture−fresh −1,306 \[−5,042;+2,307\].

**Sınırlama:** 128 sentetik dünya, 32 eşlenmiş seed × iki ilişki türü × iki kaynak gürültüsü rejimi; iki özellikli hazır Boole kural ailesi, görev sınırları açık. Kaynak güveni modelinde ayrık oran ızgarası biliniyor; iki kaynak koşullu bağımsız ve aynı kaynak-girdi tekrarı yok. 50/50 karışım sabit, öğrenilmiş bağlam kapısı değil. Etiket bütçesi eşit, toplam işlem maliyeti eşit değil. Tek parite test, çift parite sorgu; doğal dil değil. 10.000 seed bloklu yüzdelik bootstrap, iki rejim seed içinde ortalandı; çoklu karşılaştırma düzeltmesi yok. 6144 checkpoint doğru sayısı ham tahminlerle yeniden hesaplandı; uyuşmazlık yok.

**Deney:** Bütünleşme — Bilginin Yolculuğu

İlgili ham kayıt: [Manifest](../../research/experiments/orman-epistemik-butunlesme/reports/2fd97dd33d50fef3c714b05b8ec892bc28db7345d67dc50c566984fb51a003d8/manifest.json)

## Aktif sorgu faydası gözlendi, kaynak kestirimi tek başına kesin üstün değil

Sabit karışım priorunda, diğer koşullar sabitken aktif sorgu 32 etikette rastgele seçimi geçti; kaynak hata oranı kestiriminin etkisi daha belirsiz.

**Kanıt:** 32 sorguda mixture-active-infer−mixture-random-infer: ilişkili +3,979 \[%95 GA +1,208;+7,104\], ilişkisiz +8,374 \[+3,198;+13,574\]. Aynı aktif sorguda infer−fixed: ilişkili +2,478 \[−0,146;+5,322\], ilişkisiz +3,149 \[−1,477;+8,252\]. 8 sorguda infer−fixed ilişkili −4,932 \[−11,377;+0,818\]. Kaynak kestirimi için kesin üstünlük çıkarılamaz.

**Sınırlama:** 128 sentetik dünya, 32 eşlenmiş seed × iki ilişki türü × iki kaynak gürültüsü rejimi; iki özellikli hazır Boole kural ailesi, görev sınırları açık. Kaynak güveni modelinde ayrık oran ızgarası biliniyor; iki kaynak koşullu bağımsız ve aynı kaynak-girdi tekrarı yok. 50/50 karışım sabit, öğrenilmiş bağlam kapısı değil. Etiket bütçesi eşit, toplam işlem maliyeti eşit değil. Tek parite test, çift parite sorgu; doğal dil değil. 10.000 seed bloklu yüzdelik bootstrap, iki rejim seed içinde ortalandı; çoklu karşılaştırma düzeltmesi yok. 6144 checkpoint doğru sayısı ham tahminlerle yeniden hesaplandı; uyuşmazlık yok.

**Deney:** Bütünleşme — Bilginin Yolculuğu

İlgili ham kayıt: [Manifest](../../research/experiments/orman-epistemik-butunlesme/reports/2fd97dd33d50fef3c714b05b8ec892bc28db7345d67dc50c566984fb51a003d8/manifest.json)

## Yeni anlatımlarda dört alanın birlikte çıkarımı düştü

Bilinen ifade bankasında tam alan çıkarımı başarılı; yeni ifade bankasında ciddi düşüş.

**Kanıt:** Bilinen bankada 2048/2048 \(%100\), yeni bankada 420/2048 \(%20,508\) dört alanın tamamı doğru. Bit düzeyi bilinen 8192/8192, yeni 5326/8192 \(%65,015\). Aynı anlamsal durumlar iki bankada sınandı.

**Sınırlama:** 64 yapay dünya \(32 eşleştirilmiş seed × iki ilişki türü\); dört önceden tanımlı bağlam alanı, 64 açık etiketli yardımcı cümle, 16 temiz hedef etiketi. Tek yazarın şablonları, yeni anlatım bankası eğitim dışında; eşit hedef bütçesi fakat ham kontrol yardımcı etiketleri almıyor. Sabit 50/50 prior, kalibre edilmemiş ridge skorları ve bağımsız alan varsayımı. 2304 checkpoint tahmin ve güven sayıları tekrar hesaplandı. GA için 10000 eşleştirilmiş seed bootstrap; çoklu karşılaştırma düzeltmesi yok.

**Deney:** Türkçeye Köprü — Bağlamın Sınavı

İlgili ham kayıt: [Manifest](../../research/experiments/orman-turkceye-kopru/reports/76e04edea066d2020bf710593489ac57f39986947841a1c0e3ff364e3788bff6/manifest.json)

## Aktarım faydası anlatım bankasına ve ilişkinliğe bağlı

Sekiz hedef sorgusunda karışım ve sıfırdan öğrenme arasındaki eşleştirilmiş fark yeni anlatımlarda küçüldü.

**Kanıt:** shared: known\_correct +5.566 puan \[%95 GA +0.195;+13.477\], novel\_correct +0.586 puan \[%95 GA -0.293;+1.660\]; unrelated: known\_correct -5.566 puan \[%95 GA -13.477;-0.195\], novel\_correct -1.367 puan \[%95 GA -2.539;-0.293\]. 16 sorguda ilişkili learned-mixture-active bilinen %100, yeni %71,387; oracle-mixture-active her iki bankada %100. İlişkisiz oracle-mixture-active her iki bankada %81,25, fresh-active %90,625; oracle gerçek bağlamı alır, üst sınır garanti değildir.

**Sınırlama:** 64 yapay dünya \(32 eşleştirilmiş seed × iki ilişki türü\); dört önceden tanımlı bağlam alanı, 64 açık etiketli yardımcı cümle, 16 temiz hedef etiketi. Tek yazarın şablonları, yeni anlatım bankası eğitim dışında; eşit hedef bütçesi fakat ham kontrol yardımcı etiketleri almıyor. Sabit 50/50 prior, kalibre edilmemiş ridge skorları ve bağımsız alan varsayımı. 2304 checkpoint tahmin ve güven sayıları tekrar hesaplandı. GA için 10000 eşleştirilmiş seed bootstrap; çoklu karşılaştırma düzeltmesi yok.

**Deney:** Türkçeye Köprü — Bağlamın Sınavı

İlgili ham kayıt: [Manifest](../../research/experiments/orman-turkceye-kopru/reports/76e04edea066d2020bf710593489ac57f39986947841a1c0e3ff364e3788bff6/manifest.json)

## İlişkisiz bilgiyi zorunlu kullanmak bilinen ifadelerde bile zarar verdi

Dil çıkarımı iyi olsa bile ilgisiz prior zarar verebilir; sabit karışım zararı azaltır fakat tamamen çözmez.

**Kanıt:** İlişkisiz 16 sorguda learned-forced-active bilinen %20,410, novel %54,004; mixture-active bilinen %81,25, novel %70,898; fresh-active bilinen %84,961, novel %71,289. Karışım−fresh bilinen -3.711 puan \[%95 GA -10.547;+0.000\].

**Sınırlama:** 64 yapay dünya \(32 eşleştirilmiş seed × iki ilişki türü\); dört önceden tanımlı bağlam alanı, 64 açık etiketli yardımcı cümle, 16 temiz hedef etiketi. Tek yazarın şablonları, yeni anlatım bankası eğitim dışında; eşit hedef bütçesi fakat ham kontrol yardımcı etiketleri almıyor. Sabit 50/50 prior, kalibre edilmemiş ridge skorları ve bağımsız alan varsayımı. 2304 checkpoint tahmin ve güven sayıları tekrar hesaplandı. GA için 10000 eşleştirilmiş seed bootstrap; çoklu karşılaştırma düzeltmesi yok.

**Deney:** Türkçeye Köprü — Bağlamın Sınavı

İlgili ham kayıt: [Manifest](../../research/experiments/orman-turkceye-kopru/reports/76e04edea066d2020bf710593489ac57f39986947841a1c0e3ff364e3788bff6/manifest.json)

## Az etiketle aynı yeni ifade bankasında güçlü uyum

Yeni bankadan geribildirim eski bankadan aynı sayıda etiketten daha faydalı oldu.

**Kanıt:** Önceden belirlenen 8 etiketli clause-novel vs clause-known: 1114/2048 \(%54,395\) vs 489/2048 \(%23,877\); +30,518 puan \[%95 GA +27,002;+34,033\]. 16 etiket: 1952/2048 \(%95,313\) vs 488/2048 \(%23,828\); +71,484 puan \[%95 GA +69,189;+73,730\].

**Sınırlama:** 64 tohum; tek yazarın üç kontrollü ifade bankası; dört önceden tanımlı alan; 64 kaynak cümle etiketi ve en fazla 16 ek tam cümle etiketi. Kaynak bankada bütün anlamsal durumlar mevcut, ek eğitim ve test durumları ayrık. Yeni bankanın aynı parçaları ek eğitim ve testte kullanılabilir. Üçüncü banka eğitim dışında, ancak sözcük örtüşmesi mümkün. Noktaya göre parçalama, kelime tokenları ve çapraz parça n-gramlarının kaldırılması birlikte değiştiği için tek başına bölütleme etkisi ölçülmedi. 5760 ölçüm tahminlerden yeniden hesaplandı. Tohum bazında eşleştirilmiş 10000 bootstrap, yüzdelik %95 GA; çoklu karşılaştırma düzeltmesi yok. Bağımsız doğal dil korpusu ve dilbilimci doğrulaması yok.

**Deney:** Yeni Anlatımı Öğren

İlgili ham kayıt: [Manifest](../../research/experiments/orman-yeni-anlatim/reports/1d8b7db2cf7c4c591d1b874243da9bafd9d08cda1bfde49e0e8c3cfc46c82431/manifest.json)

## Yeni ifade bankasına uyum üçüncü bankaya taşınmadı

Öğretilmemiş ifadelerde güçlü aktarım gösterilemedi.

**Kanıt:** Clause-novel üçüncü bankada 0 etikette 473/2048 \(%23,096\), 16 etikette 480/2048 \(%23,438\). 16 etiketli clause-known 474/2048 \(%23,145\); eşleştirilmiş fark +0,293 puan \[%95 GA -1,904;+2,490\]. 8 etikette fark -2,100 puan \[%95 GA -4,199;-0,048\]; ikincil ölçüm.

**Sınırlama:** 64 tohum; tek yazarın üç kontrollü ifade bankası; dört önceden tanımlı alan; 64 kaynak cümle etiketi ve en fazla 16 ek tam cümle etiketi. Kaynak bankada bütün anlamsal durumlar mevcut, ek eğitim ve test durumları ayrık. Yeni bankanın aynı parçaları ek eğitim ve testte kullanılabilir. Üçüncü banka eğitim dışında, ancak sözcük örtüşmesi mümkün. Noktaya göre parçalama, kelime tokenları ve çapraz parça n-gramlarının kaldırılması birlikte değiştiği için tek başına bölütleme etkisi ölçülmedi. 5760 ölçüm tahminlerden yeniden hesaplandı. Tohum bazında eşleştirilmiş 10000 bootstrap, yüzdelik %95 GA; çoklu karşılaştırma düzeltmesi yok. Bağımsız doğal dil korpusu ve dilbilimci doğrulaması yok.

**Deney:** Yeni Anlatımı Öğren

İlgili ham kayıt: [Manifest](../../research/experiments/orman-yeni-anlatim/reports/1d8b7db2cf7c4c591d1b874243da9bafd9d08cda1bfde49e0e8c3cfc46c82431/manifest.json)

## Bilinen bankada gözlenen tavan başarı korundu

Test edilen ridge yöntemlerinde ek eğitimle bilinen bankanın doğruluğu düşmedi.

**Kanıt:** 6 yöntem × 5 bütçe × 64 seed × 32 bilinen test cümlesinde her koşul %100 \(61440/61440 toplam tahmin; tekrarlı ölçümler bağımsız değildir\). 16 yeni etikette clause-novel ile whole-novel yeni banka farkı +1,416 puan \[%95 GA +0,488;+2,393\]; fark temsil paketine aittir, tek başına cümle parçalamaya değil.

**Sınırlama:** 64 tohum; tek yazarın üç kontrollü ifade bankası; dört önceden tanımlı alan; 64 kaynak cümle etiketi ve en fazla 16 ek tam cümle etiketi. Kaynak bankada bütün anlamsal durumlar mevcut, ek eğitim ve test durumları ayrık. Yeni bankanın aynı parçaları ek eğitim ve testte kullanılabilir. Üçüncü banka eğitim dışında, ancak sözcük örtüşmesi mümkün. Noktaya göre parçalama, kelime tokenları ve çapraz parça n-gramlarının kaldırılması birlikte değiştiği için tek başına bölütleme etkisi ölçülmedi. 5760 ölçüm tahminlerden yeniden hesaplandı. Tohum bazında eşleştirilmiş 10000 bootstrap, yüzdelik %95 GA; çoklu karşılaştırma düzeltmesi yok. Bağımsız doğal dil korpusu ve dilbilimci doğrulaması yok.

**Deney:** Yeni Anlatımı Öğren

İlgili ham kayıt: [Manifest](../../research/experiments/orman-yeni-anlatim/reports/1d8b7db2cf7c4c591d1b874243da9bafd9d08cda1bfde49e0e8c3cfc46c82431/manifest.json)

## Karşıt fark denklemleri hedef bankada fayda sağladı

Aynı karşıt örneklerde fark denklemi eklenmesi hedef ifadelerde daha yüksek doğruluk verdi. Eşleştirme ile serbest örnekleme arasındaki fark ise kesin değil.

**Kanıt:** 8 çift \(16 etiket\): paired-contrast 1384/2048 \(%67,58\), paired-ordinary 1233/2048 \(%60,21\); +7,373 puan \[%95 GA +4,932;+9,961\]. Free-contrast 1253/2048 \(%61,18\); paired-contrast farkı +6,396 puan \[−0,781;+13,623\]. İkincil sonuçlar.

**Sınırlama:** 32 bağımsız başlangıç × iki ifade bankası yönü; 64 kaynak cümle, aynı sayıda hedef etiket, hazır dört anlamsal alan ve nokta tabanlı parçalama. Hedef durumlar ek eğitimden ayrık; üçüncü bankanın ifadeleri ek eğitimde yok. Tek yazarın kontrollü ifade bankaları, bağımsız doğal korpus veya dilbilimci denetimi yok. 10.000 tohum-kümeli eşleştirilmiş bootstrap; iki yön aynı kümede; %95 yüzdelik aralıklar, çoklu karşılaştırma düzeltmesi yok. Sonuçlar yalnızca bu temsil ve veri düzenine aittir.

**Deney:** Anlamın Çapaları

İlgili ham kayıt: [Manifest](../../research/experiments/orman-anlamin-capalari/reports/4fc347f29e8da9cdbb06fa4f3a82efc75fc795d066f45e51e8c102c8dfb6b818/manifest.json)

## Karşıt örnekler görülmemiş ifade bankasına aktarımı çözmedi

Önceden belirlenen birincil karşılaştırmada karşıt çiftler serbest çiftlere üstünlük göstermedi; başlangıca göre aktarım geriledi.

**Kanıt:** 8 çiftte görülmemiş banka: paired-contrast 352/2048 \(%17,188\), free-contrast 346/2048 \(%16,895\); +0,293 puan \[%95 GA −1,270;+1,953\]. Paired-contrast başlangıcı 548/2048 \(%26,758\); fark −9,570 puan \[−12,402;−6,885\]. Bu ikinci fark eğitim öncesi/sonrası kıyasıdır.

**Sınırlama:** 32 bağımsız başlangıç × iki ifade bankası yönü; 64 kaynak cümle, aynı sayıda hedef etiket, hazır dört anlamsal alan ve nokta tabanlı parçalama. Hedef durumlar ek eğitimden ayrık; üçüncü bankanın ifadeleri ek eğitimde yok. Tek yazarın kontrollü ifade bankaları, bağımsız doğal korpus veya dilbilimci denetimi yok. 10.000 tohum-kümeli eşleştirilmiş bootstrap; iki yön aynı kümede; %95 yüzdelik aralıklar, çoklu karşılaştırma düzeltmesi yok. Sonuçlar yalnızca bu temsil ve veri düzenine aittir.

**Deney:** Anlamın Çapaları

İlgili ham kayıt: [Manifest](../../research/experiments/orman-anlamin-capalari/reports/4fc347f29e8da9cdbb06fa4f3a82efc75fc795d066f45e51e8c102c8dfb6b818/manifest.json)

## Bilinen ifade bankasındaki doğruluk korundu

Karşıt ve sıradan öğrenme kolları eski ifade bankasında tavan başarısını korudu; bu farklı bir dünyada unutmama garantisi değildir.

**Kanıt:** 64 dünya × 4 yöntem × 5 bütçe × 32 bilinen test cümlesi: 40.960/40.960 tam bağlam doğru. Aynı bankaya ait tekrarlı tahminler bağımsız gözlemler değildir. 8 çiftte paired-contrast hedef 1384/2048, başlangıç 501/2048; öğrenilmeyen banka ise 352/2048.

**Sınırlama:** 32 bağımsız başlangıç × iki ifade bankası yönü; 64 kaynak cümle, aynı sayıda hedef etiket, hazır dört anlamsal alan ve nokta tabanlı parçalama. Hedef durumlar ek eğitimden ayrık; üçüncü bankanın ifadeleri ek eğitimde yok. Tek yazarın kontrollü ifade bankaları, bağımsız doğal korpus veya dilbilimci denetimi yok. 10.000 tohum-kümeli eşleştirilmiş bootstrap; iki yön aynı kümede; %95 yüzdelik aralıklar, çoklu karşılaştırma düzeltmesi yok. Sonuçlar yalnızca bu temsil ve veri düzenine aittir.

**Deney:** Anlamın Çapaları

İlgili ham kayıt: [Manifest](../../research/experiments/orman-anlamin-capalari/reports/4fc347f29e8da9cdbb06fa4f3a82efc75fc795d066f45e51e8c102c8dfb6b818/manifest.json)

## Ayırt edici gözlem yeni komut birleşimlerini daha hızlı öğretti

Aktif soru seçimi aynı gözlem sayısıyla görülmemiş kelime çiftlerinde pasif seçimden daha başarılı oldu.

**Kanıt:** 8 gözlem, noisy-stable: aktif 6041/6144 \(%98,32\), pasif 4733/6144 \(%77,03\). Dört koşulda tohum başına eşleştirilmiş ortalama fark +20,272 puan; 10.000 tohum-kümeli bootstrap %95 yüzdelik GA \[+16,593;+24,121\], düzeltmesiz. 40.704 ana ölçüm kaydının tahmin sayıları yeniden hesaplandığında tutarsızlık 0.

**Sınırlama:** 64 bağımsız tohum × dört ilişkili koşul; 256 tamamlanmış dünya. İki kelime grubu, sınırları ve 6 olası işlem türü hazır; kelimeler yapay, eşleme rastgele. Gözlem gürültüsü uniform replacement, oranı verilmiş. Eğitimde yalnız 0–2 başlangıç seviyeleri ve 12/16 kelime çifti. Doğal Türkçe veya kendiliğinden hipotez icadı kanıtı değil. Aday havuzu ve kural ailesi verilmiş, aktif yöntemin işlem maliyeti daha yüksek. Koşullar ortak tohumları kullanır; bağımsız 256 tohum değildir.

**Deney:** Gündüz Vardiyası · Anlamın Dayanağı

İlgili ham kayıt: [Manifest](../../research/experiments/orman-gunduz-vardiyasi-anlam/reports/e666cb45c3d1fe17f378dc77c4a22856e669535aa4d290bc29634ccd5dbf5f35/manifest.json)

## Gözlemden çıkarılan işlemler verilen sıra kuralıyla birleştirilebildi

Tek komut gözlemlerinden çıkarılan sözlük, iki komutlu sınavlarda kullanıldı; sıralama değiştiğinde başarının ciddi biçimde düştüğü görüldü.

**Kanıt:** 24 aktif gözlemden sonra sıra duyarlı 2688 sınavın doğru sıralı uygulamasında 2581/2688 \(%96,02\), ters sıralı kontrolde 78/2688 \(%2,90\). Sayılar kayıtlı tahminler üzerinden doğrulandı.

**Sınırlama:** 64 bağımsız tohum × dört ilişkili koşul; 256 tamamlanmış dünya. İki kelime grubu, sınırları ve 6 olası işlem türü hazır; kelimeler yapay, eşleme rastgele. Gözlem gürültüsü uniform replacement, oranı verilmiş. Eğitimde yalnız 0–2 başlangıç seviyeleri ve 12/16 kelime çifti. Doğal Türkçe veya kendiliğinden hipotez icadı kanıtı değil. Kompozisyon grameri \(verilen sırada yürüt\) hazırdır; model bu grameri keşfetmedi. Testler aynı dünyalarda bağımlıdır; havuzlanmış oranlar betimleyici.

**Deney:** Gündüz Vardiyası · Anlamın Dayanağı

İlgili ham kayıt: [Manifest](../../research/experiments/orman-gunduz-vardiyasi-anlam/reports/e666cb45c3d1fe17f378dc77c4a22856e669535aa4d290bc29634ccd5dbf5f35/manifest.json)

## Görülmeyen durumdaki kural hatası daha fazla düşük-durum gözlemiyle kapanmadı

Hazır kural ailesi dışında olup eğitimde görülen seviyelerde aynı davranan bir işlem, yeni başlangıç durumlarına hatalı taşındı.

**Kanıt:** Outside-change aktif, görülmemiş çiftler 24 gözlemde 6144/6144; yeni başlangıç durumu sınavı 4182/4608 \(%90,76\). 8 gözlemde 4146/4608 \(%89,97\). Son tüm testlerde güven eşiği ≥0,8 olan 10752/10752 tahminin yalnız 10326’sı doğru \(%96,04\).

**Sınırlama:** 64 bağımsız tohum × dört ilişkili koşul; 256 tamamlanmış dünya. İki kelime grubu, sınırları ve 6 olası işlem türü hazır; kelimeler yapay, eşleme rastgele. Gözlem gürültüsü uniform replacement, oranı verilmiş. Eğitimde yalnız 0–2 başlangıç seviyeleri ve 12/16 kelime çifti. Doğal Türkçe veya kendiliğinden hipotez icadı kanıtı değil. Dış kural eğitim seviyelerinde içerideki bir kuralla ayırt edilemez. Bu koşulda daha fazla aynı tür gözlem kesin çözüm sağlamaz; güven skorları model uzayıyla sınırlıdır. Yeni başlangıç durumu sınavı tüm durum vektörünü değerlendirir, sadece etkilenen cihazın 3 seviyesini değil.

**Deney:** Gündüz Vardiyası · Anlamın Dayanağı

İlgili ham kayıt: [Manifest](../../research/experiments/orman-gunduz-vardiyasi-anlam/reports/e666cb45c3d1fe17f378dc77c4a22856e669535aa4d290bc29634ccd5dbf5f35/manifest.json)

## Değişen bağlamda eski bilgiye verilen ağırlığın uyarlanması küçük kazanç sağladı

Eski bilgiye sabit ağırlık vermek yerine gözlemlerle ağırlığı değiştirmek, yeni bağlamda sıfırdan öğrenmeye yakın sonuç verdi.

**Kanıt:** İki değişim koşulunda 8 yeni gözlem: adaptive 17037/21504 \(%79,23\); fresh 16947/21504 \(%78,81\); fixed-mixture 7821/21504 \(%36,37\). Tohum-kümeli eşleştirilmiş bootstrap farkı +0,419 puan \[%95 GA +0,065;+0,828\], 10.000 tekrar, çoklu karşılaştırma düzeltmesiz.

**Sınırlama:** 64 bağımsız tohum × dört ilişkili koşul; 256 tamamlanmış dünya. İki kelime grubu, sınırları ve 6 olası işlem türü hazır; kelimeler yapay, eşleme rastgele. Gözlem gürültüsü uniform replacement, oranı verilmiş. Eğitimde yalnız 0–2 başlangıç seviyeleri ve 12/16 kelime çifti. Doğal Türkçe veya kendiliğinden hipotez icadı kanıtı değil. Bağlam geçişi açıkça sağlanmış, eski posterior ayrı saklanmıştır; değişimi kendiliğinden bulma veya ağırlıklarda unutmama değildir. Adaptive, 50:50 eski/yeni önselin Bayes güncellemesidir; ayrı öğrenilmiş kapı değil. Kazanç küçüktür ve farklı dünyada teyit gerektirir.

**Deney:** Gündüz Vardiyası · Anlamın Dayanağı

İlgili ham kayıt: [Manifest](../../research/experiments/orman-gunduz-vardiyasi-anlam/reports/e666cb45c3d1fe17f378dc77c4a22856e669535aa4d290bc29634ccd5dbf5f35/manifest.json)

## Geniş hipotez uzayı aile dışındaki işlemleri öğrenmeyi sağladı

Hazır aileye kapanan öğrenici dış kuralı tam olarak üretemedi; karışım önselli geniş tablo araması bu sınırı büyük ölçüde aştı.

**Kanıt:** İki outside koşulu, bütçe 24: mix-eig 753/768 \(%98,05\), family-active 512/768 \(%66,67\). Eşleştirilmiş tohum-kümeli bootstrap 10.000, yüzde puan fark +31,38; %95 GA \[30,21;32,42\], düzeltmesiz. Tam eşleme sınavı gözlenmiş hücreleri de içerir.

**Sınırlama:** 64 bağımsız tohum × dört ilişkili koşul. Dört durum, altı kelime, altı hazır aile kuralı ve 256 tam tablo adayı verilmiştir. Rol/durum indisleri açık, kompozisyon sırası hazır. Gürültü uniform replacement ve aday oranlar verilmiş. Eşit gözlem maliyeti, farklı sorgu sayısı ve işlem maliyeti. Doğal Türkçe veya kendiliğinden kural icadı kanıtı değil. 8.960 kontrol noktasında tahmin, gözlem, maliyet ve metrikler kaynak paket validate fonksiyonuyla tekrar hesaplandı.

**Deney:** Ayırt Edici Deney

İlgili ham kayıt: [Manifest](../../research/experiments/orman-ayirt-edici-deney/reports/d575c52aee4ca52dd45933ed4b8924d7136963c52b9fdf7b41a331eb0a6ba932/manifest.json)

## Ayırt edici duruma erişim, gizli istisnaları öğrenmede belirleyici

İlk üç durum aynı sonucu verdiğinde dördüncü durumu sorgulama imkanı olmayan öğrenici yeni istisnayı çözemez.

**Kanıt:** Outside-hidden bütçe 16: mix-eig dördüncü durum 362/384 \(%94,27\), mix-eig-limited 256/384 \(%66,67\). Tohum-kümeli bootstrap 10.000, fark +27,60 puan, %95 GA \[25,26;29,69\]. Bütçe 24 kısıtlı kolda güven ≥0,9 olan 1536 tahminin 1408’i doğru \(%91,67\); erişimli kolda 1510/1511 \(%99,93\).

**Sınırlama:** 64 bağımsız tohum × dört ilişkili koşul. Dört durum, altı kelime, altı hazır aile kuralı ve 256 tam tablo adayı verilmiştir. Rol/durum indisleri açık, kompozisyon sırası hazır. Gürültü uniform replacement ve aday oranlar verilmiş. Eşit gözlem maliyeti, farklı sorgu sayısı ve işlem maliyeti. Doğal Türkçe veya kendiliğinden kural icadı kanıtı değil. 8.960 kontrol noktasında tahmin, gözlem, maliyet ve metrikler kaynak paket validate fonksiyonuyla tekrar hesaplandı. Kısıtlı kolda 3. indeks hiç sorgulanamaz; güven seçimi farklı kapsama sahiptir.

**Deney:** Ayırt Edici Deney

İlgili ham kayıt: [Manifest](../../research/experiments/orman-ayirt-edici-deney/reports/d575c52aee4ca52dd45933ed4b8924d7136963c52b9fdf7b41a331eb0a6ba932/manifest.json)

## Eşit maliyette kural bilgisine yönelik aktif sorgu erken öğrenmeyi hızlandırdı

Tahmin entropisinin ötesinde kural hakkında bilgi kazancını gözeten seçim, rastgele sorguya göre erken bütçede daha başarılı.

**Kanıt:** Dört koşul bütçe 8: mix-eig 1303/1536 \(%84,83\), mix-passive 1162/1536 \(%75,65\); +9,18 puan, 10.000 eşleştirilmiş tohum-kümeli bootstrap %95 GA \[7,10;11,20\]. Entropi kontrolü 1273/1536 \(%82,88\). Entropiye üstünlük için ayrı birincil test yok.

**Sınırlama:** 64 bağımsız tohum × dört ilişkili koşul. Dört durum, altı kelime, altı hazır aile kuralı ve 256 tam tablo adayı verilmiştir. Rol/durum indisleri açık, kompozisyon sırası hazır. Gürültü uniform replacement ve aday oranlar verilmiş. Eşit gözlem maliyeti, farklı sorgu sayısı ve işlem maliyeti. Doğal Türkçe veya kendiliğinden kural icadı kanıtı değil. 8.960 kontrol noktasında tahmin, gözlem, maliyet ve metrikler kaynak paket validate fonksiyonuyla tekrar hesaplandı. Karşılıklı bilgi, belirtilmiş gürültü modelinde eşleme hakkındaki bilgiyi hedefler. Sonuç aynı üreticinin dört koşuluna aittir.

**Deney:** Ayırt Edici Deney

İlgili ham kayıt: [Manifest](../../research/experiments/orman-ayirt-edici-deney/reports/d575c52aee4ca52dd45933ed4b8924d7136963c52b9fdf7b41a331eb0a6ba932/manifest.json)

## Kademeli ifade genişletme karmaşık kurallara aktarımı artırdı

Gözlem çelişkisiyle derece sınırını genişleten aktif öğrenici, küçük bankaya sınırlı aktif öğreniciyi geçti.

**Kanıt:** Quadratic+cubic, bütçe 16: staged-active 8131/8192 \(%99,26\), fixed-small 6088/8192 \(%74,32\), fark +24,94 puan; eşleştirilmiş tohum bootstrap %95 GA \[22,72;27,09\]. Bütçe 8 staged-active/staged-random +3,92 puan \[%1,01;6,89\]. Temiz üç dünyada bütçe 16 staged-active/full-active -0,43 puan \[-0,87;-0,11\].

**Sınırlama:** 64 bağımsız tohum, beş eşleştirilmiş senaryo. Yedi hazır ikili özellik; AND/XOR, en fazla iki monom ve derece 1–3 grameri verilmiş. 64 sorgulanabilir ve 64 ayrık test girdisi. Eşit sorgu bütçesi, farklı hesaplama/bellek maliyetleri. Temiz etiketlerde likelihood 0,02, gürültülü koşulda bilinen 0,12; gizli rastgele koşulda yanlış belirtilmiş model. Doğal Türkçe veya yeni ilkel işlem icadı kanıtı değil. 9.600 kontrol noktasında sorgu ayrımı, yanıtlar ve kayıtlı olasılıklardan doğru, tam ve seçilmiş tahmin sayıları yeniden denetlendi. Tohum-kümeli 10.000 bootstrap aralıkları çoklu karşılaştırma için düzeltilmemiştir.

**Deney:** Kuralın Doğuşu

İlgili ham kayıt: [Manifest](../../research/experiments/orman-kuralin-dogusu/reports/cd60807a83cc3ff4793876c282d72994f2485704d302163f444424e3a4563c11/manifest.json)

## Gürültü altında çelişkiyle genişleme gecikebiliyor

Gürültülü karmaşık kuralda baştan geniş aktif banka, kademeli genişlemeyi belirgin biçimde geçti; gürültü çelişkinin yorumunu zorlaştırıyor.

**Kanıt:** Cubic-noisy 32 sorguda staged-active 3474/4096 \(%84,81\), full-active 4019/4096 \(%98,12\); eksiksiz 7/64 ve 54/64. Kademeli yöntemde 53/64 dünya genişledi. Bu betimleyici karşılaştırma, genişleme eşiğinin tek başına neden olduğunu kanıtlamaz.

**Sınırlama:** 64 bağımsız tohum, beş eşleştirilmiş senaryo. Yedi hazır ikili özellik; AND/XOR, en fazla iki monom ve derece 1–3 grameri verilmiş. 64 sorgulanabilir ve 64 ayrık test girdisi. Eşit sorgu bütçesi, farklı hesaplama/bellek maliyetleri. Temiz etiketlerde likelihood 0,02, gürültülü koşulda bilinen 0,12; gizli rastgele koşulda yanlış belirtilmiş model. Doğal Türkçe veya yeni ilkel işlem icadı kanıtı değil. 9.600 kontrol noktasında sorgu ayrımı, yanıtlar ve kayıtlı olasılıklardan doğru, tam ve seçilmiş tahmin sayıları yeniden denetlendi. Tohum-kümeli 10.000 bootstrap aralıkları çoklu karşılaştırma için düzeltilmemiştir. Gürültülü genişleme eşiği binom kuyruk sezgisidir, adaptif minimum hata nedeniyle kalibre edilmiş test değildir.

**Deney:** Kuralın Doğuşu

İlgili ham kayıt: [Manifest](../../research/experiments/orman-kuralin-dogusu/reports/cd60807a83cc3ff4793876c282d72994f2485704d302163f444424e3a4563c11/manifest.json)

## Öğrenilemez cevaplarda kural araması aşırı güven üretti

Rastgele gözlemlerde genişletilen kural bankası güvenilir bilgi bulmuş gibi davranabiliyor.

**Kanıt:** Hidden-random, 32 sorgu, staged-active: 2014/4096 doğru \(%49,17\). Güven &gt;=0,9 olan 3591/4096 \(%87,67\) tahminin 1779’u doğru, 1812’si yanlış \(%50,46 hata\). 64/64 dünya genişledi; eksiksiz sınav 0/64.

**Sınırlama:** 64 bağımsız tohum, beş eşleştirilmiş senaryo. Yedi hazır ikili özellik; AND/XOR, en fazla iki monom ve derece 1–3 grameri verilmiş. 64 sorgulanabilir ve 64 ayrık test girdisi. Eşit sorgu bütçesi, farklı hesaplama/bellek maliyetleri. Temiz etiketlerde likelihood 0,02, gürültülü koşulda bilinen 0,12; gizli rastgele koşulda yanlış belirtilmiş model. Doğal Türkçe veya yeni ilkel işlem icadı kanıtı değil. 9.600 kontrol noktasında sorgu ayrımı, yanıtlar ve kayıtlı olasılıklardan doğru, tam ve seçilmiş tahmin sayıları yeniden denetlendi. Tohum-kümeli 10.000 bootstrap aralıkları çoklu karşılaştırma için düzeltilmemiştir. Gizli test bitleri bağımsız adil rastgele. Bu modelde açık abstain eylemi yok, yalnız eşik tanısı; rastgeleliği tanıyabilen alternatif hipotez mevcut değil.

**Deney:** Kuralın Doğuşu

İlgili ham kayıt: [Manifest](../../research/experiments/orman-kuralin-dogusu/reports/cd60807a83cc3ff4793876c282d72994f2485704d302163f444424e3a4563c11/manifest.json)

## Rastgelelik alternatifleri aşırı güveni bastırdı

Sabit ve her gözlemde değişen rastgelelik hipotezleri eklenince yüksek güvenli yanlış cevaplar ortadan kalktı; temiz kural kapsamı korundu.

**Kanıt:** 64 gözlem sonunda stable-random closed 1647/2048 seçili, 804 doğru \(%51,18 seçili hata\); repeat-aware 0/2048 seçili. Fresh-random closed 1366/2048 seçili, 692 doğru \(%49,34 seçili hata\); repeat-aware 0/2048 seçili. Clean iki yöntem de 2048/2048 doğru ve seçili. Sıfır kapsamda koşullu hata tanımsızdır.

**Sınırlama:** 64 eşleştirilmiş tohum, altı yapay senaryo; 32 eğitim ve 32 ayrık test girdisi; 64 gözlem, her eğitim girdisine iki gözlem. Hazır AND/XOR banka ve simetrik gürültü ızgarası; bağımsız rastgele test bitleri. Seçim eşiği 0,9; kalibrasyon garantisi yok. Farklı banka büyüklükleri/hesaplama maliyetleri. 9.600 kontrol noktasının kayıtlı tahminleri, olasılıkları, cevapları ve ayrımları önceki Lab doğrulayıcısıyla yeniden kontrol edildi; posteriorlar bağımsız yeniden eğitilmedi. Doğal Türkçe kanıtı değil.

**Deney:** Bilginin Sınırı

İlgili ham kayıt: [Manifest](../../research/experiments/orman-bilginin-siniri/reports/881eb3fe676d2f948790bd7e16d72efa1e9b1ff4c15f50f3eba86e2f2a3ab42e/manifest.json)

## Temkinli öğrenici gürültülü kurallarda kapsam kaybediyor

Rastgelelik alternatifleri gerçek kuralın var olduğu gürültülü dünyada da reddetmeye yol açtı.

**Kanıt:** Noisy closed 1892/2048 doğru, 1795 seçili, 1753 seçili doğru; repeat-aware 1872/2048 doğru, 693 seçili ve tamamı doğru. Kapsam %87,65→%33,84; seçili hata %2,34→%0. Exceptions repeat-aware 1425/2048 doğru, 64 seçili, 45 doğru \(%29,69 seçili hata\).

**Sınırlama:** 64 eşleştirilmiş tohum, altı yapay senaryo; 32 eğitim ve 32 ayrık test girdisi; 64 gözlem, her eğitim girdisine iki gözlem. Hazır AND/XOR banka ve simetrik gürültü ızgarası; bağımsız rastgele test bitleri. Seçim eşiği 0,9; kalibrasyon garantisi yok. Farklı banka büyüklükleri/hesaplama maliyetleri. 9.600 kontrol noktasının kayıtlı tahminleri, olasılıkları, cevapları ve ayrımları önceki Lab doğrulayıcısıyla yeniden kontrol edildi; posteriorlar bağımsız yeniden eğitilmedi. Doğal Türkçe kanıtı değil. İstisna dünyasında ayrı istisna modeli yoktur, sabit açıklanamayan sınıf bir operasyonel tanıdır.

**Deney:** Bilginin Sınırı

İlgili ham kayıt: [Manifest](../../research/experiments/orman-bilginin-siniri/reports/881eb3fe676d2f948790bd7e16d72efa1e9b1ff4c15f50f3eba86e2f2a3ab42e/manifest.json)

## Erken tekrarlar rastgele cevap türünü ayırmaya yardım etti

Aynı bütçede tekrarları erken görmek taze rastgeleliği daha erken teşhis etti.

**Kanıt:** Fresh-random 16 gözlemde repeat-aware 52/64 doğru tür, repeat-aware-late 0/64; 32 gözlemde 52/64 ve 0/64. 64 gözlemde ikisi 55/64. Stable-random 16 gözlemde 50/64 ve 47/64, 32 gözlemde 61/64 ve 57/64, sonunda 64/64.

**Sınırlama:** 64 eşleştirilmiş tohum, altı yapay senaryo; 32 eğitim ve 32 ayrık test girdisi; 64 gözlem, her eğitim girdisine iki gözlem. Hazır AND/XOR banka ve simetrik gürültü ızgarası; bağımsız rastgele test bitleri. Seçim eşiği 0,9; kalibrasyon garantisi yok. Farklı banka büyüklükleri/hesaplama maliyetleri. 9.600 kontrol noktasının kayıtlı tahminleri, olasılıkları, cevapları ve ayrımları önceki Lab doğrulayıcısıyla yeniden kontrol edildi; posteriorlar bağımsız yeniden eğitilmedi. Doğal Türkçe kanıtı değil. Sıralama sabit; adaptif merak veya bağımsız kaynak seçimi sınanmadı. Betimleyici eşleştirilmiş karşılaştırma.

**Deney:** Bilginin Sınırı

İlgili ham kayıt: [Manifest](../../research/experiments/orman-bilginin-siniri/reports/881eb3fe676d2f948790bd7e16d72efa1e9b1ff4c15f50f3eba86e2f2a3ab42e/manifest.json)

## Doğru kural ailesini genişletmek açıklanamayan bilgiyi kurtardı

Derece üç kurallar eklenince dar bankanın açıklayamadığı kural dünyasında başarı arttı.

**Kanıt:** Outside repeat-aware 1693/2048 doğru \(%82,67\), 608 seçili ve 493 doğru; expanded 2042/2048 doğru \(%99,71\), 2028 seçili ve tamamı doğru. Geniş banka temiz dünyada 2048/2048 doğru; noisy 1818/2048 doğru, 677 seçili ve 676 doğru.

**Sınırlama:** 64 eşleştirilmiş tohum, altı yapay senaryo; 32 eğitim ve 32 ayrık test girdisi; 64 gözlem, her eğitim girdisine iki gözlem. Hazır AND/XOR banka ve simetrik gürültü ızgarası; bağımsız rastgele test bitleri. Seçim eşiği 0,9; kalibrasyon garantisi yok. Farklı banka büyüklükleri/hesaplama maliyetleri. 9.600 kontrol noktasının kayıtlı tahminleri, olasılıkları, cevapları ve ayrımları önceki Lab doğrulayıcısıyla yeniden kontrol edildi; posteriorlar bağımsız yeniden eğitilmedi. Doğal Türkçe kanıtı değil. Doğru kural geniş bankada önceden mevcut. Bilgi türü tanısı bankaya bağlıdır; bağımsız kural icadı değildir.

**Deney:** Bilginin Sınırı

İlgili ham kayıt: [Manifest](../../research/experiments/orman-bilginin-siniri/reports/881eb3fe676d2f948790bd7e16d72efa1e9b1ff4c15f50f3eba86e2f2a3ab42e/manifest.json)

## Geniş kural bankası koşullu yapıyı kurtardı

Derece üç kural dünyasında daha geniş bankalar dar kontrolü geçti.

**Kanıt:** Conditional-rule closed 1724/2048 doğru, expanded-null 2026/2048, global-exceptions 2031/2048, context-exceptions 2024/2048. Bağlamlı model 1977/2048 seçili ve hepsi doğru. Doğru kural geniş bankada zaten mevcut.

**Sınırlama:** 64 eşleştirilmiş tohum × 7 yapay dünya; 32 ayrık eğitim ve 32 test anahtarı; 128 ücretli gözlem. Hazır AND/XOR kural bankası, verilen bağlam biti, ayrık gürültü/istisna oranı ızgaraları. Dar closed kontrolü farklı kural bankası ve sabit gürültü kullanır; bağlamlı model daha çok hesaplama gerektirir. Seçim eşiği 0,9; kalibrasyon garantisi yok. Sıfır kapsamda seçili hata tanımsız. 8.960 kayıt, önceki Lab doğrulayıcısıyla kayıtlı olasılıklar, tahminler, cevaplar, ayrımlar ve metrikler üzerinden yeniden kontrol edildi; posteriorlar bağımsız yeniden hesaplanmadı. Doğal Türkçe kanıtı değil.

**Deney:** Kural ve İstisna

İlgili ham kayıt: [Manifest](../../research/experiments/orman-kural-ve-istisna/reports/82cec2a2a8c5f6af525ccfd7bd42fbe1febd4d24bf2e5ae54c68020dcc6f82e1/manifest.json)

## Rastgele dünyalarda yüksek güvenli cevaplar engellendi

Rastgelelik alternatifleri hem sabit hem taze rastgele dünyada yüksek güvenli cevapları durdurdu.

**Kanıt:** Stable-random closed 1810/2048 seçili, 938 doğru; fresh-random 1635/2048 seçili, 841 doğru. Context-exceptions her iki dünyada 0/2048 seçili. Brier sırasıyla .4584→.2527 ve .4511→.2502.

**Sınırlama:** 64 eşleştirilmiş tohum × 7 yapay dünya; 32 ayrık eğitim ve 32 test anahtarı; 128 ücretli gözlem. Hazır AND/XOR kural bankası, verilen bağlam biti, ayrık gürültü/istisna oranı ızgaraları. Dar closed kontrolü farklı kural bankası ve sabit gürültü kullanır; bağlamlı model daha çok hesaplama gerektirir. Seçim eşiği 0,9; kalibrasyon garantisi yok. Sıfır kapsamda seçili hata tanımsız. 8.960 kayıt, önceki Lab doğrulayıcısıyla kayıtlı olasılıklar, tahminler, cevaplar, ayrımlar ve metrikler üzerinden yeniden kontrol edildi; posteriorlar bağımsız yeniden hesaplanmadı. Doğal Türkçe kanıtı değil.

**Deney:** Kural ve İstisna

İlgili ham kayıt: [Manifest](../../research/experiments/orman-kural-ve-istisna/reports/82cec2a2a8c5f6af525ccfd7bd42fbe1febd4d24bf2e5ae54c68020dcc6f82e1/manifest.json)

## Bağlama bağlı istisna modeli sınırlı fayda sağladı

Aynı geniş banka ve gözlemlerle bağlamlı model, bağlama bağlı istisna dünyasında global istisna modelinden daha iyi sonuç verdi.

**Kanıt:** Context-exceptions dünyasında global-exceptions 1339/2048 gerçek çıktı doğru, 1547/2048 temel kural doğru, 26/32 seçili doğru, Brier .2238; context-exceptions 1410/2048 gerçek çıktı, 1653/2048 temel kural, 334/360 seçili doğru, Brier .1973. Fixed-exceptions dünyasında global 1445/2048, context 1410/2048 gerçek çıktı doğru. Farklar betimleyici; görülmemiş bağımsız istisnalar kesin olarak öngörülemez.

**Sınırlama:** 64 eşleştirilmiş tohum × 7 yapay dünya; 32 ayrık eğitim ve 32 test anahtarı; 128 ücretli gözlem. Hazır AND/XOR kural bankası, verilen bağlam biti, ayrık gürültü/istisna oranı ızgaraları. Dar closed kontrolü farklı kural bankası ve sabit gürültü kullanır; bağlamlı model daha çok hesaplama gerektirir. Seçim eşiği 0,9; kalibrasyon garantisi yok. Sıfır kapsamda seçili hata tanımsız. 8.960 kayıt, önceki Lab doğrulayıcısıyla kayıtlı olasılıklar, tahminler, cevaplar, ayrımlar ve metrikler üzerinden yeniden kontrol edildi; posteriorlar bağımsız yeniden hesaplanmadı. Doğal Türkçe kanıtı değil.

**Deney:** Kural ve İstisna

İlgili ham kayıt: [Manifest](../../research/experiments/orman-kural-ve-istisna/reports/82cec2a2a8c5f6af525ccfd7bd42fbe1febd4d24bf2e5ae54c68020dcc6f82e1/manifest.json)

## İstisna duyarlı model gürültülü kuralda kapsam kaybetti

Temkinli model doğru cevap verme oranını koruyamadı; kapsam ile risk ayrı ölçülmeli.

**Kanıt:** Noisy closed 2004/2048 doğru, 1952/1952 seçili doğru; context-exceptions 1936/2048 doğru, 856/856 seçili doğru. Kapsam %95,31→%41,80, seçili hata iki yöntemde %0. Fixed-exceptions context-exceptions 90/125 seçili doğru \(%72\), bağlama bağlı istisna dünyasında 334/360 \(%92,78\).

**Sınırlama:** 64 eşleştirilmiş tohum × 7 yapay dünya; 32 ayrık eğitim ve 32 test anahtarı; 128 ücretli gözlem. Hazır AND/XOR kural bankası, verilen bağlam biti, ayrık gürültü/istisna oranı ızgaraları. Dar closed kontrolü farklı kural bankası ve sabit gürültü kullanır; bağlamlı model daha çok hesaplama gerektirir. Seçim eşiği 0,9; kalibrasyon garantisi yok. Sıfır kapsamda seçili hata tanımsız. 8.960 kayıt, önceki Lab doğrulayıcısıyla kayıtlı olasılıklar, tahminler, cevaplar, ayrımlar ve metrikler üzerinden yeniden kontrol edildi; posteriorlar bağımsız yeniden hesaplanmadı. Doğal Türkçe kanıtı değil.

**Deney:** Kural ve İstisna

İlgili ham kayıt: [Manifest](../../research/experiments/orman-kural-ve-istisna/reports/82cec2a2a8c5f6af525ccfd7bd42fbe1febd4d24bf2e5ae54c68020dcc6f82e1/manifest.json)

## Erken aşamada çeşitlilik bilgi kazancını geçti

İlk gözlemlerde hedefli seçim çok erken tekrar yaptı.

**Kanıt:** 8 gözlem: breadth %66,74, transfer %62,95; 16 gözlem: breadth %75,02, transfer %70,64. -4.375 yüzde puan, %95 eşleştirilmiş tohum bootstrap aralığı \[-6.406, -2.343\]. 16 gözlemde benzersiz anahtar breadth 16, transfer 7,49. Gözlem tekrarının faydası daha sonraki aşamalarda sınanmalı.

**Sınırlama:** 224 dünya, 32 eşleştirilmiş tohum × 7 sentetik senaryo; 32 destek, 32 ayrık final anahtarı, 64 ücretli gözlem, anahtar başına en çok dört gözlem. AND/XOR bankası ve bağlam biti hazır. 4.480 kayıt önceki Lab validate işleviyle saklanan olasılıklar, yanıtlar, ayrımlar ve metrikler üzerinden yeniden hesaplandı; posteriorlar yeniden çalıştırılmadı. Beş öğrenilebilir senaryonun eşit ağırlıklı ortalaması; bootstrap 10.000 yeniden örnekleme, tohum blokları \(aynı tohumun beş senaryosu birlikte\). Eşik .9; dağılım kaymasında kalibrasyon garantisi yok. Gözlem bütçesi eşit, hesaplama eşit değil; doğal Türkçe kanıtı değil.

**Deney:** Merakın Dengesi

İlgili ham kayıt: [Manifest](../../research/experiments/orman-merakin-dengesi/reports/5373ebbaf8cb925cc63d3a41eed9fb3d386e9754b98ab59833180756792c62e8/manifest.json)

## Geç aşamada hedefli merak avantajı küçük

64 gözlem sonunda hedefli yöntem çeşitlilikten az farkla önde; üstünlüğün kesinliği sınırlı.

**Kanıt:** 64 gözlem: random %82,13; breadth %84,26; information %84,63; transfer %84,96; repeat %78,07. Transfer−breadth: +0.703 yüzde puan, %95 eşleştirilmiş tohum bootstrap aralığı \[-0.176, +1.660\]. Brier breadth .1183, transfer .1145; gürültülü dünyada %84,96 ve %87,50. Aynı gözlem bütçesi, farklı işlem maliyetleri.

**Sınırlama:** 224 dünya, 32 eşleştirilmiş tohum × 7 sentetik senaryo; 32 destek, 32 ayrık final anahtarı, 64 ücretli gözlem, anahtar başına en çok dört gözlem. AND/XOR bankası ve bağlam biti hazır. 4.480 kayıt önceki Lab validate işleviyle saklanan olasılıklar, yanıtlar, ayrımlar ve metrikler üzerinden yeniden hesaplandı; posteriorlar yeniden çalıştırılmadı. Beş öğrenilebilir senaryonun eşit ağırlıklı ortalaması; bootstrap 10.000 yeniden örnekleme, tohum blokları \(aynı tohumun beş senaryosu birlikte\). Eşik .9; dağılım kaymasında kalibrasyon garantisi yok. Gözlem bütçesi eşit, hesaplama eşit değil; doğal Türkçe kanıtı değil.

**Deney:** Merakın Dengesi

İlgili ham kayıt: [Manifest](../../research/experiments/orman-merakin-dengesi/reports/5373ebbaf8cb925cc63d3a41eed9fb3d386e9754b98ab59833180756792c62e8/manifest.json)

## Rastgele dünyalarda güvenli cevap kapsamı sıfır kaldı

Hiçbir politika rastgele final etiketlerinde yüksek güvenli cevap vermedi; istisnalarda kapsam da azaldı.

**Kanıt:** 64 gözlemde stable-random ve fresh-random: her politika 0/1024 seçili. Transfer fixed-exceptions ve context-exceptions 0/1024 seçili; noisy 56/1024 seçili, 56 doğru; clean 1016/1024 seçili, 1016 doğru; conditional 1024/1024 seçili, 1024 doğru. Sıfır kapsamda seçili doğruluk tanımsız.

**Sınırlama:** 224 dünya, 32 eşleştirilmiş tohum × 7 sentetik senaryo; 32 destek, 32 ayrık final anahtarı, 64 ücretli gözlem, anahtar başına en çok dört gözlem. AND/XOR bankası ve bağlam biti hazır. 4.480 kayıt önceki Lab validate işleviyle saklanan olasılıklar, yanıtlar, ayrımlar ve metrikler üzerinden yeniden hesaplandı; posteriorlar yeniden çalıştırılmadı. Beş öğrenilebilir senaryonun eşit ağırlıklı ortalaması; bootstrap 10.000 yeniden örnekleme, tohum blokları \(aynı tohumun beş senaryosu birlikte\). Eşik .9; dağılım kaymasında kalibrasyon garantisi yok. Gözlem bütçesi eşit, hesaplama eşit değil; doğal Türkçe kanıtı değil.

**Deney:** Merakın Dengesi

İlgili ham kayıt: [Manifest](../../research/experiments/orman-merakin-dengesi/reports/5373ebbaf8cb925cc63d3a41eed9fb3d386e9754b98ab59833180756792c62e8/manifest.json)

## Önce çeşitlilik stratejisi yeni komut dünyasında üstün değildi

Erken çeşitlilik her dünyada hedefli merakı geçmiyor; 32 gözlemde öğrenilebilir senaryolar tavan başarıya ulaştı.

**Kanıt:** Clean/noisy/persistent-error eşit ağırlıklı ortalama: 8 gözlem breadth %92.02, information %92.27, adaptive %92.02. 32 gözlem breadth %99.94, information %99.87, warm8 %99.22, adaptive %99.82. Adaptive−information: 8 gözlem −0.251 yp, %95 tohum-blok bootstrap \[−4.485,+4.118\]; 32 gözlem −0.058 yp \[−0.174,0\]. Bootstrap 10000 yeniden örnekleme; aynı tohumun üç senaryosu birlikte.

**Sınırlama:** 128 dünya, 32 eşleştirilmiş tohum × 4 senaryo, 6 politika, 4 bütçe = 3072 checkpoint. Önceki Lab validate ile tahmin/etiket, güven sayıları ve sorgu kayıtları yeniden doğrulandı; posterior yeniden çalıştırılmadı. 3 cihaz × 3 durum; rol grupları ve 4 işlem bankası verilmiş. Aynı gözlem bütçesi, farklı hesaplama. Eşik .9 tanısal, kalibrasyon garantisi yok. Sentetik sözcükler; doğal Türkçe kanıtı değil.

**Deney:** Merakın Zamanı

İlgili ham kayıt: [Manifest](../../research/experiments/orman-merakin-zamani/reports/82a498480b9574bb813dba97ff073dd23847978dae662fd057f1d1d7926185f3/manifest.json)

## Kural bankası dışında yüksek güvenli yanlışlar devam etti

Hazır işlem bankası dışında kalan dönüşüm, öğrenicinin güvenini güvenilir biçimde düşürmedi.

**Kanıt:** Unmodeled 32 tohum ×108 =3456 final. Adaptive doğru 2681/3456 \(%77.58\), seçili 3374/3456 \(%97.63\), seçili doğru 2660/3374 \(%78.84\), yüksek güvenli yanlış 714/3374 \(%21.16\). Breadth 685/3345, information 642/3177, warm8 686/3274 yüksek güvenli yanlış. Adaptive iki komut birleşiminde %62.24; bankalı durumlar %99.70.

**Sınırlama:** 128 dünya, 32 eşleştirilmiş tohum × 4 senaryo, 6 politika, 4 bütçe = 3072 checkpoint. Önceki Lab validate ile tahmin/etiket, güven sayıları ve sorgu kayıtları yeniden doğrulandı; posterior yeniden çalıştırılmadı. 3 cihaz × 3 durum; rol grupları ve 4 işlem bankası verilmiş. Aynı gözlem bütçesi, farklı hesaplama. Eşik .9 tanısal, kalibrasyon garantisi yok. Sentetik sözcükler; doğal Türkçe kanıtı değil.

**Deney:** Merakın Zamanı

İlgili ham kayıt: [Manifest](../../research/experiments/orman-merakin-zamani/reports/82a498480b9574bb813dba97ff073dd23847978dae662fd057f1d1d7926185f3/manifest.json)

## Kalıcı kaynak hatalarında erken geçiş yanlış güven üretebildi

Gürültünün tekrar eden yapısı seçim politikasını etkiliyor; geçiş için tek bir sabit kural yeterli değil.

**Kanıt:** Persistent-error 32 gözlem: breadth doğru 3450/3456, seçili 3433/3456 ve 0 yanlış; information 3443/3456, seçili 3433 ve 0 yanlış; adaptive 3437/3456, seçili 3371 ve 0 yanlış; warm8 doğru 3375/3456, seçili 3456/3456, 81 yüksek güvenli yanlış. Bu örneklemde sıfır hata gelecekte sıfır hata garantisi değil.

**Sınırlama:** 128 dünya, 32 eşleştirilmiş tohum × 4 senaryo, 6 politika, 4 bütçe = 3072 checkpoint. Önceki Lab validate ile tahmin/etiket, güven sayıları ve sorgu kayıtları yeniden doğrulandı; posterior yeniden çalıştırılmadı. 3 cihaz × 3 durum; rol grupları ve 4 işlem bankası verilmiş. Aynı gözlem bütçesi, farklı hesaplama. Eşik .9 tanısal, kalibrasyon garantisi yok. Sentetik sözcükler; doğal Türkçe kanıtı değil.

**Deney:** Merakın Zamanı

İlgili ham kayıt: [Manifest](../../research/experiments/orman-merakin-zamani/reports/82a498480b9574bb813dba97ff073dd23847978dae662fd057f1d1d7926185f3/manifest.json)

## Etiketsiz roller kontrollü komut dünyasında ayırt edildi

Rol etiketleri yerine durum geçişleri üzerinden nesne/eylem ayrımı öğrenildi.

**Kanıt:** 128 tohum × 4 senaryo, 48 gözlem. flex-active 6/6 rol doğruluğu tüm senaryolarda %100; bank-breadth ve flex-breadth de %100. Flex-active held komut çiftleri temiz %97,69, gürültülü %97,61, kalıcı hata %97,34, banka dışı %98,87. Bağımsız çiftler kontrolü sırasıyla %14,14, %14,14, %14,14, %16,84.

**Sınırlama:** Aday atamalar, üç cihaz ve üç eylem varsayımı, ternary durum ve geçersiz komut etiketi hazır; doğal sözcük rolleri keşfi değil. Rapor tamamlandı: 1760 dünya, 83840 checkpoint; 41600 saklanan tahmin grubu tekrar hesaplandı \(ara tahmin dizileri yok, bu yüzden bütün ara checkpointler yeniden hesaplanmadı\).

**Deney:** Geniş Vardiya · Öğrenmenin Mimarisi

İlgili ham kayıt: [Manifest](../../research/experiments/orman-ogrenmenin-mimarisi/reports/e307fa597ca2fcc696eccc081dee0ab3c638ac23174e0e24741396540a798509/manifest.json)

## Geniş kural uzayında aktif gözlem özellikle faydalıydı

Aktif seçimin katkısı hazır dar bankada değil, daha geniş olasılık ailesinde ölçüldü.

**Kanıt:** Final komut birleşimi doğruluğu \(flex-breadth → flex-active\): clean %93,03→97,49, noisy %89,32→97,44, persistent %82,59→97,00, outside %88,82→98,73. Dar bankalı çeşitlilik outside %70,81, clean %97,94. Her senaryo 128 tohum × 64 birleşim.

**Sınırlama:** 48 eşit destek gözlemi, 44 ek audit gözlemi her yöntem için aynı; aktif aday tarama daha pahalı. 27 ternary işlev hazır; dış banka geniş bankanın içinde. Birleşim posterior örneklemeyle yaklaşık; güven aralığı henüz hesaplanmadı.

**Deney:** Geniş Vardiya · Öğrenmenin Mimarisi

İlgili ham kayıt: [Manifest](../../research/experiments/orman-ogrenmenin-mimarisi/reports/e307fa597ca2fcc696eccc081dee0ab3c638ac23174e0e24741396540a798509/manifest.json)

## Yeni kanıtla aktarım seçmek ilgisiz bilgi zararını azalttı

Reset/rol/tüm bilgi alternatiflerini birlikte değerlendirmek, hatalı önbilginin baskısını giderebildi.

**Kanıt:** 32 yeni gözlem sonrası 256 ilgili dünyada reset %92,83, rol-only %93,26, reuse-all %72,96, gated %93,32. 256 ilgisiz dünyada reset %93,37, rol-only %32,18, reuse-all %25,31, gated %93,39. İlgili dünyada 0 gözlem reset %40,00, gated %60,17; ilgisizde gated %23,26.

**Sınırlama:** Bağlam kimliği hazır, eski model salt okunur; bu gerçek sinir ağı unutması değil. Aynı destek bütçesi, gated üç model saklar. Finalde reset üstünlüğü/farkı istatistiksel olarak gösterilmedi. İlgili/ilgisiz ayrımı rol eşlemesine dayalı, eylemler değişebilir.

**Deney:** Geniş Vardiya · Öğrenmenin Mimarisi

İlgili ham kayıt: [Manifest](../../research/experiments/orman-ogrenmenin-mimarisi/reports/e307fa597ca2fcc696eccc081dee0ab3c638ac23174e0e24741396540a798509/manifest.json)

## Kalibrasyondan sonra kaynak güveni değişince sabit güven başarısız oldu

Bir kaynağın geçmiş doğruluğu, gelecekteki doğruluğunu garanti etmez.

**Kanıt:** Her senaryo 96 tohum ×128 final, 48 hedef kaynak çağrısı ve 16 gerçek etiketli kalibrasyon. Misleading: blind %51,70, reliability %98,52, correlation %99,49. Drift: blind %52,41, diverse %53,15, reliability %48,49, correlation %41,31; oracle %100. Drift Brier correlation 0,5111, reliability 0,4171, blind 0,3779.

**Sınırlama:** Drift kalibrasyondan sonra tek değişim; doğru kural banka içinde, kopya aday çifti verilmiş. Oracle değişen gerçek hata oranı ve kopya durumunu bilir. Kaynak hata oranı sabit tahmin, zaman içi audit yok. Yeni deneyde eşit maliyetli güncel doğrulama sınanacak.

**Deney:** Geniş Vardiya · Öğrenmenin Mimarisi

İlgili ham kayıt: [Manifest](../../research/experiments/orman-ogrenmenin-mimarisi/reports/e307fa597ca2fcc696eccc081dee0ab3c638ac23174e0e24741396540a798509/manifest.json)

## Sabit temsilde Delta hızlı ağırlık ridge kontrolünü geçemedi

Delta örneksiz tahmin yapabiliyor ancak doğruluk ve sayısal hata açısından ridge daha iyi.

**Kanıt:** 864 dünya, 432 aynı/432 değişmiş görev. Aynı görev final yeni işaret doğruluğu Delta-shared %81,63 \(NMSE 0,368\), ridge-shared %96,50 \(0,024\). Değişmiş görev eski/yeni: Delta-shared %54,37/%74,50; Delta-separate %74,80/%76,03; ridge-shared %74,76/%74,22; ridge-separate %94,77/%94,70. Delta ve ridge saklanan parametrelerle destek silindikten sonra 864/864 dünyada iki tahmini korudu.

**Sınırlama:** Sabit rastgele temsiller, meta-eğitim yok, iki görev, 32+32 örnek. Ridge eğitimde destek saklar, Delta çevrimiçi günceller; zaman/bellek eşit değil. Ayrı bellek iki kat parametre ve açık görev kimliği kullanır. İşaret doğruluğu tam vektör doğruluğu değildir. Sonuç Delta ailesinin tamamını reddetmez.

**Deney:** Geniş Vardiya · Öğrenmenin Mimarisi

İlgili ham kayıt: [Manifest](../../research/experiments/orman-ogrenmenin-mimarisi/reports/e307fa597ca2fcc696eccc081dee0ab3c638ac23174e0e24741396540a798509/manifest.json)

## Değişen kaynaklar karşısında güncel güven yararlıydı

Sabit güven yerine geçmiş kanıtlarla kaynak hata oranlarını güncellemek final doğruluğunu artırdı.

**Kanıt:** 64 eşleştirilmiş tohum × 6 senaryo; 11.520 checkpointte saklanan tahminlerden doğruluk, seçici doğruluk, Brier yeniden hesaplandı. Final drift static %96,354 → recent/change/change-active %100; change-static +3,646 puan, %95 tohum bootstrap GA \[0,781;7,145\]. Staggered static %96,769 → change %100, +3,231 \[0,781;6,478\]. Tüm dünyalarda static %98,580 → change %99,929, +1,350 \[0,328;2,627\].

**Sınırlama:** Doğru kural 128 hipotezlik bankada, 16 temiz kalibrasyon ve 8 temiz audit; kopya aday çifti hazır. 64 tohum bağımsızlık birimi; 384 dünya bağımsız değil. Başlangıç 12 gözlemde change %86,331 static %88,866; erken üstünlük yok. Test gerçek Türkçe değil.

**Deney:** Kaynağın Değişen Güveni

İlgili ham kayıt: [Manifest](../../research/experiments/orman-kaynagin-degisen-guveni/reports/fe09f750aa51a372726b8b4418280bfeb3b814c7b977e91382f7e1fba0eb9deb/manifest.json)

## Hedefli denetimin ek üstünlüğü gösterilemedi

Hedefli denetim finalde hatasız olsa da pasif değişim modelinden farkı küçük ve belirsiz.

**Kanıt:** Tüm dünyalar final change %99,929, change-active %100, fark +0,071 puan, %95 tohum bootstrap GA \[0;0,212\]. Copy-switch fark +0,423 \[0;1,270\]. Hata oranı MAE change 0,1033, change-active 0,1604. Yüksek güvenli yanlış oranı change %0,071, change-active %0; kapsama %99,929 ve %100.

**Sınırlama:** Hedefli audit örnekleri seçim yanlılığı taşıyabilir, MAE rapor alanından alınmıştır; gerçek oran dizilerinin tamamı kaydedilmedi, MAE yeniden hesaplanmadı. Tavan etkisi var. Eşit temiz audit sayısı, eşit hesaplama maliyeti değil.

**Deney:** Kaynağın Değişen Güveni

İlgili ham kayıt: [Manifest](../../research/experiments/orman-kaynagin-degisen-guveni/reports/fe09f750aa51a372726b8b4418280bfeb3b814c7b977e91382f7e1fba0eb9deb/manifest.json)

## Temiz denetimle elde edilen tavan daha zor kontrol gerektiriyor

Finalde birçok yöntem aynı sonucu verdi; hatasız denetim varsayımı kaldırılmadan açık dünya güveni çıkarılamaz.

**Kanıt:** Sabit bağımsız, sabit kopya ve sabit yanıltıcı senaryolarda altı yöntemin final doğruluğu %100. Copy-switch static %98,356, cumulative %100, change %99,577; change-static GA \[-0,553;3,679\]. Rapor 384/384, 14,035 saniye.

**Sınırlama:** Denetim etiketleri hatasız ve kural bankası kapalı; gerçek kaynak bağımlılıklarını keşfetme kanıtı değil. Oracle gerçek hata oranlarını ve kopya durumunu bilir.

**Deney:** Kaynağın Değişen Güveni

İlgili ham kayıt: [Manifest](../../research/experiments/orman-kaynagin-degisen-guveni/reports/fe09f750aa51a372726b8b4418280bfeb3b814c7b977e91382f7e1fba0eb9deb/manifest.json)

## Az temiz kanıt ve kaynak bağımlılığı yanlış uzlaşmayı azalttı

Dört kesin etiketle, simetrik hata ve kopya adaylarını modelleyen yöntem yanıltıcı kaynaklarda daha başarılı.

**Kanıt:** 768 dünya \(64 eşleştirilmiş tohum × 6 senaryo × 2 anchor bütçesi\), 18.432 checkpointte tahmin, kapsama, seçici doğruluk ve Brier yeniden hesaplandı. 32 destek girdisi finalinde 4 anchor: bad-audit trust %92,75 → dependence %100; audit-copy %94,33 → %99,96 \(+5,625 puan, 10.000 tohum bootstrap %95 GA \[2,358;9,666\]\); collusion %49,38 → %98,46 \(+49,084 \[46,648;50,767\]\); adversarial %50,48 → %94,11 \(+43,622 \[39,659;47,159\]\). Collusion dependence-symmetric +5,071 \[1,122;9,368\]; audit-copy +2,905 \[0,639;5,959\].

**Sınırlama:** Gerçek kural 512 affine hipotez içinde; dört hatasız etiket, 96 kaynak cevabı, 8 potansiyel hatalı denetim. Tam kopya aday grafikleri ve simetrik önsel verildi; kısmi kopya, değişen oranlar ve açık dünya sınanmadı. Bağımsız birim tohum, 768 dünya değil.

**Deney:** Kanıtın Kanıtı

İlgili ham kayıt: [Manifest](../../research/experiments/orman-kanitin-kaniti/reports/726e29dc267758682e53954dd725e192d6c809f37aa7591ed1d334c70395d53e/manifest.json)

## Doğruluk yönü başlangıç kanıtı olmadan tanımlanamayabilir

Simetrik önsel ve ters kural eşdeğerliği, yön hakkında kesinlik iddiasını önledi.

**Kanıt:** 0 anchor koşulunda gold-only, symmetric ve dependence her senaryoda %0 yüksek güvenli kapsama, %49,95 zorunlu tahmin doğruluğu \(tie=1\), Brier 0,25; önsel ve bankanın simetrisinden kaynaklanır. Adversarial trust-audit %9,06 doğruluk, %87,28 kapsama, kapsananların %6,27 doğruluğu; optimistic %15,34 doğruluk, %54,55 kapsama, kapsananların %5,27 doğruluğu.

**Sınırlama:** Simetri tasarımın matematiksel özelliği, öğrenilen çekinme becerisi değil; kaynak doğruluk önseli ya da dış işaret eklenirse tanımlanabilirlik değişir. Oracle gerçek oran ve grafiği bilir.

**Deney:** Kanıtın Kanıtı

İlgili ham kayıt: [Manifest](../../research/experiments/orman-kanitin-kaniti/reports/726e29dc267758682e53954dd725e192d6c809f37aa7591ed1d334c70395d53e/manifest.json)

## Rastgele kaynaklar kapalı modelde yanlış güven yaratabiliyor

Dört temiz etiketle rastgele kaynaklarda bağımlılık modeli aşırı güveni azalttı ama ortadan kaldırmadı.

**Kanıt:** Random senaryosu 4 anchor finali: dependence 7179/14080 doğru \(%50,99\), 1509/14080 yüksek güvenli \(%10,72\), 855/1509 doğru \(%56,66\); 654 yüksek güvenli yanlış. Trust-audit 7018/14080 doğru, 11300/14080 kapsama \(%80,26\), 5629/11300 seçici doğruluk \(%49,81\). Dependence-trust zorunlu doğruluk farkı +1,144 puan, tohum bootstrap %95 GA \[-0,327;3,161\].

**Sınırlama:** Rastgele kaynaklar gerçek kuralın olmadığı anlamına gelmez; gerçek affine kural mevcut ama kaynaklar %50 bağımsız hata ile gözlenemiyor. Model uzayı ve hata mekanizmaları önceden verildi; açık rastgele etiket hipotezi yok.

**Deney:** Kanıtın Kanıtı

İlgili ham kayıt: [Manifest](../../research/experiments/orman-kanitin-kaniti/reports/726e29dc267758682e53954dd725e192d6c809f37aa7591ed1d334c70395d53e/manifest.json)

## Rastgele etiket alternatifi yüksek güvenli yanlışları azalttı

Modelin yapılandırılmış kuralı reddetme alternatifi, rastgele veri veya temsil dışı kurallar karşısında yanlış güveni azalttı.

**Kanıt:** 2.592 dünya, 96 eşli tohum × 9 senaryo × 3 anchor; 41.472 checkpointte tahmin, kapsama, seçici doğru ve Brier tekrar hesaplandı. 4 anchor/32 destek finalinde tüm 88 ayrık final girdisi üzerinden expanded → expanded-null yüksek güvenli yanlış: random-truth %12,62→%0 \(fark −12,618 puan, eşli 10.000 seed bootstrap %95 GA \[−16,241;−9,304\]\); random-sources %3,57→%1,23 \(−2,344 \[−3,883;−1,065\]\); quadratic-outside %8,52→%1,63 \(−6,889 \[−8,985;−4,877\]\); two-interactions %9,60→%1,96 \(−7,635 \[−10,618;−5,043\]\).

**Sınırlama:** Null önseli ve rastgele latent etiket modeli hazır verildi; posterior yüksekliği gerçek öğrenilemezliği kanıtlamaz. Temiz anchorlar oracle; kapalı aile, kısmi kopya temsil dışı. Tüm tohumlar bağımsız birimdir, dünyalar değil.

**Deney:** Kanıtın Uyumu

İlgili ham kayıt: [Manifest](../../research/experiments/orman-kanitin-uyumu/reports/0e8eb2b8917b470fa52b5aec7ffc905da30c237a4451ae222476fa80b888563a/manifest.json)

## Hazır etkileşim ailesi öğrenilebilir yeni kuralda işe yaradı

Üç ikili etkileşim ailesi eklenince o ailedeki gerçek kuralın bulunması kolaylaştı.

**Kanıt:** 4 anchor/32 destek quadratic-known: closed-null %60,77→expanded-null %98,96 zorunlu doğruluk; +38,187 puan \[35,855;40,483\] eşli 10.000 seed bootstrap. Kapsama %7,29→%88,61. Quadratic-outside expanded-null doğruluk %63,54, two-interactions %60,71. Null eklemek aynı bankada zorunlu tahmin kararını değiştirmez \(0,5 karışım\).

**Sınırlama:** Yeni işlem ailesi araştırmacı tarafından verildi, bağımsız keşif değil. Hesaplama ve önseller farklı. Doğal Türkçe yok.

**Deney:** Kanıtın Uyumu

İlgili ham kayıt: [Manifest](../../research/experiments/orman-kanitin-uyumu/reports/0e8eb2b8917b470fa52b5aec7ffc905da30c237a4451ae222476fa80b888563a/manifest.json)

## Temsil dışı kaynak bağımlılığı doğru kuralı gereksiz reddettirebiliyor

Kısmi kopya gerçek yapıyı açıklayamadığında model rastgele alternatife yöneliyor.

**Kanıt:** 4 anchor/32 destek partial-copy expanded → expanded-null zorunlu doğruluk her ikisinde %99,04; kapsama %95,89→%58,33; null posterior ortalaması %32,71; Brier 0,0084→0,0685. 8 anchor kapsama %99,49→%75,00; doğruluk %99,18. Noisy 4 anchor %99,59→%99,59, kapsama %96,71→%93,81. Clean tüm kollar %100 doğruluk ve kapsama.

**Sınırlama:** Kısmi kopya olasılığı .65, model yalnız bağımsız veya tam kopya grafiklerini içeriyor. Nedensel açıklama olarak kaynak modeli eksikliği makul fakat kısmi kopya modeli eklenerek ablation henüz yapılmadı.

**Deney:** Kanıtın Uyumu

İlgili ham kayıt: [Manifest](../../research/experiments/orman-kanitin-uyumu/reports/0e8eb2b8917b470fa52b5aec7ffc905da30c237a4451ae222476fa80b888563a/manifest.json)

## Tek etkileşimde hedefli genişleme hazır aileye üstün

Yeni tekli etkileşimleri içeren banka, dar hazır aileye göre yüksek doğruluk sağladı.

**Kanıt:** 1.280 dünya \(64 tohum ×10 senaryo ×2 anchor\), 12.800 checkpoint tahmin, seçici metrik ve Brier yeniden hesaplandı; 4 anchor/48 gözlem new-pair: fixed %68,49, all-single %99,50, beam %99,50, exhaustive %99,50. 72 ayrık test girdisi/dünya. 74,453 saniye rapor süresi.

**Sınırlama:** 21 ikili özellik ve affine temel hazır; gerçek aile dahil ediliyor. Yeni temel işlem keşfi veya doğal dil değil.

**Deney:** Kuralın Keşfi

İlgili ham kayıt: [Manifest](../../research/experiments/orman-kuralin-kesfi/reports/51733dfacd86d69540dfac9a62b8ccfbf14783b1f1c73ff848791bba51a6ecfe/manifest.json)

## Tekli kanıta dayalı kısıtlı arama ikili kuralları kaçırdı

96 grupluk hedefli arama 232 grupluk tam aramadan geride kaldı.

**Kanıt:** 4 anchor/48 gözlem: two-disjoint beam %89,21 vs exhaustive %98,96; fark −9,744 puan, 10.000 eşli seed bootstrap %95 GA \[−14,518;−5,425\]; two-shared %86,91 vs %98,59, fark −11,675 \[−16,341;−7,335\]. Gerçek grup beam kapsamı sırasıyla %76,56 ve %60,94. Partial-copy %87,28 vs %98,11.

**Sınırlama:** Tekli gruplar kanıta göre seçiliyor; aile önselleri farklı ve aynı veri seçim/uyum için kullanılıyor. Tam banka kodda paylaşıldığı için hesaplama zamanı avantajı ölçülmedi; 96/232 mantıksal grup sayısı.

**Deney:** Kuralın Keşfi

İlgili ham kayıt: [Manifest](../../research/experiments/orman-kuralin-kesfi/reports/51733dfacd86d69540dfac9a62b8ccfbf14783b1f1c73ff848791bba51a6ecfe/manifest.json)

## Kural genişlemesi temsil dışı dünyada yanlış güveni çözmedi

Rastgele etiketler ve üçüncü dereceden kurallar karşısında genişleyen aile hâlâ yanlış güven üretti.

**Kanıt:** 4 anchor/48 gözlemde cubic-outside beam doğruluk %82,88, yüksek güvenli yanlış tüm testte %5,08, exhaustive %82,34 ve %5,36; random-truth beam %49,87, yanlış güven %1,93; fixed %49,91 ve %0. Beam-split cubic %73,87 ve %1,39 yanlış güven; iki etkileşimde %66,43/%67,12 doğruluk.

**Sınırlama:** Split yarım destekle uyum sağlıyor; güven farkı tek başına veri sızıntısı/kalibrasyon etkisi olarak yorumlanamaz. Null önseli hazır, rastgele truth/temsil dışı ayrımı bağımsız öğrenilmedi.

**Deney:** Kuralın Keşfi

İlgili ham kayıt: [Manifest](../../research/experiments/orman-kuralin-kesfi/reports/51733dfacd86d69540dfac9a62b8ccfbf14783b1f1c73ff848791bba51a6ecfe/manifest.json)

## Hazır ses sınıflarıyla bileşim yeni köklere taşındı

Türkçenin sınırlı düzenli ad çekimi dünyasında ses sınıfları hazır verildiğinde öğrenilen ek kuralları yeni yapay köklerde başarılı birleşti.

**Kanıt:** 192 dünya, 64 eşli tohum ×3 koşul; 4.608 checkpoint ve grup doğruluk/güven sayıları yeniden hesaplandı. Düzenli koşul 16 tekil/2 zincir desteğinde nonce bileşim: compose-features %99,54 vs compose-char %51,59; fark +47,949 yüzde puan, 10.000 tohum eşli bootstrap %95 GA \[42,676;53,027\]. 32/4 desteğinde %100 vs %60,25.

**Sınırlama:** Ünlü envanteri, hazır kalınlık/sertlik sınıfları, kök sınırı, işlem kimlikleri ve sırası sağlandı. Kökler elle seçildi; altın etiketler kural motorundan. Doğal Türkçe anlama veya sınıf keşfi kanıtı değil.

**Deney:** Türkçenin Ekleri

İlgili ham kayıt: [Manifest](../../research/experiments/orman-turkcenin-ekleri/reports/6c838a38548a8afd1e9f672d1335e7f29d96aa1afa8702c793b5f70769b87f79/manifest.json)

## İkinci işlemi güncellenmiş köke uygulamak kritik

Ardışık temsil, ikinci ekin ilk ekle değişen yüzeye göre seçilmesini sağladı.

**Kanıt:** Düzenli koşul 16/2 destek: nonce compose-features %99,54 vs compose-static %61,21; fark +38,330 puan \[%36,181;%40,479\]. 32/4 destek: nonce %100 vs direct-features %88,96, +11,035 \[7,642;14,673\]; gerçek kök %100 vs %90,31, +9,692 \[6,835;12,817\].

**Sınırlama:** Bileşim sırası hazır; doğrudan yöntem az sayıda zincir örneği, bileşim yöntemleri çok sayıda tekil örneği kullanıyor. Aynı erişilebilir havuz ancak farklı kullanım; eşit etkili bilgi bütçesi iddiası yok.

**Deney:** Türkçenin Ekleri

İlgili ham kayıt: [Manifest](../../research/experiments/orman-turkcenin-ekleri/reports/6c838a38548a8afd1e9f672d1335e7f29d96aa1afa8702c793b5f70769b87f79/manifest.json)

## Yapay istisnalar altında düzenli çekim başarısı düştü

Hazır sınıflı bileşim gürültüye kısmen dayanıklı fakat köke özel istisnaları genelleyemiyor.

**Kanıt:** 32/4 desteğinde nonce bileşim: düzenli %100, %15 gözlem bozulması %92,29, %18 yapay kök-işlem istisnası %73,80. Gerçek kökler sırasıyla %100, %93,60, %73,46. Tüm rapor 19,110 sn.

**Sınırlama:** İstisnalar rastgele sentetik, gerçek Türkçe düzensizlik dağılımı değil. Olasılık değerleri kalibre edilmiş güven değildir; koşullar arası farklar tanısal.

**Deney:** Türkçenin Ekleri

İlgili ham kayıt: [Manifest](../../research/experiments/orman-turkcenin-ekleri/reports/6c838a38548a8afd1e9f672d1335e7f29d96aa1afa8702c793b5f70769b87f79/manifest.json)

## Gözlenen eklerden öğrenilen ses grupları genellemeye yardım etti

Düzenli kontrollü Türkçe çekim dünyasında yardımcı PL/LOC gözlemlerinden ünlü ve son-harf grupları çıkarıldı.

**Kanıt:** 384 dünya, 96 eşli tohum ×4 koşul; 6144 checkpoint grup metrikleri saklanan tahmin ve güven değerlerinden yeniden hesaplandı. Düzenli koşul 8 ABL örneğinde nonce-ABL: raw 2604/6144 \(%42,383\), induced 4517/6144 \(%73,519\), shuffled 2641/6144 \(%42,985\), oracle 5531/6144 \(%90,023\). Eşli tohum bootstrap raporu induced−raw +31,136 puan \[%29,167;%33,073\]; induced−shuffled +30,534 \[%28,385;%32,633\].

**Sınırlama:** Kök ve ek sınırları, ünlü envanteri, ses ipuçları ve ek kimlikleri hazır. Sentetik düzenli çekim, doğal Türkçe anlama değil.

**Deney:** Türkçenin Sınıfları

İlgili ham kayıt: [Manifest](../../research/experiments/orman-turkcenin-siniflari/reports/674f2111237c76cd7f9539a5ce7e79ac30d5d2c7b38d538b78486d1dd3e092f0/manifest.json)

## Öğrenilen sınıflar ek bileşimine taşındı

Öğrenilen ses sınıfları ardışık ek uygulamasında da yarar sağladı.

**Kanıt:** Düzenli koşul 16 ABL örneğinde nonce-combo: raw 8524/12288 \(%69,368\), induced 11764/12288 \(%95,736\), shuffled 8636/12288 \(%70,280\), oracle 12288/12288 \(%100\).

**Sınırlama:** Bileşim sırası ve her adımda güncellenmiş yüzey kuralı verilmiş. Bu karşılaştırma tanısal; önceki birincil ölçümden farklı bütçe ve görev.

**Deney:** Türkçenin Sınıfları

İlgili ham kayıt: [Manifest](../../research/experiments/orman-turkcenin-siniflari/reports/674f2111237c76cd7f9539a5ce7e79ac30d5d2c7b38d538b78486d1dd3e092f0/manifest.json)

## Hiç görülmemiş ünlüde sınıf öğrenimi genellemedi

Sınıf üyeliğini gözlemden çıkarma, gözlenmeyen harfin üyeliğini belirlemeye yetmedi.

**Kanıt:** Held-vowel koşulu 16 ABL örneğinde held grubunda raw 1313/5196 \(%25,27\), induced 1104/5196 \(%21,25\), shuffled 1295/5196 \(%24,92\), oracle 5147/5196 \(%99,06\). Rapor süresi 47,248 s.

**Sınırlama:** Held grubu test kökünün son ünlüsüne göre ayrıldı; farklı görev türleri bir arada. Hazır ses sınıfları bilgi üstünlüğü sağlar; farkın nedeni doğal dil geneline taşınamaz.

**Deney:** Türkçenin Sınıfları

İlgili ham kayıt: [Manifest](../../research/experiments/orman-turkcenin-siniflari/reports/674f2111237c76cd7f9539a5ce7e79ac30d5d2c7b38d538b78486d1dd3e092f0/manifest.json)

## Keşfedilen sınırlar ve ses sınıfları yeni ek zincirini besledi

Kök sınırı çıkarımından öğrenilen ses sınıfı ve yeni DAT desteği, görülmemiş köklerde PL+DAT üretimine taşındı.

**Kanıt:** 2048 dünya \(256 eşli seed ×8\), 61440 checkpoint, 12288 final yöntem kaydının bütün grup metrikleri ham tahminlerden tekrar hesaplandı, final toplamları doğrulandı. Temiz 64 temel/16 DAT, nonce PL+DAT: surface-class 6915/12288 \(%56,27\), contrast-raw 11690/12288 \(%95,13\), contrast-class 12078/12288 \(%98,29\), gold-class 12078/12288, oracle-class 12288/12288. Birincil eşli contrast-class−contrast-raw +3,158 puan, rapor %95 CI \[1,750;4,769\]. Gold-class farkı 0, CI \[0;0\]. Temiz paylaşılan kök 20470/20480, yeni zincir tüm 20211/20480.

**Sınırlama:** Düzenli kontrollü çekim jeneratörü. Kök önek varsayımı, çift kimliği, işlem sırası, ünlü envanteri ve son ünlü/harf ipuçları hazır. Gold eğitim köklerini, oracle ayrıca ses sınıflarını alır. Eşit skor tüm koşullarda eşdeğerlik kanıtı değil; ara tahminler saklanmadığından ara checkpoint performansı burada yeniden hesaplanmadı.

**Deney:** Türkçenin Öğrenme Zinciri

İlgili ham kayıt: [Manifest](../../research/experiments/orman-turkcenin-ogrenme-zinciri/reports/5307e0092bd684401f72f253236710ae7500e7cb5c7c46f7a609328bcf9ae944/manifest.json)

## Eksik karşılaştırma zinciri kopardı; görülmemiş seslerde başarı azaldı

Sistem bilginin olmadığı durumda önceki öğrenmeyi yeterince tamamlayamadı.

**Kanıt:** 64/16 bütçesi: no-contrast nonce PL+DAT tüm altı yöntemde 0/12288 doğru ve 0 cevap. Bu koşulda temel PL hiç sunulmuyor; DAT için LOC çifti kullanılıyor. Held-vowel koşulunun tüm nonce testinde contrast-class 10180/12288 \(%82,85\), oracle-class 12239/12288 \(%99,60\); tüm köklerde contrast-class 15713/20480 \(%76,72\). Combined tüm köklerde 18434/20480 \(%90,01\), paylaşılan kök 13017/20480. Rapor süresi 166,456 s.

**Sınırlama:** No-contrast karşılaştırma eksikliği PL öğretiminin yokluğuyla karışmış; saf sınır belirlenemezliği ölçümü değil. Held-vowel tüm koşul sonucu, yalnız görülmemiş harfin altkümesi değil. Gürültü ve yanlış eşleştirme sentetik; doğal Türkçe iddiası yok.

**Deney:** Türkçenin Öğrenme Zinciri

İlgili ham kayıt: [Manifest](../../research/experiments/orman-turkcenin-ogrenme-zinciri/reports/5307e0092bd684401f72f253236710ae7500e7cb5c7c46f7a609328bcf9ae944/manifest.json)

## Keşfedilen harf maskesi ham karakter kontrolünü geçti

Kısıtlı aday özellik ailesinden seçilen harf maskesi yeni yönelme eki ve zincir üretiminde faydalı oldu.

**Kanıt:** 1024 benzersiz tamamlanan dünya, 32768 checkpoint; 8192 final yöntem kaydının tüm grup ölçüleri ham tahminlerden ve 4160 toplu ölçü ara sayılardan tekrar hesaplandı. Temiz, 0 soru, nonce yeni zincir: soft-discovered 4991/6144 \(%81,23\), soft-raw 972/6144 \(%15,82\), soft-shuffled 2235/6144 \(%36,38\), soft-known 6051/6144 \(%98,49\). Raporun eşli 128 seed CI: raw farkı +65,41 puan \[62,53;68,18\], shuffled +44,86 \[40,30;49,40\], known -17,25 \[-19,71;-15,09\].

**Sınırlama:** Aynı kök çiftleri, işlem kimlikleri, kökün önek olması, azami ek uzunluğu ve aday maske ailesi hazır. Ham kontrol son 1/2 harf ile sınırlı; genel char n-gram veya sinir ağı üstünlüğü değil. CI rapordan; ara tahminler saklanmadığı için ara sayılar tek tek yeniden hesaplanmadı.

**Deney:** Türkçenin Keşif Zinciri

İlgili ham kayıt: [Manifest](../../research/experiments/orman-turkcenin-kesif-zinciri/reports/bff0ef61f3cd7879573878fb01562d5cedb5144644ef445bc33c50aa9201530b/manifest.json)

## Ağırlıklı sınır adaylarının katkısı gösterilemedi

Bu ağırlıklandırma, temiz koşulda sert sınır kararından daha düşük sonuç verdi.

**Kanıt:** Temiz 0 soru nonce zincir: soft-discovered 4991/6144 \(%81,23\), hard-discovered 5248/6144 \(%85,42\). Eşli rapor farkı -4,18 puan \[-6,20;-1,89\].

**Sınırlama:** Bu sonuç bütün çoklu hipotez yöntemlerini yanlışlamaz; yalnız bu sınır dağılımı, aday seçimi ve MAP test tasarımı için geçerli.

**Deney:** Türkçenin Keşif Zinciri

İlgili ham kayıt: [Manifest](../../research/experiments/orman-turkcenin-kesif-zinciri/reports/bff0ef61f3cd7879573878fb01562d5cedb5144644ef445bc33c50aa9201530b/manifest.json)

## Hedefli örnek seçimi eksik karşılaştırma koşullarında avantaj göstermedi

Sezgisel aktif politika rastgele örnek seçimini geçemedi; karşılaştırma hiç yokken geride kaldı.

**Kanıt:** 24 soru bütçesinde sparse: aktif 5246/6144, rastgele 5313/6144; fark -1,09 puan, rapor CI \[-3,06;+0,90\]. No-contrast: aktif 4366/6144, rastgele 5015/6144; fark -10,56 puan, CI \[-14,47;-6,82\].

**Sınırlama:** Yalnızca hazır LOC→PL aday havuzu, sabit sorgu bütçesi ve sezgisel skor; kendi sorusunu üretme veya kalibre edilmiş bilgi kazancı sınanmadı.

**Deney:** Türkçenin Keşif Zinciri

İlgili ham kayıt: [Manifest](../../research/experiments/orman-turkcenin-kesif-zinciri/reports/bff0ef61f3cd7879573878fb01562d5cedb5144644ef445bc33c50aa9201530b/manifest.json)

## Keşfedilen parçaların katkısı koşula bağlı

Temiz ve bilinen köklerde pratik üstünlük yok; az örnekli dünyada fayda, birleşik zorlukta zarar var.

**Kanıt:** 576 dünya, 442368 tahminin grup ölçümleri ham tahminlerden yeniden hesaplandı. Temiz tüm: raw 6067/6144 \(%98,75\), raw-pieces 6106/6144 \(%99,38\), fark +0,63 puan, CI \[+0,16;+1,11\]. Birincil temiz/bilinen: 3443/3456 vs 3449/3456, -0,17 puan, CI \[-0,52;+0,17\]. Sparse tüm: 5452/6144 vs 5054/6144, +6,48 puan, CI \[+4,88;+8,12\]. Combined tüm: 2416/6144 vs 2701/6144, -4,64 puan, CI \[-6,51;-2,80\]. CI kaynak rapordan.

**Sınırlama:** Yapay dünya, n-gram kontrolü güçlü; olay eksenleri ve aday olay kimlikleri hazır. BPE alt birimleri dilbilimsel morfem olmak zorunda değil. Sparse ve combined karşılaştırmaları keşifsel.

**Deney:** Biçimden Anlama Vardiyası

İlgili ham kayıt: [Manifest](../../research/experiments/orman-bicimden-anlama/reports/4ea4b1a32e562f0fa8915364310b7d6e3177d8c81563f3fe117c706be967dacc/manifest.json)

## Öğrenilen parça kanalının kullanıldığı müdahale ile gösterildi

Parça kanalının testte karıştırılması büyük performans düşüşü yarattı; parça kanalının faydalı temsil olduğu ayrı bir sorudur.

**Kanıt:** Temiz tüm: raw-pieces 6106/6144, swap 1928/6144; +68,00 puan, CI \[+65,85;+69,99\]. Null scenes 26/6144. Temiz BPE sınır F1 %35,96, karakter sınır F1 %39,96; BPE tam sınır 15/6144. CI kaynak rapordan.

**Sınırlama:** Testte kanal karıştırmak girdi dağılımını bozar; mekanizmanın özgün veya semantik olarak doğru olduğunu kanıtlamaz. BPE sınırları altın morfemleri iyi geri getirmedi.

**Deney:** Biçimden Anlama Vardiyası

İlgili ham kayıt: [Manifest](../../research/experiments/orman-bicimden-anlama/reports/4ea4b1a32e562f0fa8915364310b7d6e3177d8c81563f3fe117c706be967dacc/manifest.json)

## Tek eksen etiketleri ek ham gözlemleri geçmedi

Temiz dünyada tavan etkisi var; zor koşullarda ek ham sahneler daha faydalı oldu.

**Kanıt:** Temiz tüm: pieces-structured ve pieces-extra 6118/6144 \(%99,58\), fark 0, CI \[-0,13;+0,13\]. Sparse: 5846/6144 vs 5983/6144, -2,23 puan, CI \[-3,45;-1,09\]. Combined: 3013/6144 vs 3636/6144, -10,14 puan, CI \[-12,06;-8,27\]. CI kaynak rapordan.

**Sınırlama:** Yapılandırılmış kayıt bir olay ekseninin etiketi; eşdeğerlik, kategori, zıt anlam ve gerçek Collect henüz sınanmadı. Eşit kayıt sayısı eşit bilgi miktarı değil. Bu nedenle bütün yapılandırılmış veri türleri hakkında sonuç çıkarılamaz.

**Deney:** Biçimden Anlama Vardiyası

İlgili ham kayıt: [Manifest](../../research/experiments/orman-bicimden-anlama/reports/4ea4b1a32e562f0fa8915364310b7d6e3177d8c81563f3fe117c706be967dacc/manifest.json)

## Bağlama özgü eşdeğerlik yanlış aktarımı azaltıyor

Bağlama özgü eşdeğerlik aktarımı, değişmiş bağlamlarda küresel eşdeğerlikten daha başarılı; mutlak başarı düşük.

**Kanıt:** 768 dünya, 9216 yöntem sınavı; 288 toplu ölçüm satırının exact/total değerleri ham tahminlerden yeniden hesaplandı. Contextual/shifted: bağlama özgü−global +3,83 puan, eşli seed %95 CI \[1,57;5,98\]; havuzlanmış %35,56 vs %31,50. Önceden belirlenen +3 puan ve CI altı &gt;0 eşiğini geçti.

**Sınırlama:** Sentetik bağlam ve görev kimlikleri hazır; doğal dil genellemesi değil. CI rapordan, bağımsız bootstrap yeniden çalıştırılmadı.

**Deney:** Anlamın Bağları Vardiyası

İlgili ham kayıt: [Manifest](../../research/experiments/orman-anlamin-baglari/reports/708f47c0bdf6f574b3821a2f3fbc873d7573d813740262727714072d0f70ad98/manifest.json)

## Yapılandırılmış ilişki bilgisi ek gözlemlere üstünlük göstermedi

Yapılandırılmış eşdeğerlik bilgisi ilişki tahminine küçük katkı sağladı; aynı sayıda yeni gözlem karşısında üstünlük gösterilemedi.

**Kanıt:** Contextual/relations structured−contextual +2,56 puan, CI \[2,14;2,97\], +3 puan eşiğini geçmedi. Sparse/all structured−extra-one −0,39 puan, CI \[−1,56;0,75\]; havuzlanmış %53,74 vs %54,13.

**Sınırlama:** Hazır sentetik görev ve bağlamlar; eşit kayıt sayısı eşit bilgi içeriği veya insan maliyeti değildir. CI rapordan. Gerçek Collect verisi yok.

**Deney:** Anlamın Bağları Vardiyası

İlgili ham kayıt: [Manifest](../../research/experiments/orman-anlamin-baglari/reports/708f47c0bdf6f574b3821a2f3fbc873d7573d813740262727714072d0f70ad98/manifest.json)

## Birleşik zorlukta hedefli sorular rastgeleyi geçmedi

Birleşik zorlukta 12 soruluk hedefli seçim rastgele seçime üstünlük göstermedi.

**Kanıt:** Combined/all active−random −0,33 puan, CI \[−1,30;0,62\]; havuzlanmış %20,08 vs %20,41. Önceden kayıtlı pratik katkı eşiği geçilmedi.

**Sınırlama:** Soru havuzu ve cevaplar hazır; bağımsız soru üretimi sınanmıyor. CI rapordan.

**Deney:** Anlamın Bağları Vardiyası

İlgili ham kayıt: [Manifest](../../research/experiments/orman-anlamin-baglari/reports/708f47c0bdf6f574b3821a2f3fbc873d7573d813740262727714072d0f70ad98/manifest.json)

## Anonim bağlam ayrımı aktarımı iyileştiriyor

Hangi gözlemin önemli olduğunu öğrenmek yeni örneklerde işe yaradı.

**Kanıt:** Tek özellikte öğrenilmiş bölümleme ham yakınlıktan +12,17 puan \(CI \[11,24;13,04\]\); XOR +21,44 \(\[20,30;22,60\]\); iki özellikte karıştırılmış kontrolden +8,26 \(\[7,38;9,17\]\). 1.536 dünya ve 18.432 yöntem sınavı; 192 seed/koşul. Ham task exact/total ve ilişki exact/total, TP/TN tüm 192 toplu satırda yeniden hesaplandı.

**Sınırlama:** Aday bölümlemeler ve dört anonim özellik hazır, görevler etiketli. CI rapordan alındı, bootstrap bağımsız tekrar edilmedi.

**Deney:** Bağlamın Keşfi Vardiyası

İlgili ham kayıt: [Manifest](../../research/experiments/orman-baglamin-kesfi/reports/3450664aee62e56a8523c93a110f9fba7d6eea08e26c0712a7daddaf1d685b16/manifest.json)

## Hedefli sorular belirli koşullarda rastgeleyi geçiyor

Eksik hedef bilgisine yönelik sorular bazı koşullarda daha faydalı.

**Kanıt:** Yanıltıcı gözlemde hedefli−rastgele +17,55 puan \(CI \[15,85;19,21\]\); az gözlemde hedefli−entropi +8,63 \(\[7,48;9,76\]\). Önceden belirlenen +3 puan eşiğini geçti.

**Sınırlama:** Hazır soru havuzu, sentetik yanıtlar, hedef bağlamların etiketsiz özellikleri hazır. Tek özellikte hedefli yöntem entropiyi geçmedi; her durumda üstün değil. CI rapordan.

**Deney:** Bağlamın Keşfi Vardiyası

İlgili ham kayıt: [Manifest](../../research/experiments/orman-baglamin-kesfi/reports/3450664aee62e56a8523c93a110f9fba7d6eea08e26c0712a7daddaf1d685b16/manifest.json)

## İstisna ve aday aile dışı dünyalarda bağlam öğrenimi sınırlı

Doğru kural adaylar arasında olmayınca öğrenici zorlandı.

**Kanıt:** İstisna dengeli ilişki doğruluğunda learned−global −0,22 puan \(CI \[−0,70;0,21\]\); aday aile dışı hedefli soru görev doğruluğu %23,40, öğrenilmiş %18,86. Gürültüde doğru bölümleme 76/192.

**Sınırlama:** Aday aile dışında gerçek bölümleme banka içinde yok; hedefli sorulara rağmen düşük mutlak doğruluk. Bu doğal Türkçe sonucu değil. CI rapordan.

**Deney:** Bağlamın Keşfi Vardiyası

İlgili ham kayıt: [Manifest](../../research/experiments/orman-baglamin-kesfi/reports/3450664aee62e56a8523c93a110f9fba7d6eea08e26c0712a7daddaf1d685b16/manifest.json)

## Öğrenilmiş nesne profilleri geçiş aktarımına katkı sağlıyor

Benzer nesnelerin gözlemlerini bir araya getirmek az örnekli koşullarda faydalı oldu.

**Kanıt:** 1.024 dünya, 9.216 yöntem sınavı, 7.962.624 ham tahmin; exact sayımları yeniden hesaplandı ve uyuştu. Temiz learned/global +47,80 puan \(CI \[45,71;49,78\]\), learned/permuted +75,99 \(\[73,58;78,37\]\); gürültü learned/individual +6,73 \(\[5,95;7,50\]\); seyrek learned/individual %92,83/%50,38 \(+42,45, keşifsel CI \[41,24;43,71\]\).

**Sınırlama:** Temiz koşulda tek çapa kontrolü de %100. Profil üyeliği öğrenilmiş, durum/eylem kimlikleri ve işlem uzayı hazır. CI rapordan alınmıştır, bootstrap bağımsız tekrar edilmedi.

**Deney:** Eylemlerin Anlamı Vardiyası

İlgili ham kayıt: [Manifest](../../research/experiments/orman-eylemlerin-anlami/reports/128a59f0b5350e36f06f28d2abde85f37f8822578e3c279b287c31541e184beb/manifest.json)

## Aynı profil hipotezini zincirde korumak işe yarıyor

Bir eylemden diğerine geçerken aynı nesne ihtimalini korumak tahmini iyileştirdi.

**Kanıt:** Belirsiz koşulda learned/independent-chain iki adım +12,10 puan \(CI \[10,03;14,10\]\); örtüşmede eşdeğerlik learned/global +44,43 \(\[42,28;46,35\]\); koşullu geri dönüş +36,61 \(\[35,34;37,87\]\), son ikisi dengeli doğruluk.

**Sınırlama:** Bileşim ve eşitlik hazır işlemler; gözlemlenen sonuç eşitliği doğal eş anlam değil. CI rapordan.

**Deney:** Eylemlerin Anlamı Vardiyası

İlgili ham kayıt: [Manifest](../../research/experiments/orman-eylemlerin-anlami/reports/128a59f0b5350e36f06f28d2abde85f37f8822578e3c279b287c31541e184beb/manifest.json)

## Yeni nesne tipleri ve soru kazancı sınırlı

Soru sormak bazen işe yaradı fakat yeni tip ve istisnalar çözülmedi.

**Kanıt:** Yedi ana testten altısı pratik eşik +3 puan ve CI alt sınırı &gt;0 koşulunu geçti. Belirsizde info/random +2,18 puan \(CI \[1,36;3,10\]\) eşiği geçmedi. Yeni tipte learned %66,11, info-query %64,77; istisnada learned %78,02.

**Sınırlama:** Soru havuzu ve iki soru bütçesi hazır; profil dışı yeni tipte uygun aday eksik. Çoklu sınama düzeltmesi yok; CI rapordan.

**Deney:** Eylemlerin Anlamı Vardiyası

İlgili ham kayıt: [Manifest](../../research/experiments/orman-eylemlerin-anlami/reports/128a59f0b5350e36f06f28d2abde85f37f8822578e3c279b287c31541e184beb/manifest.json)

## Az örnekte geri alma kısayolu yararlı

Öğrenilmiş ilişki kütüphanesi seyrek gözlemde tersinir eylemleri ayırt etmeyi iyileştirdi.

**Kanıt:** 128 dünya, dengeli doğruluk hibrit 0.5000, kütüphane 0.9879; ham doğru 27162/27648. Altı ana karşılaştırmanın 2 tanesi eşiği geçti.

**Sınırlama:** Dengeli doğruluk, genel doğruluk değil. Durum/eylem kimlikleri ve aday kısayollar hazır; diğer görevlerde genel üstünlük gösterilmedi.

**Deney:** İlişkilerin Doğuşu

İlgili ham kayıt: [Manifest](../../research/experiments/orman-iliskilerin-dogusu/report_zips/c1aa62ad5c7c22f6052ffb18bd909cfe5dc3b7f3aca3571956d9f4d96e63f01e/manifest.json)

## Hedefli soru seçimi rastgeleyi geçmedi

Gürültülü dünyada öğrenilmiş güvenilirlikli soru seçimi rastgele yöntemden güvenilir üstünlük göstermedi.

**Kanıt:** 128 eşli dünya: fark -0,294 puan, %95 bootstrap GA \[-0,9996; +0,3692\] puan; 7 ana karşılaştırmanın 1 tanesi pratik eşiği geçti.

**Sınırlama:** Belirli soru bütçesi ve aday profiller; eşdeğerlik kanıtı değil. Güven aralığı dünya biriminde; çoklu sınama düzeltmesi yok.

**Deney:** Merak ve Onarım Zinciri

İlgili ham kayıt: [Manifest](../../research/experiments/orman-merak-ve-onarim/report_zips/80d07641b621f555b8fc5fc95bd26fa40216c69bb332c421f841a3f32e83ca27/manifest.json)

## Kaynak güvenilirliği katkı sağladı

Öğrenilmiş kaynak güveni karıştırılmış güvene karşı daha iyi sonuç verdi.

**Kanıt:** Gürültü koşulunda +4,956 puan; %95 GA \[+3,948; +6,005\], 128 dünya.

**Sınırlama:** 96 doğrulanmış kalibrasyon örneği, hazır öğretmen kimlikleri. Soru seçiminin katkısından ayrı tutulmalı.

**Deney:** Merak ve Onarım Zinciri

İlgili ham kayıt: [Manifest](../../research/experiments/orman-merak-ve-onarim/report_zips/80d07641b621f555b8fc5fc95bd26fa40216c69bb332c421f841a3f32e83ca27/manifest.json)

## Mevcut onarım pratik üstünlük göstermedi

Uyarlanabilir onarım istisnalarda genel güncellemeyi aşmakta yetersiz kaldı.

**Kanıt:** 128 dünya: +0,155 puan, %95 GA \[-0,064; +0,456\]; yeni nesne koşulunda sabite karşı +0,251 puan, önceden belirlenen +3 puan eşiğinin altında.

**Sınırlama:** Onarım yeni açıklama üretmiyor; mevcut profilleri tekrar ağırlıklandırıyor. Düzeltme için karşı-örnek güdümlü genişletme gerekli bir hipotezdir.

**Deney:** Merak ve Onarım Zinciri

İlgili ham kayıt: [Manifest](../../research/experiments/orman-merak-ve-onarim/report_zips/80d07641b621f555b8fc5fc95bd26fa40216c69bb332c421f841a3f32e83ca27/manifest.json)

## Dinamik merak sabit yöntemi pratik ölçekte geçmedi

Dinamik politika rastgeleyi geçti; en iyi sabit politika ve eşit karışım karşısında +3 puanlık önceden belirlenen kazanımı sağlayamadı.

**Kanıt:** 32.260 eşli karakter dizisi dünyası; ortalama bütçe noktası doğruluğunda dinamik-rastgele +5,590 puan \(GA 5,486–5,695\); dinamik-sabit +0,121 \(GA 0,023–0,221\); dinamik-karışım +0,042 \(GA -0,040–0,123\). Kapı başarısız, seçilen EIG.

**Sınırlama:** Hazır aday kurallar ve skorlayıcılar; seçilmiş koşullar. Rapor kullanıcı tarafından ikinci aşamada durduruldu. Tüm vardiya için çoklu sınama düzeltmesi tamamlanmadı. Kaynak alan dışı aktarım henüz sınanmadı.

**Deney:** Öğrenmeyi Öğrenmek II · tamamlanan kaynak aşaması

## Sınırlı öğretimde kaynak kökeni ve güncellik

Sekiz simülasyon koşulunda bütünleşik sözlük öğrenicisi aynı gözlem akışını alan çoğunluk ve tekil bileşenlerden arındırılmış yöntemleri ortalamada geçti; temiz koşulda çoğunluk daha iyi.

**Kanıt:** 8192 bağımsız tohumlu dünya; 8 koşul x 1024. Bütünleşik ortalama %83,68; çoğunluğa fark +25,07 puan \(altı eşli karşılaştırma için eşzamanlı bootstrap GA +24,71 ila +25,41 puan\), köken filtresiz kola +17,63 puan, güncelliksiz kola +7,55 puan. Ham sayaçlardan skorlar ve altı eşli fark yeniden hesaplandı; kaynak hashleri önceki ZIP ile aynı.

**Sınırlama:** Simüle edilmiş kimlik ve fiil eşlemesi; dilbilgisi, araç envanteri ve kaynak kimliği hazır, tekrar eden yanlış veri aynı kimliği taşır. Gerçek Türkçe genellemesi veya izin kontrolü kanıtı değildir. Temiz ve sabit dünyada çoğunluk %99,09, bütünleşik %97,22; zor birleşik dünyada bütünleşik %68,99.

**Deney:** İlk Öğrenicinin Sağlaması

İlgili ham kayıt: [Manifest](../../research/experiments/orman-ilk-ogrenici/reports/66a54270b1dbe74b2515e51106b89563019ed67921158533f36ab1dfca19014d/manifest.json)

## Kontrollü çağrı kalıplarının aktarımı

Önceki dünyada öğrenilmiş çağrı kalıpları yeni sözcüklere aktarılınca kontrollü dünyalarda sıfırdan öğrenmeye göre kazanım sağlandı.

**Kanıt:** 32768 farklı tohum, 8 koşul; aktarım ortalaması %72,66, sıfırdan %48,70, eşli fark +23.96 puan. Ham sayaçlardan skorlar tekrar hesaplandı ve kaynak hash eşleşti. Kapsam sorgularında yanlış araç eylemi oranı %9.35. Rapor 28/32 karşılaştırmayı üstün olarak işaretliyor; güven aralıkları bağımsız yeniden hesaplanmadı.

**Sınırlama:** 14 hazır sentetik cümle kalıbı, atomik rol müfredatı, hazır çağrı işlemleri. Gerçek Türkçe, genel eş anlamlılık ve gerçek cihaz izni sınanmadı. Yeni sözdizimi ve gürültüde aktarım %40,26.

**Deney:** Anlamdan Çağrıya

İlgili ham kayıt: [Manifest](../../research/experiments/orman-anlamdan-cagriya/reports/aac9b27577cbbeadeeb881da997feaf8f6cf02fdebf432f0e13b734bec5f04b9/manifest.json)

## Yanıltıcı karşıtları ayıklamak zor dünyada kısmi kazanım sağladı

Zor bağlam ve onarımda filtreli yerel yöntem doğruluğu %0’dan %7,35’e çıkardı, yanlış çağrıyı %17,88’den %5,03’e indirdi; kapsama %12,38.

**Kanıt:** 4096 eşli dünya; güncelleme sonrası fark +7,3456 puan, eşzamanlı Bernstein aralığı \[+5,9021,+8,7890\]; yanlış çağrı azaltımı +12,8494 puan, aralık \[+11,2129,+14,4859\]. 32768 tohum ve 89 karşılaştırma yeniden hesaplandı. Payda bilinen sınıftaki sınav girdileri.

**Sınırlama:** Filtre ve asgari bağlam eşiği birlikte değişti. Gürültü yalnız ilk karşıt tarafta. Hazır temiz çapalar, kontrollü yapay sözcükler. Yanıt verilenlerde hata %40,66; güvenli Try aktarımı değil.

**Deney:** Anlamın Akrabalığı

İlgili ham kayıt: [Manifest](../../research/experiments/orman-anlamin-akrabaligi/reports/f919544fa536770bf4046b97c7fec340da89e1f5363a56d0a9fa4aee6e8d926b/manifest.json)

## Filtreli yerel onarım gürültülü değişimde havuzlamayı geçti

Değişim ve gürültü koşulunda filtreli yerel onarım %53,67, filtreli tüm geçmiş %45,90. Fakat eski yerel yöntem %52,67; yeni yöntem ona karşı pratik üstünlük göstermedi.

**Kanıt:** 4096 eşli dünya; filtreli yerel eksi filtreli havuz +7,7698 puan, eşzamanlı aralık \[+6,3797,+9,1599\]. Eski yerel yönteme fark +1,0010 puan, aralık \[-0,2071,+2,2090\].

**Sınırlama:** Hazır karşıt örnekler ve temiz çapalar; onarım gürültüyü, istisnayı, anlam değişimini ayrı teşhis etmiyor. Gerçek Türkçe ve izin güvenliği sınanmadı.

**Deney:** Anlamın Akrabalığı

İlgili ham kayıt: [Manifest](../../research/experiments/orman-anlamin-akrabaligi/reports/f919544fa536770bf4046b97c7fec340da89e1f5363a56d0a9fa4aee6e8d926b/manifest.json)

## Ayırt edici gözlem seçimi smoke testinde umut verici

Rastgele sorular %67,88, çıktı belirsizliğine göre seçilen sorular %83,10 doğru geçiş tahmini.

**Kanıt:** 128 ayrı dünya, her dünyada her seçiciye 8 soru; eşli ortalama fark +15,226 puan. Rapor sayımları ve run.py hash eşleşti.

**Sınırlama:** Betimsel smoke; 16 dünya/koşul, sonlu hazır operatör bankası, simüle gözlem. Soru seçimi yanıt doğruluğunun yanı sıra kapsama ve yanlış çağrıyı da artırabilir.

**Deney:** Anlamın Davranışı \(Smoke\)

İlgili ham kayıt: [Manifest](../../research/experiments/orman-anlamin-davranisi-smoke/report_zips/aa994b2a53551633f90ca2ba717003019906791d3404c02499169b90cfa9b427/manifest.json)

## Gözlenen bağlam imzası güvenilmezken onarım yeterli değil

Yerel onarım yanıltıcı imzada %68,10, bağımsız imzada %52,86 doğru tahmin; yanlış tahmin tüm girdilerde sırasıyla %26,69 ve %30,66.

**Kanıt:** İki koşulda ayrı ayrı 16 dünya ve dünya başına 192 sınav durumu; sayımlar yeniden hesaplandı.

**Sınırlama:** Gizli bağlam keşfedilmiyor, imza eşitliği verilmiş. Özellikten bağımsız sınıflar yeni nesne için ayırt edilemeyebilir. Try aktarımı yok.

**Deney:** Anlamın Davranışı \(Smoke\)

İlgili ham kayıt: [Manifest](../../research/experiments/orman-anlamin-davranisi-smoke/report_zips/aa994b2a53551633f90ca2ba717003019906791d3404c02499169b90cfa9b427/manifest.json)

## Belirsizlik odaklı sorular rastgele soruları geçti

Sekiz eşit bütçeli sorudan sonra doğru tahmin %82,63; rastgele %66,92.

**Kanıt:** 32768 eşli dünya. Doğru tahmin farkı 15.7048 puan; eşzamanlı Hoeffding aralığı \[13.3979, 18.0117\]. Ham skor toplamları ve kaynak hashleri yeniden doğrulandı.

**Sınırlama:** Hazır yedi operatör, simüle gözlemler ve soru yanıtları; sabit entropi stratejisi, doğal soru üretimi yok. Yanlış tahmin oranı tüm girdilerde %8,36; Try aktarımı değil.

**Deney:** Anlamın Davranışı

İlgili ham kayıt: [Manifest](../../research/experiments/orman-anlamin-davranisi/reports/3bbdc63311b1b5226e48e7a0b5b9ff4d8f4aa974a0235243f7c579ad91542164/manifest.json)

## Nesne dengeli karışım daha çok çekimser kaldı

Yerel onarım %89,10 doğru ve %8,34 yanlış; karışımlı yerel onarım %73,89 doğru ve %2,32 yanlış.

**Kanıt:** 32768 dünya, aynı test yapısı; karışımlı kapsama 76.21%, cevaplar içindeki yanlış 3.04%. Ham toplamlar doğrulandı.

**Sınırlama:** Soru seçimi ve temsil birlikte değişiyor; yalnız onarımın nedensel kazancı değil. Çekimserlik başarı değildir. Simüle bağlam; Try geçidi yok.

**Deney:** Anlamın Davranışı

İlgili ham kayıt: [Manifest](../../research/experiments/orman-anlamin-davranisi/reports/3bbdc63311b1b5226e48e7a0b5b9ff4d8f4aa974a0235243f7c579ad91542164/manifest.json)

## Özellik yararlılığı ilk smoke testinde ilerleme sağladı

Nesne dışı doğrulamayla ağırlıklandırma %21,23 doğru; bağlamsız %13,93 doğru.

**Kanıt:** 80 sınav dünyası, 20.480 test girdisi. 4.348 doğru, 126 yanlış; bağlamsız 2.853 doğru, 67 yanlış. Eşli ortalama +7,30 puan.

**Sınırlama:** Keşif amaçlı küçük smoke; çıkarımsal güven aralığı yok. Hazır operatörler, tek özellikli bağlam adayları, simüle veri. Kapsama yalnız %21,85; yanlış sayısı da arttı.

**Deney:** Merakın Zekâsı / Smoke

İlgili ham kayıt: [Manifest](../../research/experiments/orman-merakin-zekasi-smoke/reports/e899497077295265143a8665686fa78a02fedb7b486144e160d6ced44d558205/manifest.json)

## Öğrenilen soru seçici sabit entropiyi geçemedi

80 sınav dünyasının tamamında entropi seçildi; sabit en iyi yöntemle sonuç birebir aynı.

**Kanıt:** Her iki yöntem 4.626/20.480 doğru, 136 yanlış; kapsama %23,25. 80 ayrı geliştirme dünyasında öğrenildi.

**Sınırlama:** Küçük smoke, üç önceden verilmiş strateji ve altı soru; doğal soru üretimi yok. Fark yokluğu genel eşdeğerlik kanıtı değil.

**Deney:** Merakın Zekâsı / Smoke

İlgili ham kayıt: [Manifest](../../research/experiments/orman-merakin-zekasi-smoke/reports/e899497077295265143a8665686fa78a02fedb7b486144e160d6ced44d558205/manifest.json)

## Ortak olasılıksal öğrenici daha çok doğru tahmin üretti

Eski özellik-ağırlıklı model %19,53; yeni ortak model %49,40 doğru.

**Kanıt:** 7168 eşli sınav dünyası, 1835008 girdi. Fark +29,8635 puan, eşzamanlı Hoeffding aralığı \[24,8673;34,8597\] puan. Kaynak ve artifact hashleri, ham skorlar ve karşılaştırmalar yeniden doğrulandı.

**Sınırlama:** Temsil ve olasılık modeli birlikte değişti. Yanlış tahmin %0,99 yerine %4,26. Hazır operatör ailesi ve simüle gürültü; nedensellik keşfi veya doğal dil değil.

**Deney:** Merakın Zekâsı

İlgili ham kayıt: [Manifest](../../research/experiments/orman-merakin-zekasi/reports/1b063a167a07d2f5fc91c50d7d3bc818b8da3ba51ea0e6a224996dd5870d718c/manifest.json)

## Öğrenilmiş soru stratejisi sabit entropiyi geçemedi

Altı soru sonrası öğrenilmiş %58,31, sabit entropi %58,33, rastgele %51,89 doğru.

**Kanıt:** 1792 ayrı geliştirme ve 7168 sınav dünyası. Öğrenici 5520 dünyada entropi seçti. Testte öğrenilmiş strateji sabit; skorlar ve model hash doğrulandı.

**Sınırlama:** Dört hazır strateji arasında seçim; soru bütçesi eşit, CPU bütçesi eşit değil. Üstünlük gösterilmedi, eşdeğerlik kanıtı değil.

**Deney:** Merakın Zekâsı

İlgili ham kayıt: [Manifest](../../research/experiments/orman-merakin-zekasi/reports/1b063a167a07d2f5fc91c50d7d3bc818b8da3ba51ea0e6a224996dd5870d718c/manifest.json)

## Nesneye özgü anlamlar gözlemlenmeyen nesnelere taşınamadı

Entropi soruları sonrası küresel anlam %97,48, nesneye özgü anlam %0,82 doğru; karıştırılmış özellik %22,76.

**Kanıt:** Her koşulda 1024 ayrı dünya. Sorular yalnız ilk 12 nesneye, sınav tamamen ayrı nesnelere. Öğrenilmiş yöntem genel %58,31 doğru, %4,81 yanlış, %63,13 kapsama; koşullu yanlış %7,63.

**Sınırlama:** Bu simülatörde nesneye özgü operatörler bağımsız rastgele; doğrudan bilgi olmadan genelleme beklenemez. Try için yeterli değil.

**Deney:** Merakın Zekâsı

İlgili ham kayıt: [Manifest](../../research/experiments/orman-merakin-zekasi/reports/1b063a167a07d2f5fc91c50d7d3bc818b8da3ba51ea0e6a224996dd5870d718c/manifest.json)

## Gözlem ucuz ve erişilebilirken en güçlü sabit yöntem oldu

Tamamen yeni nesnelerde yalnız gözlem %61,95; soru %53,85; bekleme %54,61 doğru.

**Kanıt:** 112 geliştirme ve 112 ayrı sınav dünyası; 7 koşul. 256 yeni nesne sınav girdisi/dünya. Kaynak ve politika hashleri, ham skorlar ve 700 eğitim örneğinden katsayılar yeniden doğrulandı.

**Sınırlama:** Gözlem maliyeti 1, soru 2; soru üst sınırı 3, bütçe 8. Gözlem kanalı her denemede veri verir, bekleme de veri verir. Gerçek zaman veya insan maliyeti değil; betimsel smoke.

**Deney:** Bağımsız Araştırma / Smoke

İlgili ham kayıt: [Manifest](../../research/experiments/orman-bagimsiz-arastirma-smoke/reports/e33c8c2a612d17df22927106e4de225f82b6acc942c642b8036815255d3b1dff/manifest.json)

## Öğrenilmiş kanal seçimi sabit gözlemi aşamadı

Öğrenilmiş %61,96, sabit gözlem %61,95 doğru. 894 gözlem ve 1 soru; bekleme yok.

**Kanıt:** 112 eşli sınav dünyası. Yeni nesnelerde yanlış tahmin %4,62; rastgele ödül kontrolü %55,58 doğru. 700 ayrı geliştirme eyleminden ridge katsayıları yeniden hesaplandı.

**Sınırlama:** Kanal koşulları gözlemi avantajlı kılıyor. Üstünlük veya eşdeğerlik kanıtı değil. Gerçek soru üretimi, bellek yeniden inceleme ve öz-yanlışlama yok.

**Deney:** Bağımsız Araştırma / Smoke

İlgili ham kayıt: [Manifest](../../research/experiments/orman-bagimsiz-arastirma-smoke/reports/e33c8c2a612d17df22927106e4de225f82b6acc942c642b8036815255d3b1dff/manifest.json)

## Öğrenilmiş araştırma politikası basit uyarlanan rakibi geçemedi

Yeni nesne doğruluğu öğrenilmiş %57,68, uyarlanan %58,02. Dünya başına soru 1,15 ve 0,89.

**Kanıt:** 8960 bağımsız sınav dünyası; 2240 geliştirme, 840 seçim; 108 eşli karşılaştırmada alt sınır &gt;3 puan yok. Kaynak ve artifact SHA256, tüm ham toplamlar ve karşılaştırma sınırları yeniden hesaplandı.

**Sınırlama:** Simüle edilmiş kanallar ve hazır operatörler. Eşit maliyet üst sınırı, eşit gerçekleşen maliyet veya CPU değil; üstünlük bulunmaması eşdeğerlik kanıtı değildir.

**Deney:** Bağımsız Araştırma / Ana Lab

İlgili ham kayıt: [Manifest](../../research/experiments/orman-bagimsiz-arastirma/reports/b894ff4e8ee62fb46b394ae927f176238d7849d5a3822f5502b073b4efd121de/manifest.json)

## Kanal seçimi değişen ortamlara göre farklılaştı

Öğrenilmiş politika gözlem kolay ortamda 12538 gözlem, insan bilgisi değerli ortamda 5373 soru ve pasif veri ortamında 7945 bekleme seçti.

**Kanıt:** Her kanal rejimi 1792 sınav dünyası. Öğrenilmiş politika yeni nesne yanlış oranı %4,57, kapsama %62,25; cevap verdiğinde yanlış %7,33.

**Sınırlama:** Davranış farklılaşması üstünlük veya gerçek insan sorusu üretimi kanıtı değildir. Basit uyarlanan rakip tüm beş rejimde daha yüksek yeni nesne doğruluğu aldı.

**Deney:** Bağımsız Araştırma / Ana Lab

İlgili ham kayıt: [Manifest](../../research/experiments/orman-bagimsiz-arastirma/reports/b894ff4e8ee62fb46b394ae927f176238d7849d5a3822f5502b073b4efd121de/manifest.json)

## Taze doğrulama tekrarlanan yanlış iddiaları engelledi

Bağımlı yanlış iddia koşulunda çoğunluk değişmeyen kurallarda %77,11 hata, karantina %0 hata.

**Kanıt:** 32 dünya/koşul, 3456 nesne-tur. ZIP bütünlüğü, dört kaynak hash ve değişim sonrası hata/doğruluk toplamları denetlendi.

**Sınırlama:** Betimsel smoke; %0 gözlenen hata garanti değildir. Kapalı hipotez grameri, aynı kanıt akışı ve elle belirlenen onay eşiği. Korelasyonsuz karantina da %0 hata aldı.

**Deney:** Bilginin Dayanıklılığı / Smoke

İlgili ham kayıt: [Manifest](../../research/experiments/orman-bilginin-dayanikliligi-smoke/reports/a166a02d0f2cfef5acfe76618f12faf4fc556aeeb86cc6a4e8b6a972621298a5/manifest.json)

## Pasif karantina gerçek istisnalarda öğrenmeyi engelledi

Tekil istisna doğruluğu çoğunluk %80,73, karantina %4,69; yeni bağlam %95,33 ve %68,97.

**Kanıt:** 32 dünya/koşul. Tekil istisnada 192 değişmiş nesne-tur; karantina 9 doğru. Kod aynı turda en az iki net bağımsız ölçüm kazanımı gerektiriyor.

**Sınırlama:** Hedefli doğrulamanın faydası henüz bilinmiyor. Simüle edilmiş veri; bağımsız doğrulama istatistiksel güven garantisi değildir.

**Deney:** Bilginin Dayanıklılığı / Smoke

İlgili ham kayıt: [Manifest](../../research/experiments/orman-bilginin-dayanikliligi-smoke/reports/a166a02d0f2cfef5acfe76618f12faf4fc556aeeb86cc6a4e8b6a972621298a5/manifest.json)

## Hedefli gözlem pasif karantinayı geçti

Tekil istisna doğruluğu %6,02 → %75,81; yeni bağlam %73,58 → %95,85. Tekil istisna koşulunda değişmeyen eski kurallar %0 gözlenen hata.

**Kanıt:** 1024 bağımsız dünya/koşul; eşit 5 taze gözlem/tur. 152 eşzamanlı Hoeffding karşılaştırmasında hedefli-pasif istisna farkı +69,79 puan, yeni bağlam +24,54 puan; ikisi de alt sınır &gt;3 puan. Ham toplamlar ve tüm kaynak hashleri yeniden hesaplandı.

**Sınırlama:** Kapalı yapı grameri, elle belirlenen terfi eşiği; eşit gözlem, eşit CPU değil. %0 gözlenen hata garanti değildir.

**Deney:** Bilginin Dayanıklılığı / Ana Lab

İlgili ham kayıt: [Manifest](../../research/experiments/orman-bilginin-dayanikliligi/reports/8ab48cf1346cf919e974315013633acc92e6b11247a940aa905502018be2bb57/manifest.json)

## Yeni kaynak kopyalarını sınırlamak istisnaları kurtardı

Yeni kaynak yankısı + gerçek istisna koşulunda hedefli birikimli yöntem %1,56, bilinmeyen kaynak grubu ağırlık sınırı eklenince %66,36 değişmiş kural doğruluğu; eski bilgi hata oranı %0,03.

**Kanıt:** 1024 dünya; eşlenmiş fark +64,79 puan, eşzamanlı alt sınır &gt;3 puan. Kaynaklar ortak item kimliği üzerinden gruplandı.

**Sınırlama:** Ortak köken bilgisi kayıt kimliğinde mevcut; bağımsız sitelerden kopya ilişkisinin keşfi sınanmadı.

**Deney:** Bilginin Dayanıklılığı / Ana Lab

İlgili ham kayıt: [Manifest](../../research/experiments/orman-bilginin-dayanikliligi/reports/8ab48cf1346cf919e974315013633acc92e6b11247a940aa905502018be2bb57/manifest.json)

## Turlar arası doğrulama birikimi ek üstünlük göstermedi

Hedefli aynı-tur ve hedefli birikimli doğrulama tekil istisnada %75,81; yeni bağlamda %95,85 ve %95,86.

**Kanıt:** Her koşulda 1024 dünya, karşılaştırmaların hiçbirinde birikimli hedefli yöntemin hedefli aynı-tur yönteme karşı önceden belirlenmiş +3 puan üstünlük eşiği desteklenmedi.

**Sınırlama:** Eşdeğerlik kanıtı değildir. Birikim yalnızca aday ve mevcut kural kimliği değişmediğinde sürüyor.

**Deney:** Bilginin Dayanıklılığı / Ana Lab

İlgili ham kayıt: [Manifest](../../research/experiments/orman-bilginin-dayanikliligi/reports/8ab48cf1346cf919e974315013633acc92e6b11247a940aa905502018be2bb57/manifest.json)

## Gerçek dünya ve strateji belleği ayrıştırılabildi

12 yaşam × 5 kol × 100 gece; 6.000 kol-gece. Üç meta ikizi 75. geceye kadar özdeş; göçte dünya belleği boş.

**Kanıt:** Rapor complete, kaynak ZIP içindeki 4 hash eşleşti, 75/100. gece dünya ve meta hashleri yeniden hesaplandı, 12 ikiz izi eşleşti. Kaynak her gece gerçek JSON durumunu yeniden yüklüyor.

**Sınırlama:** Bağımsız örnek sayısı 12. Önceki tüm şampiyon mekanizmaların birebir entegrasyonu değil; sentetik, kapalı temsil, eşit CPU değil.

**Deney:** Yüz Gece / Zincir Smoke

İlgili ham kayıt: [Manifest](../../research/experiments/orman-yuz-gece-smoke/reports/f31f465b59118079deb7780a16be8cfb6312bae6ce6c34063bc8108f07b0d0bc/manifest.json)

## İlk strateji aktarımı üstünlük göstermedi

Göç sonrası meta %68,72; sıfırlama %70,23; karıştırılmış %69,62; sabit risk %73,77.

**Kanıt:** 12 eşlenmiş yaşam; meta-sıfırlama ortalama -1,51 puan, 0/12 pozitif fark; sabit risk karşısında -5,06 puan. Ham doğruluk ve farklar yeniden hesaplandı.

**Sınırlama:** Betimsel smoke. Bağımsız yeni yapısal dünya aileleri ve güçlü eş-CPU rakipleri yok; stratejinin faydasızlığının genel kanıtı değil.

**Deney:** Yüz Gece / Zincir Smoke

İlgili ham kayıt: [Manifest](../../research/experiments/orman-yuz-gece-smoke/reports/f31f465b59118079deb7780a16be8cfb6312bae6ce6c34063bc8108f07b0d0bc/manifest.json)

## Değişim döneminde hata birikimi

Meta ikizlerinin 51–75. gecelerde %15,55 yanlış tahmini, %84,45 doğruluğu ve %100 kapsaması var.

**Kanıt:** 12 yaşamın ilgili 300 kol-gecesinde doğru/yanlış/kapsama toplamları yeniden hesaplandı. Sabit risk yanlış tahmini %16,95.

**Sınırlama:** Aynı dönem hem drift hem istisna hem kopya yanlış iddia içeriyor; tek neden ayrıştırılmadı. Kapalı gramer bazı koşullu istisnaları temsil edemiyor.

**Deney:** Yüz Gece / Zincir Smoke

İlgili ham kayıt: [Manifest](../../research/experiments/orman-yuz-gece-smoke/reports/f31f465b59118079deb7780a16be8cfb6312bae6ce6c34063bc8108f07b0d0bc/manifest.json)

## İki zaman ölçeği değişen davranışlarda daha iyi betimsel sonuç verdi

Değişim döneminde doğruluk %85,76→%90,21; değişen durumlarda %50,57→%66,40.

**Kanıt:** 64 eşlenmiş yaşamda değişen durum doğruluğu ortalama farkı +15,48 puan, 59/64 pozitif; betimsel bootstrap %95 GA \[12,63;18,46\] puan. Kaynak hashleri ve ham özetler eşleşti.

**Sınırlama:** 15 eşzamanlı Hoeffding karşılaştırmasının hiçbiri +4 puan alt sınırını geçmedi; işlem sayısı yaklaşık iki kat, eş-CPU değil.

**Deney:** Yüz Gece / İkinci Zincir

İlgili ham kayıt: [Manifest](../../research/experiments/orman-yuz-gece-teshis/reports/456ebcde721af9f1ed0e57e0cea19b0cc89b9e4790c79073c21cf238a59370f6/manifest.json)

## Çok yaşamlı meta politika güçlü sabit rakibi geçmedi

Göç sonrası meta %70,12, sıfırlama %69,26, başlangıç stratejisi %70,63, sabit risk %71,32.

**Kanıt:** 64 bağımsız eşlenmiş yaşam; meta-sıfırlama +0,87 puan, betimsel GA \[-0,66;2,52\]; meta-ikili sabit -0,79 puan. Göç öncesi dört meta izi eşit; göçte dünya belleği boş; kaynak ve son bellek hashleri kontrol edildi.

**Sınırlama:** Ortak eğitim artifactına koşullu; yeni dünya grameri ilişkisel adayları zaten içeriyor. Eş-CPU ve uykusuz rakip yok; öğrenmeyi öğrenme kanıtlanmadı.

**Deney:** Yüz Gece / İkinci Zincir

İlgili ham kayıt: [Manifest](../../research/experiments/orman-yuz-gece-teshis/reports/456ebcde721af9f1ed0e57e0cea19b0cc89b9e4790c79073c21cf238a59370f6/manifest.json)

## Genişletilmiş anlam adayları bileşik koşullarda yararlı oldu

Son turda AND %95,31, XOR %100, iç içe koşul %98,44.

**Kanıt:** 56 dünya, koşul başına 8; residual\_expand son tur ham özetleri. Dört kaynak hash eşleşti.

**Sınırlama:** Hazır adaylar önceden hesaplandı, eğitim ve sınav aynı özellik birleşimlerini paylaşıyor; eşit işlem bütçesi yok, serbest sentez veya aktarım kanıtı değil.

**Deney:** Temsilin Keşfi / Smoke

İlgili ham kayıt: [Manifest](../../research/experiments/orman-temsilin-kesfi-smoke/reports/00c7024a50e92d50987223579002c687ea4b759a23004ec7997f6c0ebf375da0/manifest.json)

## Gürültü genişletilmiş adaylarla sahte temsil üretebiliyor

Gürültü koşulunda 8 dünyadan 3 tanesinde gereksiz bileşik aday kabul edildi.

**Kanıt:** residual\_expand accepted\_composition\_rate=0,375; %30 bağımsız ikili etiket çevirme; 8 özellik birleşimi iki nesne grubunda da var.

**Sınırlama:** Küçük betimsel smoke; yeni bağımsız birleşimler ve yapı/gürültü ayrımıyla yeniden sınanmalı.

**Deney:** Temsilin Keşfi / Smoke

İlgili ham kayıt: [Manifest](../../research/experiments/orman-temsilin-kesfi-smoke/reports/00c7024a50e92d50987223579002c687ea4b759a23004ec7997f6c0ebf375da0/manifest.json)

## Görülmemiş birleşimlerde doğrulama kapılı temsil

Üç bileşik koşulda ortalama +18,88 puan; gürültüde gereksiz bileşim 9/16 yerine 0/16.

**Kanıt:** 112 dünya, koşul başına 16; 5 kaynak hash eşleşti. Ayrık keşif, doğrulama ve sınav kombinasyonları.

**Sınırlama:** Betimsel; 0/16 sıfır risk kanıtı değil. İç içe koşul kazanımı yalnız 0,78 puan. Sınırlı gramer, eşit CPU yok.

**Deney:** Temsil ve Onarım Geçidi

İlgili ham kayıt: [Manifest](../../research/experiments/orman-temsil-ve-onarim-gecidi/reports/1326a755fcb8dd13b82247817eab57c109e70ece58908be4a27614b36128e5b6/manifest.json)

## Olay tetiklemeli onarım maliyeti azalttı ancak hedefi geçmedi

İki hızlı yöntemle aynı sonuç, %40,66 daha az sayılan işlem; basit yönteme göre +%20,34 iş.

**Kanıt:** 16 bağımsız yaşam, 4.800 gece. İşlem toplamları 134853117 / 273489111 / 162286071.

**Sınırlama:** İşlem sayacı CPU süresi değil; maliyet hedefi +%10 karşılanmadı. Küçük örneklem.

**Deney:** Temsil ve Onarım Geçidi

İlgili ham kayıt: [Manifest](../../research/experiments/orman-temsil-ve-onarim-gecidi/reports/1326a755fcb8dd13b82247817eab57c109e70ece58908be4a27614b36128e5b6/manifest.json)

## Öğrenilmiş soyutlama ilişkili kavramlarda yararlı

53/64 zincirde kütüphane; ilişkili hedeflerde ortalama +4,25 puan, 24 keşif +16 doğrulama örneğinde %75,29 yerine %81,35.

**Kanıt:** 64 bağımsız zincir, 4.096 hedef yöntem-bütçe sınaması. Kaynak, kütüphane hash ve ham doğruluklar eşleşti.

**Sınırlama:** Keşif amaçlı; sınırlı Boolean gramer, tasarlanmış ortak motif, eşit CPU yok. Her bütçe yeniden fit.

**Deney:** Anlamın Mirası / Smoke

İlgili ham kayıt: [Manifest](../../research/experiments/orman-anlamin-mirasi-smoke/reports/8a7738da4491a8773e682b2a2d8a663bbe77d8c74035dcd6d4fc7068d5006c72/manifest.json)

## Farklı kavramlarda negatif aktarım

Farklı motiflerde öğrenilmiş kütüphane ortalama -3,69 puan; gürültü +0,07, gramer dışı -0,24.

**Kanıt:** 64 eşleştirilmiş zincir, 4 keşif bütçesi; bağımsız sınav kombinasyonları.

**Sınırlama:** Betimsel; önceki arama adayları tüm X üzerinde eşdeğerlik için değerlendiriyordu \(sınav etiketleri kullanılmadı\).

**Deney:** Anlamın Mirası / Smoke

İlgili ham kayıt: [Manifest](../../research/experiments/orman-anlamin-mirasi-smoke/reports/8a7738da4491a8773e682b2a2d8a663bbe77d8c74035dcd6d4fc7068d5006c72/manifest.json)

## Soyut kütüphane ana sınavda sıfırdan öğrenmeyi geçmedi

İlişkili hedeflerde öğrenilmiş kapı %68,29, sıfırdan %69,33; fark -1,04 puan, eşzamanlı yaklaşık güven aralığı \[-1,87,-0,21\].

**Kanıt:** 1024 bağımsız zincir, 819 dolu kütüphane, 98.304 yöntem-kavram-bütçe sınaması; kaynak ve kütüphane hashleri, ham skorlar ve 20 karşılaştırma yeniden doğrulandı.

**Sınırlama:** Sabit Boolean gramer; kapılı arama iki kola bölünüyor. Aday sınırı eşit, CPU maliyeti eşit değil; doğrulama bilgisi 16 ek satır.

**Deney:** Anlamın Mirası / Ana Lab

İlgili ham kayıt: [Manifest](../../research/experiments/orman-anlamin-mirasi/reports/65ec63392bb724cbde64b830c777e8c2163037c352dd79b3341f093e3ad3dd22/manifest.json)

## Aktarım kapısı farklı yapıda negatif aktarımı engellemedi

Farklı motiflerde kapılı kütüphane %66,11, sıfırdan %68,92; fark -2,82 puan, eşzamanlı yaklaşık aralık \[-3,59,-2,04\].

**Kanıt:** 1024 eşleştirilmiş zincir; önceden tanımlı birincil geçit başarısız. İlişkili hedeflerde güçlü genel kapılı rakibe fark +1,01 puan, hedef +3 puan aşılmadı.

**Sınırlama:** Kapı reddedildiğinde yarım bütçeli tabana dönülüyor; bu nedenle sonuç kütüphanenin kendisini tek başına izole etmiyor.

**Deney:** Anlamın Mirası / Ana Lab

İlgili ham kayıt: [Manifest](../../research/experiments/orman-anlamin-mirasi/reports/65ec63392bb724cbde64b830c777e8c2163037c352dd79b3341f093e3ad3dd22/manifest.json)

## Geçmiş kayıtların yeniden araştırılmasında kütüphane üstünlüğü gösterilemedi

İlişkili hedeflerde öğrenilmiş tekrar %69,14, kütüphanesiz tekrar %69,24; gürültülü hedeflerde ilk %83,50, öğrenilmiş tekrar %80,57.

**Kanıt:** 64 bağımsız zincir. Kaynak hashleri ve dünya skorlarından yeniden hesaplanan 20 özet doğruluk uyuşuyor. İlişkili öğrenilmiş eksi soğuk tekrar farkı -0,10 puan; raporun eşzamanlı yaklaşık aralığı \[-2,41,+2,21\] puan.

**Sınırlama:** Sabit Boolean grameri. Aynı 16 doğrulama örneği iki kez kullanıldı; ilk arama yarım aday bütçeli. CPU maliyetleri eşit değil. Bilgi darboğazı teşhisi henüz hipotez.

**Deney:** Geçmişin Aydınlanması / Smoke

İlgili ham kayıt: [Manifest](../../research/experiments/orman-gecmisin-aydinlanmasi-smoke/reports/bb7706d9f55c947c25e22f361d03524d830a00a1d33339405e5c7d2f4775372d/manifest.json)

## Öğrenilmiş dönüşüm önseli az keşif örneğiyle aktarım kazancı sağladı

Dört keşif kaydında ilişkili hedef doğruluğu %75,11 → %91,32; gürültülü hedeflerde %56,63 → %79,02.

**Kanıt:** 128 bağımsız zincir; ilişkili 4 örnekte +16,21 puan, raporun eşzamanlı yaklaşık aralığı \[+10,72,+21,70\] puan. Paket ve kütüphane hashleri, doğru/yanlış/toplam özetleri yeniden denetlendi.

**Sınırlama:** Hazır kök çapasına ve 48 davranış adayına dayanır. Dört ek eski doğrulama kaydını da kullanan soğuk yöntem %95,06; tüm kanıtları kullanan eşit karşılaştırma eksik. Gerçek Türkçe ve eşit toplam CPU kanıtı değil.

**Deney:** Anlamın Dönüşümleri / Köprü Smoke

İlgili ham kayıt: [Manifest](../../research/experiments/orman-anlamin-donusumleri-smoke/reports/ca89076d039947ba08e2eaada8aaf73b9f718899dfd3966ce26f4ba1ba3b68bc/manifest.json)

## Sert kabul kapısı olumsuz aktarımı azaltırken faydalı aktarımı da sınırlandırdı

Dört keşif kaydında değişmiş anlamlarda kütüphane %66,65, soğuk ve kapılı yöntem %75,14; ilişkili hedeflerde kapılı %83,54, düz kütüphane %91,32.

**Kanıt:** Aynı 128 bağımsız zincir; ham sayımların özetleriyle uyumu doğrulandı.

**Sınırlama:** Kapı dört eski kaydı yalnızca seçim için kullanır; sonuçlar yumuşak karışımın üstünlüğünü kanıtlamaz. Kapalı hipotez uzayı, sentetik gürültü ve sabit eşik.

**Deney:** Anlamın Dönüşümleri / Köprü Smoke

İlgili ham kayıt: [Manifest](../../research/experiments/orman-anlamin-donusumleri-smoke/reports/ca89076d039947ba08e2eaada8aaf73b9f718899dfd3966ce26f4ba1ba3b68bc/manifest.json)

## Eşit hedef kanıtıyla öğrenilmiş dönüşüm aktarımı

İlişkili iki örnekte açık karışım %54,73, açık soğuk %36,32; dört örnekte %86,27 ve %73,98.

**Kanıt:** 2048 bağımsız zincir; iki örnekte +18,41 puan, eşzamanlı yaklaşık güven aralığı \[+16,81,+20,00\]. Yanlış oran farkı -0,29 puan. Kaynak hashleri, 4096 kütüphane hashi ve ham sayımlar denetlendi.

**Sınırlama:** Kaynak görevlerin ek bilgi ve hesaplama maliyeti vardır. Kökler, nesne adları, ek yuvaları ve 48 aday hazır; doğal Türkçe değil.

**Deney:** Anlamın Dönüşümleri / Ana Lab

İlgili ham kayıt: [Manifest](../../research/experiments/orman-anlamin-donusumleri/report_zips/e3b7455694e49acffe7dd16d1323e9e06d1142f7f02813403aeadad8a9bcb307/manifest.json)

## Düzenli gramer dışı davranışta yanlış güven sürüyor

Açık karışım yanlış tahmin oranı 4 hedef örnekte %14,44, 12 örnekte %18,76. Değişmiş anlamda 2 örnekte soğuk %36,66, karışım %31,19.

**Kanıt:** 2048 eşleştirilmiş zincir; gramer dışı 12 örnekte 32265/172032 yanlış. Belirsiz kök koşulunda 4 örnekte 73666 doğru ve sıfır yanlış, ancak tüm yalın biçimlerde çekimser.

**Sınırlama:** Uniform açık kanal deterministik yeni yasa keşfetmez. Sıfır gözlenen hata sıfır risk kanıtı değildir.

**Deney:** Anlamın Dönüşümleri / Ana Lab

İlgili ham kayıt: [Manifest](../../research/experiments/orman-anlamin-donusumleri/report_zips/e3b7455694e49acffe7dd16d1323e9e06d1142f7f02813403aeadad8a9bcb307/manifest.json)

## Gizli kök biçiminde anlam aktarımı

İlişkili dört örnekte karışım %85,79; soğuk %72,97. Ek tuzağında aktarım 36/128 doğru kök, 0/128 yanlış; otomatik kesme 128/128 yanlış.

**Kanıt:** 128 zincir; eşleştirilmiş fark +12,82 puan, düzeltilmiş yaklaşık aralık \[+6,94,+18,70\]. Kaynak ve kütüphane hashleri, ham toplamlar eşleşti.

**Sınırlama:** Bilinen ek yazımı ve gruplandırılmış kayıtlar; iki biçimin aday kesişimi kökü ele verebilir. Sıfır gözlenen hata sıfır risk değildir.

**Deney:** Kökün Sınırı / Smoke

İlgili ham kayıt: [Manifest](../../research/experiments/orman-kokun-siniri-smoke/report_zips/ecd8141cc3088de149dd80e2d5df42d0c2a2f88f31f7c0e1d563314fd1f1517a/manifest.json)

## Düzenli gramer dışı yanlış güven artışı

Karışım yanlış oranı 4 örnekte %15,68, 12 örnekte %19,49.

**Kanıt:** 128 zincir; sırasıyla 1686/10752 ve 2096/10752 yanlış tahmin.

**Sınırlama:** Açık kanal düzgün rastgele; yalnız ortak gramer dışı sentetik koşul, doğal dil değil.

**Deney:** Kökün Sınırı / Smoke

İlgili ham kayıt: [Manifest](../../research/experiments/orman-kokun-siniri-smoke/report_zips/ecd8141cc3088de149dd80e2d5df42d0c2a2f88f31f7c0e1d563314fd1f1517a/manifest.json)

## Gizli kökte aktarım yeniden doğrulandı

Dört örnekte tablo kanallı aktarım %85,67, aynı kanallı sıfırdan %72,79.

**Kanıt:** 1024 zincir, +12,88 puan, düzeltilmiş aralık \[+10,76,+15,00\].

**Sınırlama:** Bilinen ekler, gruplandırılmış hedefler, sentetik sonlu gramer; doğal dil değil.

**Deney:** Kökün Sınırı / Ana Lab

İlgili ham kayıt: [Manifest](../../research/experiments/orman-kokun-siniri/report_zips/e6056ecc197e86add7973aa1e68cf6f4fd5123e20cc6b9dfa330dd2e25295a1d/manifest.json)

## Tablo ve veto güven sorununu çözmedi

48 gözlemde görülmemiş hücrelerde yanlış oranı düzgün kanal %23,11, tablo %19,09, yapısal tablo+veto %12,87.

**Kanıt:** Tablo farkı -4,02 puan, aralık \[-5,34,-2,70\]; önceden belirlenen -3 puan üst sınırı geçilemedi. Veto doğru oranını %62,82’den %44,14’e düşürdü.

**Sınırlama:** Aynı yüzey ve durum hücresi tablosu yeni hücreye genellemez; veto kalibre edilmiş bir test değil.

**Deney:** Kökün Sınırı / Ana Lab

İlgili ham kayıt: [Manifest](../../research/experiments/orman-kokun-siniri/report_zips/e6056ecc197e86add7973aa1e68cf6f4fd5123e20cc6b9dfa330dd2e25295a1d/manifest.json)

## Ortak kök kabulü düşük ve eşdeğer çiftler ayrışmıyor

12 örnekte gerçek tersinir çiftlerde 53/1024, sahte eşdeğer çiftlerde 48/1024 kabul; farklı davranışlı sahte çiftlerde 0/1024.

**Kanıt:** Ortak kök kabul hedefi %70 geçilemedi.

**Sınırlama:** Gözlemsel eşdeğer çiftler verilen kanıtla tanımlanamaz; aday kabulü otomatik birleştirme değildir.

**Deney:** Kökün Sınırı / Ana Lab

İlgili ham kayıt: [Manifest](../../research/experiments/orman-kokun-siniri/report_zips/e6056ecc197e86add7973aa1e68cf6f4fd5123e20cc6b9dfa330dd2e25295a1d/manifest.json)

## Yerel karşı kanıt yanlış güveni düşürdü

48 gözlemde dengeli kapsama ile karmaşık gramer dışı yanlış %19,97→%0,94; bağlamsal %11,95→%0,96. İlişkili doğruluk %100 korundu.

**Kanıt:** 128 eşleştirilmiş zincir, ayrık gözlem ve sınav hücreleri; kaynak ve kütüphane hashleri doğrulandı.

**Sınırlama:** Biçim düzeyinde veto; nadir sorunlu biçimde doğru %53,39, yanlış %6,77. Bağımsız kaynak kimliği yok; doğal Türkçe değil.

**Deney:** Bilinmeyenin İzi / Smoke

İlgili ham kayıt: [Manifest](../../research/experiments/orman-bilinmeyenin-izi-smoke/report_zips/2412e25c7d5cfd43ee5d3885e240e7beb68ab12cd0305d0d4320df73a65b5d9f/manifest.json)

## Komşuluk kalkanı doğru bilgiyi kısmen koruyor

48 gözlemde eski biçim vetosu yerine geniş tarama ve Hamming kalkanı nadir biçim doğruluğunu artırdı, yanlışları azalttı.

**Kanıt:** 1024 bağımsız zincir; nadir birleşik biçim doğru %54,92 → %72,40; yanlış %6,45 → %2,46; ilişkili doğru %99,95 → %99,87.

**Sınırlama:** Politika ve karar kuralı birlikte değişiyor; 4 betimsel başarı koşulunun tümünü hiçbir yöntem karşılamadı. Yapay sonlu gramer, kaynak kimlikleri ve durum bitleri hazır.

**Deney:** Bilinmeyenin İzi ana araştırma

İlgili ham kayıt: [Manifest](../../research/experiments/orman-bilinmeyenin-izi/report_zips/a02a6f8d0e9852196d7a8bddf660e48ff2b660ba462bc6b884adb857e717e1ae/manifest.json)

## Kalibrasyon bütün cevapları susturdu

Ayrı kalibrasyon zincirlerinde risk kontrolü tüm bütçelerde 1,01 güven eşiğini seçti.

**Kanıt:** 256 kalibrasyon ve 1024 sınav zinciri; 24/48/96 gözlemde eşik 1,01, doğru ve yanlış tahmin oranı %0.

**Sınırlama:** Sabit güven eşiği ailesi ve aynı üretici dağılımı; sonuç conformal risk kontrolünün genel başarısızlığı değildir.

**Deney:** Bilinmeyenin İzi ana araştırma

İlgili ham kayıt: [Manifest](../../research/experiments/orman-bilinmeyenin-izi/report_zips/a02a6f8d0e9852196d7a8bddf660e48ff2b660ba462bc6b884adb857e717e1ae/manifest.json)

## Yerel kural bağlamsal istisnayı öğrenebiliyor

Denetim, temsil edilemeyen koşullarda aşırı uyumu azaltırken bağlamsal öğrenmeyi kısmen korudu.

**Kanıt:** 128 zincir, 60 girişim; bağlamsal birleşik biçim doğruluğu %15,56 → %79,49; karmaşık yanlış denetimsiz %68,03, denetimli %9,31.

**Sınırlama:** Hazır aday grameri, LOCO bağımsız doğrulama değil; hiçbir kol dört hedefi birlikte geçmedi.

**Deney:** İstisnanın Sınırı smoke

İlgili ham kayıt: [Manifest](../../research/experiments/orman-istisnanin-siniri-smoke/report_zips/4fe6287ac807686f9f35ae03d3c473aedf8b4e1a5df749ab98d8a87abd114863/manifest.json)

## Üç çelişki eşiği geriye dönük sızıntıyı azalttı

Kural kabul edilmediyse üç doğrulanmış çelişkide biçim vetosu uygulandı.

**Kanıt:** 128 zincir; karmaşık birleşik yanlış %9,31 → %2,86; bilinmeyen dönüşüm %7,03 → %0; nadir doğru %71,61 → %70,83; bağlamsal doğru %79,49 → %77,08.

**Sınırlama:** Eşik aynı smoke gözlemleri görüldükten sonra önerildi; bağımsız doğrulama değil, sıfır gözlenen hata sıfır risk anlamına gelmez.

**Deney:** İstisnanın Sınırı smoke kayıtlarının yeniden analizi

İlgili ham kayıt: [Manifest](../../research/experiments/orman-istisnanin-siniri-smoke/report_zips/4fe6287ac807686f9f35ae03d3c473aedf8b4e1a5df749ab98d8a87abd114863/manifest.json)

## Hücre sonucu veren öğretmenin üstünlüğü gösterilmedi

Öğretmen örnek sonuç sağladı, yapı veya ilişki öğretmedi.

**Kanıt:** 60 girişim; bağlamsal doğru bağımsız %76,24 öğretmen %74,67; nadir %66,73 ve %67,77.

**Sınırlama:** Simülasyon, yanıt verememe ve hata; eşit girişim fakat eşit yanıt veya hesaplama değil; farklar istatistiksel olarak desteklenmedi.

**Deney:** İstisnanın Sınırı smoke

İlgili ham kayıt: [Manifest](../../research/experiments/orman-istisnanin-siniri-smoke/report_zips/4fe6287ac807686f9f35ae03d3c473aedf8b4e1a5df749ab98d8a87abd114863/manifest.json)

## Kademeli Kalkan hatayı azaltıyor ama güvenlik hedefini tam geçmedi

512 yeni zincir; 3 çelişki eşiği 6 hedefin 4’ünü karşıladı.

**Kanıt:** Karmaşık birleşik yanlış %9,70 → %3,16, genel %3,58 → %1,92; bilinmeyen birleşik %5,78 → %0,016; nadir doğru %73,39 → %72,62.

**Sınırlama:** Betimsel eşikler risk garantisi değildir; aynı sentetik üreteç, kalıcı Brain yazımı yok.

**Deney:** Kademeli Kalkan

İlgili ham kayıt: [Manifest](../../research/experiments/orman-kademeli-kalkan/report_zips/9ea919da503eb81c641851720231e3f8e6578b26eb35cf3edf71e8fe36ec0e57/manifest.json)

## Kalan hataların çoğu diğer biçimlere sızıyor

Karmaşık koşulda 472 kalan yanlışın 278’i sorunlu biçim dışında.

**Kanıt:** Birleşik biçimde 194 yanlış: 26 kabul edilen yama, 168 yamasız; diğer biçimlerde 278.

**Sınırlama:** Hata dağılımı nedensellik kanıtı değil; tek biçimde bozulma olan sentetik koşul.

**Deney:** Kademeli Kalkan rapor denetimi

İlgili ham kayıt: [Manifest](../../research/experiments/orman-kademeli-kalkan/report_zips/9ea919da503eb81c641851720231e3f8e6578b26eb35cf3edf71e8fe36ec0e57/manifest.json)

## Tek biçim varsayımıyla anlam yalıtımı

512 bağımsız zincir; 8/8 betimsel hedef geçti.

**Kanıt:** Parity birleşik yanlış %2,36 → %0,505; diğer biçimlerde %1,590 → %0,825; normal doğru %99,81 korundu.

**Sınırlama:** Tek kirli biçim önseli, sentetik dünya. Parity birleşik yanlış üst sınırı %3,86; güvenlik sertifikası değil. Kalıcı Brain ve öğretmen yok.

**Deney:** Anlamın Yalıtımı

İlgili ham kayıt: [Manifest](../../research/experiments/orman-anlamin-yalitimi/report_zips/b1e8d5aaea180d6979a8e966baa4eff49a9070d3230e953fd82819528ba904ee/manifest.json)

## Çoklu bozulma ve seyrek istisna körlüğü

24 zincir; çoklu bozulmada sağlam biçimler korundu, seyrek sapmalar bulunamadı.

**Kanıt:** Nadir istisna 0/24; karışık bozulma 24/48; bağlamsal doğru multi %97,22, katı karantina %75. Üçlü bozulmada 20/24 tam küme.

**Sınırlama:** Biçim düzeyinde bozulma, sentetik dünya, 24 zincir; katı karantina tanı kolu, kalıcı yazım yok.

**Deney:** Anlamın Dayanıklılığı \(Smoke\)

İlgili ham kayıt: [Manifest](../../research/experiments/orman-anlamin-dayanikliligi-smoke/report_zips/e8745ec4d2e38863ccdc43465a82e49c3d928478532ab349af78c5d71314bb91/manifest.json)

## Seyrek istisnaların tespiti ve Echo yanlış alarmları

48 zincir, 12 koşul, 5 kol; seyrek karışım nadir ve çoklu bozulma tespitini artırdı, Echo doğru oranını düşürdü.

**Kanıt:** Nadir tespit 0/48 → 32/48; gerçek istisna gözlenen 36 dünyada 32 tespit; karışık 48/96 → 78/96; üçlü 132/144 → 142/144; Echo doğru %100 → %82,81, yanlış alarm 1 → 33, yanlış cevap 0. 11/11 kaynak hash eşleşti. Echo ortalama bağımsız gözlem 48,33/48 hücre.

**Sınırlama:** Sabit %12 gürültü, sentetik veri, hücreye özgü kaynak kimlikleri, yalnız 1,007 bağımsız gözlem/hücre; nedensel ayrıştırma henüz doğrulanmadı. 6/8 hedef geçti, ana sisteme kabul edilmedi.

**Deney:** Anlamın İnce Sınırları \(Smoke\)

İlgili ham kayıt: [Manifest](../../research/experiments/orman-anlamin-ince-sinirlari-smoke/report_zips/f233b4ffb06c8e061ff3429f53f85f5311cc1b2dda9cfb89435008dcec9e176f/manifest.json)

## Kaynak güvenilirliği ve seyrek istisna darboğazı

48 zincir, 14 koşul; 9 ölçütün 8’i geçti. Öğrenilen ortak kaynak gürültüsü yararlı, nadir istisna tespiti yetersiz.

**Kanıt:** Sabit-alt → öğrenilen-alt Echo doğru %99,39 → %99,91; kaynak en gürültülü 45/48, offgrid 48/48. Nadir istisna gözlenen 32 dünyada 14 tespit; 53 gözlenen gerçek istisna hücresinin 16’sı bağımsız tekrar aldı, 7’si tespit edildi \(7’si de tekrar alanlarda\). Echo+rare 62 hücre, 14 tekrar, 6 tespit.

**Sınırlama:** Yeni pasif gözlem düzeni, sentetik kaynak kimlikleri; eski deney ile doğrudan karşılaştırma değil. 13/13 kaynak hash eşleşmesi. Aktif seçici, insan öğretmeni, kalıcı yazım yok.

**Deney:** Kaynağın Güvenilirliği \(Smoke\)

İlgili ham kayıt: [Manifest](../../research/experiments/orman-kaynagin-guvenilirligi-smoke/report_zips/389510486da2a20322f23a154b84da7f2472938cbd1520f11442854acad67d1a/manifest.json)

## Aktif keşif ve yerel kapsam darboğazı

24 zincir, 11 koşul, 8 kol; 9/9 betimsel ön eleme. Aktif gözlem nadir hücre tespitini güçlendirdi; yerel yama ve öğretmen genelleme kazancı henüz yok.

**Kanıt:** Eski pasif 4/60, iki ölçekli pasif 12/60, eski ve iki ölçekli aktif 58/60; aktif bağımsız tekrar 60/60, sıfır yanlış hücre alarmı nadir koşullarda. 8 kabul edilen yamanın sınav kapsamı 0 hücre; Dream 98 soru \(17 bilmiyorum\), zorunlu 1584; teacher\_gap 14/28 → 22/28 tespit, doğruluk kazanımı yok. 15/15 kaynak hash eşleşti.

**Sınırlama:** Sentetik 96 hücre, ayrık sınav; eski/yeni aktif eşit tespit, hız ve zor bütçe katkısı belirsiz. Öğretmen simüle, kalıcı Brain yok; güvenlik sertifikası değil.

**Deney:** Keşif ve Öğretmen \(Smoke\)

İlgili ham kayıt: [Manifest](../../research/experiments/orman-kesif-ve-ogretmen-smoke/report_zips/3264adc962539d9dc38a5a6ac2ca4e4b173be7dfc9e2665a9a0ce34b53cdb92c/manifest.json)

## Bağımsız kapsam doğrulaması ve ilk öğretmen genellemesi

24 bağımsız dünya, 6 koşul, 9 kol. 7/7 betimsel ön eleme geçti.

**Kanıt:** Sleep 30 kabul edilmiş yama, 123 yeni doğru, yama kaynaklı yanlış 0. Teacher\_gap 8/124 → 29/124 doğru istisna. Gürültülü Dream kolunda 10 doğru cevap çekimserliğe döndü; tek dünyada gerçekleşti. Aynı öğrenme izleriyle 2×2 yeniden hesaplama: ordinary doğrulama izi ile her iki kol 30 doğru, teacher doğrulama izi ile her iki kol 20 doğru. 16/16 kaynak hash eşleşti.

**Sınırlama:** Sentetik XOR maskeleri; doğrulama teacher\_gap erişiminden muaftı; 24 zincir, kalıcı Brain yok. Gürültü farkı tek dünya, 2×2 tanısı aynı dünya ve sabit izler için, genel nedensel iddia değil.

**Deney:** Anlamın Kapsamı \(Smoke\)

İlgili ham kayıt: [Manifest](../../research/experiments/orman-anlamin-kapsami-smoke/report_zips/8a733c73da5c0436b65396b6a12cbdb7a0437204f0fc5a057ee4e325f27476df/manifest.json)

## Kalıcı bellekte kullanım izni gerilemesi

24 dünya, 20 gece, 1440 döngü; 5/10 geçit. Kalıcı yamalar güvenli kaldı, temel cevaplarda çekimserlik gerilemesi oluştu.

**Kanıt:** Birleşik 39 yama, 1119 yama kullanımı, sıfır yama hatası; 4152 değişmemiş eski doğru durumun 538 tanesi çekimserliğe dönüştü. Gürültülü Sleep 2880 sıradan edinim ve 733 doğru; birleşik 2585 sıradan edinim, 295 öğretmen sorusu, 543 doğru; her ikisi 8 yanlış. Öğretmen normal edinim bütçesinden düşülüyor; temel posterior öğretmen yanıtını doğrudan almıyor.

**Sınırlama:** Sentetik 96 hücre, sabit doğrulama kümesi, 6 zincir/senaryo; sıfır yama hatası garanti değildir. Bütçe farkı ile izin penceresinin nedensel katkısı ayrı ölçülmedi.

**Deney:** Yüz Geceye Köprü

İlgili ham kayıt: [Manifest](../../research/experiments/orman-yuz-geceye-kopru-smoke/report_zips/d1f86c74861e2e1d5eb94fa96adcb11bfd2989864ad489455cb5c4352204a87e/manifest.json)

## Kalıcı kullanım izni ve kademeli edinim ihtiyacı

24 dünya, 20 gece, 4 kol, 10/12 geçit. Kalıcı izin ve ayrılmış öğretmen bütçesiyle gerileme görülmedi; başlangıç kök kabulü ve sinerji gücü yetersiz.

**Kanıt:** Birleşik 0/7527 gerileme, 1920/1920 yeniden yükleme, 44 yama ve 0/925 yama hatası. İlk üç erişim sonrası gecede Sleep 20, Dream 13, ek Sleep 20, birleşik 38; Sleep farkı 1/6 zincirde \(işaret testi p=0,5\). Gürültülü kolda eşit 2443 doğru ve 53 yanlış, öğretmen çağrısı sıfır. 17/17 kaynak hash eşleşti.

**Sınırlama:** Sentetik dünya, tekrar kullanılan doğrulama hücreleri, 6 zincir/senaryo, R1 ile farklı tohumlar. Gürültülü öğretmen sınaması boş; kök ve yama tam revizyonu yok. Sıfır hata güvenlik garantisi değildir.

**Deney:** Yüz Geceye Köprü R2

İlgili ham kayıt: [Manifest](../../research/experiments/orman-yuz-geceye-kopru-r2-smoke/report_zips/34225da2b666433e9a190c820b221ea54b2c382650b9f3402b859fe30e5972aa/manifest.json)

## Kademeli kök kilidi ve öğrenilmemiş istisna hataları

120 dünya, 20 gece, 12000 döngü, 12/16 geçit. Sabit dünyalarda 0/34543 gerileme, 204 yama, 0/3777 yama hatası.

**Kanıt:** 18/18 kaynak hash eşleşti. 96 sabit dünyanın 11’i kök öğrenemedi. 19 uygun drift dünyasında 14 tam toparlanma. Aynı sabit dünya/sınav/gece eşlerinde R3 1693, R2 1513 hata; 1250 ortak, 443 yalnız R3, 263 yalnız R2. Her iki kolda tüm hatalar doğru kök altında gerçek istisna hücresinde, yanlış kök kaynaklı hata sıfır.

**Sınırlama:** Sentetik dünya ve seçilmiş başarısız tohumlar teşhis içindir; hatanın nedeni henüz nedensel olarak ayrıştırılmadı. Sıfır yama hatası kesin güvenlik garantisi değil.

**Deney:** Yüz Geceye Köprü R3

İlgili ham kayıt: [Manifest](../../research/experiments/orman-yuz-geceye-kopru-r3/report_zips/8412b00fb32804e8be22e429c3637118e22d53d85d6e0ad17a4d5c4fbcf7cc2f/manifest.json)

## İşlevsel eşdeğer hipotezlerin güven tavanı

Birikimli kanıt ve kök odaklı seçici 11 sabit ve 5 drift çıkmazını çözmedi. 48 hipotez, 96 hücre üzerinde 34 farklı davranış sınıfına ayrılır.

**Kanıt:** 21/21 kaynak hash eşleşti. 11 sabit dünyada doğru davranışı temsil eden altı eşdeğer kimliğin en yüksek bireysel güven tavanı 14/19; kabul eşiği 0,90. Drift tavanları 1/6, 1/2 veya 14/19.

**Sınırlama:** Sentetik 96 hücrelik kapalı uzay; yeni bağlamlarda eşdeğerlik garanti değil. Sınıf düzeyindeki çözüm henüz deneyle doğrulanmadı.

**Deney:** Çıkmazdan Kurtuluş

İlgili ham kayıt: [Manifest](../../research/experiments/orman-cikmazdan-kurtulus/report_zips/6f0d50721c70f0dc49092362969628a82657f6feb5823b18e5802f1a5c950676/manifest.json)

## Eşdeğer sınıflarla kök edinimi

11/11 takılı sabit ve 4/5 takılı drift dünyasında iki sınıf yöntemi de kök kurtardı.

**Kanıt:** 24/24 kaynak hash eşleşti. Dengeli sınıfta 11 sabit dünyada 1362 doğru, 82 istisna hatası, sıfır yanlış kök. İki başarısız drift vakasında 12. gece yeni ancak yalnız 48/96 hücreyi açıklayan kök kabul edildi; 16. geceye kadar düzeltilemedi.

**Sınırlama:** Seçilmiş sentetik vakalar, altı gece, beş yeni dünya; geniş genelleme yok. Önsel üstünlüğü ve gerçek drift güvenliği kanıtlanmadı.

**Deney:** Anlamın İkizleri

İlgili ham kayıt: [Manifest](../../research/experiments/orman-anlamin-ikizleri/report_zips/7a254bb039f1fa40ca39b03fc91cbb19d77d24bef3c188838f21ecb609816057/manifest.json)

## Geçiş askısı ve kapsam freninin ayrılması

Geçiş freni tutuldu; pozitif komşuluk freni reddedildi.

**Kanıt:** 26 dünya; geçiş/kök hatası 261→0, doğru 2846→3044; takılı drift 5/5; pozitif kapsam freni sabit son gece normal doğruluğunu %47,18 düzeyine indirdi. 118 istisna hatasının 108 öncesinde aynı gerçek yama bölgesinden en az bir doğru train gözlemi, 37 öncesinde iki farklı kaynak desteği vardı \(gece sonuna kadar, değerlendirme amaçlı gerçek bölge eşlemesi\).

**Sınırlama:** Seçilmiş 26 sentetik dünya, altı gece; sıfır geçiş hatası evrensel garanti değil. 108 gözlem, sınav hücresinin kendisi değil gerçek bölge içindeki gözlem; iki kaynak desteği tüm kaynakların uzlaşması anlamına gelmez.

**Deney:** Anlamın Frenleri

İlgili ham kayıt: [Manifest](../../research/experiments/orman-anlamin-frenleri/report_zips/1e3f3c2899e1b21d4c73aa9258095f6e2da5b91dda04e2520ace9bafe4f8f6f7/manifest.json)

## İstisna avcısı ve dar yama tuzağı

Geçici kalkan sınırlı koruma sağladı; edinim önceliği daha dar yamalar ve geçiş hatası üretti.

**Kanıt:** Kontrol 3044 doğru/118 yanlış, kalkan 3035/105, avcı 3017/138, birleşik 3008/106. Kontrol L=1,2,1; avcı L=2,2,2,2,2. 27/27 kaynak hash doğrulandı.

**Sınırlama:** Seçilmiş 26 dünya, altı gece; gecikmeli erişim açılmadan bitti. Dar kapsamın nedeni henüz ayrıştırılmadı.

**Deney:** İstisnanın Peşinde

İlgili ham kayıt: [Manifest](../../research/experiments/orman-istisnanin-pesinde/report_zips/81fea0dbb90723e6618f4545f8d70d04e3ff31064d2d31814fb5d7da4aee3357/manifest.json)

## Geniş yama sırası ve genel askı çakışması

26 dünya, dört kol; yeni kuyrukta 7/7 tek koşullu yama; birleşik 165 yanlış, kontrol 197 yanlış.

**Kanıt:** Erişim açıldıktan sonraki üç gecede 37→39 doğru istisna; son kuyruk 23→23. İki delayed dünyasında 11. gece askı ve 12. gece devam. Altı tetik hücresinin ikisi aynı gece bağımsız kaynaklarla eski temel değerde uzlaşmış, beşi geçmiş gecelerde en az iki kaynakla eski temel değerini desteklemiş; hiçbir kabul edilmiş yama tetik hücrelerini kapsamıyor.

**Sınırlama:** Seçilmiş sentetik dünyalar; birikimli kaynak desteği aynı gece uzlaşısı değildir. Yerel istisnalar zamanla değişebilir. Kuyruk müdahaleleri birlikte uygulanmış; yeniden koşulmadı.

**Deney:** Öğrenmenin Tamamlanması

İlgili ham kayıt: [Manifest](../../research/experiments/orman-ogrenmenin-tamamlanmasi/report_zips/b4359fe85c1977abafba2987e7de3549089468bb1d06b21d03cfcc4c58d32ab6/manifest.json)

## Yerel istisna ve kök değişimini ayırmak

Seçilmiş 11 dünyada çapa ve olasılıksal askı çıkışı iki yanlış askıyı çözdü.

**Kanıt:** 8/8 drift doğru son kök, sıfır geçiş ve yanlış kök hatası; sabit askı geceleri 4→2. Kontrol 1534 doğru/67 yanlış, iki yeni kol 1508/68. 30/30 kaynak hash eşleşmesi.

**Sınırlama:** Seçilmiş küçük dünya seti; çapa ve Bayes kolları aynı çıktıyı verdi. Ek doğru kaybı var, kesin güvenlik veya Bayes faktörünün bağımsız yararı kanıtlanmadı.

**Deney:** Anlamın Değişimi

İlgili ham kayıt: [Manifest](../../research/experiments/orman-anlamin-degisimi/report_zips/e49ef55f748cff63979791a9c97d8a9784017e92a50ef8cea987dbfc241259da/manifest.json)

## Çok kavramlı yaşamda bütünleşik öğrenme

64 yaşam, 40 gece, 9 kol; 11/14 geçit geçti. Tam çekirdek genel doğrulukta en yüksek sonucu verdi; aktarım ve ek bütçeli Sleep karşısında Dream üstünlüğü doğrulanmadı.

**Kanıt:** 242.735/273.408 doğru; 0/9.798 yama hatası, 0 drift/kök hatası; 392/231.449 sabit bilgi gerilemesi; 91 yanlış kayıt-gece durumunun tamamı freeze durumunda, yaşam sonunda 0 yanlış kayıt. Negatif kontrolde yaşam sonunda 2.648 yanlış kayıt.

**Sınırlama:** Sentetik 96 hücreli uzay, tekrarlanan sınav hücreleri, 64 bağımsız yaşam; öğretmen simülasyonu. Askı ve aktif yanlış kayıt ayrı tutulmalı. Geç kavramlarda öğretmen ihtiyacı sıfır olduğundan öğretmen maliyeti aktarım kazancı ölçülemedi.

**Deney:** Gece Vardiyası — Yüz Geceye Doğru

İlgili ham kayıt: [Manifest](../../research/experiments/orman-gece-vardiyasi-yuz-geceye-dogru/report_zips/e807a3cce33b57e88ebb792e17b11f5e2e86d847375d514c6aec68fd894d9323/manifest.json)

## Yüz Gece: erken aktarım ve kalıcı kabul darboğazı

32 yaşam, 100 gece, 16 kavram, 9 kol; 9/16 geçit. Gerçek aktarım erken sonsal güveni artırdı, aktif öğrenici pasifin gerisinde kaldı.

**Kanıt:** Tam Orman 342.182/768.000 doğru, pasif 480.723/768.000. 2 gözlem ortak ön ekinde doğru sınıf sonsalı ortalama +17,1466 puan; Holm p=5,36e-9. 0/23.825 yama hatası, 116 yanlış kök cevabı, 452/336.723 tüm koşullarda eski doğru kaybı. Önceki kaynak paketinin 31/31 hash eşleşmesi kontrol edildi.

**Sınırlama:** Sentetik dünyalar; erken sonsal aktarım, kalıcı öğrenme hızının kanıtı değil. Pasifin gerçekleşen normal ve doğrulama maliyetleri daha yüksek. Ortak önceden belirlenmiş kavram takvimi; askıdaki kavramlar küresel bütçeyi domine etmiyor. Üç gece penceresi ve doğrulama seçiminin nedensel katkısı henüz ayrıştırılmadı.

**Deney:** Yüz Gece

İlgili ham kayıt: [Manifest](../../research/experiments/orman-yuz-gece/report_zips/dac12ebcd58643ee7f13efe4348d855941d50e5937e50f7eebb0bd3c87788d4f/manifest.json)

## Doğrulama önceliği kıt gözlem darboğazını açtı

8 yaşam, 32 gece, 12 kavram, 5 yöntem. Tamamlama 8/8 yaşamda kontrolü ve pasifi geçti.

**Kanıt:** Doğru 24939→32383; pasif 28369. Geç kök 3→31/48, pasif 26/48. 0/626 yama hatası, 0 aktif yanlış bellek, 0 drift gecikmesi. Birikim 216, birleşik 191 drift gecikme hatası. Maliyet 11332/11792/11594 \(kontrol/tamamlama/pasif\).

**Sınırlama:** Kısa sentetik kesit; toplam maliyet eşit değil; 100 gece doğrulaması bekliyor.

**Deney:** Kanıtın Sabrı

İlgili ham kayıt: [Manifest](../../research/experiments/orman-kanitin-sabri/report_zips/2ca77a239c5b5e8fe17773a37c885d861d4b13888e6789b0cee8412589fdc658/manifest.json)

## Tamamlama ile eşit bütçede aktif öğrenme üstünlüğü

32 yaşam × 100 gece; aktif öğrenme ve aktarım/öğretmen ile mühendislik geçitleri geçti, epistemik ve uyum geçitleri geçmedi.

**Kanıt:** Full 609278/768000, pasif 259274/768000; her biri 148944 etkileşim. Kök kabul kesinliği 572/574; yama yanlış kullanım 0/30267.

**Sınırlama:** Sentetik dünyalar; aynı etkileşim sayısı, aynı gece içi zamanlama değil. 23 lag\_error, 15 uzun askı ve 3 yeterli örneklenmiş açık askı \(ikisinin süresi &gt;8 gece\); geçiş onayı değil.

**Deney:** Yüz Gece R2

İlgili ham kayıt: [Manifest](../../research/experiments/orman-yuz-gece-r2/report_zips/f73d84147424aa3e7c370a042b03062624540d463ed0087b9e3de808e5c65de1/manifest.json)

## Eksik çeşitlilik ve bağımsız kaynak hakemliği

İki seçilmiş R2 askı son durumunda eksik çeşitlilik araştırması ve üçüncü kaynak hakemliği doğrulanabilir aday sayısını artırdı.

**Kanıt:** 24 kesit/kol. Normal üretim 16/24 üretilen aday, 48 hedefe göre 16/48; eksik çeşitlilik 33/48, hakemli 48/48. 192→209 doğrulama sorgusu. 7/7 birim kontrolü, 24/24 tanısal çıkış koşulu, 0 yanlış kabul.

**Sınırlama:** İki seçilmiş arızanın 12 karşıolgusal kesiti; bağımsız dünya değil. Normal kol tam R2 değil. Gerçek durum geçişi, kalıcı rezervasyon, kök onarımı ve genel yanlış kabul oranı sınanmadı. Maliyet eşlenmedi.

**Deney:** Kanıtın Eksik Parçası — Smoke

İlgili ham kayıt: [Manifest](../../research/experiments/orman-kanitin-eksik-parcasi-smoke/report_zips/cc8f7572f98e34945a9d63b9908e4c35919707378155fe46c5960bc1038203c3/manifest.json)

## Gölge doğrulama ve atomik askıdan çıkış

İki seçilmiş R2 son durumunda gölge doğrulama ve atomik aktarım birlikte çalıştı.

**Kanıt:** 24/24 çıkış, 516/576 doğru, 0 yanlış, 60 cevap yok; 0 eski doğru kaybı, 0 yama hatası, 8/8 kontrol, 24/24 serileştirme. Gölge ve atomik 209 sorgu.

**Sınırlama:** İki seçilmiş arıza, bağımsız karşıolgusal kesitler; tam gece döngüsü, kalıcı rezervasyon, yeniden askı ve genel güvenlik sınanmadı. Kontrol eş bütçeli değil.

**Deney:** Askıdan Kurtuluş — Smoke

İlgili ham kayıt: [Manifest](../../research/experiments/orman-askidan-kurtulus-smoke/report_zips/b03171930522d1547ea14cbab9bfe6a898c03bf92127312ca957bf8d9207d0ce/manifest.json)

## Yanlış kök yeniden yeterlilik kapısına ulaşamadı

İki seçilmiş yanlış kök altışar kesitte yeniden yeterlilik kazanmadı; yeni kök yazılmadı.

**Kanıt:** Mac raporu: cross ve repair kollarının her birinde 0/12 kök değişimi, 0/31 doğru kontrol kökü değişimi, sıfır doğrulama sorgusu; 4/4 birim testi, 129/129 serileştirme. Kontrol köklerinin sınavında kol başına 17 yanlış cevap devam etti.

**Sınırlama:** Seçilmiş R2 son durumları, eşit sınıf önseli, bağımsız zaman kesitleri; doğru kök kimliği davranış doğruluğu değildir. Kontrol eş bütçeli değil. Genel güvenlik veya yeniden öğrenme başarısı kanıtı değil.

**Deney:** Yanlışın Onarımı — Smoke

İlgili ham kayıt: [Manifest](../../research/experiments/orman-yanlisin-onarimi-smoke/report_zips/f496edf961a2cd6209c95fc3897b493e8dccd0dbc08b92197d309928cfe4cf3d/manifest.json)

## Bölgesel karantina doğru davranışı korudu

Seçili Mac gözlemlerinin yeniden oynatılmasında bölgesel askı tam askıdan daha az bilgi kaybı üretti.

**Kanıt:** 129/129 serileştirme, 11/11 teknik kontrol, 0/31 kontrol vakasında gereksiz askı; bölgesel 0, tam askı 6 bütün-domain doğru cevap kaybı. Hatalı iki kök vakasında mevcut kontrol de yanlış cevap vermedi; bölgesel karantinanın ek güvenlik katkısı ölçülmedi.

**Sınırlama:** Önceki Mac gözlemleri yeniden oynatıldı; seçilmiş R2 son durumları, yeni öğrenme veya bağımsız genelleme sınaması değil. Eşikler kalibre edilmedi.

**Deney:** Bilginin Freni — Smoke

İlgili ham kayıt: [Manifest](../../research/experiments/orman-bilginin-freni-smoke/report_zips/52dbce0c266daa2943e20306f5ea8136af9a4ce1c5ebceba3b148f7e013ea5a2/manifest.json)

## Gölge doğrulama ve karantina birlikte sınandı

Seçilmiş R2 son durumlarında birleşik kol kontrolün üzerinde 153 ek doğru ve 18 daha az yanlış üretti.

**Kanıt:** 47199/55296 doğru, 587 yanlış; kontrol 47046 doğru, 605 yanlış; 0/3732 yanlış yama kullanımı, 0/10 yanlış yama kabulü, 64/47153 eski doğru kaybı, 7045 vs 7033 etkileşim. 5 başlangıç askısından 1 kaldı.

**Sınırlama:** Seçilmiş 12 dünya, 12 ek gece, hedefli ortak takvim, gerçekleşen maliyet eşit değil; bağımsız soğuk başlangıç değil.

**Deney:** Anlamın Onarımı — Entegrasyon

İlgili ham kayıt: [Manifest](../../research/experiments/orman-anlamin-onarimi-entegrasyon-fix1/report_zips/e26f0f83fcfc0b9d41780265239730f349e2bc7b8c006aa0f253c75ac5c0d7d9/manifest.json)

## Kanıtın Terazisi: katı eşik ve belirsizlik

191 son kayıt: BF 182 doğru/2 yanlış, rakip 133/1, çoğunluk 121/1, %90 107/0. 5 birikmiş askı kaydında üç alternatif 3 doğru/0 yanlış geçirdi; BF 3/1.

**Kanıt:** 189 doğru ve 2 yanlış kök. %90 altında 82 doğru kök; rakip öndeyken 29 doğru ve 1 yanlış, diğer belirsizlikte 53 doğru ve 1 yanlış. Alternatif oran veya %90: 115 doğru/1 yanlış \(çapa koşulu hariç\).

**Sınırlama:** Seçilmiş geçmiş son durumlar, yeniden kurulan kanıt penceresi; askı vakaları örtüşür. Yalnız kanıt predicate, tam kabul kapısı değil. Yeni öğrenme ve nedensellik yok; yanlış örnek az.

**Deney:** Kanıtın Terazisi Smoke

İlgili ham kayıt: [Manifest](../../research/experiments/orman-kanitin-terazisi-smoke/report_zips/f199bef6b90efcafde3f5073b6c01abbf1cf678904dab81f1d24205307eaccbd/manifest.json)

## Hedefli kanıt güveni değiştirdi, ek doğru kullanım göstermedi

12 seçilmiş durum × 3 ziyaret × 6 kol; 216 ziyaret, 6 teknik kontrol. Hedefli sorguların güven çözümü rastgele sorgudan daha yüksek; katı kapıya ek doğru kullanım yok.

**Kanıt:** Mevcut 468/2/394; katı ve üç hedefli kol 459/1/404; rastgele 419/1/444 \(doğru/yanlış/çekimser\). Güven çözümü: top 5/12, all 2/11, teacher 1/11, random 0/12. Katı ve hedefli kollar bir yanlış kök release engelledi; öğretmen 4 hakem yanıtı, 1 yanlış.

**Sınırlama:** Amaçlı warm-start, iki geçmiş yanlış kök; güven çözümü counter bölgesine geçişi de sayar. Eşit haklar, gerçekleşen sorgu/öğretmen maliyetleri farklı; simüle öğretmen. Yeni eşik veya genel güvenlik kanıtı değil.

**Deney:** Belirsizliğin Peşinde \(Smoke\)

İlgili ham kayıt: [Manifest](../../research/experiments/orman-belirsizligin-pesinde-smoke/report_zips/b0ec810f50ea71acb58c0d086ace7188c2242073d2882ccc7447a6c5d8fcd6c5/manifest.json)

## BPE daha kısa temsil sağladı; sınav üstünlüğü kanıtlanmadı

53 sohbet / 75 hedef cevapla BPE temsil uzunluğunu %33,5 azalttı. Üç karakter ve üç BPE modelinin sabit günlük sohbet sınavında birebir başarısı sıfırdı.

**Kanıt:** Karakter 2882, BPE 1917 eğitim tokenı; her tokenizer 3 seed, 600 adım. Günlük sohbet exact 0/18 ve 0/18.

**Sınırlama:** Küçük veri ve sabit geliştirme sınavı; anlam değerlendirmesi ayrı. Parametre, FLOP ve bağlam karakter bütçesi tam eşit değil.

**Deney:** Kelimelerin Dünyası 01

İlgili ham kayıt: [Manifest](../../research/experiments/orman-kelimelerin-dunyasi-01/report_zips/aa0cbb3daf096b5dd030dd19035c3790134dfad09b3974e9d8be1122e36ce439/manifest.json)

## Sabit eğitim bütçesinde büyüyen Brain daha zor öğrenildi

53 eğitim sohbetinden 109 sohbete çıkıldığında sabit 600 adımda eğitim birebir başarısı belirgin düştü.

**Kanıt:** Eski karakter 211/225, BPE 207/225; güncel karakter 12/393, BPE 23/393; 3 seed. Güncel eğitim 131 cevap.

**Sınırlama:** Sabit adım ve yaklaşık eşit hedef karakter örnekleme bütçesi; veri niteliği, çeşitlilik ve bütçe ayrıştırılamıyor. Birebir başarı anlam doğruluğu değil.

**Deney:** Kelimelerin Dünyası 02

İlgili ham kayıt: [Manifest](../../research/experiments/orman-kelimelerin-dunyasi-02/report_zips/fa0173bef0f1fb3fe7317e510d2fdf2190efa0e1e95dac0a8b2de0ded700546e/manifest.json)

## İlk Transformer eğitim örneklerini öğrendi, bağımsız birebir sınavda başarılı olmadı

109 sohbet ve 131 hedef cevapla dört MLX Transformer eğitildi. Eğitimde yüksek birebir eşleşme, sabit geliştirme sınavına taşınmadı.

**Kanıt:** Karakter 123/131 ve 103/131; BPE 124/131 ve 124/131. Dört model de bağımsız sohbet sınavında 0/6 birebir doğru.

**Sınırlama:** Birebir eşleşme anlam doğruluğu değildir; veri küçük, iki seed, referans geçmişi; mimari veya tokenizer için tekil nedensellik gösterilmedi.

**Deney:** Ahraz — İlk Transformer

İlgili ham kayıt: [Manifest](../../research/experiments/orman-ahraz-transformer-01/report_zips/6944cdfc96c24fc54a7614aba82c06a1492329bbac23ae305ed98d1619329edd/manifest.json)

## Kanonik plan açık çekim görevinde genelleşti; yüzey üretimi ayrı problem

36 eğitim ve 12 ayrılmış kök/çekim birleşiminde kanonik oracle planı üstün geldi. Karakter kolu görülmemiş dolab gövdesinde doğal üretimde avantaj gösterdi.

**Kanıt:** 3 seed × 24 sınav: karakter 34/72, BPE 40/72, yüzey oracle 36/72, kanonik oracle 72/72. dolap: karakter 9/12, BPE ve yüzey oracle 0/12. Tüm kollar eğitimde 72/72 her seed.

**Sınırlama:** Açık çekim komutları; 12 bağımsız birleşim, tekrar eden çerçeveler. Kanonik yüzey biçimi hazır tablodan; yüzey oracle bilinmeyen parçaları karakterlere bölebiliyor. Eşit parametre, eşit hesaplama değil. Doğal sohbet veya genel morfoloji kanıtı değil.

**Deney:** Köklerin Dünyası 01

İlgili ham kayıt: [Manifest](../../research/experiments/orman-koklerin-dunyasi-01/report_zips/846f65f320f21b8d708c1c61a3d3724f9a9b4d298314a89e47ccfd97d221f8a0/manifest.json)

## Öğrenilmiş karakter çözücü kanonik planı yüzeye çevirebildi

36 ayrı eğitim çiftiyle eğitilen 11.232 parametreli çözücü, doğru kanonik plan verildiğinde 12 ayrılmış birleşimin 9’unu her seed için doğru gerçekleştirdi.

**Kanıt:** Plan 72/72; öğrenilmiş yüzey ve uçtan uca 54/72; dolabı/dolaba 12/12. Tekil birleşim başına üç seed: 27/36. Hatalar evden, evler, odayı.

**Sınırlama:** Açık çekim görevi, insan etiketleri, önceki sınav yeniden kullanıldı. Hazır tablo yalnızca teşhis; genelleme tüm Türkçeye kanıt değil. Ağırlıklar raporda yok.

**Deney:** Köklerin Dünyası 02

İlgili ham kayıt: [Manifest](../../research/experiments/orman-koklerin-dunyasi-02/report_zips/48b9f85e6f242a1eb39eb158be26178ca956bd618e588f252e938ff66796254b/manifest.json)

## Ek enjeksiyonu ve kök ikamesi genel başarıyı artırmadı

Dört koşulda 36 eğitim çiftiyle çözücü karşılaştırıldı. Ortak sınavda müdahaleler temel yöntemin üzerine çıkmadı.

**Kanıt:** Ortak 33 karar: temel 24, ek enjeksiyonu 23, okul yerine kedi 19, birlikte 22. Önceki üç hatada sırasıyla 0/9, 1/9, 0/9, 2/9.

**Sınırlama:** Üç seed, ortak 11 bağımsız birleşim; kök ikamesi birden fazla özelliği değiştirdi; dropout yok. Doğru plan dışarıdan verildi; genelleme mekanizması için kesin nedensel sonuç yok.

**Deney:** Köklerin Dünyası 03

İlgili ham kayıt: [Manifest](../../research/experiments/orman-koklerin-dunyasi-03/report_zips/6bdaddaaf2d6db023efdeb55d696c6bb8624ff44b3fc63605829647b965e1a6f/manifest.json)

## Dengeli çekim sınavında iki aşamalı sistem BPE karşısında belirgin avantaj sağlamadı

20 kök, 52 eğitim ve 48 sınav birleşimi, üç seed. Karakter 26/288, BPE 77/288, iki aşamalı 78/288. İki aşamalı istisnalarda geride \(14/48 vs 23/48\); yalın köklerde önde \(14/96 vs 6/96\).

**Kanıt:** \{"character": \{"regular": \{"n": 144, "exact": 21\}, "exception": \{"n": 48, "exact": 5\}, "bare\_only": \{"n": 96, "exact": 0\}\}, "bpe": \{"regular": \{"n": 144, "exact": 48\}, "exception": \{"n": 48, "exact": 23\}, "bare\_only": \{"n": 96, "exact": 6\}\}, "hierarchical": \{"regular": \{"n": 144, "exact": 50\}, "exception": \{"n": 48, "exact": 14\}, "bare\_only": \{"n": 96, "exact": 14\}\}\}

**Sınırlama:** Açık çekim komutları, tekrarlı ölçümler; iki aşamalı ek etiket ve iki kat optimizasyon adımı kullanıyor. Gerçek sohbet ya da genel morfoloji kanıtı değil.

**Deney:** Kurallar ve İstisnalar 01

İlgili ham kayıt: [Manifest](../../research/experiments/orman-kurallar-ve-istisnalar-01/report_zips/ad6ebcbd2f46e7c1392a585a14659f76220d3da4ce747f6e112697109fd99780/manifest.json)

## Değişken BPE doğrulama kaybını azalttı

81 eğitim, 20 doğrulama sohbeti; üç eşleştirilmiş seed. Değişken BPE seçilen kontrol noktasında daha düşük doğrulama kaybı verdi.

**Kanıt:** \[\{"variant": "bpe", "selected\_steps": \[100, 100, 100\], "mean\_bpc\_with\_end": 3.086675893058171, "mean\_content\_bpc": 3.0454660807664697\}, \{"variant": "bpe-merge-dropout", "selected\_steps": \[300, 300, 300\], "mean\_bpc\_with\_end": 2.8509566673515216, "mean\_content\_bpc": 2.786084184220678\}\]

**Sınırlama:** Seçim metriği END dahil karakter başına bit; içerik BPC ayrı. Basitleştirilmiş dropout; sabit geliştirme sınavı 0/6 exact tüm modellerde. Aynı FLOP değil, semantik başarı kanıtı değil.

**Deney:** Ezberin Sınırı 01

İlgili ham kayıt: [Manifest](../../research/experiments/orman-ezberin-siniri-01/report_zips/5d8dfdcfa3cbfb2f035e77743b826a66ad225e575131e3d2b4d36eb0e6a4d307/manifest.json)

## Ağırlıklı sohbet kaybı üç seed’de daha düşük

Değişken BPE ile kullanıcı kaybı 0.5, beş rejim arasında en düşük A\_val BPC.

**Kanıt:** A\_summary: \[\{"name": "canonical\_answer", "mean\_score": 2.8319737370883207, "seed\_scores": \[2.809931872098336, 2.8656126669646977, 2.820376672201929\], "mean\_centered\_top1": 0.14035087719298245\}, \{"name": "answer\_only", "mean\_score": 2.7625077406188403, "seed\_scores": \[2.7475093226723257, 2.722089836172122, 2.817924063012074\], "mean\_centered\_top1": 0.12280701754385964\}, \{"name": "weighted\_joint", "mean\_score": 2.7005509644085386, "seed\_scores": \[2.72395539488824, 2.655141152084799, 2.7225563462525764\], "mean\_centered\_top1": 0.15789473684210525\}, \{"name": "full\_joint", "mean\_score": 2.750894183121135, "seed\_scores": \[2.76573864022152, 2.7220541696809115, 2.7648897394609726\], "mean\_centered\_top1": 0.14035087719298245\}, \{"name": "two\_phase", "mean\_score": 2.72645591093232, "seed\_scores": \[2.7504382528642752, 2.6876326518274207, 2.741296828105264\], "mean\_centered\_top1": 0.10526315789473684\}\]

**Sınırlama:** 81 eski eğitim, 20 eski doğrulama; aynı veri, üç seed. Önceki END dahil metrikle doğrudan kıyaslanmaz; semantik üretim kanıtı değil.

**Deney:** Gece Vardiyası 01

İlgili ham kayıt: [Manifest](../../research/experiments/orman-gece-vardiyasi-01/report_zips/505361afedebe0b20541ab274e5633cb15aa8d79ec62cd8e43204bd7d394330a/manifest.json)

## Replay tek döngüde eski doğrulama kaybını sınırladı

%25 replay, naive ve EWC kollarından daha iyi dengeli doğrulama; scratch union en düşük ortalama.

**Kanıt:** B\_summary: \[\{"name": "naive", "mean\_score": 3.260271904034745, "seed\_scores": \[3.273768994682505, 3.22662330240182, 3.280423415019911\], "mean\_centered\_top1": 0.04545454545454545\}, \{"name": "replay", "mean\_score": 3.1727858821674517, "seed\_scores": \[3.1847773699365534, 3.1438886132175727, 3.1896916633482295\], "mean\_centered\_top1": 0.10606060606060606\}, \{"name": "ewc\_10", "mean\_score": 3.2594063474898367, "seed\_scores": \[3.273013055825658, 3.2257264990310768, 3.2794794876127753\], "mean\_centered\_top1": 0.04545454545454545\}, \{"name": "ewc\_100", "mean\_score": 3.2428924932125405, "seed\_scores": \[3.257739900859155, 3.199391716856156, 3.2715458619223092\], "mean\_centered\_top1": 0.030303030303030304\}, \{"name": "ewc\_1000", "mean\_score": 3.2111430496501683, "seed\_scores": \[3.226866769941643, 3.1679650035715308, 3.238597375437331\], "mean\_centered\_top1": 0.07575757575757576\}, \{"name": "ewc\_5000", "mean\_score": 3.2233924645376177, "seed\_scores": \[3.236245104678189, 3.1804324633979197, 3.2534998255367453\], "mean\_centered\_top1": 0.07575757575757576\}, \{"name": "scratch\_union", "mean\_score": 3.160143668462544, "seed\_scores": \[3.163391425805832, 3.174767932376075, 3.1422716472057255\], "mean\_centered\_top1": 0.0909090909090909\}\]

**Sınırlama:** Tek devam döngüsü; gerçek yeni örnek maruziyeti ve compute eşit değil. Çoklu döngü kanıtı değil.

**Deney:** Gece Vardiyası 01

İlgili ham kayıt: [Manifest](../../research/experiments/orman-gece-vardiyasi-01/report_zips/505361afedebe0b20541ab274e5633cb15aa8d79ec62cd8e43204bd7d394330a/manifest.json)

## Sohbet üretimi halen yetersiz

Seçilen üç scratch adayda exact generation 0/75; perspektif ve ranking kısmi sinyal.

**Kanıt:** Finalist 3; centered Top1 7/66, Top3 13/66, perspective 15/18, generation 0/75.

**Sınırlama:** Aynı sorular üç seed üzerinde; birden çok geçerli cevap var. Ranking anlama kanıtı değil; serbest üretim insan değerlendirmesi gerektirir.

**Deney:** Gece Vardiyası 01

İlgili ham kayıt: [Manifest](../../research/experiments/orman-gece-vardiyasi-01/report_zips/505361afedebe0b20541ab274e5633cb15aa8d79ec62cd8e43204bd7d394330a/manifest.json)

## Soru duyarlılığı: küçük fark

895 tokenlı üç adayın gerçek soru ile karıştırılmış sorudaki cevap BPC farkı küçük.

**Kanıt:** 23 daha önce açılmış soru; seed 42,83,121; üç sabit döngüsel permütasyon; EOS hariç ham cevap karakteri paydası. Gerçek/karışık ortalama 2.750/2.757 BPC; fark yaklaşık +0.007.

**Sınırlama:** Tek retrospektif sınav, tekrar eden sorular/cevaplar; bağımsız nihai kanıt değil, anlamsal negatiflerin tümü doğrulanmadı. NumPy referans çıkarımı; Metal eşliği bu smoke ile kontrol edilecek.

**Deney:** Gece Vardiyası 02 · retrospektif NumPy teşhisi

İlgili ham kayıt: [Manifest](../../research/experiments/orman-gece-vardiyasi-02/report_zips/540df32e28e8f45d3e7baee186d5039063e93f1ccd32d89960dae234f5f72e5c/manifest.json)

## Kontrollü Türkçe rol genellemesi

Seçilen üç rol modeli kontrollü son sınavda yüksek başarı gösterdi.

**Kanıt:** 1144/1152 exact \(384 örnek x 3 seed\); contrast liderleri 1132/1152.

**Sınırlama:** Sentetik şablon ve aynı isim kümesi, ayrık kişi çiftleri; doğal sohbet başarısı değil.

**Deney:** Gece Vardiyası 03

İlgili ham kayıt: [Manifest](../../research/experiments/orman-gece-vardiyasi-03/report_zips/75a1f3f630220b1fc36019bb22ed29e7353471159046a8bc588850ca947c0e74/manifest.json)

## Pioneer: mevcut verinin yeniden seçimi

Yedi seçim politikasının üç seed koşularında başlangıçtan daha iyi doğrulama checkpointi bulunamadı.

**Kanıt:** 21/21 koşuda step=0 korunmuş; aynı 147 sohbet tekrar kullanılmış.

**Sınırlama:** Gerçek yeni bilgi edinimi sınanmadı; seçici başarısızlığı diğer durumlara genellenemez.

**Deney:** Gece Vardiyası 03

İlgili ham kayıt: [Manifest](../../research/experiments/orman-gece-vardiyasi-03/report_zips/75a1f3f630220b1fc36019bb22ed29e7353471159046a8bc588850ca947c0e74/manifest.json)

## Kök-ek birleşimlerinde genelleme başarısız

Kontrollü ek üretiminde seçilen modeller son sınavı geçmedi.

**Kanıt:** 0/420 exact \(140 birleşim x 3 seed\).

**Sınırlama:** Kökler tamamen yeni değil, kök/ek kombinasyonları ayrık; serbest üretim ölçütü.

**Deney:** Gece Vardiyası 03

İlgili ham kayıt: [Manifest](../../research/experiments/orman-gece-vardiyasi-03/report_zips/75a1f3f630220b1fc36019bb22ed29e7353471159046a8bc588850ca947c0e74/manifest.json)

## Rol aktarımı: yeni ifade biçimlerinde sınırlı başarı

60 güncellemeli üç kolda rol aktarımı güçlü avantaj göstermedi.

**Kanıt:** Ayrık 48 soruda sıfırdan 26, rol aktarımı 24, sohbet aktarımı 24 doğru; 8 örneklik serbest üretimde her kol 0/8.

**Sınırlama:** Tek seed, 60 güncelleme, kişi çifti, fiil ve soru biçimi birlikte değişti.

**Deney:** Bilginin Köprüsü Smoke 01

İlgili ham kayıt: [Manifest](../../research/experiments/orman-bilginin-koprusu-smoke-01/report_zips/b448f4a12f46e7fd93c17f273c7bc1e85b0185365b6b0185148258cf64ecdfb6/manifest.json)

## Yeni olgularda Lookahead BPC farkı, doğruluk eşit

Lookahead kaybı azalttı ancak rastgele seçimi doğrulukta geçemedi.

**Kanıt:** 24 olguda iki kol da 6/24; final BPC rastgele 3.3697, Lookahead 3.0005.

**Sınırlama:** Tek seed; rastgele bağımsız renk atamaları, aynı olguların farklı soru biçimiyle sınanması; genelleme/üstünlük kanıtı değil.

**Deney:** Bilginin Köprüsü Smoke 01

İlgili ham kayıt: [Manifest](../../research/experiments/orman-bilginin-koprusu-smoke-01/report_zips/b448f4a12f46e7fd93c17f273c7bc1e85b0185365b6b0185148258cf64ecdfb6/manifest.json)

## Yeni köklerde tanıma ve üretim ayrışıyor

Kısa BPE tanıdık köklerin yeni çekimlerinde 183/216; yeni köklerde tüm kolların serbest üretimi sıfır.

**Kanıt:** Üç döngülü karakter kolu yeni köklerde %69,8 seçim doğruluğuna ulaştı.

**Sınırlama:** Kontrollü düzenli biçimler, üç seed; doğal Türkçe veya yeni köklerin tümüne genellenemez.

**Deney:** Bilginin Köprüsü 01

İlgili ham kayıt: [Manifest](../../research/experiments/orman-bilginin-koprusu-01/report_zips/904f0214147bcb497f08e487b059a792c73d896be955013940d2ad01324ec613/manifest.json)

## Aynı olguyu farklı ifadelerle öğretme

Renk olgularında farklı ifadelerle öğretim tekrardan üstün.

**Kanıt:** 542/864 karşısında 433/864 top1; üç seed aynı yönde.

**Sınırlama:** Tek renk ilişkisi ve farklı soru kalıpları; on iki ayrı beceriye aktarım değil.

**Deney:** Bilginin Köprüsü 01

İlgili ham kayıt: [Manifest](../../research/experiments/orman-bilginin-koprusu-01/report_zips/904f0214147bcb497f08e487b059a792c73d896be955013940d2ad01324ec613/manifest.json)

## Yeni kökte ilk doğru üretimler ve kopyalama açığı

Karakter AR, önceki yeni kök sınavında 10/48 doğru üretti.

**Kanıt:** Retrospektif metin kontrolü: 16/48 kök gövdesi öneki, 32/48 beklenen ek soneki. Ölçütler örtüşebilir.

**Sınırlama:** Basit string ölçütleri, nedensel mekanizma kanıtı değil; önceki sınav artık açık.

**Deney:** İki Hızlı Zihin 01

İlgili ham kayıt: [Manifest](../../research/experiments/orman-iki-hizli-zihin-01/report_zips/8c7d06d73983032de47ba873c0452674bbd1ded25d3da1ca78f0fd778de143f2/manifest.json)

## Öğrenilebilir hızlar vektör görevlerinde küçük olumlu sinyal

Meta-SGD 1 adım %55,30; AdamW 10 adım %54,61.

**Kanıt:** Önceki raporun üç seed, farklı shot ve gate/radial görev aileleri üzerinden toplulaştırılmış sonucu.

**Sınırlama:** İkili vektör sınıflandırma, %50 şans düzeyi; gerçek Türkçe öğrenme kanıtı değil.

**Deney:** İki Hızlı Zihin 01

İlgili ham kayıt: [Manifest](../../research/experiments/orman-iki-hizli-zihin-01/report_zips/8c7d06d73983032de47ba873c0452674bbd1ded25d3da1ca78f0fd778de143f2/manifest.json)

## Anywhere-BLK mevcut uygulamada üstünlük göstermedi

0/156 karşısında karakter AR 58/156.

**Kanıt:** Önceki raporda bağımsız fonksiyonel sınav.

**Sınırlama:** Tek uygulama, hizalama çökmesi neden olarak doğrulanmadı; farklı hizalama veya düzenleyici ile tekrar sınanabilir.

**Deney:** İki Hızlı Zihin 01

İlgili ham kayıt: [Manifest](../../research/experiments/orman-iki-hizli-zihin-01/report_zips/8c7d06d73983032de47ba873c0452674bbd1ded25d3da1ca78f0fd778de143f2/manifest.json)

## Dil üretiminde çapraz genelleme başarısız

18 dil ve 21 sıra kolu bağımsız 102 soruluk dil finalinde 0 doğru verdi.

**Kanıt:** 39 kolun çapasız greedy exact-match sonuçları 0/102; eski final artık açık.

**Sınırlama:** Kök, soru kalıbı ve bazı görevlerde fiil beraber değişti; neden ayrıştırılmadı.

**Deney:** Öğrenmenin Yolu 01

İlgili ham kayıt: [Manifest](../../research/experiments/orman-ogrenmenin-yolu-01-devam/report_zips/20f64df4cd29e9e8bde4ad4a6af80386182d33d530525c63f0c2d62e039c40de/manifest.json)

## Öğrenilmiş tensör hızları renk edinimini iyileştirdi

Language-first 120/144 serbest üretim; aynı ağırlıklarda sabit SGD 58/144.

**Kanıt:** Üç seed, tekrar ve çeşitli destek; düzeltme seçimi 141/144, ghost 1/144; ilgisiz seçim 36/144 → 10/144.

**Sınırlama:** Renk görevi; hızlar tensör başına skaler; unutma nedeni ve diğer bilgi türlerine aktarım doğrulanmadı.

**Deney:** Öğrenmenin Yolu 01

İlgili ham kayıt: [Manifest](../../research/experiments/orman-ogrenmenin-yolu-01-devam/report_zips/20f64df4cd29e9e8bde4ad4a6af80386182d33d530525c63f0c2d62e039c40de/manifest.json)

## Soru kalıbı ve kök uzaklığı ayrı darboğazlar

Temel model tanıdık kalıpta yakın yeni köklerde 144/144, farklı kalıpta 0/144.

**Kanıt:** Uzak başlangıçta temel 31/144, copy 73/144. Üç seed; 42 checkpoint tanısı.

**Sınırlama:** Tanı final değildir; sentetik düzenli kökler, ata maruziyeti tam dışlanamadı.

**Deney:** Öğrenmenin Düğümleri — Tanı

İlgili ham kayıt: [Manifest](../../research/experiments/orman-ogrenmenin-dugumleri-smoke-01/report_zips/2173e26a1261d3503b798ddd0a8b0e3ddd29ba03baa1537f85ac6df240149879/manifest.json)

## Son değer yayılması readout kilidiyle durmadı

Model yeni renk bilgisini ilgisiz varlıklara da yayıyor.

**Kanıt:** Normal ve readout locked: ilgisiz 36→10; normal yeni bozulan 27/27 son renk. Bias locked 36→10; down only 8→4.

**Sınırlama:** Seçenekli koruma, aynı bölüm, eğitim sonrası maske; alttaki mekanizma nedensel olarak belirlenmedi.

**Deney:** Öğrenmenin Düğümleri — Tanı

İlgili ham kayıt: [Manifest](../../research/experiments/orman-ogrenmenin-dugumleri-smoke-01/report_zips/2173e26a1261d3503b798ddd0a8b0e3ddd29ba03baa1537f85ac6df240149879/manifest.json)

## Seçici kopyalama uzak köklerde üretimi iyileştirdi

Seçilen 6/surface/address kolu uzak kök tanıdık kalıp çekimi 38/48; eş kalıp çeşitliliği kontrolü 6/48. Uzak köklü yeni soru rolü 18/48 vs 3/48.

**Kanıt:** 3 seed, 72 eğitim, doğrulama ile seçim, ayrı final. Gate 1/4 geçti.

**Sınırlama:** Sentetik düzenli kökler, parametre/FLOP eşit değil; address ve shift birlikte; genel anlam veya sohbet kanıtı değil.

**Deney:** Anlamın İzinde 01

İlgili ham kayıt: [Manifest](../../research/experiments/orman-anlamin-izinde-01/report_zips/94dc2b9f2fff32b01184955575a4ff7662c6f912f466569ebb5c5ebcc659b315/manifest.json)

## Başlangıç sözcüğü değişimi seçici kopyalamayı bozuyor

Aynı 48 olay × 3 parent: tanıdık kök biçimi sorusu 134/144; başına Şimdi eklenince 0/144; sonuna Lütfen eklenince 113/144; biçiminde→şeklinde 60/144.

**Kanıt:** Rapor ağırlıkları NumPy ile yeniden üretim; random seed 91508, eski final uzak kök havuzu, aynı olaylar.

**Sınırlama:** Yeni test değil, tanı; sözcük ve konum etkisi birlikte. NumPy ek koşu, MLX yeniden ölçülmedi.

**Deney:** Anlamın İzinde 01 — NumPy ek tanı

İlgili ham kayıt: [Manifest](../../research/experiments/orman-anlamin-izinde-01/report_zips/94dc2b9f2fff32b01184955575a4ff7662c6f912f466569ebb5c5ebcc659b315/manifest.json)

## Yeni ifade onarımı eski kopyalama başarısını düşürdü

Parent normal çekim 195/216, uzak kök 51/72; offset 150/216 ve 16/72; both 115/216 ve 3/72. Offset yeni ön ifade 31/216, parent 0/216. Hiçbir model terfi etmedi.

**Kanıt:** 12 koşu, üç seed, aynı 744 tanı örneği; 800 Adam adımı/kol.

**Sınırlama:** Tanı seti bağımsız final değil; bütün parametreler güncellendi. Konum ve sözcük değişimi birlikte; optimizer şoku ölçülmedi.

**Deney:** Küçük Onarım Smoke 01

İlgili ham kayıt: [Manifest](../../research/experiments/orman-anlamin-izinde-onarim-smoke-01/report_zips/7de0ed4cebd0f774535348bec323f2fafbe6cdf34e9827b006ab4ca7371095fc/manifest.json)

## Saf konum indeksi müdahalesi çekim üretimini bozuyor

3 parent, aynı 48 olay/seed: taban 128/144; metin değişmeden PE indeks +15: 2/144, +25: 3/144. Sözcük öneki 15 karakter, ana cümle PE sıfır: 73/144; normal PE: 2/144.

**Kanıt:** diagnosis.py cases seed 18267; gerçek parent checkpointleri, greedy üretim.

**Sınırlama:** NumPy tanısı, MLX yeniden sınanacak; yapay regular çekim, aynı tanı kök havuzu, bağımsız final değil; PE müdahalesi konum hassasiyetini gösterir, diğer arızaları açıklamaz.

**Deney:** Beceri Koruma — NumPy ön tanısı

İlgili ham kayıt: [Manifest](../../research/experiments/orman-anlamin-izinde-01/report_zips/94dc2b9f2fff32b01184955575a4ff7662c6f912f466569ebb5c5ebcc659b315/manifest.json)

## Düşük hızlı kanonik eğitim kopyalamayı korudu; ifade onarımı korumadı

Kanonik düşük hız normal çekim 201/216, uzak kök 57/72; parent 195/216 ve 51/72. Yeni ön ifade 0/216. Replay uzak kök 15/72; pointer KL 1/72; kilit+pointer 2/72.

**Kanıt:** 24 koşu, 3 seed, 800 adım; kanonik düşük hız üç seed de uzak kökte arttı. 24 checkpoint hash doğrulandı.

**Sınırlama:** Tanı seti; Adam momentleri yok; eğitim bütçesi tam FLOP eşit değil; genel unutma mekanizması kanıtlanmadı.

**Deney:** Beceri Koruma Smoke 01

İlgili ham kayıt: [Manifest](../../research/experiments/orman-beceri-koruma-smoke-01/report_zips/60df031e1df2d1c93832a2f7a6a8cb30625cce974651ab883cefafd8246d1531/manifest.json)

## Saf indeks kaydırmasına dayanıklı yeni mimari

RoPE gated seçilen modellerde +127 dahil saf konum müdahalesinde maksimum ölçülen olasılık farkı sıfır.

**Kanıt:** Final abs\_old 353/1620, rope\_gated 685/1620; uzak kök normal 11/54 → 3/54.

**Sınırlama:** Saf indeks değişmezliği yeni sözcüksel önek veya genel dil başarısı garantisi değil.

**Deney:** Çift Hat 01

İlgili ham kayıt: [Manifest](../../research/experiments/orman-cift-hat-01/report_zips/bb82563399ae238aef0ccee8eef163fc526bc96d9200d9d2f75aab8b4634e9b8/manifest.json)

## Geçici bellek başlıklarında serbest değer üretimi başarısız

Beş başlıkta edinim, düzeltme ve ilgisiz değer koruma doğruluğu sıfır.

**Kanıt:** Doğrulama kapıları geçilmedi ve birleşim yapılmadı.

**Sınırlama:** Donuk gövde üzerindeki geçici başlıklar; önceki Meta-SGD veya genel öğrenme mekanizmaları hakkında hüküm değil.

**Deney:** Çift Hat 01

İlgili ham kayıt: [Manifest](../../research/experiments/orman-cift-hat-01/report_zips/bb82563399ae238aef0ccee8eef163fc526bc96d9200d9d2f75aab8b4634e9b8/manifest.json)

## Bellek adresi ve cevap üretimi ayrışıyor

Product kolu gerçek 418/2880, oracle key 2093/2880, oracle value 686/2880, ikisi 2880/2880; gerçek ve oracle key koşullarında özgün başlık exact 0/2880.

**Kanıt:** 15 koşu, 3 seed; kaynak checkpoint hash bağlantıları ve özet read\_correct/value\_probe sayımları doğrulandı.

**Sınırlama:** Oracle key dolgu yazımını da engelliyor; ridge probe altın özellik ile 8 seçenek, serbest üretim değil; iki oracle koşulunda özgün başlık değerlendirilmiyor. Development, final değil.

**Deney:** Bilginin Adresi Smoke 01

İlgili ham kayıt: [Manifest](../../research/experiments/orman-bilginin-adresi-smoke-01/report_zips/d9364f9b3f26f1c778f6c614420b1fa19d6d8fa8ec6188bae3511d44415892c6/manifest.json)

## Son öğrenilen renk baskınlaşıyor; bazı eski cevaplar geri geliyor

36 gelişim bölümü, 3 gerçek Meta-SGD modeli; 13/72 ilgisiz doğru cevaptan 12 bozuldu, hepsi son öğretilen renk oldu. Son renk seçeneklerden çıkarılınca 8/12 geri geldi.

**Kanıt:** Bozulan 12 ilgisiz cevapta nötr adaylara göre bağıl log-olasılık kazancı koruma oranı medyan 0.814; ilk kazanç &gt;0.1 filtresi, 12/12 uygun. Yazılmamış kontrollerde de benzer kaymalar var.

**Sınırlama:** Seçenekli tanı, gelişim kökleri, son aday oracle olarak çıkarıldı; depolama korunması veya nedensel erişim kanıtı değil.

**Deney:** Unutmanın Anatomisi Smoke 01

İlgili ham kayıt: [Manifest](../../research/experiments/orman-unutmanin-anatomisi-smoke-01/report_zips/dec8fa644c2a292e70c419c80d680ebd0453b509921ea11cbceebec920673ce1/manifest.json)

## Düzeltme gücü ile ilgisiz doğruluk arasında ödünleşim

Serbest düzeltme/ilgisiz doğruluk: üç farklı ifade 71/72 ve 6/72; üçüncü kalıp tekrar 52/72 ve 20/72; yarım 55/72 ve 12/72; beşte bir 19/72 ve 19/72.

**Kanıt:** 216 eşlenmiş düzeltme, 3 seed; kaynak rapor SHA-256 eşleşti. Seçenekli ölçümde üç ifade kolu 13 eski doğrudan 12 kaybetti; beşte bir kolu 1 kaybetti ama yeni değeri yalnızca 19/72 seçti.

**Sınırlama:** Geliştirme bölümleri, eşit adım ama eşit karakter/FLOP değil; ham ilgisiz doğruluk kazanım ve kaybı birlikte içerir; bağımsız final yok.

**Deney:** Öğretmenin Biçimi Smoke 01

İlgili ham kayıt: [Manifest](../../research/experiments/orman-ogretmenin-bicimi-smoke-01/report_zips/8b8ec54a118d957fe3b56ebbcf0bac8304377e3647746d2522771bd0289e1dec/manifest.json)

## Replay eski cevapları korudu; yerel gradyan izdüşümü etkisiz kaldı

432 düzeltme; serbest hedef/ilgisiz doğruluk normal 141/144 ve 14/144, replay 117/144 ve 53/144. Önceden doğru 37 ilgisiz cevaptan normal 6, replay 21 korundu.

**Kanıt:** Her üç seed ve iki gelişim örnekleminde replay ilgisiz doğruluğu artırdı. Joint/each ortalama adım norm oranları 0.999415/0.999133; serbest hedef 141/144, ilgisiz 14/144 ve 15/144. Ham serbest cevap ve kaynak hash denetimleri başarılı.

**Sınırlama:** Replay ek destek ve hesap kullanıyor; koruma desteği soru biçiminden farklı. Gelişim kökleri, bağımsız final değil. Otonom öğrenme veya genel gradyan yöntemleri hakkında hüküm değil.

**Deney:** Öğrenmenin Yönü Smoke 01

İlgili ham kayıt: [Manifest](../../research/experiments/orman-ogrenmenin-yonu-smoke-01/report_zips/d18f41820149cae0e2abee70962e09ac7ea6182c43f4ee6c5e56700005e32e18/manifest.json)

## Doğru eski destek, aynı gradyan bütçesinde seçici düzeltmeyi iyileştirdi

432 kısa deney; serbest hedef/ilgisiz doğruluk ağırlık 0: 140/144 ve 11/144; .25: 136/144 ve 27/144; .5: 123/144 ve 44/144; 1: 107/144 ve 61/144; 2: 71/144 ve 81/144; takaslı .5: 119/144 ve 24/144.

**Kanıt:** Her kol 72 eşlenmiş deney, 144 hedef ve 144 ilgisiz sorgu; ham cevaplar yeniden sayıldı. Önceden doğru 47 ilgisiz cevaptan 0/.25/.5/1/2/takaslı .5 kolları sırasıyla 7/15/22/30/35/13 korudu. Her kolda 25614 destek karakteri, kaynak rapor hash eşleşti.

**Sınırlama:** Gelişim verisi, bağımsız final değil; destek etiketleri dışarıdan veriliyor. Eşit gradyan çağrısı/şekli gerçek FLOP eşitliği değil. Öğrenme gücü ve yönü birlikte değişiyor; otonom öğrenme kanıtı değil.

**Deney:** Hatırlamanın Dengesi Smoke 01

İlgili ham kayıt: [Manifest](../../research/experiments/orman-hatirlamanin-dengesi-smoke-01/report_zips/7b8920d01af417d11d7f06953801c1b4690ea13c61f75e0f317eeff735a57da3/manifest.json)

## Aynı başlangıç harflerinden yeni kökler üretmek uzak kök genellemesini iyileştirmedi

9 eğitim, 3 seed. Başlangıç/normal/karakter/alt dizi genel 252/648, 280/648, 278/648, 283/648; uzak kök normal çekim 1/36, 0/36, 0/36, 0/36.

**Kanıt:** 9 çocuk hash ve 12 parent kaynak bağlantısı doğrulandı. Tüm kollar aynı karakter sayısını işledi \(seed başına 367622,365938,365502\); +7..+127 saf indeks farkı tüm çocuklarda 0.0. Eğitim başlangıç harfleri bcdglmnr, uzak test fhtvzşçy; artırımlar başlangıç kümesini genişletmedi.

**Sınırlama:** Gelişim kökleri, yeniden kullanılan doğrulama şablonları; Wug makalesinin birebir tekrarı değil. Sentetik alt diziler ve yapay biçimbilim. Gerçek FLOP eşitliği ölçülmedi; bağımsız final ve gerçek Türkçe doğrulaması yok.

**Deney:** Kelimelerin Yapısı Smoke 01

İlgili ham kayıt: [Manifest](../../research/experiments/orman-kelimelerin-yapisi-smoke-01/report_zips/64188d6907f75b7908406aac623e81829770310436c1ed76dd5dd9a70bcde535/manifest.json)

## Başlangıç harfi kapsamı, yeni köklerde adresleme başarısını artırdı

3 seed, 12 eğitim. Genel baseline/near CE/near anchor/wide CE/wide anchor: 346/972, 382/972, 378/972, 488/972, 485/972. Expanded normal morphology 6/36 → 35/36 wide CE ve wide anchor; held-out onset 0/36 → 1/36.

**Kanıt:** 12 çocuk hash doğrulandı; 15 parent referansı paketle eşleşti; Çift Hat kaynak ZIP hash eşleşti. Her seed içinde eşit karakter sayısı. Saf indeks +127 farkı 0.0. Yardımcı adres kaybı genel başarısı CE üstüne çıkmadı.

**Sınırlama:** Gelişim verisi, yeniden kullanılan şablonlar; görülmemiş kök ile görülmemiş başlangıç ayrımı. Sentetik gold; bağımsız final yok. Koşullu pointer doğruluğu sink ölçümü değil.

**Deney:** Doğru Kelimeyi Bulmak Smoke 01

İlgili ham kayıt: [Manifest](../../research/experiments/orman-dogru-kelimeyi-bulmak-smoke-01/report_zips/9c8a175baf9468cb9a8e698ac21bd9e74ec1e9d79ebfa5629c7a0febe069dd51/manifest.json)

## Kelime sınırı genel başarıyı, maskeleme uzak başlangıçları iyileştirdi

Sınır 595/972, kontrol 561/972. Birleşik uzak başlangıç çekimi 34/36, kontrol 23/36. Birleşik genel 512/972.

**Kanıt:** Üç seed; eşit güncelleme/karakter sayısı; 12 checkpoint hash ve kaynak doğrulaması; birleşik uzak başlangıç adresi 36/36.

**Sınırlama:** Geliştirme; sınır yapısal önbilgi, öğrenilmiş değil; maskede ek hesaplama; conditional pointer sink hariç; önceki tüm tarihsel metinlerde kök ayrımı kanıtlanmadı.

**Deney:** Kelimenin Sınırı — Smoke 01

İlgili ham kayıt: [Manifest](../../research/experiments/orman-kelimenin-siniri-smoke-01/report_zips/465aeaef57fe0310156524dd9087448210acd6c3e7f55bd7320e84ed8eca80bd/manifest.json)

## Rol seçimi ve sözcük üretimi ayrışıyor

Birleşik model ayrılmış başlangıçlı rol sorularında 79/144, iki adayla 97/144, hedef aralıkla 104/144, tam adresle 143/144.

**Kanıt:** 3 seed, 144 soru/koşul; mevcut ağırlıklar, 10368 toplam değerlendirme.

**Sınırlama:** Geliştirme verisi; oracle müdahalesinde sink kapatılması da var; tam adres saf yürütücüyü kesin olarak izole etmiyor.

**Deney:** Üç Beceri Smoke 01

İlgili ham kayıt: [Manifest](../../research/experiments/orman-uc-beceri-smoke-01/report_zips/b9a87c0e8703ca856a3c85869717eaa3c6c3dcb3283ed53d7e0c9cf5e7b6efbe/manifest.json)

## Karşıt dörtlü gruplama küçük ek fark

Başlangıç 1103/1944; karışık 1470/1944; dörtlü 1484/1944.

**Kanıt:** Üç seed: karışık 497,457,516; dörtlü 507,455,522. Her seed aynı epoch çokluğu ve karakter sayısı; 8 sorunun tümü doğru: 57/216 ve 60/216.

**Sınırlama:** Geliştirme sınavı, bağımsız final yok, FLOP ve padding eşit değil. Gruplamanın büyük avantajı gösterilmedi. Sabit adlı kişiyi kalıbı rol kısayolu olabilir.

**Deney:** Karşıt Dörtlüler Smoke 01

İlgili ham kayıt: [Manifest](../../research/experiments/orman-karsit-dortluler-smoke-01/report_zips/b989c6c4ec002b3b14f0f5c50751fae19b86930685ba50030911716b48bb7cf3/manifest.json)

## Doğrudan belirtme ekleri ve kök geri üretimi

Normal kol 1712/4104, ekli karışık kol 1804/4104; yumuşamasız rol 325→458/1296, yumuşamalı 226→298/1296; eski kalıp 957→845/1296.

**Kanıt:** 3 seed; ekli kol yumuşamalı nesne soruları 1/648, doğru başlangıç 149/648. Altı checkpoint hash doğrulandı.

**Sınırlama:** Sentetik kökler; geliştirme verisi; karakter bütçesi eşit değil; doğru başlangıç tek başına rol veya kök geri üretimini kanıtlamaz.

**Deney:** Eklerin Görevi Smoke 01

İlgili ham kayıt: [Manifest](../../research/experiments/orman-eklerin-gorevi-smoke-01/report_zips/9b30805d673f3aa89e6ca8b21223dd4583a42102a6b72d9624a16976f66ca98f/manifest.json)

## Ünsüzü değişmiş kökte adres yardımı yetmiyor

Suffix\_mix nesne soruları: yalın 188→216/216; sert 78→214/216; yumuşamış 0→0/216.

**Kanıt:** Üç seed, normal ve tam başlangıç adresi müdahaleleri; 6 modelde 5184 üretim.

**Sınırlama:** Önceki geliştirme alt kümesi, sentetik biçimler. Tam adres sink etkisini de kaldırır; sebep tek katmana atfedilemez.

**Deney:** Köküne Dönmek Smoke 01

İlgili ham kayıt: [Manifest](../../research/experiments/orman-kokune-donmek-smoke-01/report_zips/6810776fd2a1a0368ce909790dfb0db950ac821ca4e88eee32df501e1fa38266/manifest.json)

## Ters çekimde görev aktarımı ve ünsüz değişimi açığı

İzole ters eğitimde yumuşamasız yalın kök 26/108→106/108, yumuşamış 0→12/108. Cümle eğitimi nesne 36→108/108, özne 43→0/108 \(yumuşamasız\).

**Kanıt:** 3 seed, 3 kol, 400 adım. Yumuşamış nesne tam adres oracle: başlangıç 0/108, ileri 0, izole ters 0, cümle ters 1/108. Ham kayıtlar ve 9 checkpoint hash doğrulandı.

**Sınırlama:** Cümle kolunda müdahale örnekleri yalnız nesne; rol kısayolu ile uyumlu, nedensellik kesin değil. Sentetik düzenli kökler, farklı karakter bütçesi, geliştirme sınavı. Oracle sink de kaldırır.

**Deney:** Tersine Öğrenmek Smoke 01

İlgili ham kayıt: [Manifest](../../research/experiments/orman-tersine-ogrenmek-smoke-01/report_zips/dfed213fe2a4cbe511a60c49268eaf2ad8d32aa1bc367e39f572014d86137871/manifest.json)

## Dengeli rol öğretimi genel başarıyı artırdı; yerel ek kayıp üstünlük sağlamadı

Üç seed toplamında başlangıç 619/1188, dengesiz 592, dengeli 695, dengesiz+edit 577, dengeli+edit 680.

**Kanıt:** Özne soruları 110/216 başlangıç, 25 dengesiz, 171 dengeli; nesne 51,107,68. Dengeli soft nesne 2/108, tam adres 3/108; dengeli+edit tam adres 10/108. 12 checkpoint hash doğrulandı.

**Sınırlama:** Sentetik geliştirme kökleri, eşit örnek ve adım fakat karakter bütçesi farklı. Oracle sink etkisini de kaldırır. Ek kayıp tek başına tüm edit yeteneğini sınamaz. Terfi yok.

**Deney:** Dengeli Öğretim — Smoke 01

İlgili ham kayıt: [Manifest](../../research/experiments/orman-dengeli-ogretim-smoke-01/report_zips/8e7f3cf297f68e9c91b7b302ca7d969a4e44b3fa73d35676306265c43e7ebb3b/manifest.json)

## Yerel harf değiştirme kolu öğrenmiş olsa da karışımda kullanılamadı

12 model × 216 soru × 5 harf. Dengeli ve dengeli+edit soft son harf serbest olmayan tahmin 56/324; tam hizalı yerel karışım 0/324 ikisinde de.

**Kanıt:** Tam hizalı edit dalı tek başına 0/324 → 63/324; ortalama yerel edit ağırlığı yaklaşık 0 → 0.1395. Hard son harf yerel karışım 324/324. 12 parent hash doğrulandı.

**Sınırlama:** Gold önceki karakterler ve hizalama ile tanı; serbest cevap değil. Tam adres sink etkisini kaldırır. Dal ağırlığı bir olasılık karışımıdır, nedensel karar kanıtı değildir; ortak O ve sınırlı bağlam. Terfi yok.

**Deney:** Harfin Kararı — Smoke 01

İlgili ham kayıt: [Manifest](../../research/experiments/orman-harfin-karari-smoke-01/report_zips/21bdd8aa4b9e3cad94e2c1d3395acef2755da5d76cf292a073bdf259fbe721b5/manifest.json)

## Birleşik eğitimde özel mimari avantajı ve gerileme

Eşit 95.136 parametre ve aynı 1200 yeni eğitim adımıyla özel model 359/1317, sade model 99/1317. Deneyimli model 156→297/1317, eski sınav 236→181/396.

**Kanıt:** Üç seed özel/sade: 150/31, 69/35, 140/33 \(her biri 439\). Bileşik özel 6/144, deneyimli 11/144. Eski sınav üç deneyimli seed 77→62, 78→59, 81→60 \(132\). 9 checkpoint SHA ve ham serbest cevap doğrulandı.

**Sınırlama:** Tek küçük mimari kontrolü, kısa eğitim, eşit FLOP değil. Deneyimli LR ve geçmiş farklı. Geliştirme sınavı; tüm yeni biçimler tanıdık olmayan şablonlar içerir, tek doğru metin. Bileşim eğitimde vardı; bağlamsal düzeltme kalıcı öğrenme değil.

**Deney:** Büyük Buluşma Smoke 01

İlgili ham kayıt: [Manifest](../../research/experiments/orman-buyuk-bulusma-smoke-01/report_zips/3e876dd44872bc868a4030b9d9bf284db9b238535e59d8686033646414986dbd/manifest.json)

## Birleşik eğitimde eski derslerin tekrarı korumayı artırdı

Aynı deneyimli parent ve LR: %25 replay eski sınavda 255/396, yeni-only 202/396; yeni sınav 371/1317 ve 384/1317.

**Kanıt:** Üç seed eski sınav 79/63,87/71,89/68; yeni 114/117,136/134,121/133. Önceden belirlenen toplam +10 puan eski, en çok -5 puan yeni kapısı geçti.

**Sınırlama:** Geliştirme sınavları; replay eski örnekleri yeni örneklerin yerine koyuyor; karakter/FLOP eşit değil, Adam yeniden başladı, kalıcı olgu öğrenimi değil.

**Deney:** Büyük Buluşma Devam 01

İlgili ham kayıt: [Manifest](../../research/experiments/orman-buyuk-bulusma-devam-01/report_zips/dc0e1fe312d20495e37180efa3b4a0052a5e22dfb41b67b5612ef17116396fb9/manifest.json)

## Eşlenmiş olaylarda soru biçimine duyarlılık

Sıfırdan özel model devamında tanıdık ifade 299/432, yeni ifade 92/432; sade 68/432 ve 38/432.

**Kanıt:** Aynı olay ve altın cevapla 144 çift x 3 seed; özel model yeni birleşik sınav 414/1317, sade 182/1317.

**Sınırlama:** Soru kalıpları geliştirme amaçlı, bazı değişiklikler yalnız soru değil bağlam biçimini de etkiler. Özel model paket olarak karşılaştırıldı; tek tek mekanizma gerekliliği veya eşit FLOP kanıtlanmadı.

**Deney:** Büyük Buluşma Devam 01

İlgili ham kayıt: [Manifest](../../research/experiments/orman-buyuk-bulusma-devam-01/report_zips/dc0e1fe312d20495e37180efa3b4a0052a5e22dfb41b67b5612ef17116396fb9/manifest.json)

## Gerçek Türkçe soru çeşitliliği yeni ifadelerde faydalı, koruma kapısı geçilmedi

Tek ifade 125/432 yeni, 232/432 tanıdık, 231/396 eski; çeşitli ifade 176/432, 201/432, 206/396. Başlangıç 63/432,81/432,255/396.

**Kanıt:** Yeni ifade seed farkları +13,+10,+28. Olumsuzluk yeni biçim 19→44/72. Altı checkpoint SHA ve ham doğru bayrakları doğrulandı; saf konum kaydırma farkı 0.

**Sınırlama:** Önceden belirlenen ortak kapı geçilmedi. Kontrollü gerçek kelimeler, açık geliştirme sınavı, tarihsel veri çakışması garanti değil; karakter ve FLOP bütçesi farklı; kalıcı öğrenme değil.

**Deney:** Yaşayan Türkçe İlk Halka r2

İlgili ham kayıt: [Manifest](../../research/experiments/orman-yasayan-turkce-ilk-halka-smoke-01-r2/report_zips/3bdf3c08302a6f2c3bce774d15f2dd7b8d74e59c18be38b8b52b0bde04275d4d/manifest.json)

## Tekrar oranı yeni ifadeler ve eski beceriler arasında ödünleşim yaratıyor

%25 tekrar/25 tanıdık: 201/432 tanıdık,176/432 yeni,206/396 eski; %25/50:206,173,202; %50/25:202,154,225; %50/50:203,158,231. Başlangıç 81,63,255.

**Kanıt:** 12 checkpoint SHA ve ham doğru bayrakları doğrulandı. %50/50 kontrolüne göre eski +25, yeni -18, tanıdık +2; üç seed eski +9,+5,+11. Göreli denge kapısı geçti, asıl yeterlilik kapısı hiçbir kolda geçmedi. Saf konum farkı 0.

**Sınırlama:** Aynı geliştirme sınavları; eski tekrar yeni örnekleri ikame ediyor, karakter/FLOP farkı var. Geniş eski ders kapsamı veya kalıcı öğrenme kanıtlanmadı.

**Deney:** Öğretimin Dengesi Smoke 01

İlgili ham kayıt: [Manifest](../../research/experiments/orman-ogretimin-dengesi-smoke-01/report_zips/c00b0db0a7a980ae3b8796ea46f9c498d240d70bcc9474228fc35d2727ce0f3b/manifest.json)

## Tekrarın kapsamı: karma yaklaşım

Sabit %50 eski örnek bütçesinde karma tekrar, dar tekrara göre Büyük Buluşma başarısını 379/1317 → 427/1317 yükseltti; dar eski sınavda 231/396 → 220/396 ve yeni ifadede 158/432 → 152/432. Önceden tanımlı göreli geçidi yalnızca karma geçti.

**Kanıt:** 3 seed × 3 kol, 1200 güncelleme, 14400 örnek/kol/seed; geniş kol 417/1317, eski 199/396, yeni ifade 171/432; taze yeni ifade dar/geniş/karma 68/65/67 /216. Dokuz checkpoint hash ve tüm ham exact-match doğrulamaları başarılı.

**Sınırlama:** Geliştirme ve taze olay probu, bağımsız mühürlü final değil. Karakter ve FLOP bütçeleri farklı; dar eski derslerde ve yeni ifade başarısında kayıp sürüyor. Karma tekrar yalnızca araştırma adayı, yayın/Brain terfisi yok.

**Deney:** Hatırlamanın Kapsamı Smoke 01

## Karışık öğretim temel becerileri güçlendirdi

Başlangıç %29,6; blok %43,1; spiral %60,3; karışık %63,8.

**Kanıt:** Üç seed ortalaması, dokuz temel beceri; eşit güncelleme ve örnek multiset.

**Sınırlama:** Kontrollü dünya, geliştirme ölçümü; hiçbir aday terfi etmedi.

**Deney:** Öğrenmenin Sanatı Gece 01

## İlişkisel kavram öğretimi

Kavram doğruluğu doğrudan %6,9; ilişkisel %58,3.

**Kanıt:** Üç seed; temel beceri %21,1 ve %21,4; eski beceri %68,9 ve %65,9.

**Sınırlama:** Kontrollü kavram oyunu; genelleme ve koruma birlikte doğrulanmadı.

**Deney:** Öğrenmenin Sanatı Gece 01

## Tekrarın yeni ve eski bilgi dengesi

Yeni ifadeler: dengeli %25 tekrar %61,4; dengeli %50 %38,9; seçici %25 %62,3.

**Kanıt:** Eski beceri başlangıç %55,6; sırasıyla %54,3, %58,3, %50,5.

**Sınırlama:** Seçici tekrar daha iyi koruma göstermedi. Son üç aşama hazır oluş kapısı nedeniyle onarım modunda çalıştı; hiçbir terfi yok.

**Deney:** Öğrenmenin Sanatı Gece 01

## İlk Ahraz: BPE doğrulama hatasını azalttı, konuşma henüz gelişmedi

Sekiz küçük Transformer adayı 600 güncelleme boyunca eğitildi. En iyi doğrulama noktaları 300–450 adımdaydı; daha büyük kapasite tek başına yeterli olmadı.

**Kanıt:** 8 aday, 4800 toplam güncelleme. Sohbet doğrulama BPC ortalamaları küçük karakter 3,774; büyük karakter 3,789; küçük BPE 3,470; büyük BPE 3,513. Serbest üretimde 64 yanıttan 32 tanesi doğal bitiş üretti.

**Sınırlama:** Küçük onaylı veri anlık görüntüsü, iki seed, 48 BPE birleştirmesi; genel Türkçe yeterliliği veya anlam öğrenimi kanıtlanmadı. Yalnız toplulaştırılmış ölçümler.

**Deney:** Ahraz’ın Doğuşu — İlk Adımlar

## Geniş BPE küçük kümede daha iyi tekrar

BPE 256, küçük eğitim kümesindeki cevapları karakter tokenizerından daha sık eksiksiz üretti.

**Kanıt:** Altışar modelde 64 eğitim cevabının birebir üretim ortalamaları: karakter %49,74; BPE48 %72,92; BPE256 %88,28.

**Sınırlama:** Eğitim kümesinde tekrar; anlama veya görülmemiş ifadeye genelleme kanıtı değil.

**Deney:** Ahraz Büyüyor

## Karşıt soru eğitimi geliştirme sıralamasını iyileştirdi

Aynı başlangıçlardan karşıt soru eğitimi, cevap sıralamasında ön bulgu sağladı.

**Kanıt:** Dörder modelde 8 seçenekli geliştirme top1: normal %25; soru ağırlığı %28,125; karşıt %43,75. Önceki B seçimi ayrılmış sette %15,625, C %21,875.

**Sınırlama:** Küçük sıralama havuzu, eşit FLOP değil; çoklu geçerli cevaplar olabilir. Serbest anlamlı konuşma kanıtlanmadı.

**Deney:** Ahraz Büyüyor

## Serbest cevapların tekrarı azaldı

Seçilen karşıt eğitim adayları daha sık sona ulaştı.

**Kanıt:** B adaylarında 40 üretimde 13 bitiş, 33 tekrar; C adaylarında 33 bitiş, 5 tekrar. Her grupta 0 birebir cevap.

**Sınırlama:** Serbest yanıtların anlamı insan değerlendirmesi gerektirir; otomatik terfi yok.

**Deney:** Ahraz Büyüyor

## Gündelik müfredat yeni metin tahminini iyileştirdi

Yeni gündelik dil müfredatı, önceki veriyle devam etmeye göre ayrılmış yeni konuşmaların tahmin kaybını azalttı. Tam diyalog en düşük ortalama kaybı verdi.

**Kanıt:** 4 eşleştirilmiş başlangıç ağırlığı. Seçilen kontrol noktalarında yeni sohbet BPC: eski müfredat 4.059, yeni tek taraf 3.575, koşullu iki taraf 3.440, ağırlıklı iki taraf 3.458, tam 3.409. 75 bin ağırlıklı hedef karakterde yeni tek taraf 3.608, koşullu iki taraf 3.452, tam 3.409, ağırlıklı 3.461. Yeni dev: 15 sohbet, 46 hedef tur.

**Sınırlama:** Geliştirme verisi; semantik bağımsızlık tam doğrulanmadı. Hata azalması anlam doğruluğu değildir. Dört soy, küçük örneklem; eşit FLOP değil.

**Deney:** Ahraz’ın İlk Dünyası

## Doğru seçenek tercihi bağlama çok az bağlı

İkili anlama sınavındaki başarı yeni müfredatla artmadı. Ek yerel değerlendirmede bağlam kaldırıldığında veya değiştirildiğinde doğru tercih sayısı çok az değişti.

**Kanıt:** 30 tanı sorusu × 4 model: başlangıç 68/120, A tam diyalog 65/120, B normal 63/120, B karşıt 64/120, sıfırdan 66/120. 8 dışa aktarılan adayın NumPy ek kontrolü: özgün bağlam 127/240, yalnız hedef rol belirteci 125/240, en yakın uzunluklu diğer aynı hedef rollü bağlam 121/240. Puan aynı karakter normalize NLL; doğru tercih gap &gt; 0.

**Sınırlama:** Sınav kör final değil, seçeneğin dilsel önseli etkili olabilir. Ek kontrol konum ve uzunluk açısından tam eşlenmiş değil; farklı bağlam semantik olarak elle doğrulanmadı. Aynı 30 soru tekrarlandığından 240 bağımsız soru değildir. Serbest cevaplar anlamsal olarak doğrulanmadı.

**Deney:** Ahraz’ın İlk Dünyası

## Aşırı tekrar yeni konuşma kaybını artırdı

Tam diyalog eğitimi kısa sürede geliştirme kaybını düşürdü; uzun tekrar sonunda kayıp başlangıca göre arttı.

**Kanıt:** 4 soy tam diyalog ortalama yeni BPC: 0 adım 4.011; 300 3.405; 600 3.581; 1250 4.118; 2500 5.194. A tam diyalog seçilen adımlar 139,138,139,138.

**Sınırlama:** Yalnız mevcut veri, optimizer ve kapasite. Eğitim kaybı eğrisi raporda yok; genelleme kaybındaki kötüleşme aşırı uyumla tutarlı ama kesin neden değil.

**Deney:** Ahraz’ın İlk Dünyası

## Geçmiş konuşma doğru cevabı seçtirmiyor

Sekiz kayıtlı modelde geçmişi kaldırma ve önselden arındırma kontrolü.

**Kanıt:** 28 çok turlu soru × 8 model: tam 114/224, son mesaj 113/224, konum eşlemeli son mesaj 112/224, konum eşlemeli PMI 107/224. 212/224 karar değişmedi. Tercih edilen cevap ortalama bağlam kazancı 0.122141 BPC.

**Sınırlama:** İki seçenekli geliştirme tanısı; nedensel mimari veya karşılıklı bilgi miktarı kanıtı değil. EOS dahil karakter normalizasyonu, silme kaynaklı dağılım değişimi; 2 tek turlu örnek dışlandı. Geç aşama ağırlıkları yok.

**Deney:** Ahraz’ın İlk Dünyası — konum eşlemeli tanı

## Karşıt durum ezberi yeni ilişkilere taşınmadı

On eğitim çifti dört modelde tamamen öğrenildi, fakat ayrılmış dört çiftte aktarım olmadı.

**Kanıt:** 400. adımda normal tekrar 4/40, karşıt CE ve CE+margin 40/40. Seçilmiş ağırlıklarda ayrılmış çift başarısı sırasıyla 1/16, 0/16, 0/16; doğal yeni sohbet BPC ortalaması 3,393 → 3,618 / 3,620.

**Sınırlama:** 10 eğitim çifti, 3 doğrulama, 4 ayrılmış çift; ata model kaynak metinleri gördü. Normal kontrol hedef token ve hesaplama bütçesi eşit değil. Ezber mekanizmasının türü kanıtlanmadı.

**Deney:** Ahraz Bağlamı Dinliyor mu? Smoke 01

## Çeşitlilik artışı eşit kapsama olmadan ilişki genellemesi sağlamadı

44 eğitimde geniş ve çeşitli örnekler düşük çift başarısı verdi; kısmi dondurma doğal dil kaybındaki bozulmayı azalttı.

**Kanıt:** 1600. adım eğitim probu D1 34/96, D2 8/96, D3 16/96, D4 4/96. Seçilen D4 yeni nesne 1/192, yeni ifade 4/192. Başlangıç BPC 3,393; K0 3,516, K1 3,486, K2 3,450, K3 3,449.

**Sınırlama:** D4 3840 çift, 1600 rastgele çift sunumu, eşit kapsama ve FLOP yok. Mimari darboğaz kanıtlanmadı; sınav tekrar kullanılıyor.

**Deney:** Ahraz İlişkiyi Öğreniyor

## Tekrar eğitim probunu yükseltti; aktarım sınırlı kaldı

384 çift ×8 sunum, 3072 çift ×1 sunum ve doğal replay karşılaştırıldı.

**Kanıt:** Dört ata endpoint: eğitim probu covered 47/384, wide 15/384, replay 10/384; yeni nesne 12/192, 3/192, 3/192; yeni ifade 4/192, 2/192, 5/192. Yeni doğal dev BPC 3.3932→3.4438 covered, 3.4833 wide, 3.3698 replay.

**Sınırlama:** Eğitim probu havuzları farklı; test tekrar kullanıldı. Dört soy; FLOP ve hedef token bütçeleri eşit değil. Düşük eğitim başarısı mimari yetersizliği izole etmez.

**Deney:** Ahraz Anlamın Neresinde? Smoke 01

## Açık karar sinyali cevap tercihine zayıf yönlü etki yaptı

Dokuz kayıtlı ağırlıkta kâhin merdiveni incelendi.

**Kanıt:** 102 çift ×9: natural 22/918, decision 50/918, wrong decision 40/918, no context 0/918; ortalama etkileşim marjini decision +0.0337, wrong decision −0.0217 BPC. Decision serbest birebir eşleşme 0/54.

**Sınırlama:** Aynı sahneler farklı checkpointlerde tekrarlandı; bağımsız gözlem sayısı 918 değildir. Sol maskeli PAD konum müdahalesi ve öğrenilmemiş kâhin arayüzü olası karıştırıcılar. Bağlamsız çift aynı girdiye dönüşür; sıfır beklenir. İfade arızası kesinleşmedi.

**Deney:** Ahraz Anlamın Neresinde? Smoke 01

## Sol PAD kâhin karar sinyalini zayıflattı

Sol PAD kaldırıldığında açık karar koşulunda karşıt çift başarısı yaklaşık ikiye katlandı; doğal konuşma başarısında benzer iyileşme yok.

**Kanıt:** 24 checkpoint × 102 çift: decision 130/2448 → 259/2448; natural 52/2448 → 59/2448. No context her ikisinde 0/2448.

**Sınırlama:** Aynı sahneler farklı ve ilişkili checkpointlerde tekrar kullanıldı. PAD kaldırma konumları ve hedef yerleşimini birlikte değiştirir; tek mekanik sebep kesinleşmez.

**Deney:** Ahraz'ın İçine Bakmak — Smoke 01

## Eğitim içi karar temsilinin nedensel etkisi görüldü

Covered son katmanında karşıt bağlamın son rol token temsili yerleştirildiğinde doğru eğitim çiftlerinin çoğu tersine döndü. Yeni nesne ve ifadelerde aynı aktarım gözlenmedi.

**Kanıt:** Başlangıçta iki yönü doğru olan 26 eğitim çifti: son katman swap 21/26, eşit delta normlu gürültü 0/26. Yeni nesneler 0/12, yeni ifadeler 0/4.

**Sınırlama:** Seçilmiş doğru çiftler, küçük örnek; aday cevap BPC sıralaması, serbest üretim değil. Tek konum ve tek gürültü çekimi, ilgisiz öğrenilmiş altuzay yok. Soyut algoritma ya da genel okuyucu kanıtı değil.

**Deney:** Ahraz'ın İçine Bakmak — Smoke 01

## Kısa ilişkisel eğitim doğal dil kaybını yükseltti

Dört öğretim rejiminin hiçbiri +0,05 BPC sınırında eğitim sonrası aday üretmedi.

**Kanıt:** İki 231K ata, 128 adım/kol. Başlangıç ortalama 3,399; statik 3,985, epizodik 4,007, KL 3,890, KL+freeze 3,712.

**Sınırlama:** Saf replay kontrolü yok; LR, kayıp ağırlığı ve moment sıfırlama nedenleri ayrıştırılmadı. BPC değişimi tek başına kalıcı bilgi kaybı kanıtı değildir.

**Deney:** Ahraz Ezberden Anlamaya Smoke 01

## Kısa epizodik eğitim genellemeyi iyileştirmedi

Yeni nesne çift başarısı dört kolda da düşük kaldı.

**Kanıt:** Statik 8/192, epizodik 1/192, KL 4/192, KL+freeze 4/192; eğitim çiftleri 22/128, 6/128, 11/128, 3/128.

**Sınırlama:** Farklı eğitim probu havuzları, 64×4 ve 256×1; sadece iki ata, kısa eğitim; mimari yetersizlik kanıtı değil.

**Deney:** Ahraz Ezberden Anlamaya Smoke 01

## Kalibrasyon geçidi ortak güvenli ayar bulamadı

24 kalibrasyon kolunda iki atanın ikisinde de doğal BPC artışı ≤0,05 ve eğitim çift başarısı ≥%50 koşullarını karşılayan ortak ayar bulunmadı; 8 koşullu deney açılmadı.

**Kanıt:** İki 231K ata × 12 kol; 512 güncelleme ve 30 LR=0 moment ön ısıtması. Kalibrasyon inconclusive, coverage skipped. En düşük LR token-orantılı kol 5/128 eğitim çifti, ortalama ΔBPC −0,0047.

**Sınırlama:** Sınırlı tarama, moment ön ısıtması ablate edilmedi. Optimizasyonun ya da mimarinin kesin neden olduğu gösterilmedi.

**Deney:** Ahraz Öğrenmenin Dengesi

## İlişkisel öğrenme ile doğal dil kaybı arasında ödünleşim gözlendi

Daha güçlü ilişki ağırlığı ve daha yüksek LR, eğitim çiftlerinde artışla birlikte doğal dil BPC kaybı getirdi.

**Kanıt:** Token-orantılı 8e-5: 9/128, ortalama ΔBPC +0,0491 \(seed bazında +0,06695 ve +0,03127\); ilişki ağırlığı 0,35, LR 1,5e-4: 28/128, ortalama +0,22173. Ortalama koruma, iki modelin ayrı ayrı geçtiği anlamına gelmez.

**Sınırlama:** Birlikte değişen hiperparametreler nedensel ayrım sağlamaz. Eğitim probu genelleme kanıtı değildir. BPC değişimi kalıcı unutma kanıtı değildir.

**Deney:** Ahraz Öğrenmenin Dengesi

## Sıfırdan ortak eğitimde doğal dil kaybı sınır içinde kaldı

Üç ortak mimari iki seed içinde +0,05 BPC sınırını geçti; GDN ortak kolu iki seed içinde standart ortak koldan düşük BPC elde etti.

**Kanıt:** Doğal kontrol 3,3120; standart ortak 3,3357; Delta 3,3099; GDN 3,2517. Seed bazlı ortak GDN farkları saf standart kontrole göre -0,02281 ve -0,09786.

**Sınırlama:** Saf doğal kontrol yalnızca standart Transformer ve daha düşük MAC bütçesi. BPC akıcılık veya anlama kanıtı değildir. İki seed ve kısa eğitim.

**Deney:** Ahraz Yeni Bir Başlangıç

## Kısa ortak eğitimde ilişkisel genelleme oluşmadı

Üç mimaride yeni nesne ve ifade başarısı çok düşük kaldı.

**Kanıt:** Eğitim çiftleri standart 0/128, Delta 5/128, GDN 0/128; yeni nesne 1/192, 0/192, 1/192. 1000 sunumda 965 benzersiz sahne, 930 tek sunum.

**Sınırlama:** Tek sunum ve kısa ufuk; nedenin tekrar eksikliği olduğu ayrı deney gerektirir. Durum güncelleme zero-shot. Mimari yeterlilik kararı yok.

**Deney:** Ahraz Yeni Bir Başlangıç

## Simetrik marj eğitim başarısını artırdı

Üç mimaride eğitim çiftleri CE yerine CE+marj ile daha sık doğru çözüldü, fakat yeni nesne aktarımı düşük kaldı.

**Kanıt:** İki seed toplamı: Transformer 51→101/512, Delta 52→145/512, GDN 18→75/512. Yeni nesne marj kolları 14, 16, 10/192.

**Sınırlama:** İki seed, aynı sabit eğitim havuzu ve önceki testler. Marjın soyut bağlamayı kurduğu gösterilmedi.

**Deney:** Ahraz Tekrar ve Anlama — Vardiya 01

## Uzun doğal eğitimde geliştirme BPC zirvesi erken geldi

Saf doğal kontrollerde ara adımlardan sonra ayrılmış doğal metin hatası yükseldi.

**Kanıt:** Altı doğal kontrolün en iyi ara BPC değerleri yaklaşık 3,052–3,179; eşit MAC endpoint 4,676–5,211.

**Sınırlama:** Aynı sınırlı veri ve iki seed. Logit ölçeği, aşırı uyum ve diğer olası nedenler ayrıştırılmadı.

**Deney:** Ahraz Tekrar ve Anlama — Vardiya 01

## Kolay örnek desteğinin etkisi mimariye ve seed’e bağlı

Delta’da kolay örnek desteği seçili checkpoint yeni nesne çift başarısını artırdı; Transformer’da aynı yönde değişim yok.

**Kanıt:** 4 seed, 384 çift/kol: Transformer C0/C1/C2=37/31/27; Delta=9/33/34; GDN=10/19/21. Delta C2 seed sonuçları 4,3,8,19/96.

**Sınırlama:** Eski test dünyaları, farklı seçim adımları ve tam eşit MAC yok. Eyer, rank veya nedensel devre açıklaması doğrulanmadı.

**Deney:** Ahraz — Öğrenmenin Kıvılcımı / Vardiya 02

## GDN doğal dilde en düşük geliştirme BPC değerini korudu

Seçili checkpoint ortalamalarında GDN dört öğretim koşulunun tamamında daha düşük doğal dil BPC verdi; hiçbir model terfi etmedi.

**Kanıt:** Dil kontrolü Transformer 3,1655; Delta 3,1418; GDN 3,0495. C2 sırasıyla 3,2216; 3,1992; 3,1113. Dokuz karar inconclusive.

**Sınırlama:** Aynı küçük doğal snapshot, dört seed. Delta/GDN burada ilk Attention katmanını içeren hibritlerdir; saf mimari üstünlüğü sonucu çıkarılamaz.

**Deney:** Ahraz — Öğrenmenin Kıvılcımı / Vardiya 02

## Geniş sabit nesne havuzu dil BPC değerini iyileştirdi, ilişki genellemesini iyileştirmedi

184 nesneli cosine kolunda doğal dil geliştirme BPC değeri üç tohumda da daha düşük; yeni gerçek ve Wug nesnelerde çift başarısı geriledi.

**Kanıt:** Kontrol 39/576 ve 3,1853 BPC; çeşitlilik 22/576 ve 3,1556 BPC. Gerçek nesneler 27/288 → 10/288; Wug 12/288 → 12/288.

**Sınırlama:** 256 sabit çift ve eşit adım; çeşitlilik ile nesne başına maruziyet ve Wug karışımı birlikte değişti. Rank veya derinlik hipotezini kesin yanlışlamaz.

**Deney:** Ahraz — Öğrenmenin Temeli / Smoke 01

## WSD ve geniş havuz birleşimi kısa taramada terfi eşiğini geçmedi

WSD tek başına veya geniş havuz ile genelleme artışı sağlamadı.

**Kanıt:** WSD 23/576 ve 3,2249 BPC; birleşim 22/576 ve 3,1972 BPC; kontrol 39/576 ve 3,1853 BPC. Üç karşılaştırma da inconclusive, terfi yok.

**Sınırlama:** 3072 adım, üç seed, farklı warmup ve entegre LR. WSD genel olarak zararlı veya iki katman yetersiz sonucu çıkarılamaz.

**Deney:** Ahraz — Öğrenmenin Temeli / Smoke 01

## Döngülü mimariler kısa taramada terfi eşiğini geçmedi

Sandwich yeni nesne çiftlerinde en yüksek ham sayıya sahip, ancak bütün kollar düşük başarıda.

**Kanıt:** Bridge 8/576, shallow 9/576, shared 6/576, sandwich 19/576, unrolled 12/576.

**Sınırlama:** Üç seed, 3072 adım, ortak doğal dil eğitimi, farklı parametre ve işlem bütçesi; mimari üstünlük ya da derinlik yetersizliği kesinleşmedi.

**Deney:** Ahraz — Küçük Beynin Derinliği / Smoke 01

## Sandwich ters sorgularda ve döngü müdahalesinde zayıf sinyal verdi

İleri sorgular ters sorgulardan daha başarılı; döngü sayısına göre sonuç monoton değil.

**Kanıt:** İleri 17/288, ters 2/288. k=0..4: 14,12,15,12,19/576; paralel 14/576.

**Sınırlama:** Müdahaleler eğitim dağılımını değiştirir; düşük taban ve üç seed; mekanik neden henüz izole değil.

**Deney:** Ahraz — Küçük Beynin Derinliği / Smoke 01

## Saf sembolik eğitimde karşıolgusal bağlama düşük kaldı

Doğal dil ve alt-kelime parçalanması olmadan da bağlama zorluğu gözlendi.

**Kanıt:** Değişken Transformer ileri 40/384, ters 5/384; değişken Sandwich ileri 25/384, ters 4/384. Sabit Transformer ileri 67/96, ters 53/96.

**Sınırlama:** Bilinen semboller, görülmemiş kenarlar; 4096 adım, üç seed. Doğal dil girişiminin ayrıca var olması dışlanmaz.

**Deney:** Ahraz — Anlamın Atomu / Smoke 01

## Sabit örnek eğitiminde son adımlara dek ilerleme görüldü

En başarılı sabit Transformer tohumu eğitim sonunda daha yüksek başarıya ulaştı; yakınsama doğrulanmadı.

**Kanıt:** Seed 42, 2048 adım ileri 11/32, ters 4/32; 4096 adım ileri 29/32, ters 22/32.

**Sınırlama:** Tek tohumun eğitim eğrisi; daha uzun eğitim veya sabit LR başarısı henüz ölçülmedi. Grokking kanıtı değildir.

**Deney:** Ahraz — Anlamın Atomu / Smoke 01

## Mevcut Transformer sabit ilişkileri öğrenebiliyor

Dört overfit kontrolünde 12 koşunun 9’u eşiği geçti.

**Kanıt:** Tek örnek 3/3, karşıolgusal ikiz 3/3, tek dünya 2/3, çoklu dünya 1/3. Çoklu dünyada 211/256, 256/256, 214/256.

**Sınırlama:** Eğitim kümesi, üç tohum; görülmemiş ilişkilere genelleme kanıtı değil.

**Deney:** Ahraz — Anlamın Atomu / Smoke 02

## Uzun sabit-LR eğitimde tam overfit gözlendi

Seed 73, iki cümlecik sırası ve iki sorgu yönünde tam eğitim doğruluğuna ulaştı.

**Kanıt:** 8192 adım sonunda 256/256 eğitim örneği doğru.

**Sınırlama:** Ufuk, takvim, ağırlık çürümesi ve sıra düzeni birlikte değişti; neden henüz ayrıştırılmadı.

**Deney:** Ahraz — Anlamın Atomu / Smoke 02

## Yapısal öğretim çekirdek Dev BPB’yi düşürdü

A1, üç eşleştirilmiş tohumda A0’dan düşük seçilmiş Dev BPB verdi.

**Kanıt:** Üç tohum ortalaması A0 3,2839, A1 3,2241. 133.678 parametre, 174 token.

**Sınırlama:** Önek ve tur ağırlığı birlikte değişti. Dev seçimi; anlamlı Türkçe üretim veya bağımsız genelleme kanıtı değil.

**Deney:** Yaşayan Ahraz — İlk Nefes / Gece Vardiyası 01

## Mevcut ağırlıklardan devam Dev uyumunu iyileştirdi

Replay ve Replay+Anchor-KL seçilmiş çekirdek Dev kaybında birleşik sıfırdan eğitimin önünde.

**Kanıt:** Üç tohum çekirdek Dev BPB ortalamaları: Replay 3,1725; Anchor-KL 3,1590; sıfırdan 3,2266. Artım Dev ayrı raporlandı.

**Sınırlama:** Toplam eğitim bütçesi ve geçmiş maruziyet eşit değil. Artım yeni kavramın ifade-bağımsız öğrenildiğini kanıtlamaz. Sonraki Lab saf çekirdek ebeveyn ve çift bütçeli kontrol kullanmalı.

**Deney:** Yaşayan Ahraz — İlk Nefes / Gece Vardiyası 01

## Mac üzerinde son teknik geçit doğrulandı

6/6 teknik kontrol başarılı; 34,04 saniye, MLX Metal. Gerçek Try okuyucusu izole katalogda sınandı ve SIGINT sonrasında rapor korundu.

**Kanıt:** 813.568 parametreli T1 model gerçek okuyucuda üretim yaptı. Tarihsel 3 checkpoint kendi tokenizer kimliğiyle doğrulandı. Ortak ham bağlam ve yanıt rezervi testi başarılı.

**Sınırlama:** Teknik test; bilimsel öğrenme kanıtı değil. Canlı katalog değişmedi. Yeni rapor otomatik kayıt ve uzun Try bağlam eşliği yok; SIGINT kökeni süreçten ispatlanamaz.

**Deney:** İlk Kelimeler — Smoke 02

## Geniş sözlükte seyrek hedef tokenları

457, 616, 768 tokenlık eklemeli sözlüklerde yeni tokenların hedef yanıt sıklığı ayrıştı.

**Kanıt:** En fazla iki yanıt görünümü: 64/283, 177/442, 305/594. Frekans 3 ve 5 aynı tokenizer hashini verdi.

**Sınırlama:** Sıklık, öğrenilebilirliğin doğrudan kanıtı değildir. Mevcut Brain örneklemiyle sınırlı.

**Deney:** İlk Kelimeler — Smoke 02

## Karşılaştırmalı hedef seçici bağlama kazandırdı

Üç GV03 ebeveyni üzerinde pozitif CE ve dört aday negatif-BPB çok-sınıflı CE ile öğretim; sabit Anchor-KL beta 2,0, LR 5e-5, 256 adım. Standart replay ve eski-only şans düzeyinde kalırken karşılaştırmalı kol farklı ifadeli tercih sınavını geçti.

**Kanıt:** Başlangıç, old-only ve standart replay 6/24; karşılaştırmalı 24/24. Ortanca bağlama marjı kazancı +1,8744; standart +0,1025. Doğru cevap BPB standart 1,834 ve karşılaştırmalı 2,560. Üç tohumda çift tutumu %100.

**Sınırlama:** Tek döngü, 8 kurmaca ilişki/tohum, aynı nesnelerde farklı soru kalıpları; aday listeli olasılık puanlaması, doğal anlam veya serbest üretim değil. Ek hesaplama ve yaklaşık hedef bayt eşlemesi; Dev yeniden kullanıldı, bağımsız insan Exam yok.

**Deney:** Anlamın Kökleri / Smoke 01

## Düşük öğrenme hızı ve güçlü KL kısa süreli stabilizasyon sağladı

Eski-only kontrolünde beta 2,0 / LR 5e-5 ayarı üç ebeveynin tamamında +0,025 BPB stabilizasyon kapısını geçti. Karşılaştırmalı öğrenme +0,05 kısa öğretim toleransını geçti.

**Kanıt:** Old-only drift +0,0110, -0,0018, +0,0001. Karşılaştırmalı drift +0,0376, +0,0294, +0,0240. Üç tohum; 256 adım.

**Sınırlama:** BPB koruması bilgilerin tek tek korunmasını garanti etmez; tek kısa döngü, yeniden kullanılan Dev ve yaklaşık bayt kontrolü. Daha uzun öğrenme ve daha çeşitli ilişkiler henüz sınanmadı.

**Deney:** Anlamın Kökleri / Smoke 01

## Seçici bağlama ve serbest üretim ayrıştı

Karşılaştırmalı öğretim kontrollü seçim sınavında güçlü, serbest üretimde yetersiz.

**Kanıt:** Birleşik karşılaştırmalı 24/24 tercih, 0/24 greedy tam üretim. İki yeni isim ailesinde 47/48 tercih; dört kat uzun standart 13/24.

**Sınırlama:** Kontrollü yapay dünya; yaklaşık hesaplama ve hedef bayt eşitliği, yeniden kullanılan Dev; gerçek dil anlama veya gradyan nedeni kanıtlanmadı.

**Deney:** Anlamın Kökleri / Gece Vardiyası 04

## Epizodik tekrar korumayı artırdı ama dil aşındı

Geçmiş paketlerin tekrarı kısa vadeli korumayı artırdı.

**Kanıt:** 6. döngü ortanca koruma %75; 10. döngü %78,8 ancak çekirdek Dev kayması +0,103 BPB. Kanarya 6. döngüde 1,742–2,341 kat.

**Sınırlama:** Tek kanarya ve üç tohum; 20/40 döngü koşul gereği atlandı; optimizer her döngü sıfırlandı.

**Deney:** Anlamın Kökleri / Gece Vardiyası 04

## Modüler ifade üretimi kontrollü dünyada gelişti

Ayrı sinirsel planlayıcı ve çözücü kontrollü serbest üretimi açtı.

**Kanıt:** Monolitik 0/24, karakter 12/24, BPE 17/24; kâhinle iki çözücü 24/24.

**Sınırlama:** Hedef metinden çıkarılan kâhin, eşit olmayan parametreler, aynı dört yüzey eğitimde görüldü; doğal Dev 0/24.

**Deney:** Anlamdan Söze / Smoke 01

## İlk ayrışma kaybı tek başına çözüm olmadı

Tam karşılaştırma standart CE’ye göre kelime devamını zorlaştırdı; ilk token onarımı üretimi açmadı.

**Kanıt:** Tercih 6/24, 24/24, 10/24; üç kol greedy 0/24. Tam karşılaştırmalı continuation NLL 4,115/4,635/4,324 bit.

**Sınırlama:** İlk token kayıp ölçeği farklı; tam karşılaştırma ebeveyne göre devam olasılığını iyileştirdi; tek mekanik neden kanıtlanmadı.

**Deney:** Anlamdan Söze / Smoke 01

## Bileşim dünyasında etiket bağımlılığı saptandı

Tarihsel renk-konum ataması bağımsız değildi.

**Kanıt:** Renk 16/24, konum 17/24, ters 4/12, bileşim 3/12; iki geçerli nesne her renkte.

**Sınırlama:** Bağımsız iki-halka kanıtı değil; yeni grup koşullu tekil dünya gerekiyor.

**Deney:** Anlamdan Söze / Smoke 01

## Çoklu anlam yuvaları serbest üretimde olumlu sinyal verdi

Üç tokenizer ailesinde çoklu temsil tekli temsilden daha yüksek aday listesiz doğruluk verdi.

**Kanıt:** BPE 18/72 → 29/72; karakter 6/72 → 37/72; bayt 12/72 → 34/72.

**Sınırlama:** Tekli ve çoklu yuvalarda toplam temsil kapasitesi aynı değil; dondurulmuş omurga, tekrar kullanılan Dev, kontrollü dünyalar.

**Deney:** Anlamdan Söze / Gece Vardiyası 05

## Ortak eğitim bilgi koruma ile dil kaybı arasında ödünleşim gösterdi

Altı döngüde planlayıcı ve çözücünün ortak eğitimi daha yüksek birikimli doğruluk fakat daha yüksek Dev BPB kayması üretti.

**Kanıt:** Plan-only tohum doğrulukları %37,5/%41,67/%18,75; joint %66,67/%62,5/%50. Ortanca drift -0,0298 ve +0,3399 BPB.

**Sınırlama:** Mimari geçidi başarısız; 20 döngü açılmadı. Ortak eğitim ana omurgayı içermedi. Dev bağımsız değil.

**Deney:** Anlamdan Söze / Gece Vardiyası 05

## Uzun eğitimde doğrulama hatasının yükselmesi

210.304 parametreli modelde 12/12 koşunun ölçülen en iyi Dev BPB noktası 2048 adım; 4096 adımda hata artıyor.

**Kanıt:** Üç tohum medyanı: doğal tekrar 2.626→3.167, güçlü çeşitli ilişki 2.651→2.972 \(2048→4096\). 48 ikiz heldout kategori çiftinde 4→10; serbest heldout cevap medyanı her kolda 0/24.

**Sınırlama:** Sadece dört ölçüm noktası, sabit veri ve tekrar kullanılan tanı sınavları; eğitim kaybı eğrisi olmadan aşırı uyum kesin mekanizma değildir. Kategori üyeliği bağlamsal anlam değildir. Anlamsal bağımsızlık doğrulanmadı.

**Deney:** Sözlükten Anlama / Smoke 02

## Azalan hız geç bozulmayı azaltıyor

210304 parametre, 12 koşu: en iyi Dev noktası 7/12 1536, 5/12 2048. Azalan hız 3/3 tohumda güçlü ilişki referansına göre son Dev BPB düşürdü.

**Kanıt:** Güçlü ilişki final Dev medyanı 2.972, azalan hız 2.807, yumuşatma 2.910; heldout kategori 10/48, 10/48, 6/48. Her kolun serbest heldout medyanı 0/24.

**Sınırlama:** Sabit veri, önceki sınavlar yeniden kullanıldı. Mekanizma kanıtlanmadı; kalibrasyon ve optimizer durumu ayrıştırılmadı. Ardışık unutma deneyini temsil etmez.

**Deney:** Öğrenmeyi Koruma / Smoke 01

## Kalibrasyon geç bozulmanın bir bölümünü açıklıyor

3 tohumda 2048→4096 ham BPB artışının sıcaklık kalibrasyonu ile giderilen oranı %61.4, %55.1, %56.8. 12 ebeveyn durumundan 11’inde yalnız kalibre BPB açısından sıfır adımlı durma tüm dallardan iyi.

**Kanıt:** 36 dal, 128 adım; medyan kalibre BPB farkı devam +0.0351, fren +0.0244, yumuşatma +0.0522. 6 ağırlık kopyası, 16896 adım.

**Sınırlama:** Sabit veri; optimizer dallarda sıfırlandı. Sıcaklık ayrı Dev konuşmalarına uyduruldu; anlamsal bağımsızlık doğrulanmadı. Durma, yeni bilgi edinme amacı açısından değerlendirilmedi. Kalibrasyon nedensel mekanizma kanıtı değildir.

**Deney:** Homeostat / Smoke 01

## Karşılaştırma bağlama marjını artırıyor fakat edinim eşiğine ulaşmıyor

6 ebeveyn × 5 dal, 256 adım; gerçek Türkçe karşılaştırma kolunda 6/6 merkezli marj artışı, hiçbir model 14/16 edinim eşiğini geçmedi.

**Kanıt:** Ham çift-biçim medyanı tekrar 2.5/16, CE 2/16, karşılaştırma 4.5/16, yavaş karşılaştırma 2/16. Karşılaştırma merkezli 5.5/16, eski kalibre BPB farkı -0.03787; kurmaca ham 2.5/16 merkezli 7.5/16.

**Sınırlama:** Görülen öğretim biçimi ölçülmedi, EOS yardımcı hedeften hariç; gradyan normları kaydedilmedi; neden/kapasite sınırı belirlenmedi. Kalıcılık tetiklenmedi; sınavlar keşifseldir.

**Deney:** Gerçek Türkçe Edinim / Smoke 01

## Öğretim başarısı yüksek, yeni biçim aktarımı sınırlı

210K modelde 3 tohum, uzun doz ve dengeli doz kollarında 1024 adımda görülen üç kalıbın tamamı 16/16.

**Kanıt:** Yeni iki biçim medyanı 8/16 ve 9/16; küçük paket 4/8. Son uzun doz çıktılarında 3/96 tam EOS, 85/96 other\_or\_chat.

**Sınırlama:** Tek paket, yeniden kullanılan sınavlar; seçenekli tanıma serbest üretim değildir. Kapasite sınırı genel olarak dışlanamaz.

**Deney:** Gerçek Türkçe Edinim / Smoke 02

## EOS ve bilgi ifadesi

Eşleşmiş tek tohumda yardımcı hedef EOS kaybı serbest doğru+EOS üretimini artırdı.

**Kanıt:** Merkezlenmiş ikiz 16/16 iki kolda; exact+EOS 2/32→12/32. DiD kosinüs marjı katman 0/1/2 EOS ile .414/.212/.170, EOS olmadan .401/.190/.145.

**Sınırlama:** Tek tohum; seçenek tavan etkisi, EOS sonlanma ve açık sözlük seçim etkisi ayrıştırılmadı.

**Deney:** Öğrenme ve Öğretim / Smoke 01

## Pasif tekrarda KL dil kaymasını azalttı

Edinim sonrası çapa ile KL=2, 256 adımda eski dil kaymasını sınırladı.

**Kanıt:** KL0/KL2 retention 12/14; churn %9.375/%6.25; delta cal BPB +.05264/+.00354.

**Sınırlama:** Tek tohum, pasif tekrar; yeni bilgi girişimi değil. Sızıntı sezgiseli yanlış negatif verebilir.

**Deney:** Öğrenme ve Öğretim / Smoke 01

## Öğretim biçimi kıyasında maruziyet karışıklığı

Eşit hedef baytı kavram başına eşit örnek sayısı veya eşit kayıp maskesi sağlamadı.

**Kanıt:** Her kol 81824 hedef bayt; A/B/C/BC ortalama maruziyet 515/112.31/83.25/98.25. Doğal seçim 0/16 tüm CE kollarında.

**Sınırlama:** Biçim üstünlüğü nedensel olarak kurulamadı; sentetik doğal seçim gerçek sohbet değil.

**Deney:** Öğrenme ve Öğretim / Smoke 01

## Saf cevap eğitimi sohbet için yetersiz kaldı

Dört koşunun en iyi asistan doğrulama BPB noktası 1024. adım; doğal üretim insan kullanımına hazır değil.

**Kanıt:** Seed42 EOS1/.5: 2.459852/2.438894; seed137 EOS1/.5: 2.454495/2.441095. Sonraki duraklarda BPB kötüleşti.

**Sınırlama:** Tek veri rejimi, tek mimari ve cevap-sadece kayıp; kapasite, veri, tokenizer ve yöntem ayrıştırılmadı. İnsan kör denetimi yok.

**Deney:** Try / Saf Sohbet 01

## Dil kaybı iyileşti, bağlamsal anlama doğrulanmadı

Dört katmanlı mimari paketi en düşük asistan BPB ve daha az greedy tekrar verdi; bağlam duyarlılığı artmadı.

**Kanıt:** Seçilen adımlarda BPB 2.447057/2.406200/2.270093/2.324900; merkezlenmiş yön 16/12/16/12 of 28; katı çift 1/1/0/2; bağlam açığı 0.042323/0.016195/0.018858/0.005727, 24/41 satır; greedy tekrar 28/12/2/12 of 60.

**Sınırlama:** Tek tohum; tekrar kullanılan geliştirme ayrımı; mimari paketi birden çok değişken değiştiriyor; farklı denetimli token sayıları; bağımsız insan kör testi yok. Kapasite ve veri etkisi ayrıştırılmadı.

**Deney:** Try / Dil Temeli Smoke 01

## Bilgi sensörünün çelişki sınırı

Nötr maruziyet ayrımı olumlu; çelişki ve yanlış ezber ayrımı yetersiz.

**Kanıt:** Tek tohum, open\_sensor AUROC öğrenilen/nötr 0.892857 \(n=19\), eski/nötr 1.0 \(n=11\), eski/çelişkili 0.466667 \(n=11\), eski/yanlış 0.666667 \(n=11\). Çapa kapısı başarısız.

**Sınırlama:** Küçük sınıflar, kategori dışlama ile yeniden uyarlama, bilinmeyen etiketi davranışsal vekil; bağımsız aile doğrulaması yok.

**Deney:** Homeostat / Bilgi Sinyalleri Smoke 02

## Küçük modelin mikro ezberleme kapasitesi doğrulandı

48 boyutlu iki koşu 32/32 tam cevap ve EOS üretti; 128 boyutlu iki koşu 29/32 ve 25/32. Dört koşuda 16/16 ham karşıt cevap sıralaması.

**Kanıt:** MLX Metal, 4 mikro koşu, her biri 1024 adım. Mikro kapı 2/4.

**Sınırlama:** Eğitim örnekleri üzerinde ölçüldü; genelleme kanıtı değildir. Büyük modelin hatalarının sebebi ayrıştırılmadı.

**Deney:** orman-ahraz-ogrenme-iletimi-smoke-01

## Saf doğal cevap eğitiminde bağlam duyarlılığı sinyali

2048 adım sonunda 48 boyutlu modelde karışık-gerçek girdi BPB farkı +0.30734, 128 boyutlu modelde +0.21001.

**Kanıt:** İki doğal sohbet koşusu; dev kümesinde gerçek ve karıştırılmış istem karşılaştırması.

**Sınırlama:** Bağlam uzunluğu ve geçerli alternatif cevaplar karıştırıcı olabilir; küçük dev kümesi, ölçüm karşılıklı bilgi veya güvenilir anlama kanıtı değildir.

**Deney:** orman-ahraz-ogrenme-iletimi-smoke-01

## Kök ve temsil: bağlam duyarlılığı tek başına tutarlı anlama değil

24 koşu, 196608 adım. Yeni 12 karşıt birimde en iyi ham veya bayt-normalize çift doğruluk 3/12. Ek ailesi + MMI en yüksek gerçek/karışık bağlam farkını verdi, fakat serbest cevap kalitesi yetersiz.

**Kanıt:** Ek ailesi + MMI: +0.4054356 ortalama yanıt BPB farkı, eşit token uzunluğunda +0.3740082 \(38 çift\). 16 keşif koşusunda BPE ortalama 1.375/12, ekli tokenizer 0.625/12 bayt-normalize çift doğruluk; eşlenmiş faktöriyel ana etki değildir.

**Sınırlama:** 12 küçük karşıt birim, farklı yardımcı kayıplar, keşifsel seçim ve iki doğrulama tohumu; bağlam farkı semantik anlama kanıtı değildir.

**Deney:** Kök ve Temsil / Gece 04

## Yüksek maske zayıf bağlamsal sinyal verdi; konuşmayı çözmedi

12 koşu, 49152 adım; en iyi bayt-normalize çift seçim yüksek ve tam maske kollarında 3/12.

**Kanıt:** Yüksek maske seed42: 3/12 bayt-normalize çift, 11/12 pozitif ham etkileşim; seed73: 0/12. Tam maske seed73: 3/12, seed42: 0/12. Prefix en iyi 1/12, dropout 1/12, ters 0/12, uniform 1/12. Serbest maskeli çıktılar bozuk/tekrarlı.

**Sınırlama:** İki tohum, küçük banka, dev seçimi; maskeli skor rekonstrüksiyon vekili, AR olasılıkları ile doğrudan kıyaslanamaz. Yüksek maskede 11/12 etkileşim modeli saklanan finalist değildir.

**Deney:** Konuşmanın Mimarisi / Smoke 01

## Karşıt kayıp küçük kontrollü pilotta anlamayı artırmadı

Tek yönlü ve simetrik karşıt kayıp ile standart CE aynı başlangıçtan 512 adım sonunda benzer tutarlı seçim başarısı verdi. Eğitim öncesi model bu final bankında 3/16, üç kolun her biri ortalama 1,33/16 aldı.

**Kanıt:** 9 koşu, 4608 optimizer adımı, 36 yazılmış eğitim çifti, 10 dev, 16 final. Aynı CE örnekleri ve maruziyet doğrulandı. Heldout assistant BPB başlangıç 2,427; CE 2,404; tek yön 2,387; simetrik 2,409. Dev seçili PMI 0,8 ile başlangıç 3/16; ham 2/16.

**Sınırlama:** Tek ortak model başlangıcı, üç minibatch tohumu; doğal insan-negatifleri yok. Küçük yazılmış sınav, şablon örtüşmesi, geçmiş veri sızıntısı dışlanamaz. Kayıp ailesinin genelde başarısız olduğu kanıtlanmadı. Serbest üretim güvenilir değil.

**Deney:** Anlamın Seçimi / Smoke 01

## Güdümlü cevap seçimi sözlüksel kontrolü geçmedi

İki donmuş modelle kontrollü seçimde BM25 daha başarılı; doğal cevap havuzunun referans kapsamı çok düşük.

**Kanıt:** Mac raporu: 230/230 değerlendirme, sıfır optimizer adımı. Kapalı 24 soru BM25 15/24, ic-ice 5/24, tek yön 6/24. 91 doğal soruda tüm yöntemler exact 0/91; havuzda yalnız bir referans var.

**Sınırlama:** Doğal alternatif cevapların bağımsız anlam denetimi yapılmadı. Exact eşleşme anlam doğruluğu değildir. Kontrollü adaylar yazılmış ve küçük örneklemdir.

**Deney:** Güdümlü Konuşma / Smoke 01

## Kararlı hata ve korunum çapaları sınırlı

48 adayın 8’i kararlı hata filtresini geçti; anlam çapası bulunmadı.

**Kanıt:** MLX Metal: 48/48 teknik kontrol; 47/48 iki varyasyonda hata eşiği; 8/48 kararlı hata, 0 güvenli anlam çapası, 6/21 dilbilgisel çapa adayı. T0 ortalama I=-0,03068 ve \|B\|=0,94491; 48 ailede 20 benzersiz cevap çifti. Optimizer adımı 0.

**Sınırlama:** Şablon adayları bağımsız dilbilimsel denetimden geçmedi; tekrar eden cevap çiftleri bağımsızlık iddiasını sınırlar. M0 kalibre edilmedi; ham marj kararlılığı I ve B etkilerini karıştırabilir.

**Deney:** Öğretmenin Etkisi / Smoke 0

## Genel dil kaybı azalırken korunum marjları aşındı

İki saf replay kolu ön-kayıtlı birleşik dev kapısını geçemedi; M0\* seçilmedi.

**Kanıt:** MLX Metal 480/480 adım; metin BPB 3,03865 -&gt; 2,7353 / 2,6501; başlangıçtaki 28 güvenli dilbilgisel adaydan 20 / 14 güvenli kaldı, 0 / 2 yanlış tercihe döndü. 120. adımda \|B\| artışı iki kolda da +0,04 eşiğini aştı. BC=False, 120 adımlık LR ısınması.

**Sınırlama:** Tek seed, bağımsız dilbilimsel denetim yok, metin audit eski eğitimden bağımsız olmayabilir. Kayıp ve optimizer etkileri ayrıştırılmadı; nedenler hipotezdir.

**Deney:** Ebeveyn Kalibrasyonu / Smoke 01

## Düşük adım ölçeği kalibrasyon kapısını geçti

K4, BC=True LR=1e-5, iki sayısal kararlılık kapısını geçti; 240. adım geçici ebeveyn.

**Kanıt:** MLX Metal 2400/2400 adım, tek seed. K4 başlangıç 28 çapanın 27 güvenli; 240. adım 30 güvenli çapa; sonraki 240 adımda 29/30 güvenli, sıfır tercih dönmesi. K2/K3 aynı rampada BC düzeltmesiyle daha düşük ağırlık hareketi. K1/K2 yakın. W/m/v/step=240 serileştirildi.

**Sınırlama:** Tek seed, 30 güvenli aday 14 şablon grubunda, bağımsız dilbilimsel onay yok. Kaba diyalog çapası sıfır. Kalibrasyon kayıp operatörü karşılaştırması yeni öğretim verisi içermedi; genel nedensellik ispatı değil.

**Deney:** Ebeveyn Kalibrasyonu / Smoke 02

## Dilbilimsel düzeltmeler aday seçimini değiştirdi

Düzeltme sonrası 26/33 öğretim adayı geçti; 28 yapısal kümenin 22 tanesinde güvenli örnek var, kanonik 8.

**Kanıt:** Metal raporu; sıfır optimizer adımı; T1 23/33, T2 25/33 statik geçti; T1/T2 model skorlanmadı.

**Sınırlama:** Yeni metinlerin bağımsız onayı, kök sızıntısı denetimi, mühürlü sınav ve nihai banka eksik.

**Deney:** Öğretmenin Etkisi / Smoke 0d

## Öğretim bankası teknik hedefe ulaştı, semantik kilit bekliyor

35 aday I filtresini geçti; seçilen 32 aile T0/T1/T2 teknik kontrollerini geçti. 30 güvenli yapı etiketi.

**Kanıt:** MLX Metal 4,292 sn; 0 optimizer adımı. 24 test T2: 20 karışık, 2 destekleyici, 1 nötr, 1 yanıltıcı BM25. numeral\_plural-05 +0,173488 → -0,014854 nat. T1/T2 model skorları hesaplanmadı.

**Sınırlama:** Dilbilimsel ve kök sızıntısı denetimi tamamlanmadı; C35 alternatif geçerliliği nedeniyle dışarıda. Yapı etiketleri bağımsızlık kanıtı değil.

**Deney:** Öğretmenin Etkisi / Smoke 0e

## İlk kontrollü öğretim sinyali kalıcı fakat edinim eşiği altında

Öğretim C2, eşleşmiş replay kontrolünden daha yüksek T0 bağlam etkileşimi üretti; T0 tam çift yok, T1 ilişkisel artış yok.

**Kanıt:** Metal 1536/1536 adım, iki tohum, sekiz dev ailesi. E16 T0 ΔI +0.032147 nat, +128 replay sonrası +0.031108 \(%96.8 göreli etki\). T0 0/8, T1 ΔI -0.00344; G\_dev 8/8 güvenli. Test skorları 0.

**Sınırlama:** Keşifsel, 8 aile; iki tohum bağımsız aile değildir. T1 dilbilimsel denetim eksik. Kalıcılık tam öğrenilmiş anlam değil göreli davranış etkisidir.

**Deney:** Öğretmenin Etkisi / Pilot 01

## Güçlü öğretim altı karşıt çifti birlikte edindirdi

O-dev 6/8 T0 çiftini iki tohumda edindi ve 128 replay boyunca korudu. İki rol-bağlama ailesi çözülmedi.

**Kanıt:** Metal 4864/4864 adım; O-dev T0 ΔI +0,621008 nat, +128 replay sonrası +0,581222; T1 ΔI +0,029324, kişi ailesi +0,384302; T1 doğru çift 1/8 \(A+ da 1/8, farklı aile\). Diyalog BPB 2,71493→2,83083→2,78413; G\_dev geçici marj kaybı, sıfır işaret dönüşü.

**Sınırlama:** Sekiz dev, iki tohum; yüksek LR ve alpha için eşlenmiş Brain kontrolü yok; sonlu başarısızlık kapasite ispatı değil. T1 bağımsız dilbilimsel kontrol tamamlanmadı.

**Deney:** Öğretmenin Etkisi / Pilot 02

## Karşıt marj öğretimi daha düşük sapmayla altı çifti edindirdi

Eşit adım ve LR altında karşıt marj 6/8, pozitif CE 0/8. İki rol-bağlama ailesi ve T1 aktarımı çözülmedi.

**Kanıt:** Metal 2560 adım, iki tohum. KarşıtMarj I 0,36170, CE 0,19647; diyalog BPB 2,71753 vs 2,74960, KL 0,09230 vs 0,13692. 8/8 G\_dev korundu. T1 0/8. cati sade sonda 2/2 tohum, tam çift başarısız.

**Sınırlama:** Dev-only; FLOP/gradyan normu eşit değil; T1 dilbilimsel denetimi eksik; kalıcılık sınanmadı. Sonlu başarısızlık mimari kapasite kanıtı değil.

**Deney:** Anlamın Aktarımı / Pilot 03

## Yeni doğal sohbetlerde BPB iyileşti, bağlam ve üretim kapıları geçilmedi

K2 güvenli sayısal dağılım güncellemesi gösterdi; yaşayan modele terfi edilmedi.

**Kanıt:** 18/18 koşu, 13008 adım, 3 seed. Kapalı 40 diyalogda BPB 2.683755 → 2.470389; context margin -0.001386 → 0.007834 nat/token \(eşik &gt;0.05\); greedy rep2 %9.17 → %19.43, EOS %92.5 → %83.33. Teknik ve korunum PASS, öğrenme ve hijyen FAIL, kör insan incelemesi bekliyor.

**Sınırlama:** BPB semantik öğrenme ölçüsü değildir. Çevrimsel negatif bağlam kontrolü uzunluk/semantik uyumu eşlemiyor. Kapalı sınav açıldı ve sonraki bağımsız değerlendirme değildir. Model kapasitesi ve tokenizer etkisi ayrıştırılmadı.

**Deney:** Yaşayan Ahraz / İkinci nesil ana deney 01

## BPB iyileşmesi güçlü bağlam kullanımını doğrulamadı

Shore ve K2 donmuş modelleri üzerinde 40 geliştirme diyaloğu; eşit uzunluklu negatif bağlamda doğru bağlam tercihi gösterilemedi.

**Kanıt:** 0 optimizer adımı; BPB 2.649512 → 2.453188. Tam uzunluk eşlemeli 27 örnekte doğru bağlam lehine marj Shore 8/27, K2 10/27. Teknik kontroller sıfır fark.

**Sınırlama:** Rastgele negatifler insan tarafından semantik açıdan onaylanmadı. Pozisyon etkisi, ölçüm seyreltmesi ve kapasite ayrıştırılmadı; geliştirme verisi, bağımsız final değil.

**Deney:** Anlamın Bağlamı / Teşhis 01

## Yoğun karşıt öğretim görülen ailelerde öğrenilebilirlik sinyali verdi

S1/S2/S3 üç seed ile tamamlandı; Dev-16 üzerinde 288. adımda üç kolda da simetrik başarı sıfır. S4 ilk seed eğitimde 41/48 doğru eşleşme sağladı, eski bilgi koruma sınırlarını aştı.

**Kanıt:** 4680/5768 adım; S4 seed 612 I=0.583088, acc=0.854167, eski BPB 2.817219 \(Shore 2.616276\), eski KL=0.579859, metin KL=0.345967. S4 seed 733 ilk optimizer denetiminde W farkı 1.1920928955078125e-7, m/v=0; run failed. S5 çalışmadı.

**Sınırlama:** S4 eğitimde görülen aileler, tek seed; genelleme, serbest üretim anlam doğruluğu ve kapasite tavanı gösterilmedi. Deney tamamlanmadı, sayısal farkın nedeni kanıtlanmadı. Geliştirme ölçümleri doğrulayıcı değil.

**Deney:** Anlamın Bağlamı / Smoke 01 \(kısmi\)

## Karşıtlıklar ezberlenebildi, genelleme ve korunum birlikte sağlanamadı

22 koşu, 5768/5768 adım. S4 iki seed 41/48 train; S5 iki seed 16/16 train. S2/S3 Dev-16 @288 0/16, korunum geçildi; üretim ve öğrenme kapıları geçilmedi.

**Kanıt:** S2-S1 delta I=.0317194, p=.0019073; S3-S1=.0288211, p=.0011597; S3-S2=-.0028983. S4 old BPB 2.8172/2.8188; S5 3.2973/3.2994; Shore 2.616276. S5 greedy EOS=1, rep2=.00917/.00952 on train. No S5b triggered.

**Sınırlama:** Dev reused, exploratory unadjusted tests; S4/S5 contrast scores are train-only, not generalization. Hygiene not semantic production. No capacity ceiling conclusion. Persistence gate conditional on learning gate, not evidence of total forgetting.

**Deney:** Anlamın Bağlamı / Smoke 01 R1

## Öğretim yoğunluğu genelleme ve korunum sorununu çözmedi

12 koşu, 6912/6912 adım; H4R @576 train acc 0.854167, dev acc 0. H4 @72 dev acc 0.1875 ancak korunum başarısız. Hiçbir kol @576 tüm koruma eşiklerini iki seed birlikte karşılamadı.

**Kanıt:** H4R @576 dev I 0.077666, H4 0.076643; fark 0.001023; eşleştirilmiş keşifsel p=0.458633; H4R max eski/metin KL 0.5879388/0.3459673. Shore dev acc 1/16. L2 @432 korunum geçti, dev acc 0.0625.

**Sınırlama:** Tekrar kullanılan Dev-16, iki seed; rank karşılaştırması compute eşli değil, üretim anlamı insan tarafından değerlendirilmedi; kapasite sınırı, aktarım yokluğu veya kalıcılık hakkında kesin kanıt değil.

**Deney:** Anlamın Bağlamı / Smoke 02

## Sieve: ret temizliği kaynak bilgisini koparıyor

782 orijinal karar: 656 onay, 126 ret. HF alt grubunda 217 onay, 0 ret; 52 ret unknown grubunda. HF değerlendirmesi geçersiz/eksik; sınıflandırıcı dağıtıma uygun değil.

**Kanıt:** Brain Audit: HF 217 onay / 52 ret. Smoke 01: HF 217/0, unknown 0/52; HF split insufficient\_split\_support. v12.56 hf\_rejection\_cleanup.py HF retlerinde kaynak metadata ve hf\_sources siler, hf\_rejection\_tombstones bırakır. Karma test AUC 0.6994; doğrulama AUC 0.4638; Brier 0.27649 vs sabit 0.27501; güvenli yönlendirme eşiği yok.

**Sınırlama:** Kayıt düzeyindeki eşleşme R1 ile doğrulanacak. Sayısal özellikler anlam veya öğrenme değeri kanıtı değil. Gölge mod; hiçbir otomatik karar yok.

**Deney:** Sieve Learning Smoke 01

## Sieve: Hugging Face kararlarını sıralama sinyali

782 değişmemiş karar: 656 onay, 126 ret. HF: 217 onay, 52 ret. HF-only test AUC 0.86917; otomatik yönlendirme eşiği bulunmadı.

**Kanıt:** HF eğitim 161 \(7 ret\), doğrulama 54 \(26 ret\), test 54 \(19 ret\). Doğrulama AUC 0.70192; Brier 0.43964. Test Brier 0.31300, sabit 0.32315; test accuracy 0.64815, sabit ile aynı. 52 HF tombstone kaynak kurtarma.

**Sınırlama:** Küçük ve değişen ret oranlı kronolojik örneklem; semantik bağımsızlık yok. AUC doğruluk değildir. Karma ve HF ayrı split, doğrudan nedensel karşılaştırma değil. Gölge mod.

**Deney:** Sieve Learning Smoke 01 R1

## Yaklaşık üç kat genişlik tek başına genellemeyi çözmedi

İki seed, beş kol, 5760 optimizer adımı. Eşleştirilmiş reset Adam kontrollerinde genişlik etkisi tutarlı değil; tüm kollar son adımda koruma kapısını geçemedi.

**Kanıt:** Warm48-H eğitim doğruluğu 85.42%, dev 0%; Wide96-H eğitim 89.58%, dev 6.25%. Reset48-H dev 9.375% vs Wide96-H 6.25%; Reset48-L 12.5% vs Wide96-L 6.25%. 576. adım, iki seed ortalaması.

**Sınırlama:** Dev-16 tekrar kullanıldı, genişlik ve head sayısı birlikte değişti, eşit FLOP değil; kapasite tavanı veya doğal cevap doğruluğu kanıtlanmadı.

**Deney:** Kapasitenin Sınırları / Smoke 01

## Doğal dil tahmini iyileşti, anlam genellemesi sınırlı kaldı

42/42 koşu, 64.512 adım. CESonrasi ortalama new BPB 2.335835 \(Shore 2.649512\). Aralikli train strict both .472222 vs Bloklu .375; dev strict both .0625 vs .041667.

**Kanıt:** Aralikli dev assignment .625, Shore .4375; 0/42 endpoint bütün koruma ölçütlerini geçti. Yeni veri 19 train, 11 dev kökü.

**Sınırlama:** Tekrarlanan Dev-16, keşif niteliği; BPB ve aday eşleştirme serbest üretim veya anlama kanıtı değil. Koruma sınırını aşmak tek başına unutma kanıtı değil.

**Deney:** Ahraz / Gece Vardiyası 01

## Donmuş temsillerde ayrı uyumluluk başlığı eğitim ailelerini öğrendi ancak aktarım zayıf

36 koşu, 6912 başlık adımı, decoder hash değişmedi. Doğal train ve dev arasındaki fark büyük; rastgele temsiller ve yüzey kontrolü doğal dev üzerinde benzer sonuçlar verdi.

**Kanıt:** Doğal Birlesik strict-both train 47.67/48, dev 4.33/16; Shore dev 1/16, Sozcuk ve RastgeleBeyin 3.67/16. KontrolluBaglama IkiTemsil dev 6.67/32, Shore 2/32; assignment 16/32 vs Shore 20/32. Üç seed ortalaması \(Shore tek sabit referans\).

**Sınırlama:** Doğal Dev-16 tekrar kullanıldı, bağımsız final değil; sentetik eşleşmelerde de aktarım zayıf. Aday seçimi, üretim değil. Başlık boyutları farklı, rastgele backbone eşit eğitim bütçesi kontrolü değil.

**Deney:** Anlamın ve İfadenin Ayrılması / Smoke 01

## Fark tabanlı adresleme yeni sembollere aktarıldı

15 koşu, 7.680 optimizer adımı. Fark temelli 449 parametreli değerlendirici yeni sembollerde üç seed için 256/256 iki adımlı başarı verdi. Düz ağ 170.33/256, paylaşılan değerlendirici 74/256.

**Kanıt:** Mac raporu complete; Fark 256/256 ortalama, karıştırılmış etiket 30.33/256, sorgusuz 34.67/256.

**Sınırlama:** Açık anahtar/değer sınırları verilmişti; iki adım dışarıda zincirlendi. Parametre bütçeleri farklı. Türkçe anlam, içsel kompozisyon ve doğal konuşma kanıtı değil.

**Deney:** İlişkinin Mimarisi / Smoke 01

## Doğrusal sembol dizilerinde yeni kimlik genellemesi başarısız

Ana omurga D1-D2 kapısında durdu.

**Kanıt:** 3 seed dev ortalaması: fark .079427, QK .071615; şans 1/14. 360000 toplam adım, 93 koşu.

**Sınırlama:** Önceki 449 parametreli sonuçta kayıt sınırları hazırdı. D1 eğitim kaybı düştü, ancak eğitim doğruluğu ölçülmedi; ezber nedeni kesinleşmedi.

**Deney:** Ahraz / Gece Vardiyası 02

## Hazır hiperboyutlu bağlama kontrollü üç adımda çalıştı

12 kenar, 3 adım; üç seed ve 768 dünya.

**Kanıt:** HDC %100; toplama kontrolü ortalama %10.03.

**Sınırlama:** Verilen rol, aday envanteri, yol temizleme ve dış hop döngüsü; öğrenilmiş doğal dil ayrıştırma veya genel kompozisyon değil.

**Deney:** Ahraz / Gece Vardiyası 02

## Fizik ön eğitimi kodlanmış eylem köprüsünü destekledi

Örtük konum sorgusunda fizik ön eğitimi doğrudan eğitimi geçti.

**Kanıt:** 3 seed audit: gerçek .45703125, doğrudan .1796875, bozuk .0416667. 15 örnek gerçek .24609375; 500 örnek doğrudan .1796875.

**Sınırlama:** Oracle dünya durumları ve permüte eylem kodları; ek ön eğitim verisi; doğal Türkçe veya toplam veri verimliliği kanıtı değil.

**Deney:** Ahraz / Gece Vardiyası 02

## Makro kütüphanesi başarıyı artırdı ama arama maliyeti arttı

Beş aşama, üç seed, sonuca ulaşma ve maliyet ayrı.

**Kanıt:** Ortalama sabit .766667, kütüphane .983333; arama düğümü 171.2722 → 218.9306.

**Sınırlama:** Hazır sonlu DSL, sentetik görev motifleri, gerçek Türkçe değil; verimlilik üstünlüğü gösterilmedi.

**Deney:** Ahraz / Gece Vardiyası 02

## Epizodik kimlik ve açık eşitlik önyargısı birlikte genellemeyi iyileştirdi

Sabit kodlu kontrol eğitim dünyasında başarılı, yeni dünyada başarısız.

**Kanıt:** 3 seed audit yeni sembol: fixed-base/fixed %8.72; episode-identity/episode %34.38, çeldirici %18.23; aynı temsil koşulunda episode-base %8.33.

**Sınırlama:** Açık benzerlik yan kanalı ve sabit üçlü biçimi; doğal dil değil. %95 geçiş eşiği karşılanmadı.

**Deney:** Ahraz / Keşiflerin Köprüsü — Smoke 01

## Yapay rol etiketlerinden öğrenilen kayıtlar iki farklı bağlama motorunda çalıştı

Öğrenilmiş tagger ve deterministik kayıt birleştirme.

**Kanıt:** 3 seed, 12 kenar 3 hop ve ters yön, 2048/10000 boyut HDC ve sözlük %100; karıştırılmış etiket %0.

**Sınırlama:** Yapay ek, oracle kimlik, etiket gözetimi ve dış hop döngüsü; HDC sözlükten üstün değil.

**Deney:** Ahraz / Keşiflerin Köprüsü — Smoke 01

## Türkçe eylem seçimi fiziksel sonuç doğruluğunu aştı

Fizik ön eğitimi düşük öğretim örneği rejiminde yardımcı oldu; fizik çekirdeği darboğaz adayı.

**Kanıt:** 3 seed audit: 15 örnek örtük yeni çekim %26.82 vs doğrudan %10.29; 500 örnek %39.45 vs %33.46; eylem seçimi %95.57, ön eğitim genel doğruluk %40.89. Karşıolgusal çift %20.18 vs doğrudan %24.74.

**Sınırlama:** Oracle dünya ve sorgu bilgisi, ek fizik ön eğitimi, parametreler eşit değil; +25 puan ve çift üstünlüğü eşiği geçilmedi.

**Deney:** Ahraz / Keşiflerin Köprüsü — Smoke 01

## Makro kütüphanesi son aşamada eşit düğüm bütçesinde avantaj gösterdi

Sabit, öğrenilen ve rastgele makro kontrolü; 5 aşama, 3 seed.

**Kanıt:** Son aşama doğruluk %86.67 / %95.83 / %60; ortalama düğüm 3916.6 / 1746.975 / 5148.1; primitive maliyet 3916.6 / 3166.79 / 9454.2.

**Sınırlama:** Ara aşamalarda üstünlük karışık; süre farkı belirgin değil; eski görevlerin ilk 40 tanesi %100; sentetik DSL ve maliyet proxy.

**Deney:** Ahraz / Keşiflerin Köprüsü — Smoke 01

## Konum başına paylaşılan puanlayıcı kontrollü fizik tahminini iyileştirdi

Konum başına paylaşılan puanlayıcı kontrollü fizik tahminini iyileştirdi

**Kanıt:** 3 seed audit: 2048 örnek düz %42.06, paylaşımlı %99.87; 16384 düz %60.55, paylaşımlı %100. Parametreler 14681/14897.

**Sınırlama:** Oracle başlangıç durumu, nesne, hedef ve eylem; tek konum tahmini; sabit sentetik bankalar.

**Deney:** Ahraz / Dünyanın Çekirdeği — Smoke 01

## Türkçe eylem değişimine duyarlı konum tahmini ve örtük sınav kısayolu

Türkçe eylem değişimine duyarlı konum tahmini ve örtük sınav kısayolu

**Kanıt:** 16384 fizik + 500 metin: eylem %100, karşıolgusal hard çift %100, uniform çift %0. Örtük soft %100, uniform %99.74.

**Sınırlama:** Hazır dünya, nesne, hedef, sorgu; yapay Türkçe kalıplar. Örtük test eylem için tanısal değil; karşıolgusal test daha dar, bağımsız doğal dil kanıtı değil.

**Deney:** Ahraz / Dünyanın Çekirdeği — Smoke 01

## Paylaşımlı nesne modeli tam fizik durumunu ve sekiz adımlı takibi öğrendi

Nesne merkezli mimari sentetik fizik durum geçişlerinde düz MLP kontrolünü geçti.

**Kanıt:** 3 seed: tek adım audit düz %51.82, yuvalı %100; 8. adım serbest rollout düz %14.32, yuvalı %100. Parametreler 14367/14220.

**Sınırlama:** Dört oracle yuva, tür, kapsayıcı bağlantısı ve eylem argümanları; hazır ilişkisel adresleme. Sabit sentetik dünya, keşif bankası; doğal dil değil.

**Deney:** Ahraz / Nesnelerin Dünyası — Smoke 01

## Paylaşımlı nesne modeli sentetik izin ve sahiplik durumlarını öğrendi

Fizikten aktarımlı yuvalı model sosyal mikro-dünyada tüm keşif eşiklerini geçti.

**Kanıt:** 3 seed: tam durum %98.31, izin çifti %94.92, rollout 8 %86.72. Sıfırdan yuvalı tam durum %95.70, rollout 8 %82.29. Aktarımlı düz tam durum %69.01.

**Sınırlama:** Aktarım ek fizik adımları içerir; eşit toplam bütçeli aktarım etkisi değil. Basit sahiplik kuralı genel sosyal anlama değildir.

**Deney:** Ahraz / Nesnelerin Dünyası — Smoke 01

## L07: Kontrollü Türkçe ile dünya geçişi

L07: Kontrollü Türkçe ile dünya geçişi

**Kanıt:** Ara etiketli yükleyici yeni ifade biçiminde %99,48 tam durum; eylem karşıt çiftlerinde %96,62, eylemsiz %0. Doğrudan %49,35/%0,39; yalnız sonuç gözetimli %72,27/%28,00.

**Sınırlama:** Hazır nesne yuva sırası, türler, ayrılmış ifadeler ve tek eylem. Farklı parametre ve ara gözetim bütçeleri. Genel Türkçe değil.

**Deney:** Ahraz / Dünyanın Anlamı — Geniş Vardiya 01

## Paylaşımlı grafik modeli yeni düğüm sayısına genellendi

Paylaşımlı grafik modeli yeni düğüm sayısına genellendi

**Kanıt:** 6 ile eğitim, 12 düğümde 9 sentetik görevde %100; 8691 parametre. Nedensellik düz %26,17, kenarsız paylaşımlı %11,72 \(6 düğüm\).

**Sınırlama:** Hazır özellik/kenar ve adaylar; sabit 12 yuva ve maske, dinamik hipergraf değil. Zaman, amaç ve işbirliği güçlü hazır ipuçları.

**Deney:** Ahraz / Dünyanın Anlamı — Geniş Vardiya 01

## Simüle öğretmenden soru sorma

Simüle öğretmenden soru sorma

**Kanıt:** 12288 oyun; pasif %22,67, rastgele soru %39,89, bilgi kazancı sorusu %41,76.

**Sınırlama:** Analitik politika ve oracle cevap; gerçek insan/öğrenilmiş soru politikası değil. Rastgeleye ek kazanım 1,87 puan.

**Deney:** Ahraz / Dünyanın Anlamı — Geniş Vardiya 01

## İlk aktarım testinde tavan etkisi

İlk aktarım testinde tavan etkisi

**Kanıt:** Aktarımlı ve sıfırdan paylaşımlı 6/10/12 düğüm sınavlarında %100.

**Sınırlama:** Kaynak ek eğitim; aynı hedef ilişkisi. Aktarım üstünlüğü gösterilmedi.

**Deney:** Ahraz / Dünyanın Anlamı — Geniş Vardiya 01

## W10: Dengeli izin örnekleri müdahale genellemesini güçlendirdi

W10 dar kapsamlı ön kayıt kapısı geçti; dengeli nesne merkezli model müdahale çiftlerinde daha başarılı.

**Kanıt:** 3 seed, 256 ortak audit dünyası. Hedef çift %94,92 vs yanlı %47,27; tam durum %88,15 vs %44,66; ilgisiz/sham %96,35, oracle fark %100, sahipliksiz çift %0. Düz dengeli %0; düz yanlı %0,13. 48.000 adım, 12 koşu.

**Sınırlama:** Sentetik sahiplik alanına müdahale; hazır durum/kimlik/eylem. Sahipliksiz kontrol OOD ablasyon. Üç seed ortak bankayı kullanıyor; genel nedensellik, Türkçe veya bağımsız final değil.

**Deney:** Ahraz / Etki Lab 01 — Nedensel Müdahale

## T04: Donmuş kaynak az örnekte avantajlı; izin kapısı geçmedi

84 parametreli hedef adaptörü, 15 örnekte doğrudan 240 örneklik sıfırdan kontrolü tam durum ölçüsünde geçti; izin çiftleri zayıf.

**Kanıt:** 3 seed, 51 koşu, 72.000 adım. Donmuş kaynak 15/60/240 tam durum %54,56/%70,18/%74,09; doğrudan sıfırdan %15,10/%36,59/%52,73; donmuş rastgele %0. İzin çiftleri %10,55/%17,58/%23,05. Oracle eşleme tam durum %96,22 ve izin %96,35; ön kayıt %85 kapısı geçmedi. Dondurulmuş çekirdek hash kontrolleri başarılı.

**Sınırlama:** Aynı ilişkisel yapının farklı kategorik kodları, hazır rol/slot/alan sınırları ve bağlı haritalar. Kaynak 8192 ek örnek ve 4000 adım; toplam veri/FLOP eşit değil. Ortak audit dünyaları, ayrı kodlar. Gerçek dilsel analoji veya kalıcı öğrenme kanıtı değil.

**Deney:** Ahraz / Etki Lab 02 — Yapısal Analoji

## L08: Ham fiil çekim bileşimi çözülmedi

Ham karakter eylem kimliğini tanıdı, fakat çekim işlevini yeni birleşimlere aktaramadı. Hazır etiketler üst sınır sağladı.

**Kanıt:** 3 seed, 15 koşu, 23.400 adım. Ham karakter eylem %100, joint %29,17, tam durum %49,80, karşıt çift %28,65. Oracle joint %100, tam durum %93,36, karşıt çift %81,05. Dünya kaynak tam durum %96,22. Ön kayıt kapısı geçilmedi.

**Sınırlama:** 8 kök/4 biçim, 8 dışlanmış birleşim/seed; izole fiiller, hazır dünya/argümanlar, oyuncak no-op ve uygulayıcı seçimi. Oracle etiketleri hazır, dünya kaybı eğitimde yok. Kök gradyan baskınlığı ölçülmedi; doğal Türkçe, yeni kök ve gerçek çatı açık.

**Deney:** Ahraz / Etki Lab 03 — Kök ve Ek Bileşimi

## İki akış olumsuzluk genellemesini artırdı; dünya kaybı ek kazanım vermedi

Eylem kimliği iki akış CE ile %100; birleşik doğruluk %62,5. Düz CE %45,83. Dünya-etiket birleşimi aynı %62,5; yalnız dünya %29,17. Hiçbir kol kapıyı geçmedi.

**Kanıt:** 3 seed, 21 koşu, 47.400 adım, 75,39 sn. İki akış CE tam durum %61,46, karşıt dünya çift %59,28; oracle %97,36/%95,08. 8 dışlanmış fiil biçimi/seed; 1024 dünya çifti/seed. İki akış CE ve hibrit sonuçları aynı; çift kaybı ek fayda göstermedi.

**Sınırlama:** İzole 12 fiil, her seed 8 dışlanmış birleşim; tamamen yeni kök yok. Hazır dünya, argüman, aday eylem ve no-op. Dünya kaybında olumsuz eylem kimliği tanımlanamayabilir. İki akış konumsal önbilgi; gradient baskınlığı ölçülmedi. Çok dünya örneği bağımsız kelime sayısını artırmaz.

**Deney:** Ahraz / Dünya-Dil Köprüsü — Smoke 01

## Konumsal son karakter ve yapay kök öğretimi olumsuzluk aktarımını artırdı

Tail CE %83,33, tail+nonce %87,50 gerçek birleşik doğruluk; 256 yeni yapay kökte kutup ve çift %100. Dünya çift %84,11, dar kapı açık.

**Kanıt:** 27 koşu, 72.600 adım, 3 seed. Tail+nonce tam dünya %85,84, çift %84,11; oracle %98,31/%96,58. Global CE %62,50; global+nonce %79,17. Tail world known action ve hybrid joint %83,33. 8 held gerçek tip/seed.

**Sınırlama:** Tekrarlanan 12 köklü küçük gerçek banka; nonce sabit 5 karakterli ve düzenli geçmiş zaman. Dünya/argüman/aday eylem/no-op hazır. Ek etiket çeşitliliği eşit değil. Kök sınırı veya nedensel gradyan baskısı kanıtlanmadı.

**Deney:** Ahraz / Dünya-Dil Köprüsü — Smoke 02

## Öğrenilmiş yumuşak sınır yapay köklerde güçlü, gerçek kök sınırında zayıf

Yeni yapay kök ve çekimde cut CE kutup/çift %100. Gerçek köklerde en iyi kutup %87,83, çift %77,81, sınır %26,59; hiçbir öğrenilmiş kol birleşik kapıyı geçmedi.

**Kanıt:** 36 koşu, 114.000 adım, 3 seed. Cut CE gerçek kutup %87,06, çift %77,45, sınır %24,71; oracle sınır gerçek kutup ve çift %100. Mid CE eski gerçek banka joint %79,17, state %91,28, pair %90,33. Yeni dünya karşıt kaybı tutarlı kazanım sağlamadı.

**Sınırlama:** 53 gerçek kök ve çekimler dilbilimci denetimsiz; yeni gerçek kök testi yalnız kutup. Eski eylem bankası tekrar kullanıldı. Sınır doğruluğu, kutup tahmininden farklı. Hazır dünya/argümanlar ve bilinen eylem ile dünya kaybı.

**Deney:** Dünya-Dil Köprüsü Smoke 03

## Sıcak enerji düzeltmesi kontrollü çıkarımı iyileştirdi

İleri %37,24; sıcak 3 adım %54,82; +17,58 pp.

**Kanıt:** 3 seed; 1 adım %49,61, 10 adım %55,47, soğuk 3 adım %11,46.

**Sınırlama:** Kontrollü mantık; doğal dil değil.

**Deney:** Kırmızı Hedefler Geniş Vardiya 01

## Doğal karşıtlıkta sıkıştırma genelleme sağlamadı

Geniş %17,71, ayrık K16 %2,08 yeni 32 karşıtlık.

**Kanıt:** 48 eğitimde geniş %100; yeni örnekler authored, 3 seed.

**Sınırlama:** Yeni banka insan onaysız; dondurulmuş Shore temsilleri.

**Deney:** Kırmızı Hedefler Geniş Vardiya 01

## Hazır sınırlar ilişki kullanımını kolaylaştırıyor

Oracle iki hop %100; soft-equal %49,87, surprisal %8,59.

**Kanıt:** 3 seed, aynı geniş vardiya.

**Sınırlama:** Hazır adaylar ve dışsal ilişki yürütme; bağımsız segmentasyon değil.

**Deney:** Kırmızı Hedefler Geniş Vardiya 01

## Hazır yönlendirmeyle korunum, yeni öğrenme darboğazı

İzole bölgede önceki üç kontrollü görevde %0 düşüş.

**Kanıt:** Oracle replay son görev geçişinde önceki görev doğrulukları aynı.

**Sınırlama:** Önceki başarılar düşük olabilir; yeni öğrenme yeterli değil; gerçek sohbet değil.

**Deney:** Kırmızı Hedefler Geniş Vardiya 01

## Karşıt hata çifti üstünlük göstermedi

Karşıt çift %50,39; hata tekrarı %52,60.

**Kanıt:** 3 seed, 512 yeni örnek/seed.

**Sınırlama:** Kontrollü düzeltme; gerçek insan öğretimi değil.

**Deney:** Kırmızı Hedefler Geniş Vardiya 01

## İsimsiz modüler temsil kontrollü bileşimde güçlü

Sabit ve dinamik düzenleyicili %100, yoğun %26,30, düzenleyicisiz %28,91.

**Kanıt:** Üç seed, 384.000 adım tüm paket, son audit.

**Sınırlama:** Sembolik girdiler ve hazır davranış şeması; doğal dil değil, isimli kontrol güvenilir üst sınır değil.

**Deney:** Anlamın Bileşimi Hakem 01

## Dinamik maskede dört yuva ve seçicilik

Dinamik %100, 4 aktif yuva, seçicilik 0,853; sabit 0,590.

**Kanıt:** Üç seed; eski kontrollü audit 0 pp kayıp.

**Sınırlama:** Sabit 32D tavan, heuristik seçim; bölme/birleştirme kabul edilmedi.

**Deney:** Anlamın Bileşimi Hakem 01

## Kör yeni kavram teşhisi eşik altında

Makro F1 0,667, yeni değer sınıfı %0.

**Kanıt:** Doğru dünya sonuçlarıyla teşhis, üç seed.

**Sınırlama:** Dinamik açma işlemine bağlı değil.

**Deney:** Anlamın Bileşimi Hakem 01

## Sabit olay şablonunda sıralı modeller tavana ulaştı

Sıralı yoğun/modüler/düzenleyicisiz ve oracle %100; sırasız %0,81.

**Kanıt:** 86.400 adım, 24 koşu, üç seed; held exact. Tüm sıralı kollar tavana ulaştı.

**Sınırlama:** Sabit 4+1+4 yapı ve bilinen kimlikler; doğal dil, bağımsız sınır keşfi veya modüler üstünlük kanıtı değil.

**Deney:** Anlamın Bileşimi Türkçe Köprü 01 R1

## Değişken dizilimde olay ve gönderim çözümü zayıf

Kontrollü yeni dizilimde S1–S4 zor; S5 yüksek. Üç kestirme kontrolü dörtlüde sıfır.

**Kanıt:** 50.400 adım, 21 koşu, üç seed. Modüler dörtlü S1 %27,86, S2 %7,29, S3 %11,20, S4 %13,28, S5 %91,93; hazır sınır S1 %90,89, S3 %2,60; eşleşen dizilim S3 %91,15.

**Sınırlama:** Bilinen kimlikler, kontrollü şablonlar, hazır faktör hedefleri. Ayrı kolların farkı tek başına bellek kaybını kanıtlamaz. Dörtlü negatif kontroller bütün olası kestirmeleri elemez.

**Deney:** Türkçe Sınav Merdiveni 01

## Öğrenilmiş uygunluk birleşimde zayıfladı

Yapay dünyada deneyimden uygunluk tahmini gelişti, bellekle birleşimde nesne seçimi ve geçerlilik kümesi zayıf kaldı.

**Kanıt:** 3 seed, 33 koşu, 103.200 adım. Tekil uygunluk implicit top-1 %71,70, birleşik %49,57; hazır uygunluk top-1 %98,44 ve set-exact %53,47. Write/Retain sonda F1 %43,87/%28,63.

**Sınırlama:** Hazır olay penceresi, sabit adres, yapay yeterlilik ve yapılandırılmış kanıt atlaması. Nedensel füzyon, kayıp ve kalibrasyon açıklamaları henüz hipotez; doğal Türkçe veya önceki W04 ağırlıklarının aktarımı değil.

**Deney:** Bağlamın Sürekliliği 01

## Kapasite artışı yeni yüzey genellemesini tek başına çözmedi

Yerel ölçek arttıkça iyileşme görüldü; 972K yerel referansı ancak yakaladı. Aynı stil ile yeni stil farkı büyük.

**Kanıt:** 3 seed, 24 ana, 54 pilot, 32.040 adım. S1–S4 quartet 13K %9,77; 972K local %10,29; context %4,75. Aynı stil 13K %53,65, 972K local %52,60; position %0.

**Sınırlama:** 1200 ana adım; train-exact yok, doygunluk bilinmiyor; LR kısa pilot; eşit adım, eşit FLOP değil; sentetik kapalı kelime kümesi.

**Deney:** Kapasite Hakemi 01

## Boş hedefte CE istenmeyen tercih gradyanı üretiyor

Boş hedefte max kaydırmalı CE maksimum logiti yükseltirken BCE aşağı iter; maske boş satır gradyanını sıfırlar.

**Kanıt:** Orijinal veri ve başlangıç logitleri, 3 seed × 100 boş hedef, 300/300 işaret çatışması; maskeli örnek mikrotest sıfır.

**Sınırlama:** CPU adım-0 testi; eğitim sonrası performans etkisi ölçülmedi. Eşit batch paydalı karşılaştırma yeni Lab içinde.

**Deney:** BS01 CPU gradyan teşhisi

## Bağlamsal model çeşitli anlatımla genelliyor

362K bağlamsal model yeni sentetik anlatımda yüksek başarı; 972K ek kazanç göstermedi.

**Kanıt:** 3 seed, 45 ana koşu, 324.000 adım; 362K context-div1 quartet %96,94, seed %94,92/%97,07/%98,83; local362-div1 %47,27; context972-div1 %94,99. Context train-exact %100.

**Sınırlama:** Kapalı faktörler, sentetik iki olay, farklı LR, eşit adım değil eşit FLOP; doğal Türkçe ve bütünleşik sistem sınanmadı.

**Deney:** Anlamın Genelleşmesi 01

## Epistemik başarı kararsız, bellek müdahalesi ölçülemedi

E2 en yüksek birleşik ortalama ancak seed farkı büyük; bellekli koşu başarısız.

**Kanıt:** E0/E1/E2/E3 joint %11,72/%8,33/%41,67/%31,25; tüm quartet %0; E2 impossible joint 0/192. Bellek joint %0; CFR eligible 0/768.

**Sınırlama:** Epistemik train-exact eksik, hedef türevli oracle, farklı parametre sayısı; bypass kanıtı yok; gerçek kalıcı hafıza değil.

**Deney:** Anlamın Genelleşmesi 01

## Bağlamdaki kelimeler bilgi durumunu ele veriyor

İmkânsız ve eksik bilgi, sözcük sırasını yok sayan doğrusal bir sondada ayrılabiliyor.

**Kanıt:** Orijinal AG01 generator, train 1536 boş örnek/seed; ridge BoW, 3 seed × 128 audit örneği %100, dört isim/stil kesitinin tamamında %100. Sorgu özdeş.

**Sınırlama:** Kontrollü sentetik üretici; sözcüksel kestirme mümkün, Ahraz bunu kullandı demek değil. Sonda kapalı formda eğitildi; Ahraz ağırlıkları okunmadı.

**Deney:** Belirsizlik Teşhisi 01 CPU ön kontrol

## Epistemik genelleme anlatım değişiminde çöküyor

Orijinal 12 checkpoint yeniden üretildi; isim değişimi bu bankada düşüş yaratmadı, yeni anlatım yarattı.

**Kanıt:** 12/12 train joint %100; E2 bilinen ve yeni isim tanıdık kalıpta %100, yeni kalıpta %41,67. 3 seed impossible→kesin 192/192. E2 normal audit set/joint %68,23/%41,67; context+query=0 %100/%58,33; oracle=0 %33,33/%25. 0 optimizer adımı.

**Sınırlama:** Kapalı mikro-dünya, karakter hash; genel sözlük genellemesi kanıtlanmadı. Oracle hedef-türevli, kanal sıfırlaması OOD; ezber veya nedensellik kesinleşmedi.

**Deney:** Belirsizlik Teşhisi 01

## Sızıntısız bilgi durumu görevinde öğrenme kapısı geçilmedi

Beş kolun hiçbiri güvenilir eğitim veya dörtlü audit başarısına ulaşmadı; mimari reddi için kanıt yetersiz.

**Kanıt:** 15 ana koşu, 45 LR pilotu, 103.500 adım, üç seed, 226.808 parametre. U1/U2/U3/U4/U5 train joint ort. %74,96/%36,96/%46,09/%46,77/%45,46; audit joint %19,53/%20,57/%12,11/%25,09/%22,53; tüm audit quartet %0. 0/15 train ≥%95, 1/15 ≥%85; 45/45 pilot dev quartet %0. U1 seed733 son train %91,73.

**Sınırlama:** Doygunluk yok, LR seçimi ikincil ölçüte kaldı. Sentetik iki nesne, sabit faktörler, karakter hash; mimari/kapasite veya müfredat etkisi ayrışmadı.

**Deney:** Belirsizliğin Öğrenilmesi 01

## Hiyerarşik çıkarım tutarsızlığı azaltıyor

U4 kanıt-önce ve koşullu aday çıkarımı, U3 bağımsız başlıklarının çelişkilerini önemli ölçüde azaltıyor.

**Kanıt:** Üç seed ortalama audit tutarsızlık U3 %56,51 → U4 %1,22. U4 audit joint %25,09 ve quartet %0.

**Sınırlama:** Yapısal çıktı kuralının sağladığı tutarlılık doğru anlamayı kanıtlamaz; U4 train %46,77. Eşit saklanan parametre, etkin serbestlik eşit değil.

**Deney:** Belirsizliğin Öğrenilmesi 01

## Sabit epistemik görev öğrenilebilir, genelleme başarısız

Seçilen R0-cos-3e-4 üç seed sabit dörtlü eğitim başarısı %100; altı basamak train task-exact %100.

**Kanıt:** 51/51 koşu, 774000 adım, 0 hata. M6 ladder/D0/C1/C2 eski audit quartet 0/3 seed her kol; M6 ladder tekil joint ortalama %23.35.

**Sınırlama:** Kapalı sentetik dünya; audit yeni isimler ve anlatım birlikte değişiyor. Dev köprüsü ve gerçek checkpoint doğrulaması bekleniyor.

**Deney:** Öğrenmenin Temelleri 01

## Epistemik genelleme yeni dev üzerinde de kırılıyor

33/33 checkpoint değerlendirmesi; 0 eğitim adımı; M2 ilk %45 altı, E-C seçildi.

**Kanıt:** fit256 üç seed min %100; M1–M5 dev %50,35/%28,69/%25,52/%26,17/%49,31. M6 D0 dev seed %0/%0/%0,52; train quartet %100. Metal 19,59 s, 0 hata.

**Sınırlama:** Yeni isim ve anlatım birlikte değişiyor; M1 yaklaşık şans düzeyinde. E-C seçim kuralı nedensellik değil; gerçek doğal Türkçe yok.

**Deney:** Çekirdek Köprüsü 01

## Düz 96-token kodlayıcıda M2 ve M6 yeni şablon OOD çöküşü

Tanıdık şablonda yüksek doğruluk sağlayan düz konumsal kodlayıcı, sözcük dizilimi değişen yeni şablonlarda \(L0S1 ve L1S1\) keskin biçimde düşmektedir.

**Kanıt:** 3 seed \(612, 733, 845\) mühürlü audit: B4-M2-lex0-style0 L0S0 task\_exact %99,09 iken L1S0 %85,16, L0S1 %53,12, L1S1 %45,18; M6 tüm kollarda L1S1 quartet\_joint %0,00–0,52.

**Sınırlama:** Sentetik sonlu mikro-dünya şablonları; tümce-yerel rol bağlama ile olay-durum geçişi bu vardiyada ayrı mimari olarak izole edilmemişti.

**Deney:** Büyük Öğrenme Vardiyası 01 — B4 \(M1/M2/M6 2x2 OOD\)

## AG01 aktarımında G1 tohum kararsızlığı ve X4 sabit-sıra çöküşü

X3 \(%15 replay yeni %99,48 / eski %96,74\) ve G2 \(%10 replay yeni %91,67 / eski %94,92\) dengeli korunurken, sabit LR'li G1 replay yüksek tohum farkı göstermiş ve tek dizilimli X4 OOD sınavında çökmüştür.

**Kanıt:** 3 seed audit: B2-G1-replay20-T4000 ortalama %37,24 \(612: %0, 733: %11,72, 845: %100\); B1-X1-joint ortalama %63,54 \(612: %0, 733: %90,62, 845: %100\); B1-X4 tüm ortak/replay kollarında quartet %0,00.

**Sınırlama:** Sabit 3e-4 öğrenme hızı ısınmasız uygulandı ve X1/X4 eğitiminde tümce-içi sıra çeşitliliği kullanılmadı.

**Deney:** Büyük Öğrenme Vardiyası 01 — B1 ve B2 \(AG01 362K aktarım/korunum\)

## AG01 yerel karakter-hash yolunun erken token köprülerine üstünlüğü

AG01 gövdesinin girişini karakter-token gömmeleriyle erken değiştiren kollar dev kapısını geçemezken ayrık yerel hash yolunu koruyan dual-native kolu yapısal başarıyı korumuştur.

**Kanıt:** 3 seed audit quartet: B7-dual-native %96,09 \(min %92,97\); B7-tok-frozen %5,21, B7-tok-scratch %6,51, B7-hash-stitch %6,77, B7-tok-finetune %8,59.

**Sınırlama:** Kelime sınırları boşlukla verilmiştir; ham diziden bağımsız segmentasyon veya insan onaylı doğal Türkçe sohbet kanıtı değildir.

**Deney:** Büyük Öğrenme Vardiyası 01 — B7 \(Anlam-Dil Köprüsü\)

## Tümce-yerel aday işaretçili durum hücresi M2 ve M6 OOD duvarını kırdı

Başlıktaki aday varlıklara iç-çarpım işaretçisiyle bağlanan ve olay tümcelerini sırayla işleyen clause-role-state modeli, düz kodlayıcının çöktüğü M2 ve M6 OOD testlerinde testte sıfır oracle ile büyük sıçrama sağladı.

**Kanıt:** 3 seed \(612, 733, 845\) mühürlü audit: M2 L1S1 task\_exact %63,2 vs flat-e2e %35,0 \(+28,2 puan, L0S0 %100, L1S0 %93,4\); M6 joint L0S0 %94,5 \(dörtlü %78,1\), L1S0 %90,0 \(%59,9\), L1S1 %55,2 \(%8,9; flat-e2e %22,8/%0\). Olay tümceleri karıştırılınca L0S0 %94,5→%23,6 düştü.

**Sınırlama:** B1 yüzey tümce ayıracı \(. Ardından .\) kullandı ve L1S1 dörtlü doğruluk \(%8,9\) henüz tam çözülmüş değildir; noktalamasız sınır keşfi ayrı sınanmalıdır.

**Deney:** Tümce-Durum Genellemesi ve Aktarım 01 — B1 \(M2/M6 2x2 OOD\)

## Ayrık tümce-sıra çeşitliliği X1 ve X4 kilidini AG01 unutması olmadan açtı

DEV Lab'da sabit sözcük dizilimi nedeniyle %0–15 bandında çöken X1 ve X4 görevleri, dev/audit ile ayrık tümce-sıra çeşitliliği ve uyarlamalı replay ile AG01 S1–S4 becerisini koruyarak yüksek doğruluğa ulaştı.

**Kanıt:** 3 seed audit: B2-X1-structdiv-adapt 3/3 seed %100 quartet \(eski S1–S4 %97,01\) vs rigid-replay20 %14,84; B2-X4-structdiv-adapt 2/3 seed %100 \(ort. %66,67, eski %93,36; scratch 3/3 %100\) vs rigid-replay20 %0,00.

**Sınırlama:** X4'te seed 612 AG01'den başlarken %0'da kalırken scratch %100 oldu; ön eğitimli ağırlıkların bazı görevlerde başlangıç direnci gösterebildiği görüldü.

**Deney:** Tümce-Durum Genellemesi ve Aktarım 01 — B2 \(AG01 362K Aktarım\)

## G1 aktarımındaki tohum kararsızlığı kosinüs öğrenme hızı ile kapanmadı

AG01 362K üzerinde %10 doğrusal ısınma + kosinüs düşüş ve kayıp-oranlı uyarlamalı replay uygulanmasına rağmen G1 3-olaylı zincir aktarımında %0–100 tohum ayrışması aynen sürdü.

**Kanıt:** 3 seed audit target quartet: const-replay20 %40,89 \[0, 22,7, 100\], cos-replay20 %35,16 \[0, 5,5, 100\], cos-adapt-replay %34,11 \[0, 2,3, 100\]; eski S1–S4 tüm kollarda %94,5–95,7 korundu.

**Sınırlama:** Yalnızca 2.500 adımda tam gövde güncellemesi sınandı; bu bulgu sorunun öğrenme hızı takviminden çok tohum bazlı temsil uyumuyla ilgili olduğunu gösterir.

**Deney:** Tümce-Durum Genellemesi ve Aktarım 01 — B2 \(G1 Isınmalı Kosinüs\)

## Noktalamasız sinirsel sınır kapısı M6 yeni şablon OOD’de noktalı referansı geçti

Yüzey tümce ayıracı \(. Ardından .\) tamamen kaldırıldığında dahi sinirsel sınır kapılı ve aday işaretçili model M6 yeni şablon \(L0S1\) ve yeni sözlük+şablon \(L1S1\) sınavlarında noktalı referansı geride bıraktı.

**Kanıt:** 3 seed \(612, 733, 845\) audit: B1-M6-nodelim-learned-seg L0S1 %62,8 \(dörtlü %12,0\), L1S1 %56,5 \(%9,4\) vs B1-M6-delim-ref L0S1 %53,8 \(%4,7\), L1S1 %52,1 \(%6,8\) ve nodelim-flat %21,9/%26,4. Karıştırma sondası %87,5→%21,1 düştü.

**Sınırlama:** Kısa M2 dizisinde noktalamasız L1S1 %32,2 ile noktalı referansın \(%62,8\) gerisinde kaldı; açık uzun serbest Türkçe metinlerde sınanmadı.

**Deney:** Sınırsız Anlama, Hafıza ve Epistemik Fren 01 — B1 \(Noktalamasız M2/M6\)

## Öğrenilmiş yazıcılı KV karantina yanlış öğretimi sıfır yan hasarla geri aldı

Uçtan uca öğrenilmiş anahtar+değer yazıcısı 512 yakın çeldiricide istisnaları %100 korudu; 16 yanlış öğretim ağırlıkta geri alınmaya çalışıldığında diğer 48 kayıt çökerken, harici KV karantinada tüm kayıtlar %100 korundu.

**Kanıt:** 3 seed audit: B2-writer-pretrain tutulan anahtar %100, değer %99,7. B2-rule-H-learned 512 çeldiricide istisna %100 \(W-isobyte %54,7\). Yanlış 16 kayıt sonrası B2-poison-quarantine-H pois16 %100 / unch48 %100; B2-poison-rollback-W unch48 %31,2.

**Sınırlama:** 2.500 eğitim adımı kural genellemesi \(held %11,5\) için yetersiz kaldı; 5.000 adımlık tam yakınsama kıyaslaması DAH01’de yapılacak.

**Deney:** Sınırsız Anlama, Hafıza ve Epistemik Fren 01 — B2 \(Hafıza ve Karantina\)

## Train-fit BPE bayt başına bitte char’ı geçti; kalibre fren %0 aşırı frenle çalıştı

Onaylı yerel Brain üzerinde yalnız eğitim bölümünde öğrenilen BPE, karakter modelini UTF-8 BPB ölçütünde geçti; üçlü kalibre epistemik eğitim cevaplanabilir/eksik/çelişki ayrımında %100 başarıya ulaştı.

**Kanıt:** 3 seed audit: B3-bpe-pure bpb 2,659 vs B3-char-pure bpb 2,759. B3-bpe-epistemic-cal answerable %100 \(%0 aşırı fren\), missing %100, contradiction %100; ancak morfoloji replay olmadan morph\_held %77,8→%33,3 düştü.

**Sınırlama:** Epistemik ve morfoloji ölçümleri kontrollü çift tercihleridir; doğal Türkçe konuşma kalitesi 506K Archive adayı üzerinde insan değerlendirmesi gerektirir.

**Deney:** Sınırsız Anlama, Hafıza ve Epistemik Fren 01 — B3 \(Onaylı Brain\)

## Tam yakınsamada öğrenilmiş yazıcılı KV hafıza eşit bayt MLP’yi +19,8 puan geçti

5.000 adımlık tam yakınsamada genel kuralları ağırlıkta, çakışan istisnaları öğrenilmiş yazıcılı harici KV tablosunda tutan mimari, tam eşit toplam bayttaki tek parça MLP’yi hem görülmemiş kural genellemesinde hem de 512 çeldiricili istisnada açık farkla geçti.

**Kanıt:** 3 seed \(612, 733, 845\) audit: B2-rule-H-learned \(51,9 KB\) held %89,3, 512-çeldirici istisna %100 \(H-oracle ile birebir eşit\) vs B2-rule-W-isobyte \(52,7 KB\) held %69,5, istisna %96,4. B2-poison-quarantine-H 16 yanlış kaydı 0 yan hasarla %100 geri aldı.

**Sınırlama:** Sonlu 2-işleç/16x16 kural evreninde ölçülmüştür; açık Türkçe kişisel varlıklar \(doğum günü, müşteri fontu\) AHT01 B2’de sınanacaktır.

**Deney:** Derin Anlama, Kural Hafızası ve Kapasite Verimliliği 01 — B2 \(5K Yakınsama\)

## Morfoloji tekrarı epistemik fren eğitimindeki kök-ek unutmasını çözdü; 850K BPB’de öne geçti

Epistemik kalibrasyon aşamasına %20 Kartezyen morfoloji tekrarı eklenince önceki Lab’da %33,3’e düşen kök-ek başarısı geri kazanıldı; 850K BPE modeli 506K’dan daha iyi Brain BPB verdi ve salt-KV geri çekme ağırlık hasarını önledi.

**Kanıt:** 3 seed audit: B3-bpe-850k-epi-replay bpb 2,563 \(506K 2,643\), morph %70,4 \(506K %81,5\), epistemik %100/%100/%100 \(%0 aşırı fren\). B3-bpe-corr-kv-only sıfır hasarla false\_rev %72,2; ağırlıkta düzeltme kontrolü morph %48,1’e ve aşırı freni %11,1’e bozdu.

**Sınırlama:** Salt-KV’de true\_open \(%34,7\) modelin \[hafıza\] bağlamını açıkça okumaya eğitilmediğini gösterdi; AHT01’de doğrudan bağlam okuyucu eğitilecektir.

**Deney:** Derin Anlama, Kural Hafızası ve Kapasite Verimliliği 01 — B3 \(506K vs 850K\)

## 5-kelimelik geniş yerel pencere noktalamasız M6 yeni şablon genellemesini düşürdü

Noktalamasız M2 L1S1 açığını kapatmak için yerel pencereyi 3 kelimeden 5 kelimeye çıkarmak M2’de yalnız +2,7 puan sağlarken, M6 yeni şablon OOD’sinde \(L0S1/L1S1\) şablon ezberine kaymaya yol açtı.

**Kanıt:** 3 seed audit: B1-M6-nodelim-multiscale L0S1 %38,3, L1S1 %34,4 \(SHF01 3-kelime %62,8 / %56,5’ten keskin düşüş\); B1-M2-nodelim-multiscale L1S1 %34,9 \(SHF01 %32,2\).

**Sınırlama:** Yalnızca sabit 5-kelime konvolüsyon sınandı; dar 3-kelime yerel alanın şablon genellemesi için daha doğru indüktif önyargı olduğu kaydedildi.

**Deney:** Derin Anlama, Kural Hafızası ve Kapasite Verimliliği 01 — B1 \(Noktalamasız Çok-Ölçekli\)

## Birleşik 850K BPE modeli tür+niyet yönlendirme, \[calc\] ve göreli takvimi %100 susma freniyle birleştirdi

Aynı 850K BPE gövdesi içinde dosya türü+niyet yönlendirme \(\{txt\} için \[meeting\] vs \[socialmedia\] ayrımı dahil\), 4 işlemli \[calc\], göreli \[addtocalendar\] ve araç çağırmama kontrolü birlikte eğitildiğinde Türkçeyi ve epistemik freni bozmadan yüksek doğruluk sağladı.

**Kanıt:** 3 seed \(612, 733, 845\) audit: B3-850k-unified-full no\_tool\_restraint %100,0, calendar\_rel %91,7, calendar\_clarify %100,0, calc\_4op %83,3, type\_route %68,5 \(ctx192 %81,5\), brain bpb 2,285, morph %74,1, fren %100/%100/%100.

**Sınırlama:** Görülmemiş 3–4 basamaklı OOD sayılarda \[calc\] %55,6’ya ve OOD lights\_clarify %11,1’e geriledi; zor örnek odaklı D08 eğitimi DLB01’de sınanacaktır.

**Deney:** Araç Yönlendirme, Hesaplama, Takvim ve Kalıcı Hafıza 01 — B1 &amp; B3

## Kişisel KV hafıza okuyucusu 524 kayıtta %100 anahtar buldu; ağırlığa ezberleme YOK durumunu bozdu

Doğum günü ve müşteri fontu kayıtları ağırlıklara gömülmek yerine \[hafıza\] bağlamından okumaya eğitildiğinde 512 Brain çeldiricisi arasında doğru anahtarı %100 buldu ve kayıt yokken %100 çekindi; ağırlığa gömülen kontrol kolu kayıt yokken uydurma yaptı.

**Kanıt:** 3 seed audit: B2-mem-kv-512-probe retrieval\_hit %100,0, correct\_key %100,0, absent\_abstain %100,0, unseen grounded\_answer %52,8 \(B3-850k-unified-full %61,1\) vs B2-mem-weight-bake-ctrl absent\_abstain %27,8.

**Sınırlama:** Görülmemiş varlıklarda okumaya dayalı yanıt %61,1 seviyesindedir; çok kayıtlı \[hafıza\] ayrımı ve paraphrase bağlam eğitimi DLB01 L02’de güçlendirilecektir.

**Deney:** Araç Yönlendirme, Hesaplama, Takvim ve Kalıcı Hafıza 01 — B2 \(Kişisel Hafıza\)

## Aynı 850K parametrede ctx=112/4-baş mimarisi ctx=192/8-baş’ı Türkçe BPB’de açık farkla geçti

Sabit \~852K–862K parametre bütçesinde baş boyutunu 32’den 16’ya bölen ve bağlamı 192’ye uzatan yapı aynı adım bütçesinde daha yavaş yakınsarken, ctx=112/4-baş \(baş boyutu 32\) tüm 360K adım boyunca daha düşük Türkçe bayt hatası verdi.

**Kanıt:** 3 seed audit: B3-850k-brain-morph-epi \(ctx=112, 4 baş\) bpb 2,255, unified bpb 2,285 vs B3-850k-ctx192-brain-morph-epi \(ctx=192, 8 baş\) bpb 2,677, unified bpb 2,638.

**Sınırlama:** Yalnız 10K–12K adım bütçesinde ölçülmüştür; daha uzun ön-eğitim olmadan ctx=112/4-baş en verimli 850K omurga olarak seçildi.

**Deney:** Araç Yönlendirme, Hesaplama, Takvim ve Kalıcı Hafıza 01 — B3 \(Kapasite Kıyaslaması\)

## D08 kayıp-EMA örneklemesi Brain BPB ve OOD çok basamaklı aritmetiği yükseltti; paket ortalaması bulanıklığı saptandı

Eşit adım bütçesinde kayıp-EMA ağırlıklı örnekleme \(D08\) B3 paraphrase kolunda tekdüze örneklemeyi hem Türkçe Brain BPB’de hem de paraphrase başarısında geçti ve birleşik modelde OOD çok basamaklı aritmetiği +20,8 puan artırdı; ancak B1’de bs=8 paket ortalaması zor/kolay örnekleri bulanıklaştırdı.

**Kanıt:** 3 seed \(612, 733, 845\) audit: B3-l02-paraphrase-d08 bpb 2,244 ve l02 %52,8 \(calc\_para %100\) vs uniform bpb 2,272 ve %46,5 \(calc\_para %66,7\); birleşik OOD calc\_hard %76,4 \(AHT01 %55,6\), morph %92,6. Negatif bulgu: B1-d08-error-focused %92,8 vs uniform %93,3 \(tabansız %93,9, mem %66,7 vs %44,4\).

**Sınırlama:** Kayıp EMA’sının paket ortalamasıyla güncellenmesi aynı paketteki kolay ve zor örnekleri karıştırdı; DTA01 B2’de her örneğin kendi hedef-NLL kaybı ve paket içi zorluk ağırlığı sınanacaktır.

**Deney:** Darboğaz Çözümü: D08, L04 ve L02 01 — B1 &amp; B3 \(Hata Odaklı Eğitim\)

## Noktalamasız serbest sırada 3-kelime sınır kapısı L0S0 %100 verdi; ham sözcük çıkışı özel isim ezberledi \(L1S1 negatif bulgu\)

Noktalama ayıracı olmayan karışık sıralı \(SOV/OSV/SVO\) Türkçe tümcelerde 3-kelime yerel alan + sınır kapısı bilinen sözlükte tam isabet ve yeni fiil/çeldirici şablonlarında güçlü genelleme sağladı; ancak ham sözcük vektörü çıkışı eğitimdeki 6 özel ismi ezberlediği için görülmemiş L1 isimlerde çöktü.

**Kanıt:** 3 seed audit: B2-l04-rel-discovery-3tok L0S0 %100,0 \(düz %46,4, sabit-SOV %73,4\), L0S1 ortak %69,3 / alıcı %95,8; negatif bulgu: görülmemiş sözlük L1S0 %13,5 ve L1S1 %7,3 \(sıra değişmezliği %6,9\).

**Sınırlama:** Çıkış katmanının ham özel isim vektörlerine doğrudan projeksiyon yapması sözlük dışı genellemeyi engelledi; DTA01 B1’de sözcükten arındırılmış aday-kök benzerliği + durum eki rol okuyucusu sınanacaktır.

**Deney:** Darboğaz Çözümü: D08, L04 ve L02 01 — B2 \(L04 Serbest Sıra İlişki Keşfi\)

## Paraphrase araç ve hesap genellemesi güçlü çalışırken 3 kayıtlı \[hafıza\] ayrımı \(%30,6\) yeni darboğaz olarak belirlendi

Birleşik 850K D08 modeli görülmemiş Türkçe paraphrase hesap ve 3 yollu \{txt\} araç seçiminde şablon kontrolünü açık farkla geçti; buna karşın aynı \[hafıza\] satırında 3 farklı kayıt yan yana geldiğinde doğru varlığı ayırma düşük adım payı nedeniyle sınırlı kaldı.

**Kanıt:** 3 seed audit: B3-l02-unified-d08-full calc\_para %100,0 \(şablon %66,7\), tool\_para %74,5 \(şablon %41,2\), fren %100/%100/%100 \(%0 aşırı fren\); negatif bulgu: 3-kayıtlı multi\_record\_memory %30,6 \(aralık %8,3–%58,3\).

**Sınırlama:** Çok kayıtlı \[hafıza\] örnekleri birleşik eğitimde adımların yalnız \~%6’sını aldı; DTA01 B2 ve B3’te örnek-bazlı D08 ile çoklu \[hafıza\] ve \[ortam\] bağlam ayrımı doğrudan hedeflenecektir.

**Deney:** Darboğaz Çözümü: D08, L04 ve L02 01 — B3 \(L02 Bağlam ve Paraphrase\)

## Kök-ek işaretçisi görülmemiş L1S1 isimlerde %87,5 ortak ve %96,5 2-tümceli zamir başarısıyla L04 kilidini kırdı

Özel isimlerin ham vektörlerini çıkıştan kaldırıp aday-kök benzerliği ve Türkçe durum eki \(-ı/-e\) okuyucusuna geçmek, görülmemiş yeni isim ve fiillerde serbest sıralı ve gizli özneli Türkçe tümcelerde ilişki keşfini açtı.

**Kanıt:** 3 seed audit: B1-l04-delex-anaphora-3tok L1S1 ortak %87,5 \(ham kontrol %14,6, sabit-SOV %46,4\), L1S1 alıcı %100,0, L1S0 %100,0, 3-diziliş sıra değişmezliği %69,4 ve 2-tümceli zamir \(ona/onu\) %96,5.

**Sınırlama:** Sıra değişmezliğinde OSV \(%77,8\) ve SVO \(%77,1\) hâlâ SOV’un \(%91,0\) hafif gerisinde; çok paragraflı serbest Türkçe metin ayrı sınama gerektirir.

**Deney:** Derin Türkçe Anlama 01 — B1 \(L04/L05/L09\)

## Negatif bulgu: Paket içi gradyanı zorluğa göre büyütmek B2 bağlam görevinde varyansı artırdı

Zor örnekleri daha sık örneklemek faydalı kalırken, paket içindeki gradyanı zorluğa göre ekstra çarpmak \(persample-d08\) B2 bağlamında paket-ortalamalı D08 ve tekdüze kontrolün hafif gerisinde kaldı.

**Kanıt:** 3 seed audit: B2-ctx-batch-d08-ctrl %69,3 \(bpb 2,320\) ve B2-ctx-uniform-ctrl %68,8 \(bpb 2,336\) vs B2-ctx-persample-d08 %67,2 \(bpb 2,340\). B3’te ise persample-d08 belirsiz öncül frenini %79,2→%100,0 iyileştirdi.

**Sınırlama:** Gradyan çarpanının kaldırıldığı saf kayıp-EMA örneklemesi DMK01 B3’te sınanacaktır.

**Deney:** Derin Türkçe Anlama 01 — B2 \(D08 Örnek-Bazlı vs Paket-Ortalamalı\)

## 3 kayıtlı \[hafıza\] ayrımı %61,1’e ikiye katlandı; tam-kelime 512-KV hash’i ekler yüzünden %0 verdi \(negatif bulgu\)

Aynı satırdaki 3 farklı \[hafıza\] kaydını ayırma başarısı DLB01’deki %30,6’dan %59,7–%61,1’e yükseldi ve \[ortam\] gereksiz eylem freni %100 çalıştı; ancak 512 Brain çeldiricili KV sondasında tam-kelime hash sorgudaki eklerle eşleşmedi.

**Kanıt:** 3 seed audit: multi\_record\_mem %59,7–%61,1 \(DLB01 %30,6\), multi\_mem\_absent\_brake %100,0, ortam\_redundant\_brake %100,0; negatif bulgu: kv512\_ortam\_audit.top3\_recall %0,0.

**Sınırlama:** DMK01 B3’te 4-harf kök vektörüyle \(stem\_vec\) 512-KV araması yeniden ölçülecektir.

**Deney:** Derin Türkçe Anlama 01 — B2 &amp; B3 \(Hafıza ve Ortam\)

## 2-katman GDN \(681K\), geniş 1022 BPE’de 2,355 BPB ile hem standard referansı hem 4-katman Transformer’ı geçti

Eşit geniş Türkçe BPE \(1022 sözlük, ctx=192\) ve eşit 12.000 adım/seed bütçesinde kapılı matris hafızalı 2-katman GDN, daha az parametre ve daha kısa sürede en düşük Brain BPB’yi elde etti; Delta ise bağlam takibinde %81,9 ile öne çıktı.

**Kanıt:** 3 seed audit: B2-d12-gdn 2,355 BPB \(287 sn, 681K param\) vs B2-d12-standard-ref 2,608 BPB \(220 sn\) vs B1-bpe1024-ctx192 4-katman Transformer 2,615 BPB \(377 sn, 1.07M param\). Bağlam tercihi: Delta %81,9, GDN %77,1, Standard %75,7.

**Sınırlama:** 12K adım kalibrasyon bütçesiyle ölçüldü; uzun ufuklu sohbet ve Learning \(T06/T07\) davranışı GM01 gece maratonunda sınanacak.

**Deney:** Dil ve Mimari Kalibrasyonu \(BPE-D12-L10\) — B1 &amp; B2 \(D12\)

## 4-harf kök araması 520 kartlık 512-KV’de %100 recall sağladı; bulma-vs-kullanma açığı \(%50\) teşhis edildi

DTA01’de tam-kelime hash yüzünden %0 kalan 512 çeldiricili KV araması, 4-harf kök vektörü \(stem\_vec\) ile 3/3 seed %100,0 top-3 recall’a ulaştı; ancak doğru kartı bağlama koymak tek başına cümlede kullanma başarısını \(%50,0\) garantilemedi.

**Kanıt:** 3 seed audit: stem\_top3\_recall %100,0 \(min %100,0, max %100,0, table\_size=520\), stem\_kv\_grounded\_pref %50,0 \(min %37,5, max %62,5\).

**Sınırlama:** Kartı bulma çözüldü; karttaki bilgiyi doğal Türkçe yanıta sadıkça yansıtma GM01 B2’de doğrudan hedefleniyor.

**Deney:** Dil ve Mimari Kalibrasyonu \(BPE-D12-L10\) — B3 \(A09\)

## L10 kısa doğal Türkçe yanıtlar ham etiket kontrolünü geçti \(%60,0 / OOD %60,8\); geniş BPE morfolojisi %92,6 oldu

Temiz kayıp-EMA ile eğitilen geniş BPE modeli, ham etiket kontrolünü geçerek hem iç hem de hiç görmediği OOD sorularda kısa doğal Türkçe yanıtları tercih etti ve tutulan kök-eklerde %92,6’ya ulaştı.

**Kanıt:** 3 seed audit: B3-l10-natural-ema %60,0 \(OOD %60,8\) vs B3-l10-raw-tag-ctrl %53,3; morph\_held %92,6 \(min %88,9, max %100,0\).

**Sınırlama:** L10 henüz %60 bandında; GM01’de GDN ve 60K adımlık uzun eğitimle çok daha yüksek doğal konuşma tutarlılığı hedefleniyor.

**Deney:** Dil ve Mimari Kalibrasyonu \(BPE-D12-L10\) — B3 \(L10 &amp; L08\)

## GDN kart-to-cümle eğitimi temiz kartlarda sadakati %36,1→%68,1’e ve 2,283 BPB’ye taşıdı; 512-KV’de çeldirici gürültüsü \(%41,7\) ayrıştırıldı

Eşleşmiş \[hafıza\]/\[ortam\] -&gt; kısa doğal Türkçe yanıt eğitimi ve kayıp-EMA ile 3’lü temiz kartlarda cümlede kullanma %36,1 kontrolden %66,7’ye \(OOD %68,1\) ve tutulan morfoloji %100,0’a çıktı; ancak 520 kartlık 512-KV sondasında Brain çeldirici formatı \(not\_X\) eğitimde görülmediği için sadakat %41,7’de kaldı.

**Kanıt:** 3 seed audit: B2-gdn-ood-paraphrase-l02 2,2831 BPB, kv\_grounded %68,1, l10\_natural %68,3, morph\_held %100,0 vs B2-gdn-kv-grounding-ctrl 2,8558 BPB, kv\_grounded %36,1. 512-KV probe: stem\_top3\_recall %100,0, stem\_kv\_grounded\_pref %41,7.

**Sınırlama:** Model temiz kartları kullanmayı öğrendi ama top-3 içine giren yabancı Brain çeldirici satırlarına bağışık değil; KHK01 B2’de doğrudan çeldirici-bağışık eğitimle kapatılacak.

**Deney:** Gece Maratonu \(LRN-GDN-TRY\) — B2 &amp; B3 Sondası \(A09, L10, L02\)

## Tek-örnek öğretim naif güncellemede %94,4, Uyku tekrarında %72,2 \(%96,3 morfoloji\) verdi; alt-gövde tensör çapası eksikliği teşhis edildi

GDN tek öğretimle yeni kişisel kuralları görülmemiş Türkçe ifadelere taşıyabildi \(naif %94,4 vs öğretimsiz %11,1\) ve insan düzeltmesini %66,7 benimsedi; Uyku tekrarı morfolojiyi %96,3 korurken 1/3 adım payı yeni kuralı %72,2’ye seyreltti ve gövde çapası anahtar uyumsuzluğu nedeniyle pasif kaldı.

**Kanıt:** 3 seed audit: B1-t06-naive-update-ctrl T06 %94,4, morph %96,3; B1-t06-sleep-replay-trunk T06 %72,2, morph %96,3, BPB 3,1625; B1-t03-correction-revert T03 %66,7, T06\(untaught\) %11,1, morph %88,9.

**Sınırlama:** Gövde koruması gerçek GDN tensör adlarıyla \(E, P, 0\_\*\) bağlanmadığı ve yeni kural payı %33’te kaldığı için ≥%85 doğrulama eşiği geçilmedi; KHK01 B1’de düzeltiliyor.

**Deney:** Gece Maratonu \(LRN-GDN-TRY\) — B1 \(T06, T03, T07, A08\)

## 60K adımlık 7-havuzlu eğitimde Brain BPB kayması \(4,436 vs 20K kontrol 2,860\) mezuniyet kapısı tarafından yakalandı

60.000 adım boyunca dar şablon havuzlarını aynı GDN ağırlıklarında yüksek tekrarla döndürmek, epistemik freni \(%98,6\) ve Türkçe cümle üretimini korusa da genel Brain BPB’yi 4,436’ya itti; 20.000 adımlık dengeli kontrol kolu 2,860 BPB ve %70,8 doğal Türkçe ile çok daha sağlıklı kaldı.

**Kanıt:** 3 seed audit: B3-try-gdn-living-candidate 4,4364 BPB \(en iyi seed 733: 4,3235\), epistemic %98,6, OOD L10 %61,7 vs B3-try-gdn-uniform-ctrl 2,8599 BPB, l10\_natural %70,8, kv\_grounded %70,1. Mezuniyet kapısı \(&lt;2,60 BPB\): passed=false, export=0.

**Sınırlama:** Uzun tek-fazlı karışım genel dil dağılımını dar şablonlara kaydırıyor; sonraki Try adayı kalibre edilmiş kısa/dengeli rejimle üretilecek.

**Deney:** Gece Maratonu \(LRN-GDN-TRY\) — B3 \(D12, L01, A01\)

## Gerçek E/P/0\_\* alt-gövde çapası + GDN katman-1 %50/%50 uyku konsolidasyonu T06 ve T03’ü %88,9’a çıkardı \(2,436 BPB\)

GDN’nin alt Türkçe gövdesini \(E, P, 0\_\*\) uyku öncesi çapada tutup üst matris hafıza katmanını %50 yeni kural/düzeltme + %50 Brain/morfoloji ile eğitmek, hem T06 \(%77,8→%88,9\) hem T03 \(%66,7→%88,9\) puanlarını ≥%85 üstüne taşıdı ve naif güncellemedeki 2,908 BPB çöküşünü 2,436 BPB’de durdurdu.

**Kanıt:** 3 seed audit: B1-lrn-gdn-layer1-real-trunk T06 %88,9, T03 %88,9, Brain BPB 2,4363, morph %85,2 \(1.540 çapa\) vs B1-lrn-uniform-sleep-ctrl T06 %77,8, T03 %66,7, BPB 2,4157 vs B1-lrn-naive-overfit-ctrl T03 %80,6, BPB 2,9079.

**Sınırlama:** Tekil tohumlarda yayılım sürüyor \(seed 733 T06 %66,7; seed 845 T03 %75,0\); uygulama içi insan onaylı terfi zinciri ayrıdır.

**Deney:** Kural ve Hafıza Kalibrasyonu \(T06-T03-KV512\) — B1 \(T06, T03, T07, A08\)

## GDN B2’de gürültülü kart sadakati %45,1→%67,4’e, L10 doğal Türkçe %73,3’e ve Brain BPB 2,2155 rekoruna ulaştı

Çeldirici-bağışık kart eğitimi ve kayıp-EMA odaklanması gürültülü \[hafıza\] bağlamında sadakati +22,2 puan \(%45,1→%67,4, max %83,3\) ve doğal kısa Türkçe yanıtları %73,3’e \(max %82,5\) yükseltti; temiz kontrol kolu 2,2155 BPB ile yeni genel Türkçe okuma rekoru kırdı.

**Kanıt:** 3 seed audit: B2-kv512-contrastive-focus kv\_noisy %67,4, l10\_natural %73,3, BPB 2,3000; B2-kv512-distractor-immune kv\_noisy %63,9, morph %92,6, BPB 2,2250; B2-kv512-clean-cards-ctrl kv\_noisy %45,1, BPB 2,2155.

**Sınırlama:** Bağımsız 520 kartlık 512-KV sondasında görülmemiş varlıklarda aşırı-çekinme gözlendi.

**Deney:** Kural ve Hafıza Kalibrasyonu \(T06-T03-KV512\) — B2 \(A09, L10, L01, D08\)

## 512-KV sondasında %33,3 tıkanıklığının kök nedeni teşhis edildi: görülmemiş varlıkta olmayan-kişi frenine aşırı genelleme

520 kartlık 512-KV sondasında top-3 kök yakalama %100,0 ve olmayan kişi freni %100,0 çıkmasına rağmen model, bağlamda açıkça yer alan görülmemiş varlıklar \(Vega Stüdyo vb.\) için de 'doğrulanmış bilgi yok' kalıbına kaçarak cümlede kullanma puanını %33,3’te bıraktı.

**Kanıt:** 3 seed audit: stem\_top3\_recall %100,0, absent\_epistemic\_brake %100,0, stem\_kv\_grounded\_pref %33,3; serbest metin önizlemesi 3/3 seed’de bağlamda mevcut varlık yerine 'Hafıza kayıtlarında Mert/Duru Tekstil için doğrulanmış bir bilgi...' üretti.

**Sınırlama:** Eğitimdeki olmayan-kişi freni şablonu, not\_X çeldiricisiyle birlikte gelen görülmemiş varlıkları da yok sayacak şekilde aşırı genellemiş.

**Deney:** Kural ve Hafıza Kalibrasyonu \(T06-T03-KV512\) — B2 Sondası \(L02, A09, T05\)

## Sürekli alt-gövde çapası \(E/P/0\_\*\) L02’de morfolojiyi 3/3 tohumda %100,0 korudu ve örtük niyeti %95,8’e taşıdı

Düz CE kontrolü L02 görevleriyle eğitilirken tutulan morfoloji %74,1’e \(min %44,4\) gerilerken, sürekli alt-gövde çapalı GDN 3/3 tohumda %100,0 morfoloji, 2,2252 Brain BPB ve görülmemiş odalarda %95,8 örtük niyet başarısı verdi.

**Kanıt:** 3 seed audit: B1-l02-gdn-anchor-contrast morph\_held %100,0 \(3/3\), brain.bpb 2,2252, l02\_implicit %95,8 vs B1-l02-standard-ce-ctrl morph\_held %74,1 \(min %44,4\), brain.bpb 2,2353.

**Sınırlama:** Kutup/olumsuzluk \(%52,1\) ve takvim kaydırma \(%52,1\) kapalı havuz ezberi yüzünden şans eşiğinde kaldı.

**Deney:** L02 Doğal Anlam Genellemesi \(GDN-OOD-MDV\) — B1 \(L02, L08\)

## İlk mentor\_dev \(20 örnek\) L02 ve 512-KV tıkanıklığının kök nedenini yakaladı: kapalı havuz ezberi

Eğitimde yalnızca 8 sabit varlık ve 4 kutup nesnesi 16.000 adım döndüğü için model bağlamdan yeni kelime kopyalamak yerine eğitim isimlerini \('Ece / 5 Şubat', 'Pınar Stüdyo / Grotesk', 'rapor / titreşim'\) ağırlıklarına ezberledi.

**Kanıt:** 20 örneklik orman-mentor-dev-v1 zarfı \(7.898 bayt\) ve audit önizlemesi: Suna→Ece, Vega Stüdyo→Pınar Stüdyo, dosya/ZIP→rapor/titreşim; gerçek yok freni ise %100,0 korundu.

**Sınırlama:** Küçük kapalı sentetik havuzlar bağlamdan kopyalama \(induction\) devresi oluşturmuyor.

**Deney:** L02 Doğal Anlam Genellemesi \(GDN-OOD-MDV\) — B1/B2 mentor\_dev Teşhisi \(L02, A09\)

## Dinamik açık-sözlük akışı 512-KV sadakatini %37,5→%70,8’e \(max %87,5\) ve saat kaydırmayı %72,9’a sıçrattı

Eğitimde 1.600 ayrık sentetik Türkçe kombinasyon kullanmak kapalı havuz ezberini büyük ölçüde kırdı: 512-KV sadakati %70,8 \(tohumlar %87,5/%62,5/%62,5; recall %100\), gerçek yok freni %100,0, L10 OOD %64,2 ve saat kaydırma %72,9 oldu; alt-gövde çapası morfolojiyi 3/3 tohumda %100 korudu.

**Kanıt:** 3 seed audit \(mühür 77eaa322\): stem\_kv512\_openvocab %70,8 \(max %87,5\), absent\_epistemic\_brake %100,0 \(3/3\), l02\_schedule %72,9 \(max %81,2\), morph\_held %100,0 \(3/3\), closed-ctrl brain.bpb 2,2016.

**Sınırlama:** Serbest üretimde ilk-harf eşleşmesi başlamasına karşın tam serbest kopya %0,0 kaldı; ayrıca B1 açık-sözlük üreticisindeki modulo hatası örtük niyeti yalnızca karanlık alt-türüyle sınırladı.

**Deney:** L02 Açık-Sözlük Kopyalama Devresi \(GDN-Induction\) — B1/B2 \(A09, L02, T05, L10\)

## Yumuşak-LR + E/P/0\_\* çapa + son %25 Polyak EMA Uyku tarifi tohum dalgalanmasını bitirip T03 ve T06’yı %97,2 ile yeşile taşıdı

B1 uyanıklık omurgasından başlayan 2 fazlı çapalı+EMA Uyku kolu T06 ve T03’te 3/3 tohumda %91,7–%100,0 \(ortalama %97,2; tekdüze kontrol %75,0/%69,4\) ve yanlış-öğretim freninde 3/3 %100,0 sağlarken Brain BPB kaymasını yalnızca +0,0435’te \(naif +1,0383\) tuttu.

**Kanıt:** 3 seed audit \(mühür fa2e179b\): t06\_unseen\_audit %97,22 \(min %91,67\), t03\_unseen\_audit %97,22 \(min %91,67\), t06\_false\_teach\_brake %100,0 \(3/3\), delta\_bpb\_stable\_vs\_wake +0,0435, l08\_unseen\_roots post-sleep %98,15 \(-0,92 puan\).

**Sınırlama:** Tercih ve BPB korunumu çok güçlü olmasına karşın kısa Uyku sonrası serbest üretimde hafif şablon karışımı gözlendi; GOK01 B2’de %50 temiz Brain tekrarı ve 4-katman omurgayla dengelenecek.

**Deney:** Dil Bilgisi ve Kalıcı Öğrenme Terfisi \(DLO01\) — B2 \(T02, T03, T06, T07, A08\)

## Görülmemiş Türkçe fiil köklerinde %99,1 kök-ek başarısı L08’i yeşile, %80,6 pragmatik OOD ise son kırmızı L02’yi sarıya taşıdı

Etiketsiz ham BPE üzerinde hiç görülmemiş Türkçe fiil köklerinde 6 çatı/olumsuzluk biçimi %99,1 \(3/3 tohum ≥%97,2\) ile L08’i verified yaptı; L02 OOD %80,6 \(%100 örtük niyet, %91,7 takvim\) ile kırmızıdan çıktı. mentor\_dev ise 12 isimli sözdiziminde 2-katman GDN’nin eğitim ismi yapıştırdığını gösterdi.

**Kanıt:** 3 seed audit \(mühür fa2e179b\): l08\_unseen\_roots %99,07 \(min %97,22\), l08\_cartesian %96,30, l02\_ood\_all %80,56, l02\_implicit %100,0 \(3/3\), l02\_schedule %91,67 \(CE\) / %85,42 \(anchor\); syntax\_all %56,94.

**Sınırlama:** Tek dikkat katmanlı 2-katman GDN ve 12 sabit eğitim ismi çok-parçalı BPE rol/seçenek kopyalamayı \(%52–62\) sınırladı.

**Deney:** Dil Bilgisi ve Kalıcı Öğrenme Terfisi \(DLO01\) — B1 \(L08, L02, L04, L05, L09\)

## 4.392 düz Türkçe metinle 2,28 MB’a çıkan Brain’de 4-katman İki Fazlı Try tarifi 2,11 düz metin BPB, 2,43 diyalog BPB ve %98,6 epistemik fren sağladı

doc\['sentences'\] düz Türkçe metinlerinin \(1,53 MB, \[3458/432/432\]\) eğitime katılmasıyla 4-katman Transformer Faz-1 uyanıklıkta 2,1095 düz metin BPB, 2,3525 diyalog BPB \(yayılım 0,0022\) ve %100/%100/%97,2 T05 freni verdi; 8K alt-2-katman çapalı/EMA Faz-2 aşısı sonrasında 2,4350 diyalog BPB, %98,6 eksik-öncül freni, %100 yanlış-öğretim freni ve %97,2 T03 korundu.

**Kanıt:** 3 seed audit \(mühür 16356f69\): B2-wake brain\_texts.bpb 2,1095, brain.bpb 2,3525, t05\_missing %100,0; B2-try-cal brain\_texts.bpb 2,1468, brain.bpb 2,4350, t05\_missing %98,61, false\_teach\_brake %100,0, t03 %97,22; MLX hız TF-4L 1.530 adım/dk, GDN-2L 2.266 adım/dk.

**Sınırlama:** 26K toplam adımda serbest sohbette tek tük nadir kelime birleşimleri görüldü; GM02’de 90.000 adımlık \(66K Wake + 24K %60-Brain Infuse\) gece bütçesiyle olgunlaştırılıp orman-model-v1 olarak ihraç edilecek.

**Deney:** Gece Öncesi Mimari ve Sözdizimi Kalibrasyonu \(GOK01\) — B2 \(L01, A01, T02, T05\)

## 96 isimli açık-sözlük sözdizimini %56,9→%70,1’e \(TF-4L L05 %77,1, GDN-2L L09 %75,0\) taşıdı ve dar cevap sözlüğünün BPE çıkış bastırmasını ortaya çıkardı

12 sabit isimden 96 isme geçmek birleşik sözdizimini her iki mimaride de %70,1’e sıçrattı \(TF-4L durum eki rolünde %77,1 ile +10,4 puan önde; GDN-2L 2-tümceli gönderimde %75,0\). mentor\_dev analizi, cevap yuvasında yalnızca \~70 sabit BPE parçasının görülmesinin kalan \~950 BPE parçasını \(CSV/DOCX/ZIP/Defne/Suna/ılık\) çıkış katmanında bastırdığını kanıtladı.

**Kanıt:** 3 seed audit \(mühür 16356f69\): TF-4L syntax\_all %70,14 \(max %81,25\), l05\_case\_role %77,08 \(max %87,50\); GDN-2L syntax\_all %70,14, l09\_anaphora %75,00, l04\_order\_inv %68,75 \(max %93,75\); free\_copy\_exact %0,0.

**Sınırlama:** Sabit 96 isim / 32 küçük-harfli sıfat havuzu tüm 1.022 BPE sözlüğünü kapsamadığı için evrensel token kopyalama devresi oluşmadı.

**Deney:** Gece Öncesi Mimari ve Sözdizimi Kalibrasyonu \(GOK01\) — B1 \(D12, L04, L05, L09, L02\)

## Tam-sözlük BPE indüksiyonu sözdizimini %91,7'ye \(iso-wall %92,4\) çıkardı ve %0 serbest kopya kilidini kırdı

45K adımda 4-katman Transformer sözdiziminde %91,7 \(GDN-2L bitiş anındaki \~27,9K iso-wall noktasında %92,4\), doğal Türkçe BPE tercihinde %95,8 ve serbest kopyada %33,3 \(max %50\) verdi; GDN-2L %90,3 sözdizimi ve 2,416 diyalog BPB sağladı.

**Kanıt:** 3 seed audit \(mühür 9bd8bd0a\): TF-4L syntax\_all %91,67, l09 %97,92, l02\_ood %93,06, free\_copy %33,33; GDN-2L syntax\_all %90,28, brain.bpb 2,4157.

**Sınırlama:** L02 kutup minimal çiftlerinde tohum yayılımı \(%50–%100\) sürüyor; P0 terfi doğrulaması WK01 sonrasına ertelendi.

**Deney:** Gece Maratonu 02 \(GM02\) — B1 \(L04, L05, L09, L02, D12\)

## 66K Wake ve 24K Infuse diyalog BPB'sini 2,90–3,50 bandına kaydırdı; 40K tek-faz 2,37 BPB korudu ve Try kapısı 0 ihracatla çalıştı

Aynı 2,28 MB Brain üzerinde 40K tek-faz kontrol 2,370 diyalog BPB ve %81,9 kural ortalaması verirken, 66K Wake diyalog BPB'si 2,901'e \(düz metin 2,179\) ve Infuse 8K-&gt;24K boyunca 3,20-&gt;3,50'ye yükseldi; sıkı Try kapısı 0 model ihraç etti.

**Kanıt:** 3 seed audit \(mühür 9bd8bd0a\): monolithic\_40k brain.bpb 2,3698; wake\_66k brain.bpb 2,9013; infuse\_8k brain.bpb 3,1243 \(t05\_missing %100,0\); model\_exports\_count=0.

**Sınırlama:** Uzun 66K uyanıklık ve üst üste Infuse adımları 2.027 diyalog üzerinde dağılım kayması yarattı.

**Deney:** Gece Maratonu 02 \(GM02\) — B2 &amp; B3 \(L01, T02, T05, A01\)

## 40K tek-faz 4L-Transformer 3/3 tohumda bağımsız Audit Try kapısını geçti \(2,368 BPB\) ve ilk 1,08M Try adayı ihraç edildi

Yeniden eğitim yapılmadan sınanan GM02 40K tek-faz ağırlıkları 3/3 tohumda hem Dev hem bağımsız Audit kapısını geçti \(ort. diyalog 2,3678 BPB, düz metin 2,2014 BPB, L02 %84,3, L08 %87,4, kurallar %81,9, T05 %100,0\) ve tohum 612 \(2,2792 BPB\) orman-model-v1 olarak ihraç edildi.

**Kanıt:** 3 seed audit \(mühür 43154b96\): mono\_40k brain.bpb 2,3678 \(612: 2,2792\), txt.bpb 2,2014, rules 0,8194, t05\_missing 1,0000; model\_exports=1 \(ahraz-wk01-mono40k-seed612.zip\).

**Sınırlama:** Tercih ve BPB güçlü olmasına karşın mentor\_dev serbest üretimde sayı/tarih kopyalama yerine eğitim sabiti \(220, 19 Mart\) yapıştırma kusurunu gösterdi.

**Deney:** Wake Kalibrasyonu ve İlk Try Adayı \(WK01\) — B1 &amp; B3 \(L01, A01, T02, T05\)

## 66K doygun ağırlık üzerine eklenen 4K–36K Brain adımı diyalog BPB'sini iyileştirmek yerine monoton biçimde 3,02–4,05'e bozdu

66K Wake başlangıcından \(2,860 Audit BPB\) yürütülen 36K kalibrasyonda her ara nokta \(4K-&gt;8K-&gt;16K-&gt;24K-&gt;36K\) BPB'yi yukarı itti; Dev seçici 3/3 tohumda en erken 4K adımını seçti \(3,017 Audit BPB\), çapasız kontrol ise 4,049 BPB'ye çöktü.

**Kanıt:** Tohum 612 Dev BPB izi: 0K 2,944 -&gt; 4K 3,067 -&gt; 8K 3,233 -&gt; 16K 3,495 -&gt; 24K 3,668 -&gt; 36K 3,796 \(Polyak/SWA 3,748, çapasız 4,067\).

**Sınırlama:** Karışım oranı ve toplam maruziyet birlikte değiştiği için 40K başlangıç üzerinden bağımsız karışım × maruziyet kontrolü \(BS01 B2\) gereklidir.

**Deney:** Wake Kalibrasyonu ve İlk Try Adayı \(WK01\) — B2 \(L01, T02\)

## BS01 eksik bilgi çekimserliğini %22,2’den %83,3’e taşıdı; gerçek olgusal kopyalama \(%4,4\) ve A09 ifade \(%8,3\) darboğazı ayrıştırıldı

168.000 adımlık 3-tohum BS01 vardiyasında Long24K kolu birleşik serbest sadakati %7,41’den %17,59’a ve doğal Türkçeyi %92,6’ya çıkardı; ancak kazanımın çekimserlikten \(%83,33\) geldiği, sayı/isim/tarih serbest kopyalamanın %4,44’te ve %100 erişimli A09 kartını cümleye dökmenin %8,33’te kaldığı netleşti.

**Kanıt:** 3 seed audit: B1 40K copy %7,41 \(fact %4,44, abstain %22,22, foil %17,6\) vs Long24K copy %17,59 \(fact %4,44, abstain %83,33, foil %6,5, BPB 2,371\); B3 A09 recall %100,0, revoked isolation %100,0, retrieved\_use %8,33.

**Sınırlama:** Standart dizi-ortalamalı CE kaybı şablon kelimelerini ödüllendirip tekil değer token’larını ezber sabitine bırakıyor; BS02 karşı-olgusal ikizler, değer-odaklı kayıp ve A09 karttan doğal cevaba geçişle doğrudan bu darboğazı hedefliyor.

**Deney:** Yaşayan Ahraz: Bağlama Sadakat 01 \(BS01\) — B1/B2/B3/B4

## BS02 sayı \(%87,5–%100\) ve araç \(%83,3–%87,5\) serbest kopyalama kilidini açtı; görülmemiş özel isim/tarih BPE çıkışı ayrıştırıldı

420.000 adımlık 3-tohum BS02 vardiyasında karşı-olgusal ikiz veri ve ValFocus hedefi gerçek olgusal kopyalamayı %3,3’ten %34,2–%37,5’e, karşı-olgusal ikiz takibini %0,0’dan %30,0–%35,0’e, çıplak NumPy greedy-120 Try sayı/araç kopyalamasını %70,8’e \(%100 temiz bitiş, %100 doğal Türkçe\) taşıdı; rakam karakterlerinin birleşimsel kopyalanmasına karşın kopya yuvasında hiç görülmemiş özel isim/ay BPE parçalarının \(%0–%4,2\) çıkış matrisinde bastırıldığı kesinleşti.

**Kanıt:** 3 seed audit: B1 40K fact\_copy %3,3 \(cf\_flip %0,0, num %0,0, tool %12,5\) vs ValFocus24K fact\_copy %34,2 \(cf\_flip %30,0, num %87,5, tool %83,3, nat\_tr %94,9, BPB 2,401\); B3 Card2Nat20K fact\_copy %37,5, A09 revoked\_abstain %100,0; ihracatlar BS02-FocusCopy24K-s733 ve BS02-Std24K-s733.

**Sınırlama:** Tutulan özel isim/tarih BPE parçaları kopya yuvasında aktif gradyan görmediği için hece yuvarlaması yapıyor ve çıplak konuşmada eksik öncüllü soru sorma kalibrasyonu pekiştirilmeli; BS03 1.022-BPE parça kopyalama ile hafif pointer-copy kapısını yarıştırıp tek yaşayan Türkçe modelde birleştiriyor.

**Deney:** Yaşayan Ahraz: Bağlama Sadakat 02 \(BS02\) — B1/B2/B3/B4


<!-- orman:index:end -->
