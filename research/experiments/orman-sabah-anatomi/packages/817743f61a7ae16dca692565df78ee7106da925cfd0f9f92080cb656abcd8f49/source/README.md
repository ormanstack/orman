# Sabah Vardiyası · Öğrenmenin Anatomisi

Orman 0.9.32, NumPy CPU, Türkçe MASSIVE 1.1. Import → Start. İnternet gereklidir; sabit arşivdeki Türkçe parçanın SHA256 değeri doğrulanır. Collect, Dictionary, Brain ve ağırlık deposu kullanılmaz.

## Protokol
- Girdi: önceki kelime/karakter hash 512+512; ham karakter 512 karşılaştırması. 1024/4096/8192 karakter hash ve 2048 boyutlu bipolar trigram HDC ek kontrol. Hash çakışmaları sayılır; bu bir tokenizer eğitimi değildir.
- 12 geliştirme başlangıcı: yeniden eğitimle önceki mimarinin yörüngesi (tanh, 64 bin adım), ön-aktivasyon, merkezleme/L2, düzenlenmiş whitening, ridge ve k-NN; etkin boyut, sınıf içi/arası iz oranı (NC1'in tam formülü değil), CKA, doyum, ridge rekonstrüksiyon. Rastgele Gaussian doğrusal ve tanh kontrolleri (ortogonal değil). Girdi+rastgele kontrolü ve ham/ağ madde bazlı tamamlayıcılık.
- 40 bin adımlık aynı 96 gözlemli eğitim: CE, label smoothing, GELU, kosinüs CE, logit norm cezası, CE+rekonstrüksiyon, denetimli kontrastif, episodik prototip, varyans/kovaryans cezası, karışık etiket CE. Varyans cezası VICReg'den esinlenmiştir, tam VICReg değildir. Örnek sayısı eşit, FLOP ve duvar saati eşit değildir.
- 12 eşleşmiş seed, ≥1 puan, ≥10/12 olumlu fark, eski kategori ve OOD koruma eşikleri. Yeterli eşleşme yoksa sonuç belirsiz, sonraki adaylar keşif amaçlı. Seed bootstrap aralıkları bağımsız popülasyon CI değildir. Okuyucu geliştirme verisinden seçilir, checkpoint ayrı proxy sınıflarından seçilir.
- En fazla iki aday 100 bin adıma kadar derinleştirilir. Geliştirme sonuçlarına göre seçilen adayda 1/2/4/8/16 örnek, prototip çeşitliliği, veri seçimi, yanlış etiketleri eşit sorgu ile onarma, aynı kanıt bütçesini rastgele yönlendirme kontrolü, donmuş/güncelleme/replay/özellik damıtma üç dalga. OOD similarity, margin, shrinkage Mahalanobis AUROC ve %5/%10 proxy yanlış ret hedefi. Güvenilirlik genel dünya garantisi değildir.
- Final: yeni seed'ler, resmi test partition'ı, kilitlenmiş okuyucu ve aday, eşit 32 bin adım baseline karşılaştırması. MASSIVE daha önce kullanılmıştır; bağımsız dış korpus değildir, seed'ler aynı sınıf/örnekleri paylaşabilir. Bu yüzden final sonuçları yalnız bu protokol içindeki seçimden ayrıdır.
- 192 üst sınır koşu yuvası. Çalışma süresi sınırsızdır: seçilmiş tüm aşamalar ve seed’ler denenir; süre nedeniyle koşu atlanmaz veya kesilmez. Seçim kapıları ve her koşunun adım sayısı korunur. JSON gerçek sayıları, geçen süreyi ve kararları saklar. Tamamlanan sonuçlar atomik JSON ile korunur. Stop sonrasında kısmi JSON alınabilir. Otomatik kaldığı yerden eğitim devamı, süreç izolasyonu veya kalıcı araştırma motoru bu sürümde yoktur.
- Gerçek MLC, DreamCoder, TRM, JEPA, morfoloji/tokenizer eğitimi, Tsetlin, ART, Sparse Coding, TrGLUE ve mimari kapasite oracle henüz ayrı araştırmalardır. HDC burada sadece trigram temsil kontrolü. Türkçe normalizasyonu mevcut NFC ve I/İ eşlemesiyle korunur. Gelişimsel CLS fikri frozen/replay/feature distillation kolunda sınırlı olarak sınanır.

Kaynak fikirleri: Papyan vd. Neural Collapse; Wang vd. SimpleShot; Lake & Baroni MLC; McClelland vd. CLS; Lee vd. Mahalanobis OOD; Kornblith vd. CKA; Bardes vd. VICReg; Pezeshki vd. Gradient Starvation. Yöntemler uyarlama ve kontrollerdir, birebir makale replikasyonu değildir.

Model eğitimi burada çalıştırılmadı. Sentetik fixture ile gradient şekilleri, veri ayrımı ve metrik akışları kontrol edildi.

## Son dilbilim kontrolü (v2)
- Aynı dev ayrımlarında tam karakter, ilk dört harf ve son dört harf karşılaştırması; kesmeler gerçek kök/ek çözümlemesi değildir.
- Sabit sentetik tanılar: ince ünlülü varlık/yokluk biçimlerinden kalın ünlülü yeni köklere aktarım (32 destek, 40 sorgu); Ankara referanslı çıkış/varış + sözcük dizimi değişimi (32 destek, 80 sorgu). Ham karakter ve karma ham referans başta, seçilen ağ ve standart ağ yalnız final koşularında ölçülür. Çift/grup başarısı ve sıra tutarlılığı saklanır. Bunlar insan doğrulamalı benchmark değildir; aynı sabit örnekler tekrar kullanılır, seçim kapılarında kullanılmaz.
- Operatör mimarisi, entropiyle morfem keşfi, eşanlamlı karşıtlık ve kip/kanıtsallık sonraki araştırmalara ayrıldı.
- Ek tanı: 48 özne/nesne karşıtlık üçlüsünde aynı olayın devrik biçimi, ters olaydan daha yakın mı? Eşitlikler başarı sayılmaz. Bu benzerlik sınavıdır, sözdizimsel çözümleme değildir.
