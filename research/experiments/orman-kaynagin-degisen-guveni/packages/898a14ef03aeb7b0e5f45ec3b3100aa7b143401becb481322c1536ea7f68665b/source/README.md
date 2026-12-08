# Kaynağın Değişen Güveni

Orman 0.9.37, Lab API 1. Python + NumPy; internet, MLX, Brain veya Collect erişimi yok. Süre sınırı yok.

**384 dünya:** 64 eşleştirilmiş tohum × 6 senaryo: sabit bağımsız, sabit kopya, sabit yanıltıcı, aniden değişen, farklı zamanlarda değişen, sonradan kopyalamaya başlayan. Gerçek kural aynı sonlu banka içinde; kaynak hataları zamanla değişebilir.

**6 yöntem:** statik kalibrasyon, birikimli hata oranı, yakın-zaman ağırlıklı hata oranı, tek bilinmeyen kırılma zamanı üzerinden Bayesçi karışım, aynı karışım ve hedefli audit seçimi, gerçek hata oranı/kopya durumunu bilen oracle. Oracle sadece karşılaştırma referansı. İlk beş yöntem gerçek değişim zamanını görmez; kopya aday çifti 0/1 olarak önceden verilir. Kopya tanısı ham cevap uyumunun tahmini bağımsızlık beklentisini aşmasına dayanır; nedensel kopya ispatı değildir.

**Bütçe:** her yöntem 16 temiz kalibrasyon etiketi ve 48 kaynak cevabı; 48 yeni girdi × 3 kaynak cevabı; her altı yeni girdide 1 temiz audit etiketi (toplam 8). Her audit seçimi aynı altı girdiden yapılır. Hedefli audit diğerlerinden farklı girdi seçebilir; kaynak akışı ve toplam maliyet aynı. Audit edilmiş örneğin temiz etiketi kural posteriorunda tek kez sayılır. Eğitim/audit/final ayrımı: kalibrasyon ve destek girdileri ayrık; audit destek içinden, final ikisinden ayrı 192 girdi. Test etiketleri tahmin ve seçim sırasında kullanılmaz. Temiz audit erişimi güçlü bir varsayımdır, henüz kusurlu audit araştırılmıyor.

**Ölçüm:** 6,12,24,36,48 yeni girdide doğruluk, Brier, .9 üstü güvenli cevaplarda yanlış oranı ve kapsama, gerçek kaynak hata oranına mutlak hata ve kopya tanısı. Tohum bazında eşleştirilmiş farklar, senaryo bazında güven aralıkları. Nihai karar tek puana değil, güven kalitesi ve doğruluğa birlikte dayanır; güven aralığı sıfır içerirse üstünlük gösterilemedi olarak raporlanır. İşlem ve bellek bütçeleri eşit değildir. Gerçek Türkçe anlama iddiası değil.

`python -B run.py --self-test` 6 küçük dünya (36 yöntem, 180 checkpoint). Tam plan 11520 checkpoint. Ara ve final tahminleri, gerçek etiketler, audit seçimi ve kaynak hata oranları raporda saklanır. Önceki vardiyadan beş ölçülmüş Discovery dahil.
