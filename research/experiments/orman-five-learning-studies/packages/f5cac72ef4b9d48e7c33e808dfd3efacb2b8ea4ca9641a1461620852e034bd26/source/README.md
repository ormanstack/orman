# Öğrenmenin Beş Yolu · 5 bağımsız araştırma
Lab API 1, Core 0.9.30 uyumlu. Import → Start. Python + NumPy; ağ, Collect, Dictionary, Brain veya Learn erişimi yok. 240 koşu, 3 veri kümesi × 5 seed × 16 yöntem (5 çalışma). Her koşu rapora ayrı kaydedilir. Başarısız kollar da raporlanır; başarısız koşu varken `all_runs_successful=false`. Tek ZIP, tek JSON; her çalışma/alan/yöntem için ayrı özet. Sınav sonuçları hiçbir başka çalışma veya eğitime girdi olmaz. Çalışmalar arasında ortak model ağırlığı yok.

## 1. İlk Mini Öğrenici — 45 koşu
8 etiket/sınıf; lineer model, 32 gizli birimli MLP, sınıf prototipi. Aynı veri; iki öğrenen modelde 160 güncelleme. Parametre sayıları aynı değil. Model henüz sohbet için değildir.
## 2. Bilginin Taşınması — 45 koşu
2 sınıf ön eğitimden saklı; bilinen sınıfların etiketsiz gözlemlerinde gürültü gideren autoencoder; rastgele dondurulmuş encoder ve ham özellik kontrolü. Saklı sınıflarda 4 etiket/sınıf ile prototip. Wine/Iris ön eğitiminde tek sınıf, dolayısıyla zor bir sınav. Ön eğitim normalizasyonu da saklı sınıfları görmez. Dilsel aktarım değildir.
## 3. Yanlış Bilginin Süzgeci — 60 koşu
Etiket oracle'ı %20 olasılıkla yanlış etiket verir. Aynı sorgu bütçesinde ayrı örnekler, üç tekrar/çoğunluk, komşu uyuşmazlığı filtreleme karşılaştırılır. Hatasız kontrol bir referanstır, eşit koşulda rakip değildir. Hatalar bağımsız simülasyondur; gerçek kaynak hataları böyle olmayabilir. Tekrar bütçesi benzersiz gözlem sayısını düşürür.
## 4. Unutmadan Öğrenmek — 45 koşu
80+80 adım; sınıflar iki dalga. Ardışık öğrenme, eski sınıf başına 4 örnek replay ve baştan tüm sınıfları gören joint referans. Eski yetenek kaybı ve yeni sınıf başarısı ayrı. Sınıf sayısı önceden tanımlı; joint çevrimiçi rakip değildir. Tüm kollar eski eğitim verisiyle aynı normalizasyonu kullanır. İlk aşama test sonucu sonraki eğitime girdi olmaz.
## 5. Bilmediğini Bilmek — 45 koşu
Saklı sınıflar; daima cevap ver, mesafe ile reddet, göreli mesafe ile reddet. Eşik sadece bilinen validation örneklerinin risk skorunun 90. yüzdeliğinden seçilir. Bilinmeyenleri yakalama, bilinenleri yanlış reddetme, kapsama ve kabul edilenlerde doğruluk ayrı ölçülür. Bu bir olasılık kalibrasyonu veya gerçek dünya güvenlik garantisi değil.

Veri: önceki Lab paketlerindeki scikit-learn 1.8.0 digits ve wine kopyaları; aynı sürümden yeni Iris kopyası. Kaynaklar: UCI Optical Recognition of Handwritten Digits https://doi.org/10.24432/C50P49 ; Wine https://archive.ics.uci.edu/dataset/109/wine ; Iris https://doi.org/10.24432/C56C76 . Her veri dosyasının SHA-256'sı raporda. Tam eşit özellik satırları bir bölmede kalır, çelişen etiket varsa durur. Sınıf bazlı train/validation/test ayırımı; model karşılaştırmalarında eşlenik seed. Kullanılan dengeli başlangıç etiketleri oracle tarafından seçilir. Bunlar kontrollü ölçümlerdir; gerçek dünyadaki anlam öğrenimini kanıtlamaz. Daha önce kullanılan veri kaynaklarında tekrar yapılan deneyler yeni dış doğrulama değildir. Veri türlerinin skorları birbirine karıştırılmamalı. 

378 önceki Discoveries kaydı aynen taşındı. Yeni ölçülmüş bulgu yok; Mac raporu incelendikten sonra eklenmeli. Asistan ortamında eğitim/deney çalıştırılmadı. Yalnız sözdizimi, paket kabulü ve veri bölmesi denetimleri yapılmıştır.
