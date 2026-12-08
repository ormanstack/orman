# Öğrenmenin Zinciri

- 20 seed, 3 yöntem, dört ardışık ders (iki yeni belirteç ailesi ve iki eski belirtecin yeni bağlamdaki ters eşlemesi). Sentetik sayısal dünya; Türkçe değil. Yön ipucu ve bağlam kimliği girdide hazırdır.
- Her turda doğru, ters, karıştırılmış, %30 gürültülü ve yalnız tek yönü gösteren ders; 4 eşit yeni maruziyetli yeniden eğitim null. Aday türü gate'e verilmez. Aday sıralaması önceden seed ile belirlenir, en yüksek ortak alt sınır seçilir.
- Gate: ortak kazanç, taban, null üstü, iki yön, önceki kabul edilmiş ailelerin korunması. Gruplu normal yaklaşım; resmi çoklu/ardışık hata garantisi yok.
- Her aday gerçek NPZ dosyası olarak yazılır, yeniden okunur; seçilen atomik olarak active.npz yerine taşınır. Red halinde aktif dosya değişmez. Ağırlık, aktif özellik ve öğrenilen aile listesi birlikte saklanır. Bir sonraki tur diskteki dosyadan başlar. Audit kararların ardından; son denetimde her önceki kabul edilmiş aile kendi commit anıyla karşılaştırılır.
- 2.180 eğitim koşusu; 9.344.000 toplam örnek gösterimi. Hatırlatma yeni gösterim sayısını korur, eşit miktarda ek eski gösterim kullanır; toplam hesap eşit değildir. Null leave-one-out yalnız teşhis, kabul/commit adayı değildir.
- 512 olay grubu/gate ve audit, taze fazlar, audit nuisance dağılımı değişir. Aynı sentetik üretici; bağımsız doğal dil paneli değil. Kaynak güvenilirliği, üretim Grow, Brain, Collect, güç kesintisi veya çökmeden devam mekanizması ölçülmez. Geçici snapshot dosyaları deney bitince temizlenir; raporda gerçek hash ve sonuçlar kalır.
- Altı yazılım testi ve iki turlu kısaltılmış deney yerel olarak çalıştırıldı. Tam 2180 koşu çalıştırılmadı.
