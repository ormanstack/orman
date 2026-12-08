# Öğrenmenin Basamakları
Core 0.9.28; NumPy. Import → Start. Birbirinden bağımsız 7 blok, 936 ilerleme kaydı, 736 sinir ağı koşusu + 200 kabul dünyası (dünya başına 46 lojistik model; toplam 9.936 model eğitimi/başlangıcı, transfer random kolunda ön eğitim yok). 436.940.800 planlanan örnek gösterimi. Tam eğitim süresi ölçülmedi; donanım ve arayüz I/O etkiler.

1. Optimizasyon: 2 kural × 2 genişlik × SGD/Adam × tüm hücreler/saklı hücreler; 12 seed. 1.440/7.200/14.400 ara ölçümü. Tüm hücreler kolu genelleme testi değil.
2. Rol: aynı genel ReLU MLP, hazır rol / öğrenilmiş dikkat / torba; 12 seed. Hazır cue tokenı ve önceki token özelliği var, sabit rol konumu yok. Role mass en iyi slot permütasyonu ile de ölçülür; dikkat tek başına açıklama değildir.
3. İstisna: 0/8, joint; 12 seed.
4. Süreklilik: birlikte, sıralı, dengeli replay, ek replay; 8 faz. Eşit toplam veya eşit yeni maruziyet ayrı.
5. Uzun optimizasyon: 86.400 adım, 4 seed; 2 kural × 2 rol. Diğer bloklardan gelen ağırlık kullanılmaz; 60x keşif.
6. Aktarım: eski marker 0–5, yeni 6–7, köprü yalnız A=0. Eğitimli, karıştırılmış, eğitimsiz ve tam güncelleme. Dondurma sadece yeni marker satırlarına izin verir; random ön eğitim görmez. Bu bağlamsal bileşim teşhisidir, doğal Türkçe yön aktarımı değildir.
7. Kabul: 200 ayrı sentetik dünya, 39 yeniden eğitilmiş null, 6 aday türü. Eşit girdi sırası ve bütçe. Bağımsız gate/audit, rank p<=.05, eski noninferiority yaklaşık alt sınır. Audit karar sonrası değerlendirilir. Null LOO bağımsız 7800 deneme değildir. Noise30 doğru öğrenirse kabul edilebilir; bu kaynak güveni değildir. Gate kaydetme/çökme testi değil, canlı Grow değişmez.

Dünyalar eşleştirilmiş seed ile üretilir ancak her blok sıfırdan başlar. Hiçbir blok önceki sonucu/parametreyi kullanmaz. Eğitim sırasında herhangi bir hata raporlanır ve diğer koşular sürer; sonunda hata varsa durum error. Panel dış uzman kör sınavı değildir. Karar ölçütleri keşif amaçlı, ardışık hata kontrolü ve gerçek kaynak denetimi sonraya bırakıldı. Çarpım/XOR hazır özellik olarak kullanılmıyor. Genel ReLU MLP ve Adam kullanıldı; önerilen LN/GELU/AdamW ve 200x yerine daha sade ve kısa uygulama.
