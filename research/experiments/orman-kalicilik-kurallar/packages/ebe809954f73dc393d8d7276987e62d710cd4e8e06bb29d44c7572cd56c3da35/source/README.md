# Öğrenmenin Kalıcılığı — Kuralların Vardiyası

Orman Lab API 1 · Python 3 + NumPy. Import → Start. 240 koşu = 20 sabit yeni seed × 3 dönüşüm ailesi × 4 bit gürültüsü. Her koşu 64/128/256 boyutta dört aşama (12 ilerleme adımı). Zaman sınırı yok. Durdurulursa tamamlanmış koşular raporda korunur, otomatik devam yok. Collect/Brain/veritabanı yazılmaz.

**Önceden sabitlenen protokol:** Her ailede dört kural, her kuralda 64 destek ve 128 ayrı sorgu. Her boyutta aynı girdiler ve destekler beş yönteme verilir. Gürültü düzeyleri aynı rastgele girdileri ve gürültü eşiklerini paylaşır. Sorgu ve destek girdileri benzersiz/ayrık. Aile seçici yalnız gürültülü desteğin iç ayrımını kullanır, K<4 için işaret ailesi; eşitlikte basit yöntem. Nihai sorgular model seçimi için kullanılmaz. Sonuçlar sentetik ve keşif amaçlı; bağımsız doğal dil doğrulaması değildir.

1. Doz: K=1/2/4/8/16/32/64. En yakın örnek, işaret (HDC çarpımı), döngüsel kaydırma+işaret, koordinat eşleme+işaret, destekten aile seçici. Koordinat eşleme birebir permütasyon kısıtı uygulamaz. Tam çıktının doğruluğu birincil, bit doğruluğu ve altı yakın çeldiriciye karşı benzersiz aday kazanımı ikincil. Çeldiriciler hedefin 1/2/4/8/16/32 bitini çevirir; modelin tahmin üretiminde kullanılmaz. Operatör parametrelerinin doğruluğu ayrıca ölçülür.
2. Birleşim: ayrı öğrenilmiş dört operatörün hiç öğretilmemiş 2/3/4 adımlı dizileri ve ters sıraları. Ters sırada doğru çıktısı değişen sorgular ayrıca raporlanır.
3. Kalıcılık: öğrenilen kural parametreleri NPZ baytlarına serileştirilir, tekrar okunur; tahmin fonksiyonu destek örnekleri almaz. Yeniden yükleme bit-özdeşliği ve ham depolama baytları ölçülür. Episodik yöntem destekler kaldırılınca çekimser kalır; bu bir tanısal alt kontrol. Kalıcı kullanıcı modeli veya sinir ağı ağırlığı yazılmaz.
4. Dört dalga: ayrı slotlar, iki slot FIFO, tüm geçmişten ortak kural ve yalnız yeni kural. Eski slot hash'leri değişmez; görev kimlikleri açık. Ortak yöntemler kimlik almaz, tüm geçmişten fit ek veri erişimine sahiptir. Bütçeler eşit değildir; amaç interferans ve kapasiteyi görünür kılmaktır, yöntem üstünlüğü iddiası değil.

Canlı göstergeler seçici yöntemin o anki boyut ve tamamlanan aşama ölçümleridir. Uygulamanın genel final alanında yalnız seçicinin K=64 tam çıktı sayıları bulunur; diğer sonuçlar ayrıntılı rapordadır. Raporun her biten koşuda atomik yazımı büyük dosya oluşturabilir. Gerekli olmayan model/dataset indirimi yok. Tam çalışma süresi Mac'te ölçülecektir; süre hedefi için yapay tekrar yok.

`python3 run.py --self-test` küçük teknik fikstür: dönüşüm geri kazanımı, aday kontrolü, serileştirme ve küçültülmüş uçtan uca akış. Gerçek 240 koşu yerel makinede çalışır.
