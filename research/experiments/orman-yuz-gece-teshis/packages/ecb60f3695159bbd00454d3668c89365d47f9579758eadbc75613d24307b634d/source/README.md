# Yüz Gece / İkinci Zincir (teşhis)

Orman Lab API 1, 0.9.50. 24 bağımsız strateji eğitim yaşamı x 75 gece; 64 yeni bağımsız eşlenmiş sınav yaşamı x 7 kol x 100 gece = 46.600 kol-gece. 4 yapısal karışım dengeli; eğitim ve sınav tohumları farklı, fakat aynı üreteç ailesinden. Göçte ilişki/XOR karışımları kullanılır, bu gramer öğreniciye baştan verilir.

Sabit risk rakibi ilk smoke çekirdeği; kısa ve ikili zaman ölçekleri yalnızca aday hipotezi değiştirir. Terfi yine yeni ayırt edici gözlemler ister. Hızlı aday daha az eski kanıt ağırlığı kullanır; ikili aday yakın geçmişte mevcut kuralı aşarsa etkinleşir. Eşikler önceden tanımlı. Gerçek değişen/aynı kalan davranış girdilerinde ayrı doğruluk raporlanır.

Strateji eğitimi: 24 yeni yaşamın dış, gecikmeli iki pasif geri bildirim kaydı üzerinden üç stratejiye ait ridge parametreleri öğrenilir. 75 gecelik öğrenilmiş durum bir sonraki eğitim yaşamına taşınır; dünya belleği taşınmaz. Sınavda ortak eğitim durumu ile başlayan dört ikiz 75. geceye dek özdeş, 76. gecede aktarım / başlangıç eğitim durumuna dönme / tüm stratejiyi sıfırlama / karıştırma ayrı sınanır. Sabit risk stratejisiyle aynı ikili onarım karşılaştırması var. Test sırasında yeni dış geri bildirimle çevrimiçi öğrenme devam eder, Try sonuçları erişilmez.

Bütçe: her kol aynı 8 pasif kayıt (6 fit + 2 bağımsız geri bildirim), en çok 2 izinli gözlem, 3 soru. Eşit CPU değildir; ikili ve hızlı yöntem ek aday-kayıt değerlendirmesi yapar. Ön eğitim meta kollarına ek maliyet getirir; raporda ayrı kaydedilir. 15 önceden tanımlı eşlenmiş karşılaştırma, konservatif eşzamanlı Hoeffding sınırları, ayrıca keşif amaçlı düzeltilmemiş bootstrap aralıkları. Bağımsız örnek 64, ortak eğitilmiş stratejiye koşullu. Sınırlar geniş; üstünlük yoksa eşitlik kanıtı değildir.

Her gecede gerçek serileştirilmiş dünya ve strateji durumu yeniden yüklenir. Göçte dünyaya özgü bilgi ve kısa süreli geri bildirim istatistikleri sıfırlanır. Kopya kaynakların soyu simülasyonda biliniyor. Açık uçlu sentez, gerçek Türkçe, gerçek Brain, eş-CPU uykusuz ikiz bu pakette yok. Tam ana deney değil; hedefli ikinci zincir teşhisi. Hiçbir özel veri, ağ bağlantısı veya gerçek araç işlemi yok.
