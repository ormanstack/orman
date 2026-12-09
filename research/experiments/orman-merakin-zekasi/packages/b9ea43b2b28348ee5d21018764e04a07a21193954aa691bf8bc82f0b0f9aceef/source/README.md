# Orman — Merakın Zekâsı

0.9.50, Lab API 1. Import / Start. NumPy mevcut çekirdek bağımlılığıdır.

1792 geliştirme + 7168 sınav dünyası (yedi koşul, farklı tohumlar). Altı soru/kol; %30 simüle Bilmiyorum. Testte hiçbir etiket öğrenmeye verilmez. Soru stratejisi geliştirme dünyalarındaki ayrı doğrulama nesnelerinin log-kayıp kazanımından ridge ile öğrenilir; testte sabittir. Karıştırılmış ödül ve geliştirmede seçilmiş en iyi sabit rakip. Tüm soru kolları karşılaştırma için ayrı yürütülür, seçici yalnız kendi seçtiği kolun skorunu alır.

Eski smoke kodu baseline.py; yeni model ortak operatörler için birleşik olabilirlik, global/tek özellik/iki özellik/bağımsız artık hipotezleri. Bilinen operatör bankası ve gürültü varsayımı verilir; eski yöntemle kıyasta hem temsil hem olabilirlik değişir. Yeni model ablasyonları aynı olabilirliği kullanır. Yeni XOR ve istisna rejimleri hazır özellik/operatör ailesiyle sınanır. Soru seçimi rastgele, gözlem entropisi, model bilgisi ve paylaşılan operatöre yönelik bilgi vekili; doğal soru üretimi yok.

Eşikler önceden belirlenir. Çekimserlik doğru sayılmaz. Risk-kapsama, zorunlu tahmin, log-kayıp, eşli dünya farkları, 192 karşılaştırma; betimsel bootstrap ve muhafazakâr eşzamanlı Hoeffding sınırları. Geliştirme maliyeti ayrıca raporlanır (dünyalar, süre, kol başına gözlem ve soru izleri; donanım düzeyinde eşit CPU bütçesi iddiası yok). Dünya kimlikleri yeniden üretilebilir. Yalnızca yapay veri; gerçek cihaz, kişisel veri veya ağ erişimi yok.

Ön kontrol her çalıştırmada otomatik yapılır. Geliştirme kontrolü 28 dünya, 15 aşama ve 192 karşılaştırmayı tamamladı; ana test henüz koşulmadı.
