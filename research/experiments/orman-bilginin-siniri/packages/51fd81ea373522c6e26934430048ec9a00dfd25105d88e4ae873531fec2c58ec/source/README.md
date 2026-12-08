# Bilginin Sınırı

Altı ikili özellik, 64 kombinasyon; 32 sorgulanabilir, 32 ayrık test. 64 bağımsız tohum × 6 senaryo, 5 yöntem × 5 bütçe = 9.600 ölçüm. Her yöntem 64 gözlem; iki yanıt/anahtar. Temiz (%1 gözlem hatası), %25 gürültülü, daha geniş gramer gerektiren, sabit rastgele, her gözlemde rastgele ve sabit istisnalı dünyalar.

Kapalı model, rastgele alternatifli model, tekrar farkını izleyen model (erken ve geç tekrar), geniş kural bankalı model. Eşit veri bütçesinde aynı gözlem sırası veya erken/geç tekrar. Öğrenici gerçek dünya türünü ve gürültü oranını bilmez. Gürültü için dört aday oran, yapı ve rastgelelik için önceden verilen hipotezler; Bayesçi kanıt karşılaştırması. Sabit istisnalar için özel karma model yok. Tahmin güveni >=0,9 seçici cevap olarak ölçülür, kapsama ve hata birlikte raporlanır.

Birincil karşılaştırmalar ve sınırlamalar run.py içindeki LIMITS alanında. Rapor sorguları, yanıtları, tahminleri, olasılıkları ve hipotez türü ağırlıklarını saklar. Tohum düzeyinde eşleştirilmiş değerlendirme yapılacak. Tam çalışma yerelde. NumPy gerekli. python -B run.py --self-test; Orman API 1: python -B -u run.py fresh --steps 5 --output orman-bilginin-siniri.json. Süre sınırı yok. Brain, Collect, Library değişmez.
