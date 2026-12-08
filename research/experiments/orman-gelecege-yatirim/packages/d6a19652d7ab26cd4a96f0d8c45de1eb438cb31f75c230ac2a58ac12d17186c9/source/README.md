# Geleceğe Yatırım — Merakın Mirası

128 koşu, 6 yöntem, 6 checkpoint = 4608 değerlendirme. Kaynak görevlerde 3×8 etiket (her sorgu politikası); yeni görevde bütün yöntemlere aynı 32 etiket. Kaynak ve hedef doğruluk tabloları ayrıdır. Ortak veya ayrık özellik çifti kullanılır; iki koşulda kaynak gözlemleri aynıdır. Kaynak örnekleri hedef tahminine verilmez; yalnız 28 boyutlu özellik çifti posterioru aktarılır. Rastgele, tahmin entropisi, ortak çift hakkında karşılıklı bilgi, karıştırılmış prior, yarı uniform prior ve sıfırdan öğrenme kontrolleri.

Birincil: 8 hedef etiketi sonrası eşlenmiş doğruluk farkı (pair_transfer−random_transfer, pair_transfer−fresh), ilişkili ve ilgisiz dünyalar ayrı. İkincil: 1–32 etiket eğrisi, tam MAP kural, Brier, negatif aktarım; seed bloklu bootstrap. Yöntem seçimi veya eşik ayarı final üzerinden yapılmaz. Eşit etiket bütçesi eşit işlem maliyeti değildir; fresh kaynak maliyeti ödemez. Hazır kural ailesi ve bilinen tanık hata oranı; gerçek doğal dil veya açık uçlu öğrenme kanıtı değildir.

Orman 0.9.32: Import → Start. NumPy gerekli. Teknik kontrol: python -B run.py --self-test.
