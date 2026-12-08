# Etkileşimin Kanıtı

Orman Lab API 1; Python + NumPy. Import → Start.

12 başlangıç × 4 mimari × 4 protokol = 192 koşu. Her koşu 8 ders × 180 adım. Batch 32; ek hatırlatmada ilk ders sonrası 64. 10.782.720 planlanan örnek gösterimi.

128 üçlü: 8 işaret × 4 A bağlamı × 4 B bağlamı. 32 üçlü saklı; her ikili birleşim eğitimde var. 8 eğitim üçlüsünde rastgele istisna. Rastgele istisna bilgisi saklı üçlülerde ölçülmez. Her ders farklı bağlam/işaret alt grubudur. Girdiler 5 cue–değer çiftinden oluşur; çift sırası rastgele, iki bağlam ve çeldirici ortak değer sözlüğündedir. İşaretli kol doğru rollere hazır erişir. Öğrenilen kol token ve önceki token üzerinden 3 softmax sorgusu öğrenir, doğru rol maskesi verilmez. Yerel MLP açık komşuluk özelliği kullanır; torba MLP sıra görmez.

Sınav: bilinen düzenli üçlü, saklı üçlü, eğitimdeki istisnalar (yeni sıra/çeldirici), yalnız çeldiricinin değerinin değiştiği karşıolgusal ikizler, ders sonrası eski doğruluk. Her ölçümün anlamı ayrıdır.

Sentetik üçlü XOR; gerçek Türkçe değil. Girdide rol işaretçisi olarak gözlenebilir yapay cue tokenları var; öğrenilen kol hazır rol maskesi almaz, fakat önceki token ve 3 sorgu tasarım önbilgisidir. İşaretli kol oracle teşhisidir. Bağlam değerleri iki rolde ortak sözlükten gelir. İstisnalar rastgele seçilen görülmüş üçlülerdir; görülmemiş keyfi istisna tahmin edilmez. Testte yeni üçlüler ve yeni dizilişler, yeni sözcükler değil. Eğitim/sınav aynı sentetik dilbilgisi; bağımsız uzman kör panel değil. Mimari parametre/FLOP eşit değil. Dengeli hatırlatma toplam bütçe eşit, ek hatırlatma yeni örnek bütçesi eşit. Gate veya kaynak doğrulaması uygulanmaz.

Test: `python -m unittest -q test_interaction` (6 test; 16 tek-adımlı kısa kontrol, tam eğitim değil).
