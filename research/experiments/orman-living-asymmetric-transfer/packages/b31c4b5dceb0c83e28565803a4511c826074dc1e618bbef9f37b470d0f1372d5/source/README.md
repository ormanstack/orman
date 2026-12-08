# Öğrenmenin Kaynağı

Amaç: dondurulmuş yeni giriş satırlarının önceki doğru öğrenmeden yararlanıp yararlanmadığını ölçmek.

- 20 başlangıç, aynı başlangıç/sıra ile doğru ve karıştırılmış temel eğitim; eğitimsiz ebeveyn de kontrol.
- Her yeni ailede 4 temel olay, yalnız öncül ilk konumda, her olay 2 ilişki × 2 sonuç kipi. Aynı belirteç iki yönde kullanılır.
- 32 taze denetim olayı, 16 farklı eski-bilgi denetim olayı. Elle yazılmış, uzman-kör değil.
- 5 çocuk kolu, eşit 200 × 16 yeni gösterim. Dondurulan satırlar doğrudan güncellenmez, hash ve bit eşitliği gerçek olarak sınanır.
- Toplam 40 temel eğitim + 200 çocuk = 240 koşu; 1.152.000 örnek gösterimi.
- Basit belirteç sözlüğü, en yakın komşu ve belirteç-sonda kuralı. Son kural bu yapıda güçlüdür, bu nedenle yüksek doğruluk soyut anlamın kanıtı sayılmaz.
- Birincil ölçüm öncül ikinci konum ortak doğruluk; doğru ebeveynin karıştırılmış ve eğitimsiz ebeveynlere göre eşli farkı. Olay/seed bootstrap aileye koşulludur. Önceki bilgi korunumu ve sıfır-köprü de ayrı raporlanır.
- Karar: pozitif ve tutarlı fark sonraki daha bağımsız test için gerekçe; fark yoksa mevcut dondurulmuş temsil hipotezi desteklenmez. Mimari başarısızlığı kesinleştirmez.
- Yeni zaman belirteçleri eski sözcükleri içerir; tam sözcüksel OOD değil. Kısıtlı kip, iki ilişki, iki aile, şablon benzerliği ve devrik cümle doğallığı sınırlamaları.
- Bu Lab gerçek kaynak güveni, ardışık commit/rollback veya Collect öğrenimi ölçmez.
