# Kural ve İstisna

448 dünya (64 yeni tohum × 7 senaryo), 5 yöntem, 4 kontrol noktası = 8.960 ölçüm.

Amaç: geçici gözlem gürültüsü, kalıcı istisna ve genel kuralı ayrı modelleyerek seçici doğruluk/kapsam ödünleşimini iyileştirmek. Aynı 32 destek anahtarı, 32 ayrık test anahtarı, destek başına 4 gözlem. Her yöntem 128 gözlem alır. Erken/geç tekrar yalnız ara bütçelerde farklı bilgi görür.

Birincil karşılaştırmalar: global-exceptions vs expanded-null (fixed-exceptions, noisy, clean), context-exceptions vs global-exceptions (context-exceptions ve negatif kontroller), context-late vs context-exceptions (16/32 gözlemde). Genel kural doğruluğu ve gerçek çıktı doğruluğunu ayrı ölç. Seçili hata ve kapsamı birlikte raporla, sıfır kapsamda hata tanımsız. Rastgele dünyalarda genel kural metriği yok. Sabit istisnalar bağımsız örneklendiği için görmediğimiz istisnayı kesin tahmin etmek mümkün değil.

Önerilen analiz: eşleştirilmiş seed bootstrap, etkiler ve belirsizlikler, aileler arasında genelleme; final üzerinde eşik ayarlama yok. Ayrıntılı sınırlamalar raporda. NumPy dışında bağımlılık yok. Çalışma süresi sınırı yok; tam koşu yerelde yapılır.

Teknik test: python -B run.py --self-test.
