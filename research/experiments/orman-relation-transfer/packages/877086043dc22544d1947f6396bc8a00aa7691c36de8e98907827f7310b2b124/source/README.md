# Öğrenmenin Yolculuğu — Smoke
Core 0.9.28 / Lab API 1. Import → Start. NumPy dışında bağımlılık yok; ağ yok; Collect/Brain yok. 30 koşu, 128 çift sorgusu, 16/32/64/128 kontrol noktaları. Yedi rakam sınıfı havuzda; üç tamamen saklı. Bilinen sınıflardan da bağımsız gözlem testi. Birincil ölçüm balanced accuracy; Core göstergesi ham doğruluk gösterebilir. Sorgu, split, ağırlık ve sonuçlar JSON raporda. Aynı/farklı ilişki tanımı hazır; genel anlama ya da alanlar arası aktarım iddiası yok. Altı seed aynı veri kümesindedir.

Veri: Alimoglu & Alpaydin (1998), Optical Recognition of Handwritten Digits, UCI, https://doi.org/10.24432/C50P49, CC BY 4.0 https://creativecommons.org/licenses/by/4.0/ ; scikit-learn 1.8.0 load_digits kopyasından önceki Lab'da dönüştürülmüş JSON. https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html . Orijinal UCI ile satır karşılaştırması yapılmadı.

370 Discoveries: 366 önceki, 2 Mac tekrar, 2 yeni yerel smoke.
