# Öğrenmenin On Adımı

665 bağımsız yöntem/alan/seed koşusu; 10 araştırma. Orman Core Lab API 1. Import → Start.

Collect, Dictionary, Brain, Try ve model kayıtlarına erişmez. Dört paketli sayısal veri kümesi; yeni Wisconsin Diagnostic Breast Cancer veri seti yalnız sayısal benchmark olarak kullanılır, klinik karar verilmez. Önceki üç alan yeniden kullanılır.

Önceki 378 + 6 ölçülmüş Discoveries. Yeni deneylerin sonucu henüz yok. Yerelde eğitim yapılmadı.

## Araştırmalar

### Az Bilginin Gücü — 100 koşu

n1, n2, n4, n8, n16

Dengeli oracle çapaları, prototip sınıflandırıcı, en fazla 16 etiket/sınıf. Sınıf sayısı baştan biliniyor; rastgele seçimin tek iç içe sırası her seed için sabit.

### Küçük Modelin Boyu — 80 koşu

linear, h8, h32, h128

Aynı 8 çapa/sınıf ve aynı 160 SGD güncellemesi; parametre sayısı ve hesaplama maliyeti farklıdır. Mimari sonucu yalnız bu görevlerle sınırlıdır.

### Bilginin Görünüşü — 60 koşu

raw, standard, robust

Aynı 8 çapa/sınıf; ölçek parametreleri yalnız çapalarla hesaplanır. Ham değerler farklı birimlerden etkilenebilir.

### Doğru Sorunun Peşinde — 60 koşu

random, uncertain, diverse

Başlangıçta 2 oracle çapa/sınıf, sonra 24 gerçek sorgu; aday havuzda gerçek etiket sorgu anına dek kullanılmaz. Ölçek ilk çapalardan. Sınıfların ilk çapalarla temsil edilmesi gerçek açık dünya değildir.

### Bağımsız Kanıt — 60 koşu

distinct, same_source, cross_source

Her kaynakta örnek başına sabit %20 hata olasılığı; aynı kaynağın tekrar cevabı deterministik ve korelasyonlu, farklı kaynaklar bağımsız simüle edilir. Eşit sorgu bütçesi, farklı benzersiz örnek sayısı. İnsan kaynakları ölçülmez.

### Yanlışı Düzeltmek — 60 koşu

random, disagreement, oracle_reference

Başlangıç etiketlerinin %20 olasılıkla bozulduğu yapay senaryo. 12 kusursuz ikinci kaynak sorgusu; oracle_reference hatalı örnekleri önceden bilir, erişilebilir yöntem değil. Düzeltmeler yalnız deney verisinde.

### Hafızanın Boyu — 100 koşu

m0, m2, m4, m8, m16

İki sınıf dalgası, 80+80 SGD adımı; aynı eski ve yeni havuzlar, farklı replay bellek boyutu. Sınıf sözlüğü önceden bilinir. Eski ve yeni doğruluk ayrı ölçülür.

### Eski ve Yeni Dengesi — 60 koşu

natural, balanced, old_heavy

4 örnek/eski sınıf sabit bellek. İkinci dalgada batch başına doğal, %50 veya %75 eski örnek; aynı güncelleme sayısı. Eski/yeni sınıf sayıları eşit olmayabilir.

### Bilmediğini Fark Etmek — 45 koşu

distance, margin, combined

Yalnız bilinen sınıflar eğitim ve kalibrasyonda. Risk eşiği bilinen validation üzerinde %90 kabul hedefiyle seçilir. Combined iki riskin ampirik yüzdeliklerinin maksimumudur; ayrı bir dış doğrulama değildir. İki sınıflı veri hariç.

### Kendine Ne Kadar Güvenmeli? — 40 koşu

raw, temperature

8 etiket/sınıf ile eğitilen aynı 32 gizli birimli model; temperature yalnız validation NLL ile seçilir. ECE 10 eşit genişlikli aralık; küçük örneklerde oynak. Açık dünya güveni ölçülmez.

## Çalıştırma

`python run.py fresh --steps 160 --output orman-ten-learning-studies.json` (NumPy gerekir).

Her koşu sonrası atomik rapor yazılır; hata koşuları da kaydedilir. Tek sonuç JSON. Core mevcut ZIP çıktı mekanizmasını kullanır.

Test gözlemleri model seçiminde kullanılmaz. Query çalışma eğrisi testte yalnız raporlama amaçlı ölçülür.