# Bilgileri Birleştirme Çalıştayı · Smoke
Core 0.9.26 Lab Import → Start. MLX/Metal yerel eğitim. 6 koşu, 1000 adım, 8 örnek/adım, toplam 48.000 örnek gösterimi. 576 eşlenmiş eğitim dünyası; dev 144 ve held 432 ayrı dünya. Üç seed. Yeni ağırlıklar, önceki model checkpoint'i kullanılmaz. 

Tekil Ders yalnız renk/konum/durum soruları; Karışık Ders aynı dünyalarda yarı tekil, yarı renk+konum veya renk+durum. Konum+durum ve üçlü birleşimler eğitim dışı. İki yöntem aynı başlangıç ağırlığı, mimari, örnek indeksi ve toplam güncelleme bütçesiyle karşılaştırılır. Tekil soru sayısı ve hedef dağılımı farklı olabilir. Üçüncü teşhis her iki eğitilmiş modelde hazır alt soruların tahminlerinin kesişimidir; özerk ayrıştırma veya öğrenilmiş AND kanıtı değildir. Kaynak maskesi tüm yöntemlerde aynı, alt sorularda gerçek kaynak pozisyonları aynı. Canlı ölçüm bağımsız dev seti; held yalnız eğitim sonunda. Birleştirme için kaynak ve okuma birlikte doğru olmalı. Dört nesneli kontrollü Türkçe, gerçek cihaz yok. 

Rapor: orman-combine-workshop.json (ZIP indirme Core üzerinden). Gerçek unutma ve tekrar oranı ölçümü bu smoke kapsamı dışında. Önceki rapordan 5 ölçülmüş bulgu ve 1 araştırma notu eklenmiştir; 171 toplam. 

Yerel CPU test: python -B -m unittest -v test_combine_workshop. MLX eğitimi Mac üzerinde yürütülecek.
