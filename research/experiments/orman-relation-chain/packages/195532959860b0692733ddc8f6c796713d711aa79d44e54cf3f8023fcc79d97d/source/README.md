# Anlam Bağları · Gece Vardiyası
Orman 0.9.26 / Lab API 1. Import → Start. Bağımsız tek Lab, 36 koşu; 3 yöntem × 3 seed × 4 etap. 108.000 optimizer adımı, 864.000 örnek gösterimi. Önceki 480 adımlı 12 koşunun 162 saniyelik raporuna göre yaklaşık 51 dakika temel hesap; ek attention, daha sık ölçüm ve donanım/ısı nedeniyle gerçek süre değişebilir (yaklaşık bir saat hedeflenmiştir).

1. Temel: renk seçimi, sabit doğal şablon.
2. Çeşitlilik: aynı model ağırlıklarıyla farklı söz dizimi/soru biçimleri.
3. Yeni Bilgi: ikinci etap ağırlıklarından sadece konum dersleri.
4. Tekrarla Öğren: yine ikinci etap ağırlıklarından, yarı renk ve yarı konum dersleri. Üçüncü etap ağırlıklarından DEVAM ETMEZ.

Her etapta 3000 adım, 8 örnek/adım. Mimari kollar: Yakın Bakış (önceki sabit pencere), Doğrudan Bağ (soru koşullu öğrenilen kaynak-kaynak dikkat), Birleşik Bağ (iki yolun ortalaması). Aynı başlangıç seed'i, parametre şekilleri, veri, örnekleme ve ortak okuyucu. Aktif parametreler/hesap eşit değildir. Önceki 48 kelime sınırı korunur. Noktalama tokenizer tarafından atılır; çeşitlilikte gerçek kelime ve soru kalıbı farkları da vardır. Hedef sayısı ve oracle konumları çıkarıma verilmez. Tüm eğitim 0–2 hedef; 5/9 hedef, bilinmeyen kelimeler, renk+konum kesişimi sadece dev/held ölçümleri. Dev ve held dünyaları birbirinden ve eğitimden ayrıdır. Held sonuçları sonraki etabı seçmez. Yeni bilgi ve tekrar kolları eşit toplam bütçeli fakat yeni bilgi gösterimleri farklıdır. Optimizatör etap başında sıfırlanır, ağırlıklar hash ile taşınır. Raporun her koşusunda gerçek seçim, kaynak, hedef sayısı, sıralama ve oracle okuma ölçümleri saklanır. Çalışma sırasında yerel checkpoint dosyaları oluşur; rapor ZIP'ine girmez.

Sadece kontrollü sentetik dünyalar; gerçek cihazlara komut göndermez. Önceki Lab kodları bağımlılık olarak korunmuştur. MLX GPU çalıştırması kullanıcı Mac'inde gerçekleşir; veri ve paket testleri GPU eğitimini kanıtlamaz.
