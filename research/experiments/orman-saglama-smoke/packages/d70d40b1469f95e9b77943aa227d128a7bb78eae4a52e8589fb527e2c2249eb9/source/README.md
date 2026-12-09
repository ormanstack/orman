# Orman'ın Sağlaması — yerel smoke

**Import → Start.** Bu bir uygulama güncellemesi veya eğitim paketi değil, denetim Lab'ıdır. Hiçbir süre sınırı ile araştırmayı kesmez. 0.9.43 kaynak ZIP'inden alınan Python modülleri ve büyük gece Lab kaynakları paketlenmiştir; kurulu uygulamanın yedi kaynak dosyasının SHA-256 eşleşmesi okunarak kontrol edilir. `snapshot_core/web/findings-seed.json` boş sentetik fixture'dır. Hiçbir gerçek Collect/Brain verisi, GitHub kimlik bilgisi veya canlı kullanıcı veritabanı dahil değildir. Gerçek GitHub'a bağlanılmaz; sahte bellek içi istemci kullanılır. Test işçileri geçici veri dizininde başlar; gerçek Stop yalnız bu işçilere uygulanır. Paket içindeki `provenance.json` kaynak ZIP ve skor izdüşümü hash'lerini taşır.

## Raporu okuma
- PASS: belirli kontrolün koşulları karşılandı.
- FINDING: gerçek kaynak davranışında kusur veya araştırma yorumunu sınırlayan durum bulundu. `kind` ve `detail` ile ayrılır. Özellikle kontrollü sentetik Türkçe, yöntem kılavuzu ve oturum gözlem bütçesi sınırlamadır, yazılım arızası değildir.
- UNTESTED: henüz sınanmamış kapsam veya test yürütme hatası. Başarı sayılmaz.
- Lab `state=complete`: denetim koşuları yürütüldü, tüm kusurlar düzeldi demek değildir. `audit_execution_error` varsa ilgili test tamamlanmamıştır. Hiçbir Discoveries kaydı otomatik eklenmez.

## Kapsam
1. Kaynak kimliği ve eski süre kesicileri; 2. Son büyük vardiyanın bütün kayıtlı skorları, ortalamaları, farkları, Holm ve artifact hash'leri; 3. Önceki smoke/yarım rapor ve eski rapor özetleri; 4. bağımsız kesin küçük işaret permütasyonu, Monte Carlo karşılaştırması, eksik eş ve Holm sayımı; 5. elle yazılmış üç değerli mantık tabloları, susma ve bağımlı ifade; 6. normal politika için gizli etiket değiştirme ve rastgele etiket kontrolü; 7. morfoloji kök ayrımı, oturum ve yöntem kapsamı; 8. gerçek kaynak kilidi (thread ve ayrı süreç); 9. gerçek mini işçi durumları ve Stop; 10. SQLite Collect revizyonu ve sahte uzak arşiv; 11. Lab ZIP kontrolleri ve zorlanmış iki yazıcılı yarış; 12. bozuk rapor enjeksiyonları.

## Sınırlamalar
Eski sekiz rapor ailesinde yalnız özet hesapları taşınır, ham tahmin doğrulaması daha sonra yapılmalıdır. Son üç raporun dünya başına skorları taşınır; uzun ham izler atılmıştır. İstatistik kararının sıfırdan farkı ve pratik eşiği ayrı yorumlanır. Etiket değiştirme kontrolü tek başına tüm kaçakları kanıtlamaz. Canlı kurulu uygulamaya yama yapılmaz; snapshot testleri ancak kaynak kimliği eşleşirse o sürüm için doğrudan geçerlidir. Gerçek ağ, frontend, sistem güç kesintisi, bütün mağazalar, tüm üretici/değerlendirici aileleri ve bütünleşik öğrenici kapsam dışıdır. Test watchdog'u (yalnız fixture hazırlık bekleme güvenliği) deney süresi sınırı değildir.

İlerleme: LAB_PROGRESS içinde aktif kontrol sayısı ve genel kontrol sayısı ayrı iletilir. Bunlar iş adedi, süre tahmini değildir; 0.9.43 mevcut UI genel yüzdesini kendi eski formülüyle hesaplamaya devam edebilir. Ana vardiyada ölçülmüş maliyetle genel ilerleme ve aktif iş birimi yüzdesi ayrı gösterilecektir; UI/çekirdek desteği gerektirir.

Mac smoke raporu incelenmeden ana sağlamanın düzeltme paketi veya bütünleşik öğrenici yayınlanmayacak. Yapay saat sınırı yok; kapsamla sonlanır.
