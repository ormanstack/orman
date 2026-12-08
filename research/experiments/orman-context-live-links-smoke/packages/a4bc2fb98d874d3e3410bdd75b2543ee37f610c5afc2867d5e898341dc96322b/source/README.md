# Bağlamın Anatomisi II — Canlı Bağlar / Smoke

Orman Research 0.9.16, Lab API 1. Labs → Import → Start.

## Merakımız
İlk Canlı Bilgi araştırmasında daha uzun eğitim ezberi artırdı; yeni konuşmalarda genelleme artmadı. Tek bir ortalama vektör yerine soruya özel dikkat ve ayrı öğrenilebilir çalışma belleği yuvaları fayda sağlayabilir mi?

## Deneyimiz
- A: Canlı Bilgi A'nın aynısı, doğrudan seçim (ortalama konuşma vektörü).
- B: Son sorunun temsilinden geçmişe dikkat; soruya göre kaynak seçimi.
- C: B + dört öğrenilmiş sorgunun geçmişteki yerel sözcük temsillerine paralel dikkati; soru bu yuvaları okur.
- D: B + dört öğrenilebilir yuva, geçmiş turları sırayla okuyup her boyut için sigmoid yazma kapısı ile eski temsili korur/değiştirir. Son soru belleğe yazılmaz. Boş/dolgu turları belleği değiştirmez.

C ve D için bellek yazma girdisi, bütün konuşmayı karıştıran çift yönlü Transformer katmanlarından ÖNCE alınır; dolayısıyla ileri turlar önceki yazma kararlarına doğrudan karışmaz. Soruya özel dikkat ve son seçim hâlâ çift yönlü kaynak kodlayıcısına erişebilir. Bu katı bellek darboğazı veya gerçek zamanlı konuşma motoru değildir. Yuvaların insan tarafından tanımlanan bilgi alanlarıyla birebir eşleştiği varsayılmaz; yuva çökmesi ve belleğin kullanılmaması olasıdır.

Bütün koşullar aynı sırada aynı 79 insan kaynağı eğitim deneyimini görür. Yeni cümle eklenmedi. Ortak kayıp: sıralı kaynak parçası seçimi ve STOP; önceki geçerlilik yardımcı kaybı kullanılmaz. Geçerli/eski değer etiketleri model girdisi değildir. Tur numaraları yalnızca doğal mesaj sınırlarından çıkarılır. Her mimari 48 boyutlu ortak kodlayıcı kullanır; yeni başlar parametre/hesap farkı oluşturur. A'nın temel ağını değiştirmedik. B,C,D aynı başlangıçta ortak parametreleri önce oluşturur. 240 adım, batch 8, seed 42, toplam 7.680 ders gösterimi. 60 ve 240 adımda değerlendirme; sonuçlar atomik JSON yazılır. Süre kesmesi yok.

## Bulgumuz
Önceki 32 teşhis deneyimi, 16 görülmemiş ilişki-alan bileşimi, 8 karşıt, 8 sözcüksel/sözdizimsel deneyim. Aynı veri yeniden kullanılıyor: bağımsız doğrulama değil. Hayalet kopyalama, eksik çoklu değer ve çift başarısı raporda. A/B/C/D için durum sınıflandırma puanı raporlanmaz (bu hedef eğitilmedi). Sayısal örnekler işlenen değeri seçme düzeyinde ölçülür, aritmetik yürütme ve doğal Türkçe cevap üretimi kapsam dışı. Adaylar daha önceki gibi metinden 1–3 sözcüklü parçalar; gerçek doğruluk, hedefe karşı seçimde ölçülür.

## Çıkarımımız
Smoke tek seed ile teknik testtir. Mimari üstünlüğü kanıtlamaz. B/C/D'nin ek parametreleri ve işlem maliyetleri farklıdır. Önce A–B farkına, sonra B–C ve C–D farkına bakılır. C/D'nin yuvaları kullandığını kanıtlamak için sonraki aşamada bellek ablasyonu ve eşleştirilmiş kontroller gerekir.

## Sıradaki adım
Mac'te smoke. Ardından rapora göre çoklu başlangıç, bellek ablasyonu, kapasite/hesap kontrolü ve dilbilimci tarafından yeni bağımsız değerlendirme. Buradaki geliştirme ortamında MLX yok; GPU eğitimi doğrulanmadı.
