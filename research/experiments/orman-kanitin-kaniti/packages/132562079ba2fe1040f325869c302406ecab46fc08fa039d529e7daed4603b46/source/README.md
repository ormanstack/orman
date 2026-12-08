# Kanıtın Kanıtı

Orman 0.9.37 Lab API 1, Python + NumPy. 768 dünya, 18.432 checkpoint. 64 eşleştirilmiş tohum, 6 senaryo, 0 veya 4 temiz başlangıç etiketi. Her dünyada 512 affine ikili kural, 32 destek girdisi × 3 kaynak, her 4 girdide bir denetçi cevabı, 220 bağımsız final girdisi. Denetçi hatalı, kaynakla aynı veya bağımsız olabilir.

Altı yöntem: yalnız temiz etiket; denetçiye koşulsuz güvenen sabit hata oranı; iyimser Beta önseli; simetrik Beta önseli; olası exact-copy grafikleri üzerinden simetrik karışım; gerçek hata oranları ve bağımlılıkları bilen oracle. Aday grafikler hazır. Tüm yöntemlere aynı akış, gold-only bunu bilerek kullanmaz. 0 ve 4 etiketli koşullarda veri aynı, ayrılan 4 girdi finalde asla kullanılmaz.

Öncelikli karşılaştırmalar: 4 etiketle bad-audit/audit-copy/collusion senaryolarında dependence vs trust-audit (doğruluk, Brier ve seçici hata); dependence vs symmetric (bağımlılık katkısı), gold-only ve oracle kontrolü. 0 etiketle simetrik hipotez ailesinde tamamlayıcı kural ayrıştırılamaz; 0.5 olasılık matematiksel kontrol, öğrenilmiş beceri değil. Random senaryo güvenli kapsama ve Brier kontrolü. 64 tohum üzerinden eşleştirilmiş bootstrap; 0/4 bütçeleri ayrı, toplulaştırılırsa tohum kümelenir. Kapsama olmadan seçici hata yorumlanmaz.

Hata oranları sabit, exact-copy veya bağımsız, gerçek kural bankada. Açık dünya ve doğal Türkçe kanıtı değil. Tam deney Mac'te; süre sınırı yok. Brain/Collect/Grow ve internet kullanılmaz. `python -B run.py --self-test` 12 küçük dünya 72 yöntem 288 checkpoint doğrulaması.
