# Hatırlama Operasyonu · Grow Smoke
Import → Start. Core 0.9.26 API 1; NumPy CPU, ağ erişimi yok. Report: orman-grow-recall.json.

Altı seed, altı kol. Her seed için ortak 180 adım ilk eğitim, sonra kopyalarda üç yeni görev × 80 adım. Batch 32; tekrarlı kollarda 8 eski + 24 yeni, kontrol kolunda 32 yeni. Gerçek toplam 311.040 örnek gösterimi (ortak ilk eğitim altı kez çalıştırılır). 18.529 parametreli MLP, sabit hash tabanlı karakter/kelime özellikleri, görev türü hazır verilir. Üretken model değildir.

- Klasik: orijinal komutlar. Akıllı: geliştirme skoruna göre aile bazlı unutma ağırlığı.
- İlişkisel: aynı bağlamda bir ek eş anlamlı ifade (iki yön dengeli); Bağlamsal: yeni cümle kalıpları; Çapraz: yarı klasik, yarı aynı yönde mi sorusu.
- Son sınav: eski komutlar, ilişkisel kolda görülen eş anlamlıların yeni bağlamları, hiç gösterilmemiş alternatif sözcükler ve üç yeni görev. Çapraz görev için ayrı teşhis sınavı. Test kalıpları ve son sınav nesneleri eğitimden ayrı. Canlı telemetri sadece geliştirme setinden.
- Eşit adım/örnek sayısı, ölçülen duvar saati eşitliği değil. Tekrarsız daha fazla yeni örnek görür. İlişkisel kol ek sözcük görür; bağlamsal kol ek kalıp görür; çapraz kol eski yön görevini yarı sıklıkta görür. Ayrı müdahaleler; saf nedensel tekrar biçimi karşılaştırması değil. Sabit küçük değerlendirme seti; sonuçlar altı seed ile sınırlı, Collect ve gerçek Türkçe değil. Wug ve gradyan çatışması sonraki deneylere bırakıldı.

`python -B -m unittest -v test_recall` ve `python -B recall_run.py --steps 420 --output report.json`.
