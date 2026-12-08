# Teşhis Operasyonu · Grow Smoke

Import → Start. Core 0.9.26, Lab API 1. CPU NumPy; MLX gerekmez. Core, Collect ve kalıcı modele yazmaz.

10 seed × 8 görev × 96 adım × 64 örnek = 491.520 eğitim örneği gösterimi. 80 bağımsız model kopyası, her biri 321 parametre; beş teşhis yöntemi aynı kısa denemeyi kullanır. 16 adımda karar verilir, kalan 80 adım yalnızca araştırma denetimi için çalışır. Her kopya ortak seed başlangıcından bağımsız başlar; commit yok. Zorluk, girdideki gözlem gürültüsüyle değiştirilir. Kaynak denetimi 128 ayrı örnekte bağımsız doğru etiket ile ders kaynağının etiketini karşılaştırır; doğrudan görev kimliğine veya gerçek sınıfa bakmaz. Karar eşikleri önceden sabittir. Test etiketleri sınıf değerlendirmesinde kullanılır; bağımsız son audit teşhis kararına girmez. Hatalı kaynak ile öngörülemez görev farklıdır; gürültü ve gizli bilgi birbirinden ayırt edilmeye çalışılmaz. Zayıf sinyal kısmen öğrenilebilir. Kısa denemede başarı yoksa yalnızca kanıt yetersiz denir. Uzun denemede de başarısızlık kapasite sınırı kanıtı değildir. Beş yöntem eşit ortak ölçüm üzerinden karşılaştırılır; yöntemlerin hesaplama maliyeti farkı ölçülmez. Doğal Türkçe, kalıcı Grow, otomatik önkoşul keşfi ve kapasite teşhisi kapsam dışı.

Test: `python -B -m unittest test_diagnosis`. Bağımsız çalıştırma: `python -B diagnosis_run.py --output orman-grow-diagnosis.json`.
