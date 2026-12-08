# Türkçenin Öğrenme Zinciri

Sade Lab API 1; özel canlı grafik yok. 256 eşli tohum × 8 koşul = 2048 dünya. 6 yöntem × 5 bütçe = 61.440 checkpoint, her checkpoint yedi görev ailesinde ölçüm.

Aynı öğrenici içinde: unsegmented PL/LOC/ABL çiftlerinden sınır çıkar; elde edilen eğitim kökü ve eklerinden ses sınıfları çıkar; daha önce hiç öğretilmemiş DAT ekini yeni çiftlerle öğren; PL+DAT üret ve zincirli biçimlerden kökü bul. Sınıf ipucu ve ses envanteri verilidir. Gold eğitim kökü ve oracle ses sınıfı ayrı kontroller; altın test kökü yalnızca kök verilmesi gereken üretim görevinde vardır. Çiftleri yanlış eşleme ve son karakter gürültüsü sentetik. Kökler gerçek Türkçe ve nonce; üretici düzenli eklerle sınırlıdır.

8 koşul: clean, sparse-contrast, no-contrast, noise, held-vowel, held-final, wrong-pair, combined. 4/8/16/32/64 temel çift ve 1/2/4/8/16 yeni ek çifti. Test kökleri destekten ayrı. Birincil karşılaştırma: temiz koşul nonce PL+DAT üretiminde contrast-class vs contrast-raw son bütçe; diğerleri tanısal. 10.000 eşli seed bootstrap; final tahminleri, ölçüm sayıları, kapsam ve sınırlamalar raporda. Ara bütçeler deterministik tohumlarla yeniden üretilebilir.

`python -B run.py --self-test` küçük yapısal kontrol. Tam çalışma `python -B run.py fresh --steps 5 --output report.json`. Mac'te tamamlanmadan yeni bulgu kabul edilmez.
