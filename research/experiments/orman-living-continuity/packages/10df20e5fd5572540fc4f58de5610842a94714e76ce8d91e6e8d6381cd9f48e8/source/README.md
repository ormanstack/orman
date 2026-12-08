# Öğrenmenin Sürekliliği

970 koşu; 1.664.000 eğitim gösterimi. 10 seed, 4 ifade ailesi, k=1 ve 10 olay (8 cümle/grup). 10 temel model + 320 doğru ders ve 640 gerçek yeniden eğitim null çocuğu. Aynı ebeveyn, aynı adım ve toplam örnek bütçesi. Tam güncelleme / %50 eski örnek replay / yalnız yeni giriş ağırlıkları / ikisi birlikte. Replay yeni örnek gösterimlerini azaltır; mekanizma ve maruziyet farkı tam ayrışmaz. Genişletilmiş sözlükte sıfır ek ağırlık kullanılır; normalizasyon kaynaklı değişim ayrıca kaydedilir.

Gate 16 eski dev/audit olayı (yeni eğitim yok), 16 yeni olay son audit. Aynı şablonlar kullanılır, dış kör panel değildir. Kabul kapısı olay düzeyinde eşli bootstrap (4096 örnekleme, adaylar ve sınırlar için Bonferroni), birleşik ilişki+yön hedefinde ebeveyn, şans ve her iki eşit bütçeli null üzerinde kazanım; eski birleşik hedefte en çok 3 pp kayıp alt sınırı. Bootstrap küçük olay kümesinde yaklaşık, sürekli Grow garantisi değil. Son audit karar verildikten sonra ölçülür; redde ebeveyn korunur. Basit sözlük ve nearest referansı ayrı raporlanır, gate'e girmez. Kaynak türü gate'e verilmez. İki null çocuğu sonlu kontrol, gerçek kaynak doğrulaması değil. Veri kontrollü ve uzman onaysız; Collect ve çalışan Grow değişmez. Yeni dış kör panel sonraki aşamada.

`python -m unittest -v test_continuity` kısa kontrol. Ana koşu Lab üzerinden.
