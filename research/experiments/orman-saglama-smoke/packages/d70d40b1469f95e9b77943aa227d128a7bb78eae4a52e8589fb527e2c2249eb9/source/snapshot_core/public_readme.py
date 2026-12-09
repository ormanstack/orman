"""Public, Turkish project overview and archive-only statistics."""
from pathlib import Path
import json

START='<!-- orman:research:start -->'
END='<!-- orman:research:end -->'
INTRO='''# Orman 🌳

**Bilgiyi değil, öğrenmeyi keşfetmek.**

Orman, küçük bir yapay zekânın yeni bilgileri nasıl keşfedebildiğini, anlayabildiğini, birleştirebildiğini ve gerektiğinde düzeltebildiğini araştıran açık bir araştırma projesidir. Türkçe, bu yetenekleri sınadığımız araştırma ortamıdır; amaç en iyi Türkçe dil modelini yapmak değil, güvenilir biçimde öğrenebilen bir sistem geliştirmektir.

## Ne araştırıyoruz?

- Hazır kategoriler olmadan örüntü, kavram ve ilişki keşfi.
- Öğrenilmiş bilgiyi yeni örneklere ve görevlere aktarma, bileşim ve anlamlandırma.
- Belirsizliği fark etme, yararlı sorular sorma, kanıtları değerlendirme ve yanlış bilgiyi düzeltme.
- Yeni şeyler öğrenirken eski bilgileri koruma ve öğrenme yöntemlerini geliştirme.

## Araştırma yaklaşımımız

Lab'lar kontrollü küçük dünyalarda hipotezleri sınar. Basit karşılaştırma yöntemleri, görülmemiş örnekler ve mümkün olduğunda müdahale testleri kullanırız. Başarı kadar başarısızlıkları, sınırlamaları ve alternatif açıklamaları da kaydederiz. Discoveries, gözden geçirilmiş bulguları kanıtlarıyla bir araya getirir. Kontrollü sentetik dünyalardaki başarı, doğal Türkçeyi anlama veya kullanılabilir bir asistan başarısı anlamına gelmez.

## Araştırma yönümüz

Temel öğrenme ve aktarım → bağımsız yapı ve anlam keşfi → öğrenmeyi öğrenme → bütünleşik öğrenici. Uzun vadede Ahraz adlı küçük, yerel ve öğrenebilir bir kişisel asistan geliştirmeyi hedefliyoruz. Bu hedef henüz tamamlanmış değildir.

## Açık araştırma arşivi

- [Lab paketleri ve deney raporları](research/experiments/) — kaynak kodları, yapılandırmalar ve sonuçlar.
- [Discoveries](research/discoveries/) — kanıtlar, sınırlamalar ve rapor kayıtları.
- [Arşiv biçimi ve geri yükleme](research/FORMAT.md) — manifest, parça sırası, sıkıştırma ve SHA-256 doğrulaması.

Her arşivin manifesti, orijinal dosya adını ve bütünlük değerini içerir. Tekrar çalıştırmak için ilgili Lab paketindeki talimatlara, bağımlılıklara ve deney yapılandırmasına bakın. Arşiv doğrulaması dosyanın bütünlüğünü kontrol eder; bilimsel sonuçların bağımsız olarak doğrulandığı anlamına gelmez.

Collect, Pool, Brain, kişisel veriler, erişim anahtarları ve özel çalışma logları yayın kapsamı dışındadır. Kamuya açık arşiv yalnızca yayınlanabilir araştırma içeriğini hedefler. Bu repo bütün kişisel asistan uygulamasının kaynak kodunu veya tüm özel verileri içermez.

'''

def statistics(records,repo,branch,discovery_record,discovery_raw):
    # Count unique archive paths; ZIP and its JSON are separate formats, not two experiments.
    unique={r['base']:r for r in records.values() if r.get('repo')==repo and r.get('branch')==branch}
    counts={k:sum(r['manifest']['kind']==k for r in unique.values()) for k in ('package','report','report_zip')}
    discoveries={x['id'] for x in json.loads(discovery_raw) if x.get('status')=='measured' and isinstance(x.get('id'),str)}
    link=discovery_record['base']+'/discoveries.json' if len(discovery_raw)<=8*1024*1024 else discovery_record['base']+'/manifest.json'
    return f'''## Yayınlanan araştırma arşivi

| Gösterge | Sayı |
| --- | ---: |
| Benzersiz Lab paket arşivi | {counts['package']} |
| Benzersiz ham JSON rapor arşivi | {counts['report']} |
| Benzersiz rapor ZIP arşivi | {counts['report_zip']} |
| Son Discoveries kaydındaki ölçülmüş bulgu | {len(discoveries)} |

[Son yayınlanan Discoveries kaydı]({link})

Bu sayılar son offload sırasında doğrulanmış arşiv indeksinden hesaplanır. JSON ve ZIP aynı deneyin iki ayrı biçimi olabilir; tablo deney veya başarı sayısı değildir. Yereldeki aktif ve yayınlanmamış deneyler dahil edilmez. Ölçülmüş bulgular olumlu veya olumsuz sonuç içerebilir; hepsi başarılı hipotez değildir.
'''

def render(existing,stats):
    body=START+'\n\n'+INTRO+stats+'\n'+END
    if not existing:return (body+'\n').encode()
    text=existing.decode('utf-8')
    if START in text or END in text:
        if text.count(START)!=1 or text.count(END)!=1 or text.index(START)>text.index(END):raise ValueError('README işaretleri geçersiz; mevcut README korunuyor.')
        a,b=text.split(START,1);_,c=b.split(END,1)
        return (a+body+c).encode()
    # GitHub initial title only: replace it. Other manually authored content stays intact.
    if text.strip().casefold() in ('','# orman','# orman-research'):
        return (body+'\n').encode()
    return (text.rstrip()+'\n\n'+body+'\n').encode()
