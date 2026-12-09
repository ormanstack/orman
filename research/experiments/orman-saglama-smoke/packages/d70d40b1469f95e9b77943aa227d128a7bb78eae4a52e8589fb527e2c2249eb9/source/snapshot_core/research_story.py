"""Optional package-authored plans; conclusions come only from measured status."""
import json
from lab_live import spec, WORLD_SPEC
from collections import defaultdict
from pathlib import Path
PLANS={
 'learning-micro03-diversity':('Binbir Anlatım Operasyonu','Aynı dersi tekrar etmek mi, farklı şekillerde anlatmak mı daha iyi öğretiyor?','Dört öğrenci aynı sayıda ders alıyor. İkisi tekrar, ikisi farklı anlatımlar görüyor; her grupta biri ayrıca dili öğreniyor.','Tekrar ve çeşitlilik sonuçlarını karşılaştır; sonraki öğrenme deneyini buna göre seç.'),
 'learning-micro03-dose-diagnostic':('Uzun Ders Denemesi','Model yeterince çalışmadı mı, yoksa yeni soruları mı çözemiyor?','Aynı öğrencilere daha uzun süre aynı dersleri veriyoruz. Bildikleri ve yeni soruları ayrı ölçüyoruz.','Eğitim ve yeni soru başarılarını karşılaştır; öğretme biçimini buna göre araştır.'),
 'learning-micro03-v2-lab':('Anlamın Peşinde','Model hangi talimatın geçerli olduğunu öğrenebilir mi?','Beş öğrenme yöntemini aynı deneylerle karşılaştırıyoruz; yeni ifadeler ve yeni birleşimler ayrı ölçülüyor.','Aktarım sonuçlarını karşılaştır ve zorlanılan anlam ilişkilerini incele.'),
 'learning-micro03-v2-smoke':('Anlamın Peşinde · Kısa kontrol','Eğitim altyapısı doğru çalışıyor mu?','Beş kısa koşuda modelin ve raporun çalışmasını kontrol ediyoruz.','Teknik kontrol başarılıysa uzun araştırmayı başlat.'),
}
NIGHT_RUNNERS=[{'method': 'Harf / Karışık / Cümle', 'guided': False}, {'method': 'Harf / Karışık / Kelime', 'guided': False}, {'method': 'Harf / Kademeli / Cümle', 'guided': False}, {'method': 'Harf / Kademeli / Kelime', 'guided': False}, {'method': 'BPE / Karışık / Cümle', 'guided': False}, {'method': 'BPE / Karışık / Kelime', 'guided': False}, {'method': 'BPE / Kademeli / Cümle', 'guided': False}, {'method': 'BPE / Kademeli / Kelime', 'guided': False}, {'method': 'Ek sınırı* / Karışık / Cümle', 'guided': True}, {'method': 'Ek sınırı* / Karışık / Kelime', 'guided': True}, {'method': 'Ek sınırı* / Kademeli / Cümle', 'guided': True}, {'method': 'Ek sınırı* / Kademeli / Kelime', 'guided': True}, {'method': 'Hazır ek bilgisi* / Karışık / Cümle', 'guided': True}, {'method': 'Hazır ek bilgisi* / Karışık / Kelime', 'guided': True}, {'method': 'Hazır ek bilgisi* / Kademeli / Cümle', 'guided': True}, {'method': 'Hazır ek bilgisi* / Kademeli / Kelime', 'guided': True}]

def plan_for(manifest,source):
    ident=manifest['id']; p=PLANS.get(ident)
    result=dict(zip(('title','question','experiment','next'),p)) if p else {'title':manifest['label'],'question':'Bu paketin araştırma sorusu henüz açıklanmadı.','experiment':f"{manifest['total']} koşu, koşu başına {manifest['steps']} adım. Ayrıntılı yöntem paketin kendisinde.",'next':'Raporu değerlendir ve sonraki deneyi belirle.'}
    if ident in ('gece-vardiyasi-01-lab','gece-vardiyasi-01-smoke'):
        result['runners']=[dict(r,expected=manifest['total']//len(NIGHT_RUNNERS)) for r in NIGHT_RUNNERS]
    try:
        obj=json.loads((Path(source)/'research.json').read_text(encoding='utf-8'))
        if isinstance(obj,dict):
            for k,limit in [('title',100),('question',300),('experiment',500),('next',300)]:
                v=obj.get(k)
                if isinstance(v,str) and v.strip() and len(v)<=limit:result[k]=' '.join(v.split())
            rs=obj.get('runners')
            if isinstance(rs,list) and 0<len(rs)<=128 and all(isinstance(r,dict) and isinstance(r.get('method'),str) and 0<len(r['method'])<=80 and type(r.get('guided')) is bool and type(r.get('expected')) is int and 0<r['expected']<=manifest['total'] for r in rs) and len({r['method'] for r in rs})==len(rs) and sum(r['expected'] for r in rs)==manifest['total']:
                result['runners']=[{k:r[k] for k in ('method','guided','expected')} for r in rs]
    except (OSError,ValueError,TypeError):pass
    if ident=='meaning-world-1':result['live']=WORLD_SPEC
    try:
        live=spec(obj.get('live')) if isinstance(obj,dict) else {}
        if live:result['live']=live
    except (NameError,TypeError):pass
    return result

def story(job,phase,findings,curve):
    p=job.get('story') or {'title':job['label'],'question':'Araştırmanın amacı henüz tanımlı değil.','experiment':'Paketin belirlediği deney yürütülüyor.','next':'Raporu değerlendir.'}
    state=job['state']; done=job.get('completed_runs',0); total=job.get('total',0)
    if findings:
        f=findings[-1]; scores=f.get('scores',[])
        info='; '.join(f"{s['label']}: {s['correct']}/{s['total']}" for s in scores)
        if f.get('macro') is not None:info+=(' · ' if info else '')+f"{f['macro_label']}: %{100*f['macro']:.1f}".replace('.',',')
        finding=f"{done}/{total} koşu kaydedildi. Son koşu: {f['method']}. "+(info or 'Sayısal özet bu rapor biçiminde bulunamadı.')
    elif curve:
        v=curve[-1];finding=f"İlk ölçümler: mevcut koşuda {v['correct']}/{v['total']} geliştirme çifti doğru ({v['step']}. adım)."
    else:finding='Henüz ölçülmüş sonuç yok.'
    if state=='complete':
        conclusion='Koşular tamamlandı. Tek bir koşunun puanı genel üstünlük kanıtı değil; yöntemlerin tüm başlangıçlardaki sonuçları karşılaştırılmalı.'
        if findings and len(findings)==done==total and total>0 and all(f.get('macro') is not None for f in findings) and len({f.get('macro_label') for f in findings})==1:
            arms=defaultdict(list)
            for f in findings:arms[f['method']].append(f['macro'])
            if len(arms)>1 and len({len(v) for v in arms.values()})==1:
                means=sorted(((sum(v)/len(v),k) for k,v in arms.items()),reverse=True)
                pct=lambda x:f'%{x*100:.1f}'.replace('.',',')
                finding=f"{done}/{total} koşu tamamlandı. "+findings[0]['macro_label']+': '+ '; '.join(f'{k} {pct(v)}' for v,k in means)+'.'
                conclusion=f"Ortalamalar arasında {100*(means[0][0]-means[-1][0]):.1f} puan fark var. ".replace('.',',',1)+'Bu tek başına kesin üstünlük kanıtı değil; ayrıntılı karşılaştırma gerekli.' 
        nxt=('Rapor ZIP’i Downloads klasöründe. ' if job.get('archive') else 'ZIP çıktısı doğrulanmadı; masaüstündeki günlüğü kontrol et. ')+p['next']
    elif state in ('error','stopped'):
        conclusion='Deney tamamlanmadı. Kısmi sonuçlar kesin bulgu değildir.';nxt='Masaüstündeki günlüğü kontrol et; gerekirse deneyi yeniden başlat.'
    else:
        conclusion='Henüz karar vermiyoruz. '+('Mevcut ölçümler ilk sinyaller; tüm koşular bitmeli.' if findings or curve else 'Önce ilk ölçümü bekliyoruz.')
        nxt='Deney bitince: '+p['next']
    return {**p,'finding':finding,'conclusion':conclusion,'next':nxt}
