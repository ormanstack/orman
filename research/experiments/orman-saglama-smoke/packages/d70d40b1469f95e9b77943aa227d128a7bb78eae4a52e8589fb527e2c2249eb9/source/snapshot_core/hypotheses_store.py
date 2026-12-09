"""Research hypotheses, deliberately separate from discoveries and training data."""
import hashlib,json,os,tempfile,re
from datetime import datetime,timezone
from research_links import field,url_value
STATES={'candidate','planned','deferred','closed'}

def load(data):
    p=data/'research-hypotheses.json'
    if not p.exists():return []
    rows=json.loads(p.read_text(encoding='utf-8'))
    if not isinstance(rows,list) or any(not isinstance(r,dict) or not isinstance(r.get('id'),str) for r in rows):raise ValueError('Hipotez arşivi okunamadı; korunuyor.')
    return rows

def pending(rows):
    return [r for r in rows if not r.get('review')]

def save(data,rows):
    data.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(dir=data,prefix='.hypotheses-')
    try:
        with os.fdopen(fd,'w',encoding='utf-8') as f:json.dump(rows,f,ensure_ascii=False,indent=2);f.flush();os.fsync(f.fileno())
        os.replace(tmp,data/'research-hypotheses.json')
    finally:
        if os.path.exists(tmp):os.unlink(tmp)

def validate(body):
    if not isinstance(body,dict):raise ValueError('Hipotez nesnesi gerekli.')
    title=field(body,'title',160,True);hypothesis=field(body,'hypothesis',8000,True)
    urls=body.get('sources',[])
    if not isinstance(urls,list) or len(urls)>20 or any(not isinstance(u,str) or len(u)>2048 for u in urls):raise ValueError('Geçersiz kaynak listesi.')
    sources=list(dict.fromkeys(url_value(u.strip()) for u in urls))
    status=body.get('status','candidate')
    if not isinstance(status,str) or status not in STATES:raise ValueError('Geçersiz hipotez durumu.')
    return dict(title=title,hypothesis=hypothesis,sources=sources,experiment=field(body,'experiment',8000),falsification=field(body,'falsification',4000),status=status)

def mutate(data,body):
    if not isinstance(body,dict):raise ValueError('Hipotez nesnesi gerekli.')
    rows=load(data);action=body.get('action','create');stamp=datetime.now(timezone.utc).isoformat(timespec='seconds')
    if action in ('create','import'):
        items=body.get('entries') if action=='import' else [body]
        if not isinstance(items,list) or len(items)>100 or (action=='create' and not items):raise ValueError('En fazla 100 hipotez gerekli.')
        items=[validate(x) for x in items];seen={r['id'] for r in rows};count=0
        for item in items:
            ident=hashlib.sha256(json.dumps([item['title'].casefold(),item['hypothesis'],sorted(item['sources'])],ensure_ascii=False).encode()).hexdigest()[:32]
            if ident in seen:continue
            rows.append(dict(item,id=ident,created=stamp,updated=stamp,revision=1));seen.add(ident);count+=1
        if len(rows)>5000:raise ValueError('Hipotez sınırı aşıldı.')
        if count:save(data,rows)
        return {'entries':pending(rows),'count':count,'skipped':len(items)-count}
    if action=='delete':
        for i,r in enumerate(rows):
            if not r.get('review') and r['id']==body.get('id') and r.get('revision')==body.get('revision'):
                rows.pop(i);save(data,rows);return {'entries':pending(rows),'count':1}
        raise ValueError('Hipotez değişmiş veya bulunamadı. Yenile.')
    if action!='update':raise ValueError('Geçersiz işlem.')
    item=validate(body)
    for i,r in enumerate(rows):
        if not r.get('review') and r['id']==body.get('id') and r.get('revision')==body.get('revision'):
            rows[i]=dict(r,**item,updated=stamp,revision=r['revision']+1);save(data,rows);return {'entries':pending(rows),'count':1}
    raise ValueError('Hipotez değişmiş veya bulunamadı. Yenile.')


def parse_text(raw):
    """Accept UTF-8 JSON in .txt, legacy .json, or a single JSON code fence."""
    try:
        value=raw.decode('utf-8-sig').strip()
        fence=re.fullmatch(r'```(?:json)?[ \t]*\r?\n(.*?)\r?\n```',value,flags=re.S|re.I)
        if fence:value=fence.group(1)
        obj=json.loads(value)
    except (UnicodeError,ValueError,RecursionError):raise ValueError('TXT içinde geçerli JSON gerekli. AI’dan yalnızca istenen biçimi iste.') from None
    if isinstance(obj,dict):
        if obj.get('schema','orman-hypotheses-v1')!='orman-hypotheses-v1':raise ValueError('Geçersiz hipotez dosya şeması.')
        items=obj.get('entries')
    else:items=obj
    if not isinstance(items,list) or len(items)>100:raise ValueError('0–100 hipotez içeren entries listesi gerekli.')
    # Imports are research candidates, never approved discoveries. Preserve old archive on failure.
    return [dict(validate(x),status='candidate') for x in items]


def export_text(data):
    rows=pending(load(data))
    prompt=("ORMAN · Araştırma notları değerlendirme arşivi\n\n"
            "Bunlar kaynak özetleri, olası faydalar, teknik fikirler veya hipotezlerdir; kanıtlanmış Orman bulguları değildir. "
            "Her kaydı mevcut araştırmamızla karşılaştır: somut katkı, daha önce incelenmiş konu, doğrulanmamış iddia, "
            "uygulanabilir bileşen veya deney adayı, sonraya bırakılacak ya da ilgisiz kaynak. "
            "Gerekirse birincil kaynağı kontrol et, erişemediğini belirt. Her not için kısa gerekçeli öneri ver. "
            "Her değerlendirme için id ve revision değerini aynen koru. Yalnız JSON ver: {\"schema\":\"orman-library-review-v1\",\"entries\":[{\"id\":\"kaynak kimliği\",\"revision\":1,\"decision\":\"keep|defer|archive\",\"area\":\"araştırma alanı\",\"priority\":\"high|normal|low\",\"assessment\":\"Orman açısından gerekçe, sınırlama ve doğrulama durumu\",\"next_step\":\"uygulanabilir sonraki adım\"}]}. keep: Library, defer: Library düşük/ertelenmiş öncelik, archive: kapsam dışı arşiv. Kaynakları doğrulamadıysan açıkça yaz. Bu notlar bilimsel kanıt değildir. Dosya kullanıcı tarafından import edilene kadar hiçbir kayıt değişmez.\n\nARAŞTIRMA NOTLARI (JSON):\n")
    return prompt+json.dumps({'schema':'orman-hypotheses-review-v1','entries':rows},ensure_ascii=False,indent=2)+'\n'


REVIEW_SCHEMA='orman-library-review-v1'

def apply_review(data,raw):
    """One atomic write for movement + original note + review. Reject whole invalid batch."""
    try:obj=json.loads(raw.decode('utf-8-sig'))
    except (ValueError,UnicodeError,RecursionError):raise ValueError('Geçerli değerlendirme JSON/TXT dosyası gerekli.') from None
    if not isinstance(obj,dict) or obj.get('schema')!=REVIEW_SCHEMA:raise ValueError('Değerlendirme dosyası şeması geçersiz.')
    items=obj.get('entries')
    if not isinstance(items,list) or not 1<=len(items)<=5000:raise ValueError('1–5000 değerlendirme gerekli.')
    rows=load(data);index={r['id']:r for r in rows};seen=set();changes=[];skipped=0
    stamp=datetime.now(timezone.utc).isoformat(timespec='seconds')
    for item in items:
        if not isinstance(item,dict):raise ValueError('Geçersiz değerlendirme.')
        ident=item.get('id');rev=item.get('revision');decision=item.get('decision');priority=item.get('priority')
        if not isinstance(ident,str) or ident in seen or type(rev) is not int or rev<1 or not isinstance(decision,str) or decision not in ('keep','defer','archive') or not isinstance(priority,str) or priority not in ('high','normal','low'):raise ValueError('Geçersiz kimlik, karar veya öncelik.')
        seen.add(ident)
        review=dict(decision=decision,priority=priority,area=field(item,'area',160,True),assessment=field(item,'assessment',12000,True),next_step=field(item,'next_step',8000),source_revision=rev)
        r=index.get(ident)
        if r is None:raise ValueError('Hipo kaydı bulunamadı: '+ident)
        old=r.get('review')
        if old and all(old.get(k)==v for k,v in review.items()):skipped+=1;continue
        if old or r.get('revision')!=rev:raise ValueError('Hipo kaydı değişmiş; yeniden export et: '+r['title'])
        changes.append((r,dict(review,reviewed_at=stamp)))
    for r,review in changes:r.update(review=review,revision=r['revision']+1,updated=stamp)
    if changes:save(data,rows)
    return {'entries':pending(rows),'count':len(changes),'skipped':skipped,'library':sum(x[1]['decision']!='archive' for x in changes),'archived':sum(x[1]['decision']=='archive' for x in changes)}

def library(data):
    return [r for r in load(data) if r.get('review')]

def restore_review(data,ident,revision):
    rows=load(data)
    for r in rows:
        if r['id']==ident and r.get('review') and type(revision) is int and r.get('revision')==revision:
            r.setdefault('review_history',[]).append(r.pop('review'));r['revision']+=1;r['updated']=datetime.now(timezone.utc).isoformat(timespec='seconds');save(data,rows);return {'entries':[x for x in rows if x.get('review')]}
    raise ValueError('Kayıt değişmiş veya bulunamadı; yenile.')

def library_export(data):
    return ('ORMAN · Library — Değerlendirilmiş kaynaklar ve araştırma fikirleri. Bunlar Discoveries kanıtı değildir. Arşivlenen kapsam dışı kayıtlar dahil değildir. Lab tasarımında kaynakları ve güncel bulguları ayrıca denetle.\n\n'+json.dumps({'schema':'orman-library-v1','entries':[r for r in library(data) if r['review']['decision']!='archive']},ensure_ascii=False,indent=2)+'\n')
