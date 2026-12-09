"""Persistent reviewed findings, notes, and immutable report references."""
import hashlib, json, os, re, tempfile, uuid
from pathlib import Path
from datetime import datetime, timezone

FIELDS=(('title',160),('experiment',160),('summary',2000),('evidence',2000),('limitation',1500),('source',300))
PLAIN_FIELDS=(('eli5_title',160),('eli5_summary',1200),('eli5_next',600))

def package_entries(raw):
    """Optional discoveries.json: reviewed findings from earlier experiments, never executable."""
    entries=json.loads(raw)
    if not isinstance(entries,list) or len(entries)>500:raise ValueError('Geçersiz keşif paketi.')
    ids=set();out=[]
    for x in entries:
        if not isinstance(x,dict):raise ValueError('Geçersiz keşif kaydı.')
        ident=x.get('id');status=x.get('status')
        if not isinstance(ident,str) or not re.fullmatch(r'[a-zA-Z0-9_-]{1,100}',ident) or ident in ids or ident.startswith(('note-','report-')) or status not in ('measured','note'):raise ValueError('Geçersiz keşif kimliği veya türü.')
        y={'id':ident,'status':status}
        for key,limit in FIELDS:
            v=x.get(key,'')
            if not isinstance(v,str) or len(v)>limit:raise ValueError('Geçersiz keşif alanı.')
            y[key]=v.strip()
        if not y['title'] or not y['summary'] or (status=='measured' and not all(y[k] for k in ('evidence','limitation','source'))):raise ValueError('Ölçülmüş bulgu için kanıt, sınır ve kaynak gerekli.')
        for key,limit in PLAIN_FIELDS:
            if key in x:
                v=x[key]
                if not isinstance(v,str) or len(v)>limit:raise ValueError('Geçersiz sade anlatım alanı.')
                y[key]=v.strip()
        if 'sha256' in x:
            if not isinstance(x['sha256'],str) or not re.fullmatch(r'[a-f0-9]{64}',x['sha256']):raise ValueError('Geçersiz rapor özeti.')
            y['sha256']=x['sha256']
        if 'report_sha256' in x:
            if not isinstance(x['report_sha256'],str) or not re.fullmatch(r'[a-f0-9]{64}',x['report_sha256']):raise ValueError('Geçersiz ham rapor özeti.')
            y['report_sha256']=x['report_sha256']
        if 'research_area' in x:
            if x['research_area'] not in ('learning','transfer','curiosity','verification','retention','uncertainty','integration','audit'):raise ValueError('Geçersiz araştırma alanı.')
            y['research_area']=x['research_area']
        if 'research_kind' in x:
            if x['research_kind'] not in ('yeni','derinleştirme','doğrulama'):raise ValueError('Geçersiz araştırma türü.')
            y['research_kind']=x['research_kind']
        ids.add(ident);out.append(y)
    return out

def report_entries(data,known,excluded=None):
    """Index completed local JSONs without claiming a scientific conclusion."""
    root=data/'lab-reports';out=[]
    for p in sorted(root.glob('*/*.json')):
        if p.is_symlink() or p.parent.is_symlink() or p==excluded:continue
        relative=p.relative_to(data).as_posix()
        if relative in known:continue
        try:
            raw=p.read_bytes();obj=json.loads(raw)
            if not isinstance(obj,dict) or obj.get('state')!='complete':continue
            runs=obj.get('runs');runs=runs if isinstance(runs,list) else []
            done=sum(isinstance(r,dict) and r.get('status','complete')=='complete' for r in runs)
            failed=sum(isinstance(r,dict) and r.get('status','complete')!='complete' for r in runs)
            title=obj.get('display_name') or p.stem
            if not isinstance(title,str):title=p.stem
            digest=hashlib.sha256(raw).hexdigest()
            evidence=f'{done} tamamlanan, {failed} başarısız/diğer koşu kaydı.' if runs else 'Tamamlandı olarak işaretlenen JSON raporu.'
            out.append(dict(id='report-'+hashlib.sha256(relative.encode()).hexdigest(),status='report',title=title[:160],experiment=title[:160],summary='Ham araştırma raporu arşivlendi. Bilimsel değerlendirme ayrı bir bulgu olarak eklenir.',evidence=evidence,limitation='Otomatik kayıt; başarı, genelleme veya hipotez doğrulaması anlamına gelmez.',source=relative,sha256=digest,date=datetime.fromtimestamp(p.stat().st_mtime,timezone.utc).isoformat()))
        except (OSError,ValueError,TypeError,RecursionError):continue
    return out

def load(root,data,excluded=None,extra=()):
    root,data=Path(root),Path(data)
    seeds=json.loads((root/'web/findings-seed.json').read_text(encoding='utf-8'))
    path=data/'discoveries.json'
    if path.exists():
        entries=json.loads(path.read_text(encoding='utf-8'))
        if not isinstance(entries,list) or any(not isinstance(x,dict) or not isinstance(x.get('id'),str) for x in entries):raise ValueError('Keşif defteri okunamadı; mevcut dosya korunuyor.')
    else:entries=[]
    known={x['id'] for x in entries};additions=[]
    for x in [*seeds,*extra,*report_entries(data,{x.get('source') for x in entries if x.get('status')=='report'},excluded)]:
        if x['id'] not in known: additions.append(x);known.add(x['id'])
    if additions:
        entries=entries+additions;save(data,entries)
    return entries

def save(data,entries):
    data.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(dir=data,prefix='.discoveries-')
    try:
        with os.fdopen(fd,'w',encoding='utf-8') as f:json.dump(entries,f,ensure_ascii=False,indent=2);f.flush();os.fsync(f.fileno())
        os.replace(tmp,data/'discoveries.json')
    finally:Path(tmp).unlink(missing_ok=True)

def add(root,data,body,excluded=None):
    entry={}
    for key,limit in FIELDS:
        value=body.get(key,'')
        if not isinstance(value,str) or len(value)>limit:raise ValueError('Not alanı geçersiz veya çok uzun.')
        entry[key]=value.strip()
    if not entry['title'] or not entry['summary']:raise ValueError('Başlık ve açıklama gerekli.')
    entry.update(id='note-'+uuid.uuid4().hex,status='note',date=datetime.now(timezone.utc).isoformat())
    entries=load(root,data,excluded);entries.append(entry);save(data,entries)
    return entries


def present(root, entries):
    """Read-only presentation: no migration or replacement of original records."""
    path=Path(root)/'web/discovery-plain.json'
    plain=json.loads(path.read_text(encoding='utf-8')) if path.exists() else {}
    out=[]
    for entry in entries:
        x=dict(entry)
        if x.get('status')=='measured':
            simple=plain.get(x.get('id'),{})
            for key in ('title','summary'):
                if not x.get('eli5_'+key) and simple.get(key):x['eli5_'+key]=simple[key]
        out.append(x)
    return out
