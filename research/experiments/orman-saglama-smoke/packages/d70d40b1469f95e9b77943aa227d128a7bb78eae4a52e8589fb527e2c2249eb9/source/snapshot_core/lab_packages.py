"""Explicitly imported, trusted Python experiment bundles. Not a sandbox.
The core app never imports bundle modules. Packages live outside the app tree.
"""
import hashlib, io, json, os, re, shutil, stat, tempfile, zipfile
from discovery import package_entries
from pathlib import Path

API=1
MAX_ZIP=16*1024*1024
MAX_EXPANDED=32*1024*1024
# Manifest admission guard, not a training or memory guarantee.
MAX_RUNS=100_000
MAX_STEPS=1_000_000
ID=re.compile(r'[a-z][a-z0-9_-]{0,63}\Z')
KEY=re.compile(r'pkg-[0-9a-f]{64}\Z')
PART=re.compile(r'[A-Za-z0-9_][A-Za-z0-9_.-]{0,119}\Z')
REPORT=re.compile(r'[A-Za-z0-9_][A-Za-z0-9_.-]{0,119}\.json\Z')


def _path(name):
    if not isinstance(name,str) or not name or len(name)>240 or any(not PART.fullmatch(x) for x in name.split('/')):
        raise ValueError('Geçersiz Lab paket yolu.')
    return name


def _manifest(raw):
    m=json.loads(raw)
    if not isinstance(m,dict) or set(m)!={'api','id','label','entrypoint','report','steps','total'}:
        raise ValueError('Lab manifest alanları geçersiz.')
    if type(m['api']) is not int or m['api']!=API:raise ValueError('Uyumsuz Lab API sürümü.')
    if not isinstance(m['id'],str) or not ID.fullmatch(m['id']):raise ValueError('Geçersiz Lab kimliği.')
    if not isinstance(m['label'],str) or not m['label'].strip() or len(m['label'])>100 or any(ord(c)<32 for c in m['label']):raise ValueError('Geçersiz Lab adı.')
    _path(m['entrypoint'])
    if not m['entrypoint'].endswith('.py'):raise ValueError('Python giriş dosyası gerekli.')
    if not isinstance(m['report'],str) or not REPORT.fullmatch(m['report']):raise ValueError('Geçersiz rapor adı.')
    for k,maximum in [('steps',MAX_STEPS),('total',MAX_RUNS)]:
        if type(m[k]) is not int or not 1<=m[k]<=maximum:raise ValueError(f'Geçersiz deney bütçesi: {k} 1–{maximum:,} arasında tam sayı olmalı.')
    return m


def _decode(raw):
    if len(raw)>MAX_ZIP:raise ValueError('Lab ZIP en fazla 16 MB olabilir.')
    files={}; seen=set()
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        entries=z.infolist()
        if len(entries)>256 or sum(e.file_size for e in entries)>MAX_EXPANDED:raise ValueError('Lab ZIP açılmış boyut veya dosya sınırını aşıyor.')
        for e in entries:
            name=e.filename.rstrip('/') if e.is_dir() else e.filename
            _path(name)
            mode=stat.S_IFMT(e.external_attr>>16)
            if mode not in (0,stat.S_IFDIR if e.is_dir() else stat.S_IFREG):raise ValueError('Lab ZIP bağlantı veya özel dosya içeriyor.')
            key=name.casefold()
            if key in seen:raise ValueError('Lab ZIP tekrarlanan yol içeriyor.')
            seen.add(key)
            if e.is_dir():continue
            if Path(name).suffix not in ('.py','.json','.txt','.md'):raise ValueError('Lab ZIP yalnızca Python, JSON ve metin kaynakları içerebilir.')
            files[name]=z.read(e)
    if 'lab.json' not in files:raise ValueError('Lab ZIP kökünde lab.json gerekli.')
    m=_manifest(files['lab.json'])
    if 'discoveries.json' in files:package_entries(files['discoveries.json'])
    if m['entrypoint'] not in files:raise ValueError('Lab giriş dosyası eksik.')
    for name,content in files.items():
        if name.endswith('.py'):compile(content,name,'exec')
        if any('/'.join(name.split('/')[:i]) in files for i in range(1,len(name.split('/')))):raise ValueError('Lab ZIP dosya/dizin çakışması.')
    return m,files


def _root(data):return Path(data)/'lab-packages'

def install(data,raw):
    raw=bytes(raw);m,files=_decode(raw);key='pkg-'+hashlib.sha256(raw).hexdigest()
    root=_root(data);root.mkdir(parents=True,exist_ok=True);target=root/key
    if target.exists():
        load(data,key);return info(key,m)
    stage=Path(tempfile.mkdtemp(prefix='.stage-',dir=root))
    try:
        (stage/'package.zip').write_bytes(raw)
        for name,content in files.items():
            p=stage/'source'/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(content)
        os.rename(stage,target)
    finally:
        if stage.exists():shutil.rmtree(stage)
    return info(key,m)


def load(data,key):
    if not isinstance(key,str) or not KEY.fullmatch(key):raise ValueError('Geçersiz Lab paket kimliği.')
    folder=_root(data)/key
    raw=(folder/'package.zip').read_bytes()
    if 'pkg-'+hashlib.sha256(raw).hexdigest()!=key:raise ValueError('Lab paket hash uyuşmazlığı.')
    m,files=_decode(raw)
    source=folder/'source'
    actual={p.relative_to(source).as_posix() for p in source.rglob('*') if p.is_file()}
    # Ignore Python bytecode? No: run with -B and reject all unexpected files.
    if actual!=set(files) or any(p.is_symlink() for p in source.rglob('*')) or source.is_symlink():raise ValueError('Lab paket kaynakları değişmiş.')
    if any((source/n).read_bytes()!=v for n,v in files.items()):raise ValueError('Lab paket kaynak hash uyuşmazlığı.')
    return m,source


def info(key,m):return {'id':key,'label':m['label'],'steps':m['steps'],'total':m['total'],'imported':True,'package_id':m['id'],'api':m['api'],'sha256':key[4:]}


def catalog(data):
    result=[]
    for p in sorted(_root(data).glob('pkg-*')):
        try:
            if not KEY.fullmatch(p.name) or p.is_symlink():continue
            # Full source verification happens again before Start; no imports here.
            m=_manifest((p/'source'/'lab.json').read_bytes());result.append(info(p.name,m))
        except (OSError,ValueError,TypeError):continue
    return result
