"""Hot UI releases. Only presentation files, no executable Python or research data.
A single atomic pointer selects an immutable, complete release. Existing tabs
keep their own pinned assets until reloaded. Backend releases have separate namespaces.
"""
import hashlib, io, json, os, re, shutil, stat, tempfile, zipfile
from pathlib import Path
from html.parser import HTMLParser

MAX_ZIP=4*1024*1024
MAX_RAW=8*1024*1024
UI_FILES=frozenset(('index.html','mobile.html','style.css','dashboard.js','desktop.js','navigation.js','discovery.js','grow.js','links.js','collect.js','mobile.js','mobile-icon.png','github.js'))
ASSETS=UI_FILES-{'index.html','mobile.html'}
RELEASE=re.compile(r'r[1-9][0-9]*-[0-9a-f]{16}')
HEADERS={'Cache-Control':'no-store','X-Content-Type-Options':'nosniff'}
class Markup(HTMLParser):
    def __init__(self,s):
        super().__init__();self.ids=set();self.refs=[];self.feed(s);self.close()
    def handle_starttag(self,tag,attrs):
        a=dict(attrs)
        if 'id' in a:
            if a['id'] in self.ids:raise ValueError('Tekrarlanan HTML kimliği: '+a['id'])
            self.ids.add(a['id'])
        if tag=='script' and a.get('src'):self.refs.append(a['src'])
        if tag=='link' and a.get('rel') in ('stylesheet','apple-touch-icon'):self.refs.append(a.get('href',''))

def validate_html(name,raw,baseline):
    text=raw.decode('utf-8');html=Markup(text);old=Markup(baseline.decode('utf-8'))
    if not re.search(r'<head(?:\s[^>]*)?>',text,re.I):raise ValueError('HTML head bölümü gerekli.')
    # API-compatible drop-in UI: retain required DOM hooks and existing local assets.
    if not old.ids.issubset(html.ids):raise ValueError('Eksik arayüz kimlikleri: '+', '.join(sorted(old.ids-html.ids)))
    def normalize(ref):
        val=ref.split('?',1)[0]
        if name=='index.html':
            if not val.startswith('/static/'):raise ValueError('Yalnızca yerel UI varlıkları destekleniyor.')
            val=val[len('/static/'):]
        elif val=='icon.png':val='mobile-icon.png'
        if val not in ASSETS:raise ValueError('Geçersiz arayüz varlığı: '+val)
        return val
    if not set(map(normalize,old.refs)).issubset(set(map(normalize,html.refs))):raise ValueError('Eksik arayüz varlıkları.')

class Frontend:
    def __init__(self,root,backend):
        self.root=Path(root);self.backend=backend;self.store=self.root/'.frontend-releases'/backend
    def _safe_store(self):
        for p in (self.root/'.frontend-releases',self.store):
            if p.is_symlink() or (p.exists() and not p.is_dir()):raise ValueError('Geçersiz UI sürüm dizini.')
        self.store.mkdir(parents=True,exist_ok=True)
    def _valid(self,release):
        if release=='bundled':return True
        if not isinstance(release,str) or not RELEASE.fullmatch(release):return False
        p=self.store/release
        return not p.is_symlink() and p.is_dir() and all((p/f).is_file() and not (p/f).is_symlink() for f in UI_FILES)
    def state(self):
        try:
            p=self.store/'active.json'
            if p.is_symlink():raise ValueError('Geçersiz UI işaretçisi.')
            s=json.loads(p.read_text())
            if not isinstance(s,dict) or not self._valid(s.get('current')):raise ValueError('Geçersiz UI sürümü.')
            previous=s.get('previous')
            return {'current':s['current'],'previous':previous if self._valid(previous) else None}
        except FileNotFoundError:return {'current':'bundled','previous':None}
        except (OSError,ValueError,TypeError):return {'current':'bundled','previous':None,'warning':'UI işaretçisi okunamadı; paket arayüzü kullanılıyor.'}
    def info(self):
        s=self.state();current=s['current'];revision=1 if current=='bundled' else int(current.split('-',1)[0][1:]);return {'release':current,'version':str(revision),'backend':self.backend,'can_rollback':s['previous'] is not None,'warning':s.get('warning','')}
    def _publish(self,current,previous):
        fd,tmp=tempfile.mkstemp(prefix='.active-',dir=self.store)
        try:
            with os.fdopen(fd,'w') as f:json.dump({'current':current,'previous':previous},f);f.flush();os.fsync(f.fileno())
            os.replace(tmp,self.store/'active.json')
        finally:Path(tmp).unlink(missing_ok=True)
    def asset(self,release,name):
        if name not in ASSETS or not self._valid(release):raise ValueError('UI varlığı bulunamadı.')
        return (self.root/'web' if release=='bundled' else self.store/release)/name
    def page(self,mobile=False,bundled=False):
        release='bundled' if bundled else self.state()['current'];folder=self.root/'web' if release=='bundled' else self.store/release
        name='mobile.html' if mobile else 'index.html';html=(folder/name).read_text(encoding='utf-8')
        # Pin each document to its release; use relative mobile paths so the LAN token is retained.
        prefix=('ui/' if mobile else '/ui/')+release+'/'
        def pin(m):
            attr,quote,ref,unquoted=m.groups();ref=ref if quote else unquoted;quote=quote or '"';base=ref.split('?',1)[0]
            if not mobile and base.startswith('/static/'):base=base[len('/static/'):]
            if mobile and base=='icon.png':base='mobile-icon.png'
            return attr+quote+prefix+base+quote if base in ASSETS else m.group(0)
        html=re.sub(r'''(?<![\w-])((?:src|href)\s*=\s*)(?:(['"])([^'"\s]+)\2|([^\s>"']+))''',pin,html,flags=re.I)
        return re.sub(r'<head(?:\s[^>]*)?>',lambda m:m.group(0)+'<meta name="orman-ui-release" content="'+release+'">',html,count=1,flags=re.I)
    def install(self,raw):
        if len(raw)>MAX_ZIP:raise ValueError('UI ZIP çok büyük.')
        files={};size=0
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            if len(z.infolist())>40:raise ValueError('Çok fazla UI dosyası.')
            for i in z.infolist():
                n=i.filename
                if i.is_dir():
                    if n!='web/':raise ValueError('UI ZIP yalnızca web/ içerebilir.')
                    continue
                if stat.S_IFMT(i.external_attr>>16) not in (0,stat.S_IFREG):raise ValueError('Bağlantı veya özel dosya yasak.')
                if n!='frontend.json' and (not n.startswith('web/') or n[4:] not in UI_FILES):raise ValueError('UI ZIP içinde backend/veri veya bilinmeyen dosya: '+n)
                if n in files:raise ValueError('Tekrarlanan UI dosyası: '+n)
                size+=i.file_size
                if size>MAX_RAW:raise ValueError('Açılmış UI paketi çok büyük.')
                files[n]=z.read(i)
        if set(files)!={'frontend.json',*('web/'+n for n in UI_FILES)}:raise ValueError('Tam arayüz paketi gerekli.')
        m=json.loads(files.pop('frontend.json'))
        if not isinstance(m,dict) or m.get('kind')!='orman-frontend' or m.get('api')!=1 or m.get('backend')!=self.backend:raise ValueError('Bu UI paketi mevcut backend ile uyumlu değil.')
        v=m.get('revision')
        if type(v) is not int or not 1<v<=999999999 or v<=int(self.info()['version']):raise ValueError('Daha yeni UI sürümü gerekli.')
        hashes={n:hashlib.sha256(b).hexdigest() for n,b in files.items()}
        if hashes!=m.get('sha256'):raise ValueError('UI bütünlük kontrolü başarısız.')
        for n,b in files.items():
            if not b:raise ValueError('Boş UI dosyası: '+n)
            if n.endswith('.html'):validate_html(n[4:],b,(self.root/n).read_bytes())
            elif n.endswith(('.css','.js')):b.decode('utf-8')
            elif not b.startswith(b'\x89PNG\r\n\x1a\n'):raise ValueError('Geçersiz PNG.')
        release='r'+str(v)+'-'+hashlib.sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest()[:16]
        self._safe_store();current=self.state()['current'];dest=self.store/release
        stage=Path(tempfile.mkdtemp(prefix='.stage-',dir=self.store))
        try:
            for n,b in files.items():
                with (stage/n[4:]).open('wb') as f:f.write(b);f.flush();os.fsync(f.fileno())
            if dest.exists():
                if not self._valid(release) or any((dest/n[4:]).read_bytes()!=b for n,b in files.items()):raise ValueError('UI sürüm yolu çakışıyor.')
            else:os.replace(stage,dest)
            self._publish(release,current)
        finally:shutil.rmtree(stage,ignore_errors=True)
        return self.info()
    def rollback(self):
        self._safe_store();s=self.state()
        if not s['previous']:raise ValueError('Geri dönülebilecek UI sürümü yok.')
        self._publish(s['previous'],s['current']);return self.info()

def pack(root,backend,revision,output):
    files={'web/'+n:(Path(root)/'web'/n).read_bytes() for n in sorted(UI_FILES)}
    manifest={'kind':'orman-frontend','api':1,'backend':backend,'revision':revision,'sha256':{n:hashlib.sha256(b).hexdigest() for n,b in files.items()}}
    with zipfile.ZipFile(output,'w',zipfile.ZIP_DEFLATED) as z:
        z.writestr('frontend.json',json.dumps(manifest,indent=2));
        for n,b in files.items():z.writestr(n,b)

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('backend');p.add_argument('revision',type=int);p.add_argument('output');p.add_argument('--root',type=Path,default=Path(__file__).resolve().parent);a=p.parse_args();pack(a.root,a.backend,a.revision,a.output)
