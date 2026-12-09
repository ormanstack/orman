"""Explicit public research archive. Never enumerate personal data stores.
Remote objects are immutable, content-addressed and verified before cleanup.
"""
import base64, gzip, hashlib, json, os, re, shutil, tempfile, urllib.request, urllib.error, io, zipfile
from pathlib import Path
from urllib.parse import quote, urlencode
import lab_packages
import discovery

CHUNK=8*1024*1024
REPO=re.compile(r'[A-Za-z0-9][A-Za-z0-9-]{0,38}/[A-Za-z0-9_.-]{1,100}\Z')
HEX=re.compile(r'[0-9a-f]{64}\Z')
RUN=re.compile(r'[0-9a-f]{32}\Z')
LOG=re.compile(r'[0-9a-f]{32}\.log\Z')

def digest(b):return hashlib.sha256(b).hexdigest()
def jsonbytes(x):return (json.dumps(x,ensure_ascii=False,indent=2,sort_keys=True)+'\n').encode()
def atomic(path,raw):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(dir=path.parent,prefix='.offload-')
    try:
        with os.fdopen(fd,'wb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
        os.replace(tmp,path)
    finally:Path(tmp).unlink(missing_ok=True)
def read_json(path,default):
    try:return json.loads(path.read_text())
    except FileNotFoundError:return default

def config(data):return read_json(Path(data)/'github-private.json',{})
def public_config(data):
    c=config(data);return {'repo':c.get('repo',''),'configured':bool(c.get('token'))}
def save_config(data,body):
    repo=str(body.get('repo','')).strip();token=body.get('token','')
    if not REPO.fullmatch(repo) or repo.split('/')[1] in ('.','..'):raise ValueError('Repo biçimi: hesap/repo')
    old=config(data)
    if not token and old.get('repo')==repo:token=old.get('token','')
    if not isinstance(token,str) or not 15<=len(token)<=512 or any(c.isspace() for c in token):raise ValueError('Geçerli GitHub token gerekli.')
    atomic(Path(data)/'github-private.json',jsonbytes({'repo':repo,'token':token}))
    return public_config(data)

class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self,*args,**kwargs):return None
class GitHub:
    def __init__(self,c):
        self.repo=c.get('repo','');self.token=c.get('token','')
        if not REPO.fullmatch(self.repo) or not self.token:raise ValueError('Settings bölümünde GitHub bağlantısını kaydet.')
        self.opener=urllib.request.build_opener(NoRedirect());self.base='/repos/'+self.repo
        meta=self.call(self.base)
        if meta.get('private') or meta.get('visibility')!='public':raise ValueError('Public araştırma reposu gerekli.')
        self.branch=meta['default_branch']
        if not self.branch:raise ValueError('Repo README ile başlatılmış olmalı.')
        self.call(self.base+'/branches/'+quote(self.branch,safe=''))
    def call(self,path,method='GET',body=None,raw=False,missing=False):
        headers={'Authorization':'Bearer '+self.token,'Accept':'application/vnd.github.raw+json' if raw else 'application/vnd.github+json','X-GitHub-Api-Version':'2022-11-28','User-Agent':'Orman-Research-Offload'}
        if body is not None:headers['Content-Type']='application/json'
        request=urllib.request.Request('https://api.github.com'+path,data=None if body is None else jsonbytes(body),headers=headers,method=method)
        try:
            with self.opener.open(request,timeout=90) as r:
                b=r.read(40*1024*1024+1)
                if len(b)>40*1024*1024:raise ValueError('GitHub yanıtı çok büyük.')
                return b if raw else json.loads(b)
        except urllib.error.HTTPError as e:
            if missing and e.code==404:return None
            raise ValueError(f'GitHub HTTP {e.code}. Repo, token izinleri, kota ve branch korumasını kontrol et.') from None
        except urllib.error.URLError:raise ValueError('GitHub bağlantısı kurulamadı.') from None
    def batch_transport(self,stop):
        from git_batch import BatchGit
        return BatchGit(self,stop)
    def path(self,name):return self.base+'/contents/'+quote(name,safe='/')
    def get(self,name):return self.call(self.path(name)+'?'+urlencode({'ref':self.branch}),raw=True,missing=True)
    def put(self,name,b):
        old=self.get(name)
        if old is None:
            self.call(self.path(name),'PUT',{'message':'Archive research: '+name[-120:],'content':base64.b64encode(b).decode(),'branch':self.branch})
        elif old!=b:raise ValueError('Uzak arşiv yolu farklı içerik taşıyor; üzerine yazılmadı.')
        if self.get(name)!=b:raise ValueError('GitHub içerik doğrulaması başarısız; yerel dosya korundu.')

    def update_readme(self,old,new):
        # Contents API updates require the previous Git blob SHA. A concurrent
        # edit must fail rather than silently overwrite a manually edited file.
        if old==new:return
        if self.get('README.md')!=old:raise ValueError('README uzakta değişti; yeniden dene.')
        body={'message':'Update Orman public research overview','content':base64.b64encode(new).decode(),'branch':self.branch}
        if old is not None:body['sha']=hashlib.sha1(b'blob '+str(len(old)).encode()+b'\0'+old).hexdigest()
        self.call(self.path('README.md'),'PUT',body)
        if self.get('README.md')!=new:raise ValueError('README uzak doğrulaması başarısız.')

def index(data):return read_json(Path(data)/'github-archive-index.json',{})
def safe(data,rel):
    p=Path(data)/rel
    if any(x.is_symlink() for x in (p,*p.parents) if x!=Path(data).parent):raise ValueError('Sembolik bağlantı arşivlenemez.')
    if not p.resolve().is_relative_to(Path(data).resolve()):raise ValueError('Geçersiz araştırma yolu.')
    return p

# The real-Collect pilot must never be included as raw data. Additional
# private-content reviews are required for arbitrary imported experiments.
PRIVATE_NAME=re.compile(r'(living[-_]turkish[-_]night|gercek[-_]turkce(?:ye)?[-_]|collect|pool|brain|personal|private)',re.I)
def private_report_runs(data):
    return {p.parent.name for p in (Path(data)/'lab-reports').glob('*/*') if PRIVATE_NAME.search(p.name)}

def public_discoveries(root,data,excluded=None):
    return [x for x in discovery.load(root,data,excluded) if x.get('status')=='measured' or (x.get('status')=='report' and not PRIVATE_NAME.search(str(x.get('source',''))))]

def valid_report_zip(p):
    return p.name.endswith('.zip') and bool(lab_packages.REPORT.fullmatch(p.name[:-4]))

def check_report_zip(raw,filename,token):
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        names=z.namelist()
        if len(names)!=len(set(names)) or set(names) not in ({filename[:-4]}, {filename[:-4],'live-observations.json'}):
            raise ValueError('Rapor ZIP içeriği beklenen biçimde değil; yerelde korundu.')
        for n in names:
            with z.open(n) as f:
                check_secrets(f.read(),token)

def check_secrets(raw,token=''):
    if (token and token.encode() in raw) or re.search(rb'github_pat_[A-Za-z0-9_]{20,}|gh[pousr]_[A-Za-z0-9]{20,}|-----BEGIN (?:[A-Z]+ )?PRIVATE KEY-----',raw):
        raise ValueError('Olası erişim anahtarı bulundu; dosya yayınlanmadı.')

def candidates(root,data,*,active_job=None):
    data=Path(data);out=[];private_runs=private_report_runs(data);active_job=active_job or {}
    active_path=Path(active_job['report']) if active_job.get('report') else None
    if active_path:private_runs.add(active_path.parent.name)
    for p in sorted((data/'lab-packages').glob('pkg-*')):
        if p.name==active_job.get('kind') or not lab_packages.KEY.fullmatch(p.name) or p.is_symlink():continue
        try:
            m,src=lab_packages.load(data,p.name)
            if PRIVATE_NAME.search(m['id']) or PRIVATE_NAME.search(m['report']):continue
            f=safe(data,f'lab-packages/{p.name}/package.zip')
            out.append({'id':f'lab-packages/{p.name}/package.zip','kind':'package','name':m['label'],'size':f.stat().st_size,'group':Path(m['report']).stem,'default':True})
        except (ValueError,OSError):continue
    for p in sorted((data/'lab-reports').glob('*/*.json')):
        if p.parent.name in private_runs or not RUN.fullmatch(p.parent.name) or not lab_packages.REPORT.fullmatch(p.name) or p.is_symlink() or p.parent.is_symlink():continue
        out.append({'id':p.relative_to(data).as_posix(),'kind':'report','name':p.name,'size':p.stat().st_size,'group':p.stem,'default':True})
    for p in sorted((data/'lab-reports').glob('*/*.json.zip')):
        if p.parent.name in private_runs or not RUN.fullmatch(p.parent.name) or not valid_report_zip(p) or p.is_symlink() or p.parent.is_symlink() or not p.is_file():continue
        out.append({'id':p.relative_to(data).as_posix(),'kind':'report_zip','name':p.name,'size':p.stat().st_size,'group':Path(p.name[:-4]).stem,'default':True})
    for p in sorted((data/'lab-logs').glob('*.log')):
        if LOG.fullmatch(p.name) and p.stem not in private_runs and p.is_file() and not p.is_symlink():out.append({'id':p.relative_to(data).as_posix(),'kind':'log','name':p.name,'size':p.stat().st_size,'group':p.stem,'default':False})
    measured=public_discoveries(root,data,active_path)
    b=jsonbytes(measured)
    out.append({'id':'discoveries-public','kind':'discoveries','name':'Discoveries (ölçülmüş bulgular ve rapor kayıtları)','size':len(b),'group':'discoveries','default':True})
    return out

def snapshot(root,data,item,excluded=None):
    if item['kind']=='discoveries':return jsonbytes(public_discoveries(root,data,excluded)),None
    p=safe(data,item['id']);raw=p.read_bytes();summary=None
    if item['kind']=='package':
        m,_=lab_packages.load(data,p.parent.name);summary=m
    if item['kind']=='report':
        try:
            obj=json.loads(raw)
            if isinstance(obj,dict):summary={k:obj[k] for k in ('display_name','experiment','version','state','config','summary','elapsed_seconds') if k in obj};summary['run_count']=len(obj.get('runs',[])) if isinstance(obj.get('runs'),list) else None
        except (ValueError,TypeError):summary={'state':'unreadable','note':'Raw bytes preserved; not a validated result.'}
    return raw,summary

def slug(s):return re.sub(r'[^a-zA-Z0-9_.-]','-',s)[:100].strip('.-') or 'research'
def prefix(item,h):
    if item['kind']=='discoveries':return 'research/discoveries/'+h
    return 'research/experiments/'+slug(item['group'])+'/'+item['kind']+'s/'+h

README=b'''# Orman research archive\n\nExperimental packages, raw measurements and reviewed discoveries. Synthetic research results are not evidence of natural-language competence. Failed and incomplete reports are retained as such. Each archive has a manifest with SHA-256, original filename, compression and ordered parts. Concatenate parts in listed order; gunzip if encoding is gzip. Package ZIPs are original importable Lab bundles. Read summary.json for reported metrics (not independently verified by the uploader). No private Collect, Pool or Brain export is included by this tool.\n'''

FORMAT=b'''# Orman archive formats (v0.9.43)\n\nEach manifest lists the original filename, size, SHA-256, encoding and ordered parts. Read parts in order, verify their individual SHA-256 and concatenate. For identity, the concatenated bytes are the original archive. For gzip, decompress the bytes. For zip-member, open the concatenated ZIP and extract the exact filename listed in the manifest; the ZIP parts may be shared with another archive manifest. Verify the extracted original size and SHA-256 before using it. Older manifests remain readable. A report JSON may be stored only inside its original ZIP; summary.json is a human-readable overview, not a substitute for the original.\n'''

def prepare_archive(root,data,ident,client,*,item=None,prepared=None,compact=False,zip_source=None):
    data=Path(data);item=item if item is not None else next((x for x in candidates(root,data) if x['id']==ident),None)
    if item is None:raise ValueError('Arşiv adayı bulunamadı.')
    raw,summary=prepared if prepared is not None else snapshot(root,data,item);h=digest(raw);base=prefix(item,h)
    token=getattr(client,'token','');check_secrets(raw,token)
    if item['kind']=='package':
        _,package_files=lab_packages._decode(raw)
        for b in package_files.values():check_secrets(b,token)
    if item['kind']=='report_zip':check_report_zip(raw,item['name'],token)
    enc='identity' if item['kind'] in ('package','report_zip') else 'gzip'
    files={'research/README.md':README};parts=[]
    if compact:files['research/FORMAT.md']=FORMAT
    if zip_source is not None:
        zraw,zm=zip_source
        with zipfile.ZipFile(io.BytesIO(zraw)) as z:
            if z.read(Path(ident).name)!=raw:raise ValueError('Rapor ZIP ile aynı değil.')
        enc='zip-member';parts=zm['parts']
    else:
        payload=raw if enc=='identity' else gzip.compress(raw,compresslevel=6,mtime=0)
        for i,start in enumerate(range(0,max(1,len(payload)),CHUNK)):
            b=payload[start:start+CHUNK];name=f'{base}/part-{i+1:04d}'+(('.zip' if enc=='identity' else '.gz') if len(payload)<=CHUNK else '.bin')
            files[name]=b;parts.append({'path':name,'size':len(b),'sha256':digest(b)})
    if summary is not None and len(jsonbytes(summary))<=CHUNK:files[base+'/summary.json']=jsonbytes(summary)
    if item['kind']=='discoveries' and len(raw)<=CHUNK:files[base+'/discoveries.json']=raw
    if item['kind']=='report' and len(raw)<=CHUNK and not compact:files[base+'/report.json']=raw
    if item['kind']=='package':
        for name,b in sorted(package_files.items()):
            if len(b)<=CHUNK:files[base+'/source/'+name]=b
    manifest={'schema':1,'kind':item['kind'],'name':item['name'],'filename':Path(ident).name,'sha256':h,'size':len(raw),'encoding':enc,'parts':parts}
    files[base+'/manifest.json']=jsonbytes(manifest)
    key=digest((client.repo+'\n'+client.branch+'\n'+ident+'\n'+h).encode());record={'key':key,'repo':client.repo,'branch':client.branch,'local_id':ident,'base':base,'manifest':manifest,'summary':summary,'removed':False}
    return record,files,raw

def register_verified(data,record):
    records=index(data);records[record['key']]=record;atomic(Path(data)/'github-archive-index.json',jsonbytes(records))

def offload(root,data,ident,client,remove=False,*,item=None,prepared=None):
    record,files,raw=prepare_archive(root,data,ident,client,item=item,prepared=prepared)
    # Preserve the old single-item interface for compatibility and restoration tests.
    for name,b in files.items():client.put(name,b)
    if fetch_archive(client,record['base'],record['manifest'])!=raw:raise ValueError('Uzak arşiv doğrulanamadı.')
    register_verified(data,record)
    if remove and record['manifest']['kind']!='discoveries':record=clean_verified(data,record,client,verify=False)
    return record

def clean_verified(data,record,client,*,verify=True):
    """Caller holds training lease and ensures no Lab is finalizing."""
    data=Path(data);ident=record['local_id'];m=record['manifest']
    if m['kind']=='discoveries':return record
    if (record['repo'],record['branch'])!=(client.repo,client.branch):raise ValueError('Repo değişti; yerel dosya korundu.')
    if verify:fetch_archive(client,record['base'],m)
    records=index(data);key=record['key']
    if records.get(key)!=record:raise ValueError('Arşiv kaydı değişti; yerel dosya korundu.')
    p=safe(data,ident)
    if digest(p.read_bytes())!=m['sha256']:raise ValueError('Yerel dosya değişti; silinmedi.')
    if m['kind']=='package':
        lab_packages.load(data,p.parent.name)
        if {q.name for q in p.parent.iterdir()}!={'package.zip','source'}:raise ValueError('Paket klasöründe ek dosya var; silinmedi.')
        tomb=p.parent.with_name('.offloaded-'+p.parent.name)
        if tomb.exists():raise ValueError('Önceki temizlik artığı var; silinmedi.')
        os.rename(p.parent,tomb);shutil.rmtree(tomb)
    else:p.unlink()
    record=dict(record,removed=True);records[key]=record;atomic(data/'github-archive-index.json',jsonbytes(records))
    return record

def fetch_archive(client,base,m):
    if client.get(base+'/manifest.json')!=jsonbytes(m):raise ValueError('Arşiv manifesti değişmiş.')
    chunks=[]
    for part in m['parts']:
        b=client.get(part['path'])
        if b is None or len(b)!=part['size'] or digest(b)!=part['sha256']:raise ValueError('Arşiv parçası doğrulanamadı.')
        chunks.append(b)
    payload=b''.join(chunks)
    if m['encoding']=='zip-member':
        with zipfile.ZipFile(io.BytesIO(payload)) as z:raw=z.read(m['filename'])
    elif m['encoding']=='gzip':raw=gzip.decompress(payload)
    elif m['encoding']=='identity':raw=payload
    else:raise ValueError('Bilinmeyen arşiv kodlaması.')
    if len(raw)!=m['size'] or digest(raw)!=m['sha256']:raise ValueError('Arşiv SHA-256 uyuşmuyor.')
    return raw

def restore(data,key,client):
    data=Path(data);records=index(data);r=records.get(key)
    if not r or (r['repo'],r['branch'])!=(client.repo,client.branch):raise ValueError('Arşiv bulunamadı veya repo/branch değişmiş.')
    m=r['manifest'];raw=fetch_archive(client,r['base'],m);ident=r['local_id']
    if m['kind']=='package':
        if ident!='lab-packages/pkg-'+digest(raw)+'/package.zip':raise ValueError('Paket yolu uyuşmuyor.')
        lab_packages.install(data,raw)
    elif m['kind'] in ('report','report_zip','log'):
        p=safe(data,ident)
        valid=(m['kind']=='report' and len(Path(ident).parts)==3 and Path(ident).parts[0]=='lab-reports' and RUN.fullmatch(Path(ident).parts[1]) and lab_packages.REPORT.fullmatch(p.name)) or (m['kind']=='log' and len(Path(ident).parts)==2 and Path(ident).parts[0]=='lab-logs' and LOG.fullmatch(p.name))
        valid=valid or (m['kind']=='report_zip' and len(Path(ident).parts)==3 and Path(ident).parts[0]=='lab-reports' and RUN.fullmatch(Path(ident).parts[1]) and valid_report_zip(p))
        if not valid:raise ValueError('Geçersiz geri yükleme yolu.')
        if p.exists() and p.read_bytes()!=raw:raise ValueError('Yerel dosya farklı; üzerine yazılmadı.')
        if not p.exists():atomic(p,raw)
    else:raise ValueError('Discoveries yerelde zaten korunur.')
    r['removed']=False;atomic(data/'github-archive-index.json',jsonbytes(records));return r
