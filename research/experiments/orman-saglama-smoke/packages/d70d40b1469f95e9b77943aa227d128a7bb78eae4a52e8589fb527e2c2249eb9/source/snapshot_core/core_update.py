"""Trusted local source ZIP updater. Never replaces the virtualenv or research data."""
import ast, fcntl, io, json, os, re, shutil, socket, stat, subprocess, sys, tempfile, time, urllib.request, zipfile
from pathlib import Path, PurePosixPath

MAX_ZIP=16*1024*1024
MAX_RAW=32*1024*1024
REQUIRED={'app.py','paths.py','orman.command','orman_cli.py','requirements.txt','core_update.py','web/index.html','web/desktop.js','web/dashboard.js','web/style.css','web/mobile.html','lab_jobs.py','lab_packages.py','lab_eli5.py','lab_live.py','research_story.py','training_lock.py','keep_awake.py','mobile.py','mobile_monitor.py','web/mobile-icon.png','collect_store.py','web/collect.js'}

def version(value):
    if not isinstance(value,str) or not re.fullmatch(r'\d+\.\d+\.\d+',value):raise ValueError('Geçersiz sürüm.')
    return tuple(map(int,value.split('.')))

def source_version(raw):
    for node in ast.parse(raw).body:
        if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='VERSION' for t in node.targets):
            v=ast.literal_eval(node.value);version(v);return v
    raise ValueError('Paket sürümü bulunamadı.')

def allowed(name):
    p=PurePosixPath(name)
    if any(not re.fullmatch(r'[A-Za-z0-9_][A-Za-z0-9_.-]*',x) or x in ('.','..','__pycache__') for x in p.parts):return False
    if len(p.parts)==1:return p.suffix=='.py' or name in ('orman.command','requirements.txt','README.md')
    return p.parts[0] in ('web','tests') and p.suffix in ('.py','.js','.html','.css','.png','.svg','.ico','.json','.md','.txt')

def target(root,name):
    p=root/name
    for part in [p,*p.parents]:
        if part==root:break
        if part.is_symlink():raise ValueError('Sembolik bağlantı güncellenemez: '+name)
    if p.exists() and not p.is_file():raise ValueError('Dosya yolu çakışıyor: '+name)
    return p

def read_status(data):
    try:return json.loads((data/'core-update.json').read_text())
    except (OSError,ValueError):return {}

def status(data,state,**kw):
    data.mkdir(parents=True,exist_ok=True)
    p=data/'core-update.json';fd,tmp=tempfile.mkstemp(dir=data,prefix='.update-')
    with os.fdopen(fd,'w') as f:json.dump(dict(state=state,**kw),f,ensure_ascii=False)
    os.replace(tmp,p)

def prepare(raw,root,data,current):
    root=Path(root).resolve();data=Path(data).resolve()
    if len(raw)>MAX_ZIP:raise ValueError('Update ZIP çok büyük.')
    files={};seen=set();size=0
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        if len(z.infolist())>500:raise ValueError('Çok fazla dosya.')
        for info in z.infolist():
            n=info.filename;parts=n.rstrip('/').split('/')
            if not parts or parts[0]!='orman-research' or any(x in ('','.','..') or '\\' in x for x in parts):raise ValueError('Tam Orman Research ZIP gerekli.')
            mode=info.external_attr>>16
            if stat.S_IFMT(mode) not in (0,stat.S_IFREG,stat.S_IFDIR):raise ValueError('Özel dosya veya bağlantı yasak.')
            if info.is_dir():continue
            name='/'.join(parts[1:]);key=name.casefold()
            if not allowed(name) or key in seen:raise ValueError('Geçersiz veya tekrarlanan dosya: '+name)
            seen.add(key);size+=info.file_size
            if size>MAX_RAW:raise ValueError('Açılmış paket çok büyük.')
            p=target(root,name)
            if p==data or data in p.parents:raise ValueError('Araştırma verileri güncellenemez.')
            files[name]=z.read(info)
    if not REQUIRED.issubset(files):raise ValueError('Eksik çekirdek paketi.')
    v=source_version(files['app.py'])
    if version(v)<=version(current):raise ValueError('Yalnızca daha yeni sürüm yüklenebilir.')
    if files['requirements.txt']!=(root/'requirements.txt').read_bytes():raise ValueError('Bu paket bağımlılık değiştiriyor; otomatik güncelleme desteklenmiyor.')
    for name,raw in files.items():
        if name.endswith('.py'):compile(raw,name,'exec')
    stage=Path(tempfile.mkdtemp(prefix='.orman-update-',dir=root.parent))
    try:
        for name,raw in files.items():
            p=stage/'new'/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(raw)
        shutil.copy2(root/'core_update.py',stage/'worker.py')
        shutil.copy2(root/'download_cleanup.py',stage/'download_cleanup.py')
        return stage,v
    except BaseException:shutil.rmtree(stage,ignore_errors=True);raise

def replace_file(src,dst):
    dst.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(dir=dst.parent,prefix='.update-');os.close(fd)
    try:shutil.copy2(src,tmp);os.replace(tmp,dst)
    finally:Path(tmp).unlink(missing_ok=True)

def backup(stage,root):
    names=[]
    for src in sorted((stage/'new').rglob('*')):
        if not src.is_file():continue
        name=src.relative_to(stage/'new').as_posix();dst=target(root,name)
        if dst.exists():
            p=stage/'backup'/name;p.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(dst,p)
        names.append(name)
    (stage/'files.json').write_text(json.dumps(names))
    return names

def clear_cache(dst):
    if dst.suffix!='.py':return
    cache=dst.parent/'__pycache__'
    if cache.is_dir() and not cache.is_symlink():
        for p in cache.glob(dst.stem+'.*.pyc'):p.unlink(missing_ok=True)

def apply(stage,root,names):
    for name in names:
        dst=target(root,name);replace_file(stage/'new'/name,dst)
        if name=='orman.command':dst.chmod(0o755)
        clear_cache(dst)

def restore(stage,root,names):
    for name in names:
        dst=target(root,name);src=stage/'backup'/name
        if src.exists():replace_file(src,dst)
        else:dst.unlink(missing_ok=True)
        clear_cache(dst)

def health(port):
    try:
        with urllib.request.urlopen(f'http://127.0.0.1:{port}/api/health',timeout=1) as r:return json.load(r)
    except (OSError,ValueError):return {}

def launch(root,port,v,lock):
    import uuid
    boot=uuid.uuid4().hex;env=dict(os.environ,ORMAN_BOOT_ID=boot,ORMAN_NO_OPEN='1',PYTHONDONTWRITEBYTECODE='1')
    with (root.parent/'.orman-research.log').open('a') as log:
        p=subprocess.Popen([sys.executable,'-B',str(root/'app.py')],cwd=root,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,pass_fds=(lock,))
    try:
        until=time.monotonic()+30
        while time.monotonic()<until and p.poll() is None:
            h=health(port)
            if h.get('boot')==boot and h.get('version')==v and h.get('console_root')==str(root):return
            time.sleep(.25)
        raise RuntimeError('Yeni sunucu sağlık kontrolünü geçemedi.')
    except BaseException:
        if p.poll() is None:
            p.terminate()
            try:p.wait(timeout=8)
            except subprocess.TimeoutExpired:p.kill();p.wait()
        raise

def worker(stage,root,data,old,new,port,read_fd,training_fd):
    # The pipe closes only when the old process exits (including mobile shutdown).
    import select
    try:
        if not select.select([read_fd],[],[],40)[0]:raise RuntimeError('Eski sunucu kapanmadı.')
        os.read(read_fd,1);os.close(read_fd)
        with (root.parent/'.orman-research-console.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            with socket.socket() as sock:
                if sock.connect_ex(('127.0.0.1',port))==0:raise RuntimeError('Port hâlâ kullanımda; dosyalar değiştirilmedi.')
            names=None
            try:
                names=backup(stage,root)
                apply(stage,root,names)
                launch(root,port,new,lock.fileno())
            except Exception as exc:
                if names is not None:restore(stage,root,names)
                launch(root,port,old,lock.fileno())
                status(data,'rollback',version=old,message='Güncelleme başarısız; eski sürüm geri yüklendi: '+str(exc))
                shutil.rmtree(stage,ignore_errors=True);return
            result='skipped'
            try:
                import download_cleanup
                result=download_cleanup.cleanup(json.loads((stage/'download-receipt.json').read_text()))
            except (OSError,ValueError):pass
            status(data,'complete',version=new,message='Orman '+new+' hazır.',download_cleanup=result)
            shutil.rmtree(stage,ignore_errors=True)
    except Exception as exc:
        status(data,'error',version=old,message='Güncelleme tamamlanamadı: '+str(exc),recovery=str(stage))
    finally:os.close(training_fd)

if __name__=='__main__':
    stage,root,data,old,new,port,r,fd=sys.argv[1:]
    worker(Path(stage),Path(root),Path(data),old,new,int(port),int(r),int(fd))
