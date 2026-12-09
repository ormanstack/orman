"""Server-owned, resumable public research offload. No browser dependency."""
import os, sys, subprocess, threading, time, uuid
from pathlib import Path
import github_offload as gh
import public_readme
import json, io, zipfile
from concurrent.futures import ThreadPoolExecutor, Future
from git_batch import Stopped
from training_lock import lease, LeaseBusy

class OffloadJobs:
    def __init__(self):
        self.lock=threading.RLock();self.thread=None;self.stop_event=threading.Event()
    def active(self):
        return self.thread is not None and self.thread.is_alive()
    def stop(self,data):
        with self.lock:
            if self.active():
                self.stop_event.set()
                s=gh.read_json(Path(data)/'offload-job.json',{})
                s.update(stop_requested=True,message='Durduruluyor; doğrulanmamış dosyalar korunuyor…')
                gh.atomic(Path(data)/'offload-job.json',gh.jsonbytes(s))
            return self.status(data)
    def status(self,data):
        with self.lock:
            s=gh.read_json(Path(data)/'offload-job.json',{'state':'idle'})
            if s.get('state')=='running' and not self.active():
                s.update(state='interrupted',finished=time.time(),message='Önceki işlem kesildi. Offload All ile güvenle yeniden başlat.')
            if s.get('started'):s['elapsed_seconds']=max(0,(s.get('finished') or time.time())-s['started'])
            return s
    def start(self,root,data,*,remove=True,active_job=None,lab_active=lambda:False):
        data=Path(data);root=Path(root)
        with self.lock:
            if self.active():raise ValueError('Offload zaten çalışıyor.')
            self.stop_event.clear()
            if not gh.public_config(data)['configured']:raise ValueError('GitHub API bağlantısı gerekli.')
            ctx=None if active_job else lease(data)
            if ctx is not None:ctx.__enter__()
            try:
                rows=[x for x in gh.candidates(root,data,active_job=active_job) if x['default'] and x['kind'] in ('package','report','report_zip','discoveries')]
                # Publish reviewed findings before deleting any raw report.
                rows.sort(key=lambda x: x['kind']!='discoveries')
                s=dict(id=uuid.uuid4().hex,state='running',started=time.time(),total=len(rows),done=0,total_bytes=sum(x['size'] for x in rows),verified_bytes=0,uploaded_object_bytes=0,freed_bytes=0,remove=remove,current='',message='GitHub bağlantısı kuruluyor…')
                def save(**kw):
                    with self.lock:
                        s.update(kw);s['stop_requested']=self.stop_event.is_set();gh.atomic(data/'offload-job.json',gh.jsonbytes(s))
                save()
                # Snapshot the discovery document while the application guard is held by the caller.
                first=gh.snapshot(root,data,rows[0],Path(active_job['report']) if active_job and active_job.get('report') else None) if rows and rows[0]['kind']=='discoveries' else None
                def work():
                    awake=None;transport=None
                    def check():
                        if self.stop_event.is_set():raise Stopped()
                    try:
                        if sys.platform=='darwin':
                            try:awake=subprocess.Popen(['/usr/bin/caffeinate','-i','-w',str(os.getpid())],stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
                            except OSError:pass
                        client=gh.GitHub(gh.config(data));pending=[];discovery_record=None
                        def finish(item,record):
                            nonlocal discovery_record
                            check()
                            size=item['size']
                            if item['kind']=='package':
                                folder=gh.safe(data,item['id']).parent
                                size=sum(p.stat().st_size for p in folder.rglob('*') if p.is_file() and not p.is_symlink())
                            if item['kind']=='discoveries':discovery_record=record
                            if remove and item['kind']!='discoveries':
                                if ctx is not None:record=gh.clean_verified(data,record,client,verify=False)
                                else:pending.append((record,size))
                            save(done=s['done']+1,verified_bytes=s['verified_bytes']+record['manifest']['size'],freed_bytes=s['freed_bytes']+(size if record['removed'] else 0))
                        if hasattr(client,'batch_transport'):
                            save(message='Git arşiv bağlantısı kuruluyor…');transport=client.batch_transport(self.stop_event)
                            files={'research/FORMAT.md':gh.FORMAT};batch=[];batch_bytes=len(gh.FORMAT)
                            def flush():
                                nonlocal files,batch,batch_bytes
                                if not batch:return
                                check();save(current=f'{len(batch)} arşiv',message='Toplu Git aktarımı…',batch_bytes=batch_bytes)
                                chunks=[];chunk={};n=0
                                for name,content in files.items():
                                    if chunk and n+len(content)>64*1024*1024:chunks.append(chunk);chunk={};n=0
                                    chunk[name]=content;n+=len(content)
                                if chunk:chunks.append(chunk)
                                for chunk in chunks:
                                    check();sent=transport.put_many(chunk);save(uploaded_object_bytes=s.get('uploaded_object_bytes',0)+sent)
                                save(message='Uzak arşivler okunuyor ve SHA-256 doğrulanıyor…')
                                # Reuse identical remote parts within a batch (JSON and ZIP).
                                class Reader:
                                    def __init__(self):self.cache={};self.lock=threading.Lock()
                                    def get(self,name):
                                        check()
                                        with self.lock:
                                            f=self.cache.get(name);owner=f is None
                                            if owner:f=Future();self.cache[name]=f
                                        if owner:
                                            try:f.set_result(client.get(name))
                                            except BaseException as exc:f.set_exception(exc)
                                        return f.result()
                                reader=Reader()
                                def verify(record):
                                    check();gh.fetch_archive(reader,record['base'],record['manifest']);check()
                                workers=3 if sum(r['manifest']['size'] for _,r in batch)<=128*1024*1024 else 1
                                with ThreadPoolExecutor(max_workers=workers) as pool:
                                    futures=[pool.submit(verify,record) for _,record in batch]
                                    for (item,record),future in zip(batch,futures):
                                        check();save(current=item['name']);future.result()
                                        check();gh.register_verified(data,record);finish(item,record)
                                files={};batch=[];batch_bytes=0
                            # Keep matching JSON/ZIP pairs together and put the ZIP first.
                            by_id={x['id']:x for x in rows};ordered=[];seen=set()
                            for item in rows:
                                if item['id'] in seen:continue
                                partner=by_id.get(item['id']+'.zip') if item['kind']=='report' else by_id.get(item['id'][:-4]) if item['kind']=='report_zip' else None
                                group=sorted([item,partner],key=lambda x:x['kind']!='report_zip') if partner else [item]
                                ordered.append(group);seen.update(x['id'] for x in group)
                            for group in ordered:
                                check();zsource=None
                                for item in group:
                                    check();save(current=item['name'],message='Arşiv hazırlanıyor…')
                                    prepared=first if item['kind']=='discoveries' else gh.snapshot(root,data,item)
                                    raw=prepared[0];base=gh.prefix(item,gh.digest(raw));existing=transport.contains(base+'/manifest.json')
                                    alias=None
                                    if item['kind']=='report' and zsource is not None and not existing:
                                        try:
                                            with zipfile.ZipFile(io.BytesIO(zsource[0])) as z:
                                                if z.read(Path(item['id']).name)==raw:alias=zsource
                                        except (KeyError,ValueError,zipfile.BadZipFile):pass
                                    record,newfiles,_=gh.prepare_archive(root,data,item['id'],client,item=item,prepared=prepared,compact=True,zip_source=alias)
                                    if existing:
                                        old=json.loads(client.get(base+'/manifest.json'))
                                        if any(old.get(k)!=record['manifest'][k] for k in ('kind','filename','sha256','size')):raise ValueError('Mevcut uzak manifest uyuşmuyor.')
                                        record['manifest']=old;newfiles={}
                                    if item['kind']=='report_zip':zsource=(raw,record['manifest'])
                                    for name,content in newfiles.items():
                                        if name in files and files[name]!=content:raise ValueError('Arşiv yolu çakışıyor.')
                                        if name not in files:files[name]=content;batch_bytes+=len(content)
                                    batch.append((item,record))
                                if batch_bytes>=32*1024*1024 or len(batch)>=16:flush()
                            flush()
                        else:
                            for i,item in enumerate(rows):
                                check();save(current=item['name'],message='Yükleme ve uzak kopya doğrulaması…')
                                record=gh.offload(root,data,item['id'],client,False,item=item,prepared=first if i==0 else None)
                                finish(item,record)
                        check()
                        if discovery_record is not None:
                            save(current='README.md',message='Araştırma özeti güncelleniyor…')
                            stats=public_readme.statistics(gh.index(data),client.repo,client.branch,discovery_record,first[0])
                            old=client.get('README.md');new=public_readme.render(old,stats)
                            client.update_readme(old,new)
                        if pending:
                            save(current='',message='Yükleme tamamlandı. Yerel temizlik için Lab bitişi bekleniyor…')
                            while True:
                                check()
                                if lab_active():time.sleep(.5);continue
                                cleanup=lease(data)
                                try:cleanup.__enter__()
                                except LeaseBusy:time.sleep(.5);continue
                                break
                            try:
                                for record,size in pending:
                                    check()
                                    save(current=record['manifest']['name'],message='Uzak kopya yeniden doğrulanıyor ve yerel dosya temizleniyor…')
                                    gh.clean_verified(data,record,client)
                                    save(freed_bytes=s['freed_bytes']+size)
                            finally:cleanup.__exit__(None,None,None)
                        save(state='complete',finished=time.time(),current='',message='Tüm arşivler doğrulandı.')
                    except Stopped:
                        save(state='stopped',finished=time.time(),current='',message='Offload durduruldu. Doğrulanmamış dosyalar yerelde; yeniden başlatılabilir.')
                    except Exception as exc:
                        # Never expose tokens or private paths in public-facing errors.
                        token=gh.config(data).get('token','');msg=str(exc)
                        if token:msg=msg.replace(token,'[gizli]')
                        save(state='error',finished=time.time(),message=msg[:500]+' · Kalan dosyalar korunuyor.')
                    finally:
                        if transport is not None:transport.close()
                        if awake is not None:
                            try:awake.terminate();awake.wait(timeout=3)
                            except (OSError,subprocess.TimeoutExpired):pass
                        if ctx is not None:ctx.__exit__(None,None,None)
                self.thread=threading.Thread(target=work,name='orman-offload',daemon=True);self.thread.start()
                return dict(s)
            except BaseException:
                if ctx is not None:ctx.__exit__(None,None,None)
                raise
