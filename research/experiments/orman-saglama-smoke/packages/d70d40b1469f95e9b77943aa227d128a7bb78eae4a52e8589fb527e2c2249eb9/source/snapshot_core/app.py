"""Orman Research 0.9: independent experiment runner. No product DB or model."""
import os, uuid, threading, json, sys, subprocess, shutil
from pathlib import Path
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, HTMLResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from starlette.background import BackgroundTask
from starlette.concurrency import run_in_threadpool
from paths import ROOT, DATA
from lab_jobs import Labs
import lab_packages
from training_lock import busy, lease
import core_update
import download_cleanup
import frontend_update
import discovery
import research_links
import hypotheses_store
import collect_store
import dictionary_store
import sqlite3
import grow
import github_offload
from offload_jobs import OffloadJobs
from mobile import Mobile
from mobile_monitor import lab_summary
VERSION='0.9.43'; BOOT=os.environ.get('ORMAN_BOOT_ID',uuid.uuid4().hex)
app=FastAPI(docs_url=None,redoc_url=None,openapi_url=None);guard=threading.RLock();labs=Labs(ROOT);server=None;closing=False;update_pipe=None;offloads=OffloadJobs()

def monitor():
    with guard:return {'activity':lab_summary(labs.status())}
frontend=frontend_update.Frontend(ROOT,VERSION)
mobile=Mobile(guard,lambda:closing,monitor, discoveries=lambda:discoveries(), links=lambda:links(), add_link=lambda body:add_link(body),frontend=frontend,export_links=lambda:export_links(), collect=lambda offset:collect_entries(offset), save_collect=lambda body:save_collect(body), export_collect=lambda:export_collect())
app.mount('/static',StaticFiles(directory=ROOT/'web'),name='static')
@app.middleware('http')
async def local_only(req:Request,next_call):
    host=req.headers.get('host','');origin=req.headers.get('origin')
    if host.split(':')[0] not in ('127.0.0.1','localhost') or (origin and origin!='http://'+host):return JSONResponse({'detail':'Yerel erişim gerekli.'},403)
    if closing and req.method not in ('GET','HEAD'):return JSONResponse({'detail':'Orman kapanıyor.'},409)
    return await next_call(req)
@app.get('/')
def home(ui:str=""):return HTMLResponse(frontend.page(bundled=ui=="bundled"),headers=frontend_update.HEADERS)
@app.get('/ui/{release}/{name}')
def ui_asset(release:str,name:str):
    try:return FileResponse(frontend.asset(release,name),headers=frontend_update.HEADERS)
    except ValueError:raise HTTPException(404,'UI varlığı bulunamadı.') from None
@app.get('/api/health')
def health():return {'boot':BOOT,'console_root':str(ROOT),'version':VERSION,'frontend':frontend.info(),'update':core_update.read_status(DATA)}
@app.get('/api/labs')
def status():
    with guard:
        job=labs.status()
        return {'labs':lab_packages.catalog(DATA),'job':job,'activity':lab_summary(job),'version':VERSION,'data':str(DATA),'offload_active':offloads.active()}
def active_report():
    return Path(labs.job['report']) if labs.active() and labs.job else None

@app.get('/api/discoveries')
def discoveries():
    with guard:
        try:return {'entries':discovery.present(ROOT,discovery.load(ROOT,DATA,active_report()))}
        except (OSError,ValueError) as e:raise HTTPException(500,str(e)) from e
@app.post('/api/discoveries')
def add_discovery(body:dict):
    with guard:
        try:return {'entries':discovery.present(ROOT,discovery.add(ROOT,DATA,body,active_report()))}
        except (OSError,ValueError) as e:raise HTTPException(400,str(e)) from e
@app.get('/api/links')
def links():
    with guard:
        try:return {'entries':research_links.load(DATA)}
        except (OSError,ValueError) as e:raise HTTPException(500,str(e)) from e
@app.get('/api/links/shortcut')
def link_shortcut():
    return JSONResponse(mobile.shortcut_config(),headers={'Cache-Control':'no-store'})
@app.get('/api/links/export')
def export_links():
    with guard:
        try:content=research_links.export_text(DATA)
        except (OSError,ValueError) as e:raise HTTPException(500,str(e)) from e
    return PlainTextResponse(content,headers={'Content-Disposition':'attachment; filename=orman-links.txt','Cache-Control':'no-store'})
@app.post('/api/links/export')
def export_and_archive_links(req:Request):
    if req.headers.get('x-orman-links')!='1':raise HTTPException(403,'Geçersiz export isteği.')
    with guard:
        if closing:raise HTTPException(409,'Orman kapanıyor.')
        try:content=research_links.export_and_archive(DATA)
        except (OSError,ValueError) as e:raise HTTPException(400,str(e)) from e
    return PlainTextResponse(content,headers={'Content-Disposition':'attachment; filename=orman-links.txt','Cache-Control':'no-store'})
@app.post('/api/links/export-download')
def export_links_download(req:Request):
    if req.headers.get('x-orman-links')!='1':raise HTTPException(403,'Geçersiz export isteği.')
    with guard:
        if closing:raise HTTPException(409,'Orman kapanıyor.')
        try:return research_links.export_to_downloads(DATA)
        except (OSError,ValueError) as e:raise HTTPException(400,str(e)) from e
@app.get('/api/links/archive')
def links_archive():
    with guard:
        try:return {'entries':research_links.archived(DATA)}
        except (OSError,ValueError) as e:raise HTTPException(400,str(e)) from e
@app.get('/api/links/archive/export')
def export_link_archive():
    with guard:
        try:content=research_links.export_text(DATA,research_links.archived(DATA))
        except (OSError,ValueError) as e:raise HTTPException(400,str(e)) from e
    return PlainTextResponse(content,headers={'Content-Disposition':'attachment; filename=orman-links-archive.txt','Cache-Control':'no-store'})
@app.post('/api/links/archive/{ident}/restore')
def restore_link(ident:str,req:Request):
    if req.headers.get('x-orman-links')!='1':raise HTTPException(403,'Geçersiz istek.')
    with guard:
        try:return {'entries':research_links.requeue(DATA,ident)}
        except (OSError,ValueError) as e:raise HTTPException(400,str(e)) from e
@app.get('/api/hypotheses')
def hypotheses():
    with guard:
        try:return {'entries':hypotheses_store.pending(hypotheses_store.load(DATA))}
        except (OSError,ValueError) as e:raise HTTPException(400,str(e)) from e
@app.get('/api/hypotheses/export')
def export_hypotheses():
    with guard:
        try:content=hypotheses_store.export_text(DATA)
        except (OSError,ValueError) as e:raise HTTPException(400,str(e)) from e
    return PlainTextResponse(content,headers={'Content-Disposition':'attachment; filename=orman-research-notes.txt','Cache-Control':'no-store'})
@app.post('/api/hypotheses/import-text')
async def import_hypothesis_text(req:Request,preview:bool=True):
    if req.headers.get('x-orman-links')!='1' or req.headers.get('content-type','').split(';')[0] not in ('text/plain','application/json'):raise HTTPException(403,'Geçersiz hipotez isteği.')
    raw=bytearray()
    async for chunk in req.stream():
        raw.extend(chunk)
        if len(raw)>512*1024:raise HTTPException(413,'Hipotez dosyası çok büyük.')
    with guard:
        if closing:raise HTTPException(409,'Orman kapanıyor.')
        try:
            items=hypotheses_store.parse_text(raw)
            if preview:return {'entries':items,'count':len(items)}
            return hypotheses_store.mutate(DATA,{'action':'import','entries':items})
        except (OSError,ValueError) as e:raise HTTPException(400,str(e)) from e
@app.post('/api/hypotheses')
async def save_hypotheses(req:Request):
    if req.headers.get('x-orman-links')!='1' or req.headers.get('content-type','').split(';')[0]!='application/json':raise HTTPException(403,'Geçersiz hipotez isteği.')
    body=await collect_store.read_body(req)
    with guard:
        if closing:raise HTTPException(409,'Orman kapanıyor.')
        try:return hypotheses_store.mutate(DATA,body)
        except (OSError,ValueError) as e:raise HTTPException(400,str(e)) from e
@app.get('/api/library')
def library():
    with guard:
        try:return {'entries':hypotheses_store.library(DATA)}
        except (OSError,ValueError) as e:raise HTTPException(400,str(e)) from e
@app.get('/api/library/export')
def export_library():
    with guard:
        try:content=hypotheses_store.library_export(DATA)
        except (OSError,ValueError) as e:raise HTTPException(400,str(e)) from e
    return PlainTextResponse(content,headers={'Content-Disposition':'attachment; filename=orman-library.txt','Cache-Control':'no-store'})
@app.post('/api/library/import-review')
async def import_library_review(req:Request):
    if req.headers.get('x-orman-links')!='1' or req.headers.get('content-type','').split(';')[0] not in ('text/plain','application/json'):raise HTTPException(403,'Geçersiz değerlendirme isteği.')
    raw=bytearray()
    async for chunk in req.stream():
        raw.extend(chunk)
        if len(raw)>4*1024*1024:raise HTTPException(413,'Değerlendirme dosyası çok büyük.')
    with guard:
        if closing:raise HTTPException(409,'Orman kapanıyor.')
        try:return hypotheses_store.apply_review(DATA,raw)
        except (OSError,ValueError) as e:raise HTTPException(400,str(e)) from e
@app.post('/api/library/restore')
async def restore_library(req:Request):
    if req.headers.get('x-orman-links')!='1' or req.headers.get('content-type','').split(';')[0]!='application/json':raise HTTPException(403,'Geçersiz istek.')
    body=await collect_store.read_body(req)
    with guard:
        if closing:raise HTTPException(409,'Orman kapanıyor.')
        try:return hypotheses_store.restore_review(DATA,body.get('id'),body.get('revision'))
        except (OSError,ValueError) as e:raise HTTPException(400,str(e)) from e
@app.post('/api/links')
def add_link(body:dict):
    with guard:
        if closing:raise HTTPException(409,'Orman kapanıyor.')
        try:return {'entries':research_links.add(DATA,body)}
        except (OSError,ValueError) as e:raise HTTPException(400,str(e)) from e
@app.delete('/api/links/{ident}')
def delete_link(ident:str):
    with guard:
        try:return {'entries':research_links.remove(DATA,ident)}
        except (OSError,ValueError) as e:raise HTTPException(400,str(e)) from e
@app.get('/api/collect')
def collect_entries(offset:int=0,ids:str=""):
    with guard:
        try:return collect_store.list_entries(DATA,offset,ids)
        except (OSError,ValueError,sqlite3.Error) as e:raise HTTPException(400,'Collect okunamadı: '+str(e)) from e
@app.get('/api/collect/export')
def export_collect():
    with guard:
        try:return collect_store.export(DATA)
        except (OSError,ValueError,sqlite3.Error) as e:raise HTTPException(400,'Collect dışa aktarılamadı: '+str(e)) from e

def save_collect(body):
    with guard:
        if closing:raise HTTPException(409,'Orman kapanıyor.')
        try:return collect_store.mutate(DATA,body)
        except (OSError,ValueError,sqlite3.Error) as e:raise HTTPException(400,'Collect kaydedilemedi: '+str(e)) from e
@app.post('/api/collect')
async def post_collect(req:Request):
    if req.headers.get('x-orman-collect')!='1' or req.headers.get('content-type','').split(';')[0]!='application/json':raise HTTPException(403,'Geçersiz Collect isteği.')
    return await run_in_threadpool(save_collect,await collect_store.read_body(req))
@app.get('/api/collect/dictionary')
def dictionary_entries():
    with guard:
        try:return dictionary_store.list_groups(DATA)
        except (OSError,ValueError,sqlite3.Error) as e:raise HTTPException(400,str(e)) from e
@app.get('/api/collect/dictionary/export')
def dictionary_export():
    with guard:
        try:return dictionary_store.export(DATA)
        except (OSError,ValueError,sqlite3.Error) as e:raise HTTPException(400,str(e)) from e
def save_dictionary(body):
    with guard:
        if closing:raise HTTPException(409,'Orman kapanıyor.')
        try:return dictionary_store.mutate(DATA,body)
        except (OSError,ValueError,sqlite3.Error) as e:raise HTTPException(400,str(e)) from e
@app.post('/api/collect/dictionary')
async def post_dictionary(req:Request):
    if req.headers.get('x-orman-collect')!='1' or req.headers.get('content-type','').split(';')[0]!='application/json':raise HTTPException(403,'Geçersiz Dictionary isteği.')
    return await run_in_threadpool(save_dictionary,await collect_store.read_body(req))
@app.get('/api/tools')
def tool_registry():
    return FileResponse(ROOT/'web/tool-registry.json',media_type='application/json',headers={'Cache-Control':'no-store'})
@app.get('/api/grow')
def grow_bank():
    try:return grow.load(ROOT)
    except (OSError,ValueError,KeyError,SyntaxError,ZeroDivisionError) as e:raise HTTPException(500,str(e)) from e
@app.get('/api/grow/lesson/{key}')
def grow_lesson(key:str):
    if key not in grow.LESSONS:raise HTTPException(404,'Bilinmeyen hata türü')
    try:return grow.lesson(ROOT,key)
    except (OSError,ValueError,KeyError,SyntaxError,ZeroDivisionError) as e:raise HTTPException(500,str(e)) from e
@app.get('/api/mobile')
def mobile_status():return mobile.status()
@app.get('/api/monitor')
def monitor_status():return monitor()
@app.post('/api/labs/import')
async def install(req:Request):
    if req.headers.get('content-type')!='application/zip':raise HTTPException(415,'Lab ZIP gerekli.')
    raw=bytearray()
    async for chunk in req.stream():
        raw.extend(chunk)
        if len(raw)>lab_packages.MAX_ZIP:raise HTTPException(413,'Lab ZIP en fazla 16 MB olabilir.')
    def work():
        with guard:
            if closing or offloads.active() or labs.active() or busy(DATA):raise HTTPException(409,'Önce çalışan Lab veya Offload işlemini tamamla.')
            try:
                # Index earlier completed reports before installing the next experiment.
                discovery.load(ROOT,DATA)
                info=lab_packages.install(DATA,raw)
                m,source=lab_packages.load(DATA,info['id'])
                findings=source/'discoveries.json'
                if findings.is_file():
                    discovery.load(ROOT,DATA,extra=discovery.package_entries(findings.read_bytes()))
                info['download_cleanup']=download_cleanup.cleanup(download_cleanup.receipt(raw,req.headers.get('x-orman-zip-name')))
                return info
            except Exception as e:raise HTTPException(400,str(e)) from e
    return await run_in_threadpool(work)
@app.post('/api/labs/start')
def start(body:dict):
    with guard:
        if closing or offloads.active() or busy(DATA):raise HTTPException(409,'Önce çalışan Lab veya Offload işlemini tamamla.')
        try:
            if not labs.active():discovery.load(ROOT,DATA)
            return labs.start(body.get('kind'),DATA)
        except (ValueError,OSError,KeyError) as e:raise HTTPException(400,str(e)) from e
@app.post('/api/labs/stop')
def stop():
    with guard:return labs.stop()
@app.get('/api/github/config')
def github_config():return github_offload.public_config(DATA)

@app.get('/api/github/status')
def github_status():return offloads.status(DATA)

@app.get('/api/github/archive')
def github_archive():
    with guard:
        try:
            rows=[]
            active=labs.active()
            blocked=offloads.active() or (busy(DATA) and not active)
            if not blocked:rows=github_offload.candidates(ROOT,DATA,active_job=labs.job if active else None)
            records=github_offload.index(DATA)
            return {'items':rows,'records':[{k:v for k,v in r.items() if k!='summary'} for r in records.values()],'busy':blocked,'lab_active':active}
        except (OSError,ValueError) as e:raise HTTPException(400,str(e)) from None

@app.get('/api/github/preview')
def github_preview(id:str):
    with guard:
        if offloads.active() or labs.active() or busy(DATA):raise HTTPException(409,'Önce çalışan Lab veya Offload işlemini tamamla.')
        try:
            item=next((x for x in github_offload.candidates(ROOT,DATA) if x['id']==id),None)
            if not item:raise ValueError('Arşiv adayı bulunamadı.')
            if item['kind']=='discoveries':
                raw,_=github_offload.snapshot(ROOT,DATA,item)
                from fastapi.responses import Response
                return Response(raw,media_type='application/json',headers={'Cache-Control':'no-store','Content-Disposition':'attachment; filename=discoveries.json'})
            p=github_offload.safe(DATA,id)
            return FileResponse(p,filename=p.name,headers={'Cache-Control':'no-store'})
        except (OSError,ValueError) as e:raise HTTPException(400,str(e)) from None

@app.post('/api/github/{action}')
def github_action(action:str,body:dict,req:Request):
    if req.headers.get('x-orman-github')!='1':raise HTTPException(403,'Geçersiz GitHub isteği.')
    with guard:
        if action=='stop':return offloads.stop(DATA)
        if closing or offloads.active():raise HTTPException(409,'Önce çalışan Offload işlemini tamamla.')
        active=labs.active()
        if (active and action!='start') or (busy(DATA) and not active):raise HTTPException(409,'Önce çalışan Lab işlemini tamamla.')
        try:
            if action=='start':
                if body.get('public_confirm') is not True:raise ValueError('Offload All isteği gerekli.')
                return offloads.start(ROOT,DATA,remove=True,active_job=dict(labs.job) if active else None,lab_active=labs.active)
            with lease(DATA):
                if action=='config':return github_offload.save_config(DATA,body)
                client=github_offload.GitHub(github_offload.config(DATA))
                if action=='test':return {'repo':client.repo,'branch':client.branch,'public':True}
                if action=='offload':
                    if body.get('public_confirm') is not True:raise ValueError('Public yayın onayı gerekli.')
                    raise ValueError('Tekil offload kaldırıldı. Settings → Offload üzerinden Offload All kullan.')
                if action=='restore':
                    r=github_offload.restore(DATA,body.get('key'),client);return {k:v for k,v in r.items() if k!='summary'}
                raise ValueError('Geçersiz işlem.')
        except (OSError,ValueError,KeyError,TypeError) as e:raise HTTPException(400,str(e)) from None

@app.post('/api/frontend/update')
async def update_frontend(req:Request):
    if req.headers.get('x-orman-frontend')!='1' or req.headers.get('content-type')!='application/zip':raise HTTPException(415,'Frontend ZIP gerekli.')
    raw=bytearray()
    async for chunk in req.stream():
        raw.extend(chunk)
        if len(raw)>frontend_update.MAX_ZIP:raise HTTPException(413,'UI ZIP en fazla 4 MB olabilir.')
    def work():
        with guard:
            if closing:raise HTTPException(409,'Backend güncelleniyor.')
            try:
                info=frontend.install(raw)
                info['download_cleanup']=download_cleanup.cleanup(download_cleanup.receipt(raw,req.headers.get('x-orman-zip-name')))
                return info
            except Exception as e:raise HTTPException(400,str(e)) from e
    return await run_in_threadpool(work)
@app.post('/api/frontend/rollback')
def rollback_frontend(req:Request):
    if req.headers.get('x-orman-frontend')!='1':raise HTTPException(403,'Geçerli frontend isteği gerekli.')
    with guard:
        if closing:raise HTTPException(409,'Backend güncelleniyor.')
        try:return frontend.rollback()
        except (OSError,ValueError) as e:raise HTTPException(400,str(e)) from e
@app.post('/api/update')
async def update(req:Request):
    if req.headers.get('x-orman-update')!='1' or req.headers.get('content-type')!='application/zip':raise HTTPException(415,'Update ZIP gerekli.')
    raw=bytearray()
    async for chunk in req.stream():
        raw.extend(chunk)
        if len(raw)>core_update.MAX_ZIP:raise HTTPException(413,'Update ZIP en fazla 16 MB olabilir.')
    def work():
        global closing,update_pipe
        with guard:
            if server is None:raise HTTPException(503,'Sunucu hazır değil.')
            if closing or offloads.active() or labs.active() or busy(DATA):raise HTTPException(409,'Önce çalışan deneyi tamamla.')
            stage=None;r=w=None
            try:
                with lease(DATA) as fd:
                    stage,v=core_update.prepare(raw,ROOT,DATA,VERSION)
                    record=download_cleanup.receipt(raw,req.headers.get('x-orman-zip-name'))
                    if record:(stage/'download-receipt.json').write_text(json.dumps(record))
                    r,w=os.pipe()
                    core_update.status(DATA,'updating',version=v,message='Orman güncelleniyor…')
                    with (ROOT.parent/'.orman-research.log').open('a') as log:
                        subprocess.Popen([sys.executable,'-B',str(stage/'worker.py'),str(stage),str(ROOT),str(DATA),VERSION,v,str(os.environ.get('ORMAN_PORT','8765')),str(r),str(fd)],cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,pass_fds=(r,fd))
                    os.close(r);r=None;update_pipe=w;w=None;closing=True
                return {'ok':True,'version':v}
            except Exception as exc:
                for f in (r,w):
                    if f is not None:os.close(f)
                if stage:shutil.rmtree(stage,ignore_errors=True)
                core_update.status(DATA,'error',version=VERSION,message=str(exc))
                raise HTTPException(400,str(exc)) from exc
    result=await run_in_threadpool(work)
    def shutdown():server.should_exit=True
    return JSONResponse(result,background=BackgroundTask(shutdown))
@app.post('/api/console/stop')
def console_stop(req:Request,body:dict):
    global closing
    if req.headers.get('x-orman-console')!='1' or body.get('boot')!=BOOT:raise HTTPException(403,'Geçerli Orman konsolu gerekli.')
    with guard:
        if server is None:raise HTTPException(503,'Sunucu hazır değil.')
        if closing or offloads.active() or labs.active() or busy(DATA):raise HTTPException(409,'Önce çalışan Lab deneyini tamamla veya durdur.')
        closing=True
    def shutdown():server.should_exit=True
    return JSONResponse({'ok':True},background=BackgroundTask(shutdown))
if __name__=='__main__':
    import uvicorn
    DATA.mkdir(parents=True,exist_ok=True)
    server=uvicorn.Server(uvicorn.Config(app,host='127.0.0.1',port=int(os.environ.get('ORMAN_PORT','8765'))))
    try:
        if mobile.enabled:mobile.start()
    except Exception as e:print('Mobil erişim başlatılamadı:',e,flush=True)
    try:server.run()
    finally:labs.shutdown();mobile.stop(disable=False)
