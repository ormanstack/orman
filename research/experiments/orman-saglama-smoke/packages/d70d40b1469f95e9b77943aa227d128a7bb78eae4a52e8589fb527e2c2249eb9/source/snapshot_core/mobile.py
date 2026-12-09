"""Restricted LAN dashboard and bibliography, isolated from the desktop admin API."""
import hashlib, hmac, ipaddress, json, os, secrets, socket, subprocess, threading, time, uuid, unicodedata
from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import FileResponse, JSONResponse, HTMLResponse
from paths import DATA, ROOT
from research_links import BODY_LIMIT
import collect_store
from starlette.concurrency import run_in_threadpool


def lan_ip(value):
    try:
        ip=ipaddress.ip_address(value)
        return ip.version==4 and any(ip in ipaddress.ip_network(n) for n in ('10.0.0.0/8','172.16.0.0/12','192.168.0.0/16','169.254.0.0/16'))
    except ValueError:return False


def addresses():
    found=[]
    try:
        with socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as s:
            s.connect(('192.0.2.1',9));found.append(s.getsockname()[0])
    except OSError:pass
    if os.uname().sysname=='Darwin':
        for iface in ('en0','en1','en2','en3','en4','en5'):
            try:found.append(subprocess.check_output(['/usr/sbin/ipconfig','getifaddr',iface],stderr=subprocess.DEVNULL,timeout=1,text=True).strip())
            except (OSError,subprocess.SubprocessError):pass
    return list(dict.fromkeys(x for x in found if lan_ip(x)))


class Mobile:
    def __init__(self,guard,is_updating,monitor=None,discoveries=None,links=None,add_link=None,frontend=None,export_links=None,collect=None,save_collect=None,export_collect=None):
        self.collect=collect;self.save_collect=save_collect;self.export_collect=export_collect;self.frontend=frontend;self.export_links=export_links;self.discoveries=discoveries;self.links=links;self.add_link=add_link
        self.guard=guard;self.is_updating=is_updating;self.monitor=monitor;self.lock=threading.Lock();self.server=None;self.thread=None
        self.port=int(os.environ.get('ORMAN_MOBILE_PORT','8766'))
        self.path=DATA/'mobile-access.json';self.enabled=True;self.token=secrets.token_urlsafe(24)
        try:
            data=json.loads(self.path.read_text());token=data['token']
            if isinstance(token,str) and len(token)>=32 and all(c.isalnum() or c in '-_' for c in token):self.token=token;self.enabled=data.get('enabled',True) is True
        except (OSError,ValueError,KeyError,TypeError):pass
        self.app=self.create_app()
    def persist(self):
        self.path.parent.mkdir(parents=True,exist_ok=True)
        temp=self.path.with_suffix('.tmp');fd=os.open(temp,os.O_WRONLY|os.O_CREAT|os.O_TRUNC,0o600)
        with os.fdopen(fd,'w') as f:json.dump({'enabled':self.enabled,'token':self.token},f)
        os.chmod(temp,0o600);os.replace(temp,self.path)
    def status(self):
        active=bool(self.server and self.server.started and self.thread and self.thread.is_alive())
        return {'enabled':active,'configured_enabled':self.enabled,'urls':[f'http://{ip}:{self.port}/m/{self.token}/' for ip in addresses()] if active else [],'port':self.port}
    def shortcut_key(self):
        return hmac.new(self.token.encode('ascii'),b'orman-shortcut-links-v1',hashlib.sha256).hexdigest()
    def shortcut_config(self):
        status=self.status()
        return {'urls':[f'http://{ip}:{self.port}/shortcut/links' for ip in addresses()] if status['enabled'] else [],'key':self.shortcut_key() if status['enabled'] else ''}
    def start(self):
        import uvicorn
        with self.lock:
            if self.thread and self.thread.is_alive():
                if self.server and self.server.started and not self.server.should_exit:return self.status()
                raise RuntimeError('Mobil sunucu kapanıyor; tekrar dene.')
            # Pre-bind to detect a busy port without killing the desktop process.
            sock=socket.socket();sock.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
            try:sock.bind(('0.0.0.0',self.port));sock.listen(128)
            except OSError:sock.close();raise
            self.server=uvicorn.Server(uvicorn.Config(self.app,host='0.0.0.0',port=self.port,access_log=False,proxy_headers=False,log_level='warning',timeout_graceful_shutdown=3))
            server=self.server
            def run():
                try:server.run(sockets=[sock])
                finally:sock.close()
            self.thread=threading.Thread(target=run,daemon=True);self.thread.start()
            until=time.monotonic()+3
            while not server.started and self.thread.is_alive() and time.monotonic()<until:time.sleep(.03)
            if not server.started:server.should_exit=True;raise RuntimeError('Mobil sunucu başlatılamadı.')
            previous=self.enabled;self.enabled=True
            try:self.persist()
            except Exception:
                self.enabled=previous;server.should_exit=True;self.thread.join(timeout=5);raise
            return self.status()
    def stop(self,disable=True):
        with self.lock:
            if disable:
                previous=self.enabled;self.enabled=False
                try:self.persist()
                except Exception:self.enabled=previous;raise
            if self.server:self.server.should_exit=True
            if self.thread:self.thread.join(timeout=5)
            if self.thread and self.thread.is_alive():raise RuntimeError('Mobil sunucu henüz kapanmadı; tekrar dene.')
            return self.status()
    def create_app(self):
        app=FastAPI(docs_url=None,redoc_url=None,openapi_url=None)
        @app.middleware('http')
        async def restricted(req:Request,next_call):
            peer=req.client.host if req.client else ''
            host=req.headers.get('host','');ip,_,port=host.partition(':')
            if not lan_ip(peer) or not lan_ip(ip) or port!=str(self.port):return JSONResponse({'detail':'Yalnızca yerel ağ.'},403)
            prefix=f'/m/{self.token}/'
            if req.url.path=='/shortcut/links':
                auth=req.headers.get('authorization','').encode('utf-8')
                expected=('Bearer '+self.shortcut_key()).encode('ascii')
                if (req.method!='POST' or not hmac.compare_digest(auth,expected) or
                    req.headers.get('origin') or req.headers.get('content-type','').split(';')[0].strip().lower()!='application/json'):
                    return JSONResponse({'detail':'Geçersiz Shortcut isteği.'},403)
                if self.is_updating():return JSONResponse({'detail':'Güncelleme sürüyor.'},409)
            else:
                if not req.url.path.startswith(prefix):return JSONResponse({'detail':'Bulunamadı.'},404)
                if req.method not in ('GET','HEAD'):
                    if (req.method!='POST' or req.url.path!=prefix+'collect' or
                        req.headers.get('origin')!='http://'+host or req.headers.get('x-orman-mobile')!='collect' or
                        req.headers.get('content-type','').split(';')[0]!='application/json'):
                        return JSONResponse({'detail':'Geçersiz istek.'},403)
                    if self.is_updating():return JSONResponse({'detail':'Güncelleme sürüyor.'},409)
            response=await next_call(req)
            response.headers['Cache-Control']='no-store';response.headers['Referrer-Policy']='no-referrer';response.headers['X-Content-Type-Options']='nosniff';response.headers['X-Frame-Options']='DENY'
            return response
        @app.get('/m/{token}/')
        def home(token:str):return HTMLResponse(self.frontend.page(mobile=True)) if self.frontend else FileResponse(ROOT/'web/mobile.html')
        @app.get('/m/{token}/ui/{release}/{name}')
        def ui_asset(token:str,release:str,name:str):
            if not self.frontend:raise HTTPException(404,'UI bulunamadı.')
            try:return FileResponse(self.frontend.asset(release,name))
            except ValueError:raise HTTPException(404,'UI varlığı bulunamadı.') from None
        @app.get('/m/{token}/dashboard.js')
        def js(token:str):return FileResponse(ROOT/'web/dashboard.js',media_type='text/javascript')
        @app.get('/m/{token}/style.css')
        def css(token:str):return FileResponse(ROOT/'web/style.css',media_type='text/css')
        @app.get('/m/{token}/icon.png')
        def icon(token:str):return FileResponse(ROOT/'web/mobile-icon.png')
        @app.get('/m/{token}/monitor')
        def monitor(token:str):
            if self.is_updating():raise HTTPException(409,'Güncelleme sürüyor.')
            return self.monitor() if self.monitor else {'activity':{'state':'idle','kind':'','eli5':[]}}
        @app.get('/m/{token}/discovery.js')
        def discovery_js(token:str):return FileResponse(ROOT/'web/discovery.js',media_type='text/javascript')
        @app.get('/m/{token}/links.js')
        def links_js(token:str):return FileResponse(ROOT/'web/links.js',media_type='text/javascript')
        @app.get('/m/{token}/mobile.js')
        def mobile_js(token:str):return FileResponse(ROOT/'web/mobile.js',media_type='text/javascript')
        @app.get('/m/{token}/discoveries')
        def get_discoveries(token:str):
            if self.is_updating():raise HTTPException(409,'Güncelleme sürüyor.')
            return self.discoveries() if self.discoveries else {'entries':[]}
        @app.post('/shortcut/links')
        async def post_shortcut_link(req:Request):
            if not self.add_link:raise HTTPException(503,'Kaynakça hazır değil.')
            raw=bytearray()
            async for chunk in req.stream():
                raw.extend(chunk)
                if len(raw)>BODY_LIMIT:raise HTTPException(413,'Kaynak bilgisi çok uzun.')
            try:body=json.loads(raw)
            except (ValueError,UnicodeError,RecursionError):raise HTTPException(400,'Geçersiz kaynak bilgisi.') from None
            if not isinstance(body,dict):raise HTTPException(400,'Kaynak bilgisi gerekli.')
            result=await run_in_threadpool(self.add_link,body)
            return {'ok':True,'message':'Kaynak kaydedildi.','kind':result['entries'][-1]['kind']}
        @app.get('/m/{token}/collect')
        def get_collect(token:str,offset:int=0):
            if self.is_updating():raise HTTPException(409,'Güncelleme sürüyor.')
            if not self.collect:raise HTTPException(503,'Collect hazır değil.')
            return self.collect(offset)
        @app.get('/m/{token}/collect/export')
        def get_collect_export(token:str):
            if self.is_updating():raise HTTPException(409,'Güncelleme sürüyor.')
            if not self.export_collect:raise HTTPException(503,'Collect hazır değil.')
            return self.export_collect()
        @app.post('/m/{token}/collect')
        async def post_collect(token:str,req:Request):
            if not self.save_collect:raise HTTPException(503,'Collect hazır değil.')
            return await run_in_threadpool(self.save_collect,await collect_store.read_body(req))
        return app
