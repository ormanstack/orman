"""Local detachable console. No PID-file killing or automatic login startup."""
import fcntl
import json
import os
from pathlib import Path
import select
import shlex
import socket
import subprocess
import sys
import termios
import time
import tty
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parent
PORT = int(os.environ.get('ORMAN_PORT', '8765'))
URL = f'http://127.0.0.1:{PORT}'
LOG = ROOT.parent / '.orman-research.log'
MARKER = '# Orman console (managed)'


def install_alias(root=ROOT, rc=None):
    rc = Path.home()/'.zshrc' if rc is None else Path(rc)
    command = '/bin/bash ' + shlex.quote(str(root/'orman.command'))
    line = 'alias orman=' + shlex.quote(command) + ' ' + MARKER
    old = rc.read_text() if rc.exists() else ''
    lines = [s for s in old.splitlines(keepends=True) if not (s.rstrip().endswith(MARKER) and s.startswith('alias orman='))]
    content = ''.join(lines)
    if content and not content.endswith('\n'): content += '\n'
    new = content + line + '\n'
    if new != old:
        rc.write_text(new)
    return rc


def health():
    try:
        with urllib.request.urlopen(URL+'/api/health', timeout=1) as response:
            data=json.load(response)
        if data.get('console_root') == str(ROOT) and isinstance(data.get('boot'), str):
            return data
    except (OSError, ValueError, AttributeError):
        pass
    return None


def port_busy():
    with socket.socket() as sock:
        sock.settimeout(.5)
        return sock.connect_ex(('127.0.0.1',PORT)) == 0


def update_running():
    try:
        data=Path(os.environ.get('ORMAN_RESEARCH_DATA',ROOT.parent/'orman-research-data')).expanduser()
        return json.loads((data/'core-update.json').read_text()).get('state')=='updating'
    except (OSError,ValueError):return False


def ensure_started(timeout=180):
    # Serialize starts of the independent research server.
    with (ROOT.parent/'.orman-research-console.lock').open('a') as lock:
        end=time.monotonic()+timeout
        while True:
            state=health()
            if state: return state, False
            if update_running():
                if time.monotonic()>=end: raise RuntimeError("Güncelleme henüz bitmedi; günlüğü kontrol et.")
                time.sleep(.5);continue
            try:
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic()>=end: raise RuntimeError('Başlatılan Orman henüz hazır değil; daha sonra yeniden bağlan.')
                time.sleep(.5)
        state=health()
        if state: return state, False
        if port_busy(): raise RuntimeError(f'{PORT} portunda başka veya eski bir sunucu var; ikinci Orman başlatılmadı.')
        env=dict(os.environ, ORMAN_NO_OPEN='1')
        env.pop('ORMAN_BOOT_ID',None)
        with LOG.open('a') as log:
            proc=subprocess.Popen(['/bin/bash',str(ROOT/'orman.command'),'--serve'],cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,pass_fds=(lock.fileno(),))
        print(f'Orman başlatılıyor; terminal kapansa da sunucu çalışabilir.\nKurulum ve sunucu günlüğü: {LOG}',flush=True)
        end=time.monotonic()+timeout
        while time.monotonic()<end:
            state=health()
            if state: return state, True
            if proc.poll() is not None: raise RuntimeError(f'Orman başlatılamadı. Günlük: {LOG}')
            time.sleep(.5)
        raise RuntimeError(f'Sağlık kontrolü henüz yanıt vermedi. Günlük: {LOG}. Tekrar orman yazabilirsin.')


def request_stop(state):
    req=urllib.request.Request(URL+'/api/console/stop',data=json.dumps({'boot':state['boot']}).encode(),headers={'Content-Type':'application/json','X-Orman-Console':'1'},method='POST')
    try:
        with urllib.request.urlopen(req,timeout=5) as r: return bool(json.load(r).get('ok')), 'Orman kapanıyor.'
    except urllib.error.HTTPError as exc:
        try: message=json.load(exc).get('detail',str(exc))
        except (ValueError,OSError): message=str(exc)
        return False,str(message)
    except OSError as exc: return False,str(exc)


def console():
    state, started=ensure_started()
    print(('Orman başlatıldı.' if started else 'Çalışan Orman’a bağlanıldı.') + '\n'+URL,flush=True)
    if os.environ.get('ORMAN_NO_OPEN')!='1' and sys.platform=='darwin':
        subprocess.run(['open',URL],check=False)
    if not sys.stdin.isatty(): return
    print('S: Orman’ı durdur | Q / Ctrl+C: yalnızca terminalden ayrıl | B: tarayıcıyı aç',flush=True)
    fd=sys.stdin.fileno(); settings=termios.tcgetattr(fd)
    file=None; missing=0; stopped=False; last_boot=state['boot']
    try:
        tty.setcbreak(fd)
        if LOG.exists():
            file=LOG.open('rb'); file.seek(max(0,LOG.stat().st_size-4096))
            if file.tell(): file.readline()
        while True:
            if file:
                chunk=file.read(16384)
                if chunk: print(chunk.decode('utf-8','replace'),end='',flush=True)
            elif LOG.exists(): file=LOG.open('rb')
            state=health()
            if state:
                missing=0
                if state['boot']!=last_boot:
                    last_boot=state['boot']; print('\nYeni Orman sürecine bağlanıldı.',flush=True)
            else:
                missing+=1
                if missing>=5 and not update_running():
                    print('\nOrman artık yanıt vermiyor. Yeniden bağlanmak için orman yaz.',flush=True); break
            if select.select([fd],[],[],.8)[0]:
                key=os.read(fd,1).lower()
                if key in (b'q',b'\x04',b''): break
                if key==b'b' and sys.platform=='darwin': subprocess.run(['open',URL],check=False)
                if key==b's':
                    if not state: print('\nSunucuya şu anda ulaşılamıyor.',flush=True); continue
                    ok,msg=request_stop(state); print('\n'+msg,flush=True)
                    if ok: stopped=True; break
    except KeyboardInterrupt: pass
    finally:
        if file: file.close()
        termios.tcsetattr(fd,termios.TCSADRAIN,settings)
    print('\nKonsol kapandı.' if stopped else '\nKonsoldan ayrıldın; çalışan Orman durdurulmadı.',flush=True)


def main():
    args=sys.argv[1:]
    if args==['--install-alias']:
        rc=install_alias(); print(f'Alias eklendi: {rc}\nYeni terminal aç veya source ~/.zshrc çalıştır.'); return 0
    if args==['--stop']:
        state=health()
        if not state: print('Bu Orman sunucusu çalışmıyor veya yanıt vermiyor.'); return 1
        ok,msg=request_stop(state); print(msg); return 0 if ok else 1
    if args not in ([],['--console']): print('Kullanım: orman [--stop | --install-alias]'); return 2
    try: console(); return 0
    except KeyboardInterrupt: return 0
    except (OSError,RuntimeError) as exc: print(exc,file=sys.stderr); return 1

if __name__=='__main__': sys.exit(main())
