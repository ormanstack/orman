"""Bounded Git uploads, using the saved token only in child environment.
Remote archive bytes are independently read by github_offload before cleanup.
"""
import base64, hashlib, os, signal, subprocess, tempfile, time
from pathlib import Path

class Stopped(Exception):pass

class BatchGit:
    def __init__(self,client,stop,remote=None):
        self.client=client;self.stop=stop;self.tmp=tempfile.TemporaryDirectory(prefix='orman-offload-git-');self.path=self.tmp.name
        self.env={k:v for k,v in os.environ.items() if not k.startswith('GIT_')}
        self.env.update(GIT_CONFIG_NOSYSTEM='1',GIT_CONFIG_GLOBAL=os.devnull,GIT_TERMINAL_PROMPT='0',GIT_LFS_SKIP_SMUDGE='1',GIT_CONFIG_COUNT='2',GIT_CONFIG_KEY_0='http.https://github.com/.extraheader',GIT_CONFIG_VALUE_0='Authorization: Basic '+base64.b64encode(('x-access-token:'+getattr(client,'token','')).encode()).decode(),GIT_CONFIG_KEY_1='http.followRedirects',GIT_CONFIG_VALUE_1='false')
        try:
            self.run('init','--quiet','--bare');self.run('remote','add','origin',remote or 'https://github.com/'+client.repo+'.git')
            self.run('config','remote.origin.promisor','true');self.run('config','remote.origin.partialclonefilter','blob:none')
            self.run('config','user.name','Orman Research');self.run('config','user.email','orman-research@users.noreply.github.com')
            self.run('fetch','--quiet','--depth=1','--filter=blob:none','origin','refs/heads/'+client.branch)
            self.head=self.run('rev-parse','FETCH_HEAD').strip().decode();self.run('read-tree',self.head)
            self.tree={}
            for line in self.run('ls-tree','-rz',self.head).split(b'\0'):
                if line:
                    meta,name=line.split(b'\t',1);mode,typ,sha=meta.split();self.tree[name.decode('utf-8')]=(mode.decode(),sha.decode())
        except BaseException:self.close();raise
    def run(self,*args,data=None):
        if self.stop.is_set():raise Stopped()
        # No command or stderr is exposed: it can contain credentials from external tooling.
        try:
            p=subprocess.Popen(['git','-C',self.path,'-c','core.hooksPath='+os.devnull,*args],env=self.env,stdin=subprocess.PIPE if data is not None else subprocess.DEVNULL,stdout=subprocess.PIPE,stderr=subprocess.PIPE,start_new_session=True)
        except OSError:raise ValueError('Git komutu bulunamadı. macOS Command Line Tools gerekli.') from None
        try:
            start=time.monotonic();first=True
            while True:
                try:out,err=p.communicate(input=data if first else None,timeout=.5);break
                except subprocess.TimeoutExpired:
                    first=False
                    if self.stop.is_set():raise Stopped()
                    if time.monotonic()-start>1200:raise ValueError('Git işlemi zaman aşımına uğradı.')
            if p.returncode:raise ValueError('Git '+args[0]+' başarısız. Bağlantıyı, repo yetkisini ve boyut sınırını kontrol et.')
            return out
        finally:
            if p.poll() is None:
                try:os.killpg(p.pid,signal.SIGTERM)
                except ProcessLookupError:pass
                try:p.communicate(timeout=2)
                except subprocess.TimeoutExpired:
                    try:os.killpg(p.pid,signal.SIGKILL)
                    except ProcessLookupError:pass
                    p.communicate()
    def contains(self,name):return name in self.tree
    def put_many(self,files):
        entries=[];new={};n=0
        for name,b in files.items():
            sha=hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()
            if name in self.tree:
                if self.tree[name]!=('100644',sha):raise ValueError('Uzak arşiv yolu farklı içerik taşıyor; üzerine yazılmadı.')
                continue
            actual=self.run('hash-object','-w','--stdin',data=b).strip().decode()
            if sha!=actual:raise ValueError('Git nesne doğrulaması başarısız.')
            entries.append(('100644 '+sha+'\t'+name+'\0').encode());new[name]=('100644',sha);n+=len(b)
        if not entries:return 0
        self.run('update-index','-z','--index-info',data=b''.join(entries));tree=self.run('write-tree').strip().decode()
        commit=self.run('commit-tree',tree,'-p',self.head,'-m','Archive Orman research batch').strip().decode()
        self.run('push','--quiet','origin',commit+':refs/heads/'+self.client.branch)
        self.head=commit;self.tree.update(new);return n
    def close(self):self.tmp.cleanup()
