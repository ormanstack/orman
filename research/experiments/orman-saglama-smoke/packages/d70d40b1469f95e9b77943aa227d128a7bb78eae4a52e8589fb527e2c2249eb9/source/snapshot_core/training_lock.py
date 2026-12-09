"""One cooperative training lease per data directory (macOS/Linux flock).
A child inherits the open file description; closing a parent does not release
its child's lease. Never unlink the lock file or explicitly unlock it.
"""
import os,fcntl,functools,contextlib,subprocess
from pathlib import Path
ENV='ORMAN_TRAIN_LEASE_FD'
_active=None

class LeaseBusy(ValueError):pass

@contextlib.contextmanager
def lease(data=None, *, inherit=False):
    if data is None:
        from paths import DATA
        data=DATA
    data=Path(data).resolve();data.mkdir(parents=True,exist_ok=True)
    path=data/'training.lock'
    fd=None
    try:
        if inherit and ENV in os.environ:
            candidate=int(os.environ[ENV]);st=os.fstat(candidate);want=path.stat()
            if (st.st_dev,st.st_ino)!=(want.st_dev,want.st_ino):raise ValueError('Eğitim kilidi veri diziniyle uyuşmuyor.')
            fd=os.dup(candidate)
        else:fd=os.open(path,os.O_CREAT|os.O_RDWR,0o600)
        try:fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise LeaseBusy('Başka bir Lab süreci çalışıyor.') from None
        yield fd
    finally:
        if fd is not None:os.close(fd)

def busy(data=None):
    try:
        with lease(data):return False
    except ValueError:return True

def child_options(fd,data=None,env=None):
    e=dict(os.environ if env is None else env);e[ENV]=str(fd)
    if data is not None:e['ORMAN_DATA']=str(Path(data).resolve())
    return {'env':e,'pass_fds':(fd,)}

def locked(fn):
    @functools.wraps(fn)
    def wrapped(*a,**kw):
        global _active
        if _active is not None:return fn(*a,**kw)
        with lease(inherit=True) as fd:
            _active=fd
            try:return fn(*a,**kw)
            finally:_active=None
    return wrapped

def worker_options():
    if _active is None:raise RuntimeError('Training lease missing')
    return child_options(_active)
