"""Best-effort Trash of the exact successful upload, never other files."""
import hashlib, os, stat, uuid
from pathlib import Path
from urllib.parse import unquote


def receipt(raw, header):
    if not header:return None
    try:name=unquote(header,errors='strict')
    except UnicodeError:return None
    if not name or len(name.encode('utf-8'))>255 or name.startswith('.') or any(c in name for c in '/\\') or any(ord(c)<32 or ord(c)==127 for c in name) or not name.lower().endswith('.zip'):return None
    return {'name':name,'size':len(raw),'sha256':hashlib.sha256(raw).hexdigest()}


def cleanup(record, home=None):
    if not record:return 'skipped'
    # Validate even when receipt comes from persisted update staging.
    try:
        name=record['name'];size=record['size'];digest=record['sha256']
        if not isinstance(name,str) or not name or name.startswith('.') or any(c in name for c in '/\\') or any(ord(c)<32 or ord(c)==127 for c in name) or not name.lower().endswith('.zip') or len(name.encode('utf-8'))>255:return 'skipped'
        if type(size) is not int or size<0 or size>16*1024*1024 or not isinstance(digest,str) or len(digest)!=64:return 'skipped'
        home=Path.home() if home is None else Path(home)
        downloads=home/'Downloads';trash=home/'.Trash'
        if downloads.is_symlink() or not downloads.is_dir():return 'skipped'
        src=downloads/name
        fd=os.open(src,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK)
        with os.fdopen(fd,'rb') as f:
            before=os.fstat(f.fileno())
            if not stat.S_ISREG(before.st_mode) or before.st_size!=size:return 'skipped'
            if hashlib.sha256(f.read(size+1)).hexdigest()!=digest:return 'skipped'
            current=src.lstat()
            if not stat.S_ISREG(current.st_mode) or (before.st_dev,before.st_ino,before.st_size,before.st_mtime_ns,before.st_ctime_ns)!=(current.st_dev,current.st_ino,current.st_size,current.st_mtime_ns,current.st_ctime_ns):return 'skipped'
            if trash.is_symlink():return 'skipped'
            trash.mkdir(mode=0o700,exist_ok=True)
            if not trash.is_dir():return 'skipped'
            dst=trash/name
            if os.path.lexists(dst):dst=trash/('orman-'+uuid.uuid4().hex+'.zip')
            # Never overwrite a Trash entry; link then unlink also works on macOS.
            # If Trash is on a different filesystem or access is denied, retain ZIP.
            os.link(src,dst,follow_symlinks=False)
            linked=dst.lstat();now=src.lstat()
            if not stat.S_ISREG(linked.st_mode) or (linked.st_dev,linked.st_ino)!=(before.st_dev,before.st_ino) or (now.st_dev,now.st_ino)!=(before.st_dev,before.st_ino):
                dst.unlink();return 'skipped'
            src.unlink()
        return 'trashed'
    except (OSError,ValueError,TypeError,KeyError,UnicodeError):return 'skipped'
