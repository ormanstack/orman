"""Read-only SQLite transaction. Mirrors 0.9.58 dialogue export without setup/writes."""
import sqlite3,json,hashlib,unicodedata
from pathlib import Path
from contextlib import closing

def norm(s):return ' '.join(unicodedata.normalize('NFC',s).translate(str.maketrans({'I':'ı','İ':'i'})).lower().split())
def digest(messages):return hashlib.sha256(json.dumps(messages,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def snapshot(data):
    p=Path(data)/'collect.sqlite3'
    if not p.is_file() or p.is_symlink():raise ValueError('Yerel Collect veritabanı bulunamadı veya bağlantı dosyası.')
    with closing(sqlite3.connect(p.resolve().as_uri()+'?mode=ro',uri=True,timeout=5)) as db:
        db.execute('PRAGMA query_only=ON');db.execute('BEGIN')
        history={(i,r,h):d for i,r,h,d in db.execute('SELECT source_id,source_revision,source_hash,decision FROM manual_teaching_events WHERE scope=? ORDER BY event',('daily_dialogue_v1',))}
        out=[];seen=set()
        for i,r,payload in db.execute('SELECT id,revision,payload FROM examples ORDER BY created,rowid'):
            row=json.loads(payload)
            if row['kind']!='conversation':continue
            ms=row['messages'];h=digest(ms)
            if history.get((i,r,h))!='approve':continue
            if len(ms)<2 or len(ms)%2 or not all(m['role']==('user' if j%2==0 else 'ahraz') and isinstance(m['text'],str) and m['text'].strip() for j,m in enumerate(ms)):continue
            key=tuple((m['role'],norm(m['text'])) for m in ms)
            if key in seen:continue
            seen.add(key);out.append(dict(source_id=i,source_revision=r,source_hash=h,messages=ms))
        db.rollback()
    return out
