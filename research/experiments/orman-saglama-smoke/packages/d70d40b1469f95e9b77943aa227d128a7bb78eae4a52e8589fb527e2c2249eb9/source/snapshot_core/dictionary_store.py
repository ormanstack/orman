"""Independent, revisioned Collect dictionary. No learning or Brain write path."""
import json, os, sqlite3, uuid, unicodedata
from contextlib import contextmanager
from fastapi import HTTPException
from collect_store import now, text, normalized
from fastapi.responses import JSONResponse

SEEDS = [('Renkler','Kırmızı\nMavi\nYeşil\nSarı'),('Meyveler','Elma\nArmut\nMuz\nKiraz'),('Hayvanlar','Kedi\nKöpek\nKuş\nAt'),('Geometrik şekiller','Daire\nÜçgen\nKare'),('Eylemler','Almak\nVermek\nAçmak\nKapatmak')]

def key(s):
    return normalized(s)

@contextmanager
def connection(data):
    data.mkdir(parents=True,exist_ok=True)
    path=data/'collect-dictionary.sqlite3'
    if path.is_symlink():raise ValueError('Geçersiz Dictionary dosyası.')
    fd=os.open(path,os.O_CREAT|os.O_RDWR,0o600);os.close(fd);os.chmod(path,0o600)
    db=sqlite3.connect(path,timeout=5)
    db.row_factory=sqlite3.Row
    try:
        with db:
            db.execute('BEGIN IMMEDIATE')
            db.execute('CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)')
            db.execute('CREATE TABLE IF NOT EXISTS groups (id TEXT PRIMARY KEY, title_key TEXT NOT NULL, revision INTEGER NOT NULL, archived INTEGER NOT NULL, payload TEXT NOT NULL)')
            db.execute('CREATE UNIQUE INDEX IF NOT EXISTS active_title ON groups(title_key) WHERE archived=0')
            db.execute('CREATE TABLE IF NOT EXISTS history (id TEXT NOT NULL, revision INTEGER NOT NULL, payload TEXT NOT NULL, PRIMARY KEY(id,revision))')
            if not db.execute("SELECT 1 FROM meta WHERE key='seed_v1'").fetchone():
                for title,content in SEEDS:
                    save(db, title,content,'assistant_example',None,False)
                db.execute("INSERT INTO meta VALUES ('seed_v1','1')")
            yield db
    finally:db.close()

def validate(body):
    title=text(body.get('title'),160).strip()
    content=text(body.get('content'),30000,False)
    lines=[s for s in content.splitlines() if s.strip()]
    if len(lines)>500 or any(len(s)>500 for s in lines):raise ValueError('En fazla 500 satır; her satır en fazla 500 karakter.')
    keys=[key(s) for s in lines]
    seen=set();duplicates=[]
    for line,k in zip(lines,keys):
        if k in seen and k not in [key(x) for x in duplicates]:duplicates.append(line.strip())
        seen.add(k)
    if duplicates:raise ValueError('Aynı başlıkta tekrarlanan öğe: '+', '.join(duplicates[:5])+('…' if len(duplicates)>5 else ''))
    return title,content

def save(db,title,content,origin,old,archived):
    stamp=now(); ident=old['id'] if old else uuid.uuid4().hex; rev=old['revision']+1 if old else 1
    item=dict(id=ident,title=title,content=content,revision=rev,created=old['created'] if old else stamp,updated=stamp,origin=origin,initial_origin=old['initial_origin'] if old else origin,status='raw',archived=archived)
    payload=json.dumps(item,ensure_ascii=False)
    if old:db.execute('UPDATE groups SET title_key=?,revision=?,archived=?,payload=? WHERE id=?',(key(title),rev,int(archived),payload,ident))
    else:db.execute('INSERT INTO groups VALUES (?,?,?,?,?)',(ident,key(title),rev,int(archived),payload))
    db.execute('INSERT INTO history VALUES (?,?,?)',(ident,rev,payload))
    return item

def list_groups(data):
    with connection(data) as db:
        entries=[json.loads(r[0]) for r in db.execute('SELECT payload FROM groups ORDER BY rowid')]
        active=[e for e in entries if not e['archived']]
        memberships={}
        for e in active:
            for line in e['content'].splitlines():
                if line.strip():memberships.setdefault(key(line),set()).add(e['id'])
        for e in active:
            seen=set();duplicates=[];overlaps=[]
            for line in e['content'].splitlines():
                if not line.strip():continue
                k=key(line)
                if k in seen and line.strip() not in duplicates:duplicates.append(line.strip())
                if len(memberships[k])>1 and line.strip() not in overlaps:overlaps.append(line.strip())
                seen.add(k)
            if duplicates:e['duplicate_items']=duplicates
            if overlaps:e['shared_items']=overlaps
            if sum(key(x['title'])==key(e['title']) for x in active)>1:e['duplicate_title']=True
        return {'entries':entries, 'training_enabled':False}

def mutate(data,body):
    action=body.get('action','create')
    if action not in ('create','update','archive','restore'):raise ValueError('Geçersiz Dictionary işlemi.')
    with connection(data) as db:
        old=None
        if action!='create':
            ident=body.get('id');rev=body.get('revision')
            if not isinstance(ident,str) or len(ident)!=32 or type(rev) is not int or rev<1:raise ValueError('Geçersiz kayıt kimliği.')
            row=db.execute('SELECT payload FROM groups WHERE id=? AND revision=?',(ident,rev)).fetchone()
            if not row:raise HTTPException(409,'Kayıt değişmiş. Listeyi yenile.')
            old=json.loads(row[0])
            if action=='update' and old['archived']:raise HTTPException(409,'Önce arşivden geri al.')
            if action in ('archive','restore') and old['archived']==(action=='archive'):raise HTTPException(409,'Kayıt zaten bu durumda.')
        title,content=validate(body) if action in ('create','update') else (old['title'],old['content'])
        if action!='archive' and any(key(e['title'])==key(title) and e['id']!=(old['id'] if old else '') for e in (json.loads(r[0]) for r in db.execute('SELECT payload FROM groups WHERE archived=0'))):raise HTTPException(409,'Bu başlık zaten var.')
        item=save(db,title,content,'manual' if action in ('create','update') else old['origin'],old,action=='archive')
        return {'ok':True,'entry':item}

def export(data):
    with connection(data) as db:
        return JSONResponse({'schema':'orman-collect-dictionary-v1','training_enabled':False,'history':[json.loads(r[0]) for r in db.execute('SELECT payload FROM history ORDER BY rowid')]},headers={'Content-Disposition':'attachment; filename=orman-dictionary.json','Cache-Control':'no-store'})
