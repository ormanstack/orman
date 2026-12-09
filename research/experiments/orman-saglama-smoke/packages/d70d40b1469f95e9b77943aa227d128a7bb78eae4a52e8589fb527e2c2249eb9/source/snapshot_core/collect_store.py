"""Local raw human-authored examples. Never consumed by training or tool execution."""
import json, os, sqlite3, uuid, unicodedata
from collections import Counter
from contextlib import closing
from datetime import datetime, timezone
from fastapi import HTTPException
from fastapi.responses import JSONResponse

BODY_LIMIT=512*1024
TEXT_LIMIT=8000
MAX_MESSAGES=120
PAGE_SIZE=30
MAX_BATCH=500
INGEST_LIMIT=256*1024

def now():return datetime.now(timezone.utc).isoformat(timespec='seconds')

def connect(data):
    data.mkdir(parents=True,exist_ok=True)
    path=data/'collect.sqlite3'
    if path.is_symlink():raise ValueError('Geçersiz Collect dosyası.')
    fd=os.open(path,os.O_CREAT|os.O_RDWR,0o600);os.close(fd);os.chmod(path,0o600)
    conn=sqlite3.connect(path,timeout=5)
    try:
        conn.execute('CREATE TABLE IF NOT EXISTS examples (id TEXT PRIMARY KEY, created TEXT NOT NULL, updated TEXT NOT NULL, revision INTEGER NOT NULL, payload TEXT NOT NULL)')
        conn.commit();return conn
    except BaseException:conn.close();raise

def text(value,limit,required=True):
    if not isinstance(value,str) or len(value)>limit or '\x00' in value or (required and not value.strip()):raise ValueError('Metin boş veya çok uzun.')
    try:value.encode('utf-8')
    except UnicodeError:raise ValueError('Geçersiz metin.') from None
    return value

def validate(body):
    if not isinstance(body,dict):raise ValueError('Kayıt gerekli.')
    kind=body.get('kind');note=text(body.get('note',''),2000,False)
    if kind=='sentence':return {'kind':kind,'text':text(body.get('text'),TEXT_LIMIT),'note':note}
    if kind!='conversation':raise ValueError('Geçersiz kayıt türü.')
    messages=body.get('messages')
    if not isinstance(messages,list) or not 1<=len(messages)<=MAX_MESSAGES:raise ValueError('Sohbet 1–120 mesaj içermeli.')
    out=[]
    for m in messages:
        if not isinstance(m,dict) or m.get('role') not in ('user','ahraz'):raise ValueError('Geçersiz konuşmacı.')
        out.append({'role':m['role'],'text':text(m.get('text'),TEXT_LIMIT)})
    return {'kind':kind,'messages':out,'note':note}

def decode(row):
    ident,created,updated,rev,payload=row
    return dict(json.loads(payload),id=ident,created=created,updated=updated,revision=rev,origin='manual',status='raw')

def normalized(value):
    # Turkish case, canonical Unicode and whitespace only. Do not erase punctuation.
    return ' '.join(unicodedata.normalize('NFC',value).translate(str.maketrans({'I':'ı','İ':'i'})).lower().split())

def content_key(entry):
    if entry['kind']=='sentence':return ('sentence',normalized(entry['text']))
    return ('conversation',tuple((m['role'],normalized(m['text'])) for m in entry['messages']))

def duplicate_key(entry):
    # Different notes may describe different observations: retain them, flag overlap.
    return (content_key(entry),unicodedata.normalize('NFC',entry.get('note','')).strip())

def existing(db):
    return [(ident,json.loads(payload)) for ident,payload in db.execute('SELECT id,payload FROM examples')]

def list_entries(data,offset=0,ids=""):
    if type(offset) is not int or offset<0:raise ValueError('Geçersiz sayfa.')
    with closing(connect(data)) as db:
        if ids:
            import re
            selected=ids.split(',')
            if len(selected)>100 or any(not re.fullmatch(r'[0-9a-f]{32}',x) for x in selected):raise ValueError('Geçersiz oturum kayıtları.')
            where=' WHERE id IN ('+','.join('?' for _ in selected)+')'
            total=db.execute('SELECT COUNT(*) FROM examples'+where,selected).fetchone()[0]
            rows=db.execute('SELECT * FROM examples'+where+' ORDER BY updated DESC,rowid DESC',selected).fetchall()
        else:
            total=db.execute('SELECT COUNT(*) FROM examples').fetchone()[0]
            rows=db.execute('SELECT * FROM examples ORDER BY updated DESC,rowid DESC LIMIT ? OFFSET ?',(PAGE_SIZE,offset)).fetchall()
        counts=Counter(content_key(e) for _,e in existing(db))
    entries=[decode(r) for r in rows]
    for e in entries:
        n=counts[content_key(e)]-1
        if n:e['duplicate_matches']=n
    return {'entries':entries,'total':total,'offset':offset,'page_size':PAGE_SIZE,'duplicate_extra_count':sum(n-1 for n in counts.values())}

def sentence_batch(raw,note=''):
    raw=text(raw,INGEST_LIMIT)
    lines=[line for line in raw.splitlines() if line.strip()]
    if not 1<=len(lines)<=MAX_BATCH:raise ValueError('1–500 dolu cümle satırı gerekli.')
    return [validate({'kind':'sentence','text':line,'note':note}) for line in lines]

def parse_ingest(raw):
    raw=text(raw,INGEST_LIMIT)
    if len(raw.encode('utf-8'))>INGEST_LIMIT:raise ValueError('TXT en fazla 256 KB olabilir.')
    lines=raw.removeprefix('\ufeff').splitlines()
    if not lines:raise ValueError('TXT başlığı gerekli.')
    header=lines[0].strip().lower()
    if header=='@cumle':return sentence_batch('\n'.join(lines[1:]))
    if header!='@sohbet':raise ValueError('İlk satır @cumle veya @sohbet olmalı.')
    messages=[{'role':'user' if i%2==0 else 'ahraz','text':line} for i,line in enumerate(line for line in lines[1:] if line.strip())]
    return [validate({'kind':'conversation','messages':messages})]

def insert_batch(data,entries):
    # Validate the whole batch first. Skip only matching content AND note.
    entries=[validate(e) for e in entries]
    payloads=[json.dumps(e,ensure_ascii=False) for e in entries]
    if any(len(p.encode('utf-8'))>BODY_LIMIT for p in payloads):raise ValueError('Kayıt çok uzun.')
    stamp=now();ids=[];skipped=0;overlap=0
    with closing(connect(data)) as db,db:
        db.execute('BEGIN IMMEDIATE')
        old=existing(db);seen={duplicate_key(e) for _,e in old};contents={content_key(e) for _,e in old}
        for e,p in zip(entries,payloads):
            k=duplicate_key(e);c=content_key(e)
            if k in seen:skipped+=1;continue
            if c in contents:overlap+=1
            ident=uuid.uuid4().hex
            db.execute('INSERT INTO examples VALUES (?,?,?,?,?)',(ident,stamp,stamp,1,p));ids.append(ident)
            seen.add(k);contents.add(c)
    return {'ok':True,'count':len(ids),'ids':ids,'duplicates_skipped':skipped,'context_overlaps':overlap}

def mutate(data,body):
    action=body.get('action','create');stamp=now()
    if action=='sentences':return insert_batch(data,sentence_batch(body.get('text'),body.get('note','')))
    if action=='ingest':return insert_batch(data,parse_ingest(body.get('text')))
    if action not in ('create','update','delete'):raise ValueError('Geçersiz işlem.')
    payload=None if action=='delete' else json.dumps(validate(body),ensure_ascii=False)
    if payload is not None and len(payload.encode('utf-8'))>BODY_LIMIT:raise ValueError('Kayıt çok uzun.')
    overlap=0
    with closing(connect(data)) as db,db:
        db.execute('BEGIN IMMEDIATE')
        if action=='create':
            entry=json.loads(payload);old=existing(db)
            if any(duplicate_key(e)==duplicate_key(entry) for _,e in old):raise HTTPException(409,'Bu kayıt zaten var. Tekrar eklenmedi.')
            overlap=int(any(content_key(e)==content_key(entry) for _,e in old))
            ident=uuid.uuid4().hex
            db.execute('INSERT INTO examples VALUES (?,?,?,?,?)',(ident,stamp,stamp,1,payload))
        else:
            ident=body.get('id');rev=body.get('revision')
            if not isinstance(ident,str) or len(ident)!=32 or type(rev) is not int or rev<1:raise ValueError('Geçersiz kayıt kimliği.')
            if action=='update':
                row=db.execute('SELECT payload FROM examples WHERE id=? AND revision=?',(ident,rev)).fetchone()
                if not row:raise HTTPException(409,'Kayıt değişmiş veya silinmiş. Listeyi yenile.')
                entry=json.loads(payload);previous=json.loads(row[0]);others=[e for i,e in existing(db) if i!=ident]
                if duplicate_key(entry)!=duplicate_key(previous) and any(duplicate_key(e)==duplicate_key(entry) for e in others):raise HTTPException(409,'Bu değişiklik başka bir kaydın tekrarı olur.')
                overlap=int(any(content_key(e)==content_key(entry) for e in others))
                cur=db.execute('UPDATE examples SET payload=?,updated=?,revision=revision+1 WHERE id=? AND revision=?',(payload,stamp,ident,rev))
            else:cur=db.execute('DELETE FROM examples WHERE id=? AND revision=?',(ident,rev))
            if cur.rowcount!=1:raise HTTPException(409,'Kayıt değişmiş veya silinmiş. Listeyi yenile.')
    return {'ok':True,'id':ident,'context_overlaps':overlap}

def export(data):
    with closing(connect(data)) as db:rows=db.execute('SELECT * FROM examples ORDER BY created,rowid').fetchall()
    return JSONResponse({'schema':'orman-collect-v1','entries':[decode(r) for r in rows]},headers={'Content-Disposition':'attachment; filename=orman-collect.json','Cache-Control':'no-store'})

async def read_body(req):
    raw=bytearray()
    async for chunk in req.stream():
        raw.extend(chunk)
        if len(raw)>BODY_LIMIT:raise HTTPException(413,'Collect kaydı çok uzun.')
    try:body=json.loads(raw)
    except (ValueError,UnicodeError,RecursionError):raise HTTPException(400,'Geçersiz kayıt.') from None
    if not isinstance(body,dict):raise HTTPException(400,'Kayıt gerekli.')
    return body
