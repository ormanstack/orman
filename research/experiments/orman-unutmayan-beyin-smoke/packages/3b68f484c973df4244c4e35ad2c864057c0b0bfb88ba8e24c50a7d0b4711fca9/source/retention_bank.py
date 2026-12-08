import random,hashlib,json
from bank import row,OPS,audit,audit_calls,encode
from extra import banks,generate
# Old task includes math, ordinary chat, and incomplete math requests, but no OCR or file references.
# New task includes OCR commands and file-related controls. No old math requests in new-task bank.
FILE_WORDS=('ocr','dosya','görsel','metin','yazı','tara','resim')
def file_related(r):
 return any('_' in w and '.' in w for w in r['words']) or any(k in r['text'].lower() for k in FILE_WORDS)
def old(r):return r['labels'][0]==0 or (r['labels'][0] in (2,3) and not file_related(r))
def new(r):return r['labels'][0]==1 or (r['labels'][0] in (2,3) and file_related(r))
FRESH={'+':['{a} sayısına {b} ekleyip sonucu söyle.','{b} eklenince {a} kaç olur?','{a} ve {b} toplansa ne çıkar?'], '-':['{a} içinden {b} çıkarınca ne kalıyor?','{b} eksilt {a} sayısından.','{a} sayısından {b} düşülürse kaç kalır?'], '*':['{a} sayısını {b} katına çıkar.','{a} ile {b} çarpıldığında kaç olur?','{a} sayısını {b} ile çarpmak istiyorum.'], '/':['{a} sayısını {b} eşit kısma ayır.','{a} sayısını {b} ile bölüp sonucu söyle.','{b} eşit gruba pay et {a} sayısını.']}
FO=['{f} üzerindeki yazıları metin halinde ver.','{f} dosyasını yazıya çevirir misin?','{f} içindeki metni okuyup aktar.','OCR ile {f} dosyasını oku.']
FN=['{a} sayısını not ettim.','Bugün çok yoruldum.','Selam, keyfin nasıl?','{f} dosyasını dün okuduk.','{f} dosyasını okumana gerek yok.']
FC=['{a} sayısını bir değere böl.','Bir sayı ile {a} sayısını çarp.','Bir görseli yazıya çevir.','Dosya için OCR yapar mısın?']
def make():
 b=banks();tr=b['train']+b['rich'];dev=b['new_values']+b['new_forms']+b['both'];diagnostic=b['final']
 fresh=generate('retention_fresh',FRESH,FO,FN,FC,list(range(1001,1999,3)),['taslak','defter','baski','etiket'],16,987)
 out={'old_train':[r for r in tr if old(r)],'new_train':[r for r in tr if new(r)],'old_dev':[r for r in dev if old(r)],'new_dev':[r for r in dev if new(r)],'old_diagnostic':[r for r in diagnostic if old(r)],'new_diagnostic':[r for r in diagnostic if new(r)],'old_final':[r for r in fresh if old(r)],'new_final':[r for r in fresh if new(r)]}
 for k,rs in out.items():assert rs and len({r['text'] for r in rs})==len(rs)
 assert all(r['labels'][0]!=1 and not file_related(r) for r in out['old_train'])
 assert all(r['labels'][0]!=0 for r in out['new_train'])
 audit_calls(out);meta=audit(out)
 return out,meta
if __name__=='__main__':
 b,m=make();print(json.dumps(m,ensure_ascii=False,indent=2))
