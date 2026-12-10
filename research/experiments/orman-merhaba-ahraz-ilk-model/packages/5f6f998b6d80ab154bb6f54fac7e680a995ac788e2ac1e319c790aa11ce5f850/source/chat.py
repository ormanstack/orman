"""Local interactive inspection of a completed report; no tools or Brain writes."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):os.environ[k]='1'
import argparse,json,hashlib,base64,zipfile
from pathlib import Path
from tokenizer import build_tokenizer
from model import TinyLM
p=argparse.ArgumentParser();p.add_argument('report');a=p.parse_args();f=Path(a.report)
if f.suffix=='.zip':
    with zipfile.ZipFile(f) as z:
        names=[n for n in z.namelist() if n.rsplit('/',1)[-1]=='orman-merhaba-ahraz-ilk-model.json'];assert len(names)==1; r=json.loads(z.read(names[0]))
else:r=json.loads(f.read_text())
assert r['state']=='complete' and not r['quick'] and r['version']=='orman-merhaba-ahraz-ilk-model'
t=build_tokenizer(r['tokenizer']['kind']);assert t.config()==r['tokenizer'];c=r['checkpoint'];assert hashlib.sha256(base64.b64decode(c['weights'])).hexdigest()==c['sha256'];m=TinyLM.restore(r['model_config'],c['weights']);history=[]
print('Deneysel Ahraz — /reset: bağlamı temizle, /quit: çık. Araçlar kapalı.')
while True:
    try:s=input('Sen: ')
    except (EOFError,KeyboardInterrupt):break
    if s=='/quit':break
    if s=='/reset':history=[];continue
    try:ids=t.encode(s)
    except ValueError as e:print(e);continue
    prefix=history+[t.user]+ids+[t.end,t.ahraz];g=m.generate(prefix,t);print('Ahraz:',g['text'],'' if g['ended'] else '[uzunluk sınırı]');history=prefix+t.encode(g['text'])+[t.end]
