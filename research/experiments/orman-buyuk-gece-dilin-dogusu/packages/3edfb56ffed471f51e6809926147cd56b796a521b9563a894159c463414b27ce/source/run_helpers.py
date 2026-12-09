import json,os
from pathlib import Path
def emit(k,v):print(k+' '+json.dumps(v,ensure_ascii=False,allow_nan=False,separators=(',',':')),flush=True)
def save(p,o):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix('.tmp');q.write_text(json.dumps(o,ensure_ascii=False,allow_nan=False,separators=(',',':')),encoding='utf-8');os.replace(q,p)
