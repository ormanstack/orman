import argparse, json, os, time, traceback
from pathlib import Path
import numpy as np
import data as d, relative as a, parent_run as pr, contrast_data as cd, dual_data as dd
ID='orman-uc-beceri-smoke-01'
MODES=('control','masked','boundary','both')
CONDITIONS=('normal','sink_off','two_starts','target_span','exact_start','exact_with_sink')
JOBS=[('preflight',None)]+[('probe',[m,s]) for m in MODES for s in d.SEEDS]
def exam():
 rows=[]
 for v in cd.exam():
  if v['prefix']=='neutral' or int(v['pair'].split('/')[1])>=3:continue
  roots=[r for r in cd.POOLS[v['pair'].split('/')[0]] if r in v['q']]
  # Distractor root is in the prefix; only role sentence supplies oracle candidates.
  start=v['q'].find('. ')+2 if v['prefix']=='distractor' else 0
  roots=[r for r in roots if r in v['q'][start:]]
  assert len(roots)==2 and v['a'] in roots
  ix=[v['q'].index(r,start) for r in roots];assert v['anchor'] in ix
  rows.append({**v,'candidates':ix,'other':next(r for r in roots if r!=v['a'])})
 assert len(rows)==144
 return rows

def evaluate(p,x,rows,condition):
 rec=[]
 for i in range(0,len(rows),24):
  rr=rows[i:i+24];q,_=d.encode([(r['q'],'') for r in rr]);B,N=q.shape;allowed=None
  if condition in ('two_starts','target_span','exact_start','exact_with_sink'):
   allowed=np.zeros((B,N),bool)
   for j,r in enumerate(rr):
    if condition=='two_starts':allowed[j,r['candidates']]=True
    elif condition=='target_span':allowed[j,r['anchor']:r['anchor']+len(r['a'])]=True
    else:allowed[j,r['anchor']]=True
   assert np.all(allowed.any(1));allowed=x.array(allowed)
  q=x.array(q);ys=np.full((B,1),d.TOK.ahraz,np.int32);done=np.zeros(B,bool);out=[[] for _ in rr];anchors=None;gates=None
  for t in range(d.A-1):
   z,_,ptr,g=a.forward(p,q,x.array(ys),x,'rope_gated',trace=True,allowed=allowed,disable_sink=condition not in ('normal','exact_with_sink'))
   if t==0:anchors=np.asarray(ptr[:,0,:]).argmax(-1);gates=np.asarray(g[:,0,0]);
   v=np.asarray(z[:,-1,:]).copy();v[:,:3]=-np.inf;ids=np.where(done,d.TOK.end,v.argmax(-1))
   for j,k in enumerate(ids):
    if not done[j] and k!=d.TOK.end:out[j].append(int(k))
   done|=ids==d.TOK.end;ys=np.concatenate([ys,ids[:,None].astype(np.int32)],1)
   if done.all():break
  for j,r in enumerate(rr):
   y=d.TOK.decode(out[j]);rec.append({**r,'condition':condition,'output':y,'correct':bool(done[j] and y==r['a']),'anchor_pred':int(anchors[j]),'anchor_correct':bool(anchors[j]==r['anchor']),'anchor_offset':int(anchors[j]-r['anchor']),'other_root_output':bool(done[j] and y==r['other']),'missing_first_char':bool(done[j] and y==r['a'][1:]),'first_vocab_gate':float(gates[j])})
 return rec

def score(p,x,rows):
 rec=[]
 for c in CONDITIONS:rec+=evaluate(p,x,rows,c)
 stats={}
 for v in rec:
  for cell in ('all',v['cell']):
   s=stats.setdefault(v['condition']+'/'+cell,{'n':0,'correct':0,'anchor_correct':0,'other_root_output':0,'missing_first_char':0});s['n']+=1
   for k in ('correct','anchor_correct','other_root_output','missing_first_char'):s[k]+=int(v[k])
 return {'records':rec,'cells':stats}

def main(output,steps=1,technical=False,resume=False):
 import mlx.core as mx
 if not mx.metal.is_available():raise RuntimeError('Apple Silicon Metal gerekli')
 mx.set_default_device(mx.gpu);out=Path(output);ts=time.monotonic();src=json.loads(Path(__file__).with_name('parents.json').read_text());rows=exam();dataset={'count':len(rows),'sha256':dd.digest(rows),'source':'subset of Cümledeki Görev diagnostic; same rows across all arms; not independent final'}
 r={'version':ID,'state':'running','plan':JOBS,'runs':[],'source_sha256':src['source_sha256'],'dataset':dataset,'brain_reads':0,'brain_writes':0,'limitations':['Oracle candidate masks replace native address restriction, not learned behavior. Except normal and exact_with_sink, sink suppression is held fixed. Exact_with_sink alters the softmax denominator so it is not the original sink mass. Target span includes root letters only. Vocab branch remains available; exact address does not isolate local execution perfectly. Conditional pointer argmax excludes sink. No training or promotion. Synthetic familiar role templates. Shared development rows, not independent final.']}
 if resume and out.exists():
  old=json.loads(out.read_text());assert old['version']==ID and old['source_sha256']==r['source_sha256'] and old['dataset']==dataset and old['plan']==json.loads(json.dumps(JOBS));r=old;r['state']='running';r.pop('error',None)
 prev=float(r.get('elapsed_seconds',0))
 def save():
  r['elapsed_seconds']=prev+time.monotonic()-ts;out.parent.mkdir(parents=True,exist_ok=True);tmp=out.with_suffix('.tmp');tmp.write_text(json.dumps(r,ensure_ascii=False,allow_nan=False));os.replace(tmp,out)
 try:
  for i,(kind,spec) in enumerate(JOBS):
   if i<len(r['runs']):assert r['runs'][i]['kind']==kind and r['runs'][i]['spec']==spec;continue
   def prog(n):pr.emit('LAB_PROGRESS',{'step':n,'steps':1,'overall_completed':i+(n==1),'overall_planned':len(JOBS),'overall_unit':'Araştırma'})
   pr.emit('LAB_RUN',{'index':i+1,'total':len(JOBS),'arm':str(spec) if spec is not None else kind});prog(0)
   if kind=='preflight':
    result={}
    for mode in MODES:
     ck=src['parents'][f'{mode}:42'];a.ADDRESS_MODE=mode;p=pr.unpack(ck,mx);z=score(p,mx,rows[:8]);assert len(z['records'])==8*len(CONDITIONS);assert all(v['anchor_correct'] for v in z['records'] if v['condition'] in ('exact_start','exact_with_sink'));result[mode]={'count':len(z['records']),'sha256':ck['sha256']}
   else:
    mode,seed=spec;a.ADDRESS_MODE=mode;ck=src['parents'][f'{mode}:{seed}'];p=pr.unpack(ck,mx);result={'source_sha256':ck['sha256'],**score(p,mx,rows)}
   r['runs'].append({'kind':kind,'spec':spec,'result':result});save();prog(1)
   if technical:r['state']='technical_only';save();return
  r['state']='complete';save()
 except BaseException:r['state']='error';r['error']=traceback.format_exc();save();raise
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('mode',nargs='?',default='fresh');ap.add_argument('--steps',type=int,default=1);ap.add_argument('--output',required=True);ap.add_argument('--technical',action='store_true');ar=ap.parse_args();main(ar.output,ar.steps,ar.technical,ar.mode=='resume')
