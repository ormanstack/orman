import argparse, json, os, time, traceback, collections
from pathlib import Path
import numpy as np
import data as d, relative as a, parent_run as pr, case_data as w, dual_data as dd
ID='orman-kokune-donmek-smoke-01'; MODES=('phrase','suffix_mix'); CONDITIONS=('normal','exact_start'); JOBS=[('preflight',None)]+[('probe',[m,s]) for m in MODES for s in d.SEEDS]
def exam():
 rows=[r for r in w.exam() if r['cell'].startswith('role/') and r['cell'].endswith('/base')]
 assert len(rows)==432
 return rows

def evaluate(p,x,rows,condition):
 rec=[]
 for i in range(0,len(rows),24):
  rr=rows[i:i+24];q,_=d.encode([(r['q'],'') for r in rr]);B,N=q.shape;anchor=None
  if condition=='exact_start':
   av=np.zeros((B,N),np.float32)
   for j,r in enumerate(rr):av[j,r['anchor']]=1
   anchor=x.array(av)
  q=x.array(q);ys=np.full((B,1),d.TOK.ahraz,np.int32);done=np.zeros(B,bool);out=[[] for _ in rr]
  for t in range(d.A-1):
   z,_,ptr,g=a.forward(p,q,x.array(ys),x,'rope_gated',anchor=anchor,trace=True)
   if t==0:anchors=np.asarray(ptr[:,0,:]).argmax(-1)
   v=np.asarray(z[:,-1,:]).copy();v[:,:3]=-np.inf;ids=np.where(done,d.TOK.end,v.argmax(-1))
   for j,k in enumerate(ids):
    if not done[j] and k!=d.TOK.end:out[j].append(int(k))
   done|=ids==d.TOK.end;ys=np.concatenate([ys,ids[:,None].astype(np.int32)],1)
   if done.all():break
  for j,r in enumerate(rr):
   y=d.TOK.decode(out[j]);style=r['cell'].split('/')[2];surface=r['a'] if r['role']==0 or style=='phrase' else d.form(r['a'],'belirtme',soft=style=='soft')
   rec.append({**r,'condition':condition,'output':y,'correct':bool(done[j] and y==r['a']),'anchor_correct':bool(anchors[j]==r['anchor']),'surface':surface,'surface_output':bool(done[j] and y==surface),'softened_stem_output':bool(done[j] and style=='soft' and r['role']==1 and y==d.soften(r['a']))})
 return rec

def score(p,x,rows):
 rec=[r for c in CONDITIONS for r in evaluate(p,x,rows,c)];stats={}
 for v in rec:
  key=f"{v['condition']}/{v['cell']}/{v['role']}";s=stats.setdefault(key,{'n':0,'correct':0,'anchor_correct':0,'surface_output':0,'softened_stem_output':0});s['n']+=1
  for k in ('correct','anchor_correct','surface_output','softened_stem_output'):s[k]+=int(v[k])
 return {'records':rec,'cells':stats}

def main(output,steps=1,technical=False,resume=False):
 import mlx.core as mx
 if not mx.metal.is_available():raise RuntimeError('Apple Silicon Metal gerekli')
 mx.set_default_device(mx.gpu);out=Path(output);ts=time.monotonic();src=json.loads(Path(__file__).with_name('parents.json').read_text());rows=exam();dataset={'count':len(rows),'sha256':dd.digest(rows),'scope':'base subset of prior development exam, not independent'}
 r={'version':ID,'state':'running','plan':JOBS,'runs':[],'source_sha256':src['source_sha256'],'dataset':dataset,'brain_reads':0,'brain_writes':0,'limitations':['Exact anchor also removes sink mass; vocabulary branch remains active. Not a pure local executor test. Prior development questions, synthetic suffix forms. No new training.']}
 if resume and out.exists():
  old=json.loads(out.read_text());assert old['version']==ID and old['source_sha256']==r['source_sha256'] and old['dataset']==dataset and old['plan']==json.loads(json.dumps(JOBS));r=old;r['state']='running';r.pop('error',None)
 prev=float(r.get('elapsed_seconds',0))
 def save():
  r['elapsed_seconds']=prev+time.monotonic()-ts;out.parent.mkdir(parents=True,exist_ok=True);tmp=out.with_suffix('.tmp');tmp.write_text(json.dumps(r,ensure_ascii=False,allow_nan=False));os.replace(tmp,out)
 try:
  a.ADDRESS_MODE='both'
  for i,(kind,spec) in enumerate(JOBS):
   if i<len(r['runs']):assert r['runs'][i]['kind']==kind and r['runs'][i]['spec']==spec;continue
   def prog(n):pr.emit('LAB_PROGRESS',{'step':n,'steps':1,'overall_completed':i+(n==1),'overall_planned':len(JOBS),'overall_unit':'Araştırma'})
   pr.emit('LAB_RUN',{'index':i+1,'total':len(JOBS),'arm':str(spec) if spec is not None else kind});prog(0)
   if kind=='preflight':
    result={}
    for mode in MODES:
     ck=src['parents'][f'{mode}:42'];p=pr.unpack(ck,mx);z=score(p,mx,rows[:12]);assert len(z['records'])==24;assert all(v['anchor_correct'] for v in z['records'] if v['condition']=='exact_start');result[mode]={'count':24,'sha256':ck['sha256']}
   else:
    mode,seed=spec;ck=src['parents'][f'{mode}:{seed}'];p=pr.unpack(ck,mx);result={'source_sha256':ck['sha256'],**score(p,mx,rows)}
   r['runs'].append({'kind':kind,'spec':spec,'result':result});save();prog(1)
   if technical:r['state']='technical_only';save();return
  r['state']='complete';save()
 except BaseException:r['state']='error';r['error']=traceback.format_exc();save();raise
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('mode',nargs='?',default='fresh');ap.add_argument('--steps',type=int,default=1);ap.add_argument('--output',required=True);ap.add_argument('--technical',action='store_true');ar=ap.parse_args();main(ar.output,ar.steps,ar.technical,ar.mode=='resume')
