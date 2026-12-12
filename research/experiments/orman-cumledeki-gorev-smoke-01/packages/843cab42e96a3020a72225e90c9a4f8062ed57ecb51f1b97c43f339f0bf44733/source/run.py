import argparse, json, os, time, traceback, collections
from pathlib import Path
import numpy as np
import data as d, relative as a, parent_run as pr, contrast_data as cd
from dual_run import evaluate
ID='orman-cumledeki-gorev-smoke-01'
MODES=('control','masked','boundary','both')
JOBS=[('preflight',None)]+[('probe',[m,s]) for m in MODES for s in d.SEEDS]
def score(p,x,rows):
 rr=evaluate(p,rows,x,'rope_gated')
 for i in range(0,len(rr),24):
  batch=rr[i:i+24];q,_=d.encode([(v['q'],'') for v in batch]);y=x.array(np.full((len(batch),1),d.TOK.ahraz,np.int32))
  _,_,ptr,_=a.forward(p,x.array(q),y,x,'rope_gated',trace=True);ids=np.asarray(ptr[:,0,:]).argmax(-1)
  for j,v in enumerate(batch):v['anchor_pred']=int(ids[j]);v['anchor_correct']=bool(ids[j]==v['anchor'])
 groups={}
 for v in rr:
  for tag,keys in [('role_switch',('pair','swap','order','prefix')),('order_switch',('pair','swap','role','prefix')),('agent_swap',('pair','order','role','prefix')),('prefix_switch',('pair','swap','order','role'))]:
   k=tag+'|'+ '|'.join(str(v[key]) for key in keys);groups.setdefault(k,[]).append(v)
 stats={}
 for k,vs in groups.items():
  tag=k.split('|')[0];n=3 if tag=='prefix_switch' else 2;assert len(vs)==n
  for cell in ('all',vs[0]['pair'].split('/')[0]):
   s=stats.setdefault(tag+'/'+cell,{'groups':0,'all_correct':0,'all_anchors_correct':0});s['groups']+=1;s['all_correct']+=int(all(v['correct'] for v in vs));s['all_anchors_correct']+=int(all(v['anchor_correct'] for v in vs))
 return {'records':rr,'paired':stats}
def main(output,steps=1,technical=False,resume=False):
 import mlx.core as mx
 if not mx.metal.is_available():raise RuntimeError('Apple Silicon Metal gerekli')
 mx.set_default_device(mx.gpu);out=Path(output);ts=time.monotonic();src=json.loads(Path(__file__).with_name('parents.json').read_text());rows=cd.exam()
 r={'version':ID,'state':'running','plan':JOBS,'runs':[],'source_sha256':src['source_sha256'],'dataset':cd.audit(),'brain_reads':0,'brain_writes':0,'limitations':['No training, no promotion. Conditional pointer argmax excludes sink. All sentences synthetic, role verbs and base templates familiar. Prefix effect includes content and length; no independent final. Paired contrasts are dependent, not independent trials.']}
 if resume and out.exists():
  old=json.loads(out.read_text());assert old['version']==ID and old['source_sha256']==r['source_sha256'] and old['dataset']==r['dataset'] and old['plan']==json.loads(json.dumps(JOBS));r=old;r['state']='running';r.pop('error',None)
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
     ck=src['parents'][f'{mode}:42'];a.ADDRESS_MODE=mode;p=pr.unpack(ck,mx);z=score(p,mx,rows[:24]);result[mode]={'count':len(z['records']),'sha256':ck['sha256']}
   else:
    mode,seed=spec;a.ADDRESS_MODE=mode;ck=src['parents'][f'{mode}:{seed}'];p=pr.unpack(ck,mx);result={'source_sha256':ck['sha256'],**score(p,mx,rows)}
   r['runs'].append({'kind':kind,'spec':spec,'result':result});save();prog(1)
   if technical:r['state']='technical_only';save();return
  r['state']='complete';save()
 except BaseException:r['state']='error';r['error']=traceback.format_exc();save();raise
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('mode',nargs='?',default='fresh');ap.add_argument('--steps',type=int,default=1);ap.add_argument('--output',required=True);ap.add_argument('--technical',action='store_true');ar=ap.parse_args();main(ar.output,ar.steps,ar.technical,ar.mode=='resume')
