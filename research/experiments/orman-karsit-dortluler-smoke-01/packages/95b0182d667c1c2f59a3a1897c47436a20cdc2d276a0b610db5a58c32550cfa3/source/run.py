import argparse,collections,hashlib,json,os,random,time,traceback
from pathlib import Path
import numpy as np
import data as d, relative as a, quartet_data as w, parent_run as pr
from dual_run import evaluate, cells, audit_position
from meta import adam,state,realize
ID='orman-karsit-dortluler-smoke-01';STEPS=300;BATCH=12;ARM='rope_gated';JOBS=[('preflight',None)]+[('baseline',s) for s in d.SEEDS]+[('train',[m,s]) for m in w.ARMS for s in d.SEEDS]

def load(seed,x):
 obj=json.loads(Path(__file__).with_name('parents.json').read_text());ck=obj['parents'][str(seed)];p=pr.unpack(ck,x);return p,ck['sha256']
def score(p,x):
 r=evaluate(p,w.exam(),x,ARM)
 for i in range(0,len(r),24):
  rr=r[i:i+24];q,_=d.encode([(v['q'],'') for v in rr]);y=np.full((len(rr),1),d.TOK.ahraz,np.int32);_,_,ptr,_=a.forward(p,x.array(q),x.array(y),x,ARM,trace=True);pv=np.asarray(ptr[:,0,:]);ids=pv.argmax(-1)
  for j,v in enumerate(rr):v['anchor_pred']=int(ids[j]);v['anchor_correct']=None if v['anchor']<0 else bool(ids[j]==v['anchor'])
 return {'records':r,'cells':cells(r)}
def objective(p,q,y,x):
 return a.loss(p,q,y,x,ARM)
def fit(mx,mode,seed,steps,progress):
 a.ADDRESS_MODE='both';p,sha=load(seed,mx);opt=state(p,mx);grad=mx.value_and_grad(lambda pp,q,y:objective(pp,q,y,mx));hist=[];chars=0;padchars=0;epoch_hashes=[]
 for i in range(1,steps+1):
  if (i-1)%12==0:
   batches=w.epoch(seed,(i-1)//12,mode);epoch_hashes.append(w.dd.digest(sorted(v for batch in batches for v in batch)))
  rows=batches[(i-1)%12];q,y=d.encode(rows);chars+=int((q!=0).sum()+(y!=0).sum());padchars+=q.size+y.size
  l,g=grad(p,mx.array(q),mx.array(y));p,opt=adam(p,g,opt,mx,.0001*min(i/50,1));realize(mx,p,opt)
  if i==1 or i%50==0 or i==steps:
   v=float(l.item());assert np.isfinite(v);hist.append([i,v]);progress(i)
 return {'source_sha256':sha,'checkpoint':pr.pack(p),'test':score(p,mx),'position_audit':audit_position(p,mx,ARM),'loss':hist,'train_chars':chars,'padded_chars':padchars,'epoch_multiset_hashes':epoch_hashes,'steps':steps}
def main(output,steps,technical=False,resume=False):
 import mlx.core as mx
 if not mx.metal.is_available():raise RuntimeError('Apple Silicon Metal gerekli')
 mx.set_default_device(mx.gpu);out=Path(output);ts=time.monotonic();src=json.loads(Path(__file__).with_name('parents.json').read_text());r={'version':ID,'state':'running','plan':JOBS,'runs':[],'steps_per_train':steps,'source_sha256':src['source_sha256'],'dataset':w.audit(),'brain_reads':0,'brain_writes':0,'limitations':['Same examples and updates across paired arms, grouping only. Same role templates and root pools for training; fresh development roots relative to available pools; no independent final. Padding and actual FLOPs may differ. Existing word-boundary and onset-mask priors retained. No promotion or Brain writes. Optimizer restarted.']}
 assert steps>0 and steps%12==0, 'steps must be a multiple of 12 for equal example budgets'
 if resume and out.exists():
  old=json.loads(out.read_text());assert old['version']==ID and old['steps_per_train']==steps and old['dataset']==r['dataset'] and old['plan']==json.loads(json.dumps(JOBS)) and old['source_sha256']==r['source_sha256'];r=old;r['state']='running';r.pop('error',None)
 prev=float(r.get('elapsed_seconds',0))
 def save():
  r['elapsed_seconds']=prev+time.monotonic()-ts;out.parent.mkdir(parents=True,exist_ok=True);tmp=out.with_suffix('.tmp');tmp.write_text(json.dumps(r,ensure_ascii=False,allow_nan=False));os.replace(tmp,out)
 try:
  for i,(kind,spec) in enumerate(JOBS):
   if i<len(r['runs']):assert r['runs'][i]['kind']==kind and r['runs'][i]['spec']==spec;continue
   cap=steps if kind=='train' else 1
   def prog(n):pr.emit('LAB_PROGRESS',{'step':n,'steps':cap,'overall_completed':i,'overall_planned':len(JOBS),'overall_unit':'Araştırma'})
   pr.emit('LAB_RUN',{'index':i+1,'total':len(JOBS),'arm':str(spec) if spec is not None else kind});prog(0)
   if kind=='preflight':
    result={}
    for mode in w.ARMS:
     a.ADDRESS_MODE='both';p,_=load(42,mx);rows=w.epoch(42,0,mode)[0];q,y=d.encode(rows);l,g=mx.value_and_grad(lambda pp:objective(pp,mx.array(q),mx.array(y),mx))(p);mx.eval(l,g);assert np.isfinite(float(l.item())) and all(np.isfinite(np.asarray(v)).all() for v in g.values());result[mode]=float(l.item())
   elif kind=='baseline':
    a.ADDRESS_MODE='both';p,sha=load(spec,mx);result={'source_sha256':sha,'test':score(p,mx),'position_audit':audit_position(p,mx,ARM)}
   else:result=fit(mx,*spec,steps,prog)
   r['runs'].append({'kind':kind,'spec':spec,'result':result});save();pr.emit('LAB_PROGRESS',{'step':cap,'steps':cap,'overall_completed':i+1,'overall_planned':len(JOBS),'overall_unit':'Araştırma'})
   if technical:r['state']='technical_only';save();return
  r['state']='complete';save()
 except BaseException:r['state']='error';r['error']=traceback.format_exc();save();raise
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('mode',nargs='?',default='fresh');ap.add_argument('--steps',type=int,default=STEPS);ap.add_argument('--output',required=True);ap.add_argument('--technical',action='store_true');ar=ap.parse_args();main(ar.output,ar.steps,ar.technical,ar.mode=='resume')
