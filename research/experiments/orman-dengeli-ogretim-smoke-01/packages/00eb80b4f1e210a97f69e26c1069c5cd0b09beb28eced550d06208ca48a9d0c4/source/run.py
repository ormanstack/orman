import argparse,collections,hashlib,json,os,random,time,traceback
from pathlib import Path
import numpy as np
import data as d, relative as a, edit_data as w, parent_run as pr
from dual_run import evaluate, cells, audit_position
from meta import adam,state,realize
ID='orman-dengeli-ogretim-smoke-01';STEPS=400;BATCH=12;ARM='rope_gated';JOBS=[('preflight',None)]+[('baseline',s) for s in d.SEEDS]+[('train',[m,s]) for m in w.ARMS for s in d.SEEDS]

def load(seed,x):
 obj=json.loads(Path(__file__).with_name('parents.json').read_text());ck=obj['parents'][str(seed)];p=pr.unpack(ck,x);return p,ck['sha256']
def score(p,x):
 rows=w.exam();r=evaluate(p,rows,x,ARM)
 for i in range(0,len(r),24):
  rr=r[i:i+24];q,_=d.encode([(v['q'],'') for v in rr]);y=np.full((len(rr),1),d.TOK.ahraz,np.int32);_,_,ptr,_=a.forward(p,x.array(q),x.array(y),x,ARM,trace=True);ids=np.asarray(ptr[:,0,:]).argmax(-1)
  for j,v in enumerate(rr):v['anchor_pred']=int(ids[j]);v['anchor_correct']=None if v['anchor']<0 else bool(ids[j]==v['anchor'])
 oracle=[];sub=[v for v in rows if v['cell'].startswith('role/') and '/soft/1' in v['cell']]
 for i in range(0,len(sub),24):
  rr=sub[i:i+24];q,_=d.encode([(v['q'],'') for v in rr]);n=len(rr);anc=x.array(np.eye(q.shape[1],dtype=np.float32)[[v['anchor'] for v in rr]]);q=x.array(q);ys=np.full((n,1),d.TOK.ahraz,np.int32);done=np.zeros(n,bool);outs=[[] for _ in rr]
  for _ in range(d.A-1):
   z,_=a.forward(p,q,x.array(ys),x,ARM,anchor=anc);v=np.asarray(z[:,-1,:]).copy();v[:,:3]=-np.inf;ids=np.where(done,d.TOK.end,v.argmax(-1))
   for j,k in enumerate(ids):
    if not done[j] and k!=d.TOK.end:outs[j].append(int(k))
   done|=ids==d.TOK.end;ys=np.concatenate([ys,ids[:,None].astype(np.int32)],1)
   if done.all():break
  for j,v in enumerate(rr):
   y=d.TOK.decode(outs[j]);oracle.append({**v,'output':y,'correct':bool(done[j] and y==v['a'])})
 return {'records':r,'cells':cells(r),'oracle_records':oracle,'oracle_cells':cells(oracle)}
def objective(p,q,y,anc,x,weight):
 base=a.loss(p,q,y,x,ARM)
 cp,_=a.local_execute(p,q[8:10],y[8:10,4:5],anc,x)
 label=y[8:10,5:6]
 prob=x.take_along_axis(cp,label[:,:,None],axis=-1)[:,:,0]
 aux=-x.log(prob+1e-9).mean()
 return base+weight*aux
def fit(mx,mode,seed,steps,progress):
 a.ADDRESS_MODE='both';p,sha=load(seed,mx);opt=state(p,mx);grad=mx.value_and_grad(lambda pp,q,y,anc:objective(pp,q,y,anc,mx, .25 if mode.endswith("_edit") else 0.));hist=[];chars=0;padchars=0
 for i in range(1,steps+1):
  q,y,anc=w.encoded(seed,i,mode);chars+=int((q!=0).sum()+(y!=0).sum());padchars+=q.size+y.size
  l,g=grad(p,mx.array(q),mx.array(y),mx.array(anc));p,opt=adam(p,g,opt,mx,.0001*min(i/50,1));realize(mx,p,opt)
  if i==1 or i%50==0 or i==steps:
   v=float(l.item());assert np.isfinite(v);hist.append([i,v]);progress(i)
 return {'source_sha256':sha,'checkpoint':pr.pack(p),'test':score(p,mx),'position_audit':audit_position(p,mx,ARM),'loss':hist,'train_chars':chars,'padded_chars':padchars,'steps':steps}
def main(output,steps,technical=False,resume=False):
 import mlx.core as mx
 if not mx.metal.is_available():raise RuntimeError('Apple Silicon Metal gerekli')
 mx.set_default_device(mx.gpu);out=Path(output);ts=time.monotonic();src=json.loads(Path(__file__).with_name('parents.json').read_text());r={'version':ID,'state':'running','plan':JOBS,'runs':[],'steps_per_train':steps,'source_sha256':src['source_sha256'],'dataset':w.audit(),'brain_reads':0,'brain_writes':0,'limitations':['Shared 8 examples plus 2 identical isolated soft reverse examples and 2 role examples: balanced vs only object. Auxiliary loss on aligned final root character (training only), weight .25; no inference oracle except separate diagnostics. Equal steps and examples, role question character counts differ; auxiliary computation evaluated in all arms but FLOP equality not guaranteed. Synthetic regular roots; development only. Oracle removes sink mass. Existing priors retained. No promotion or Brain writes. Optimizer restarted.']}
 assert steps>0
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
     a.ADDRESS_MODE='both';p,_=load(42,mx);q,y,anc=w.encoded(42,1,mode);l,g=mx.value_and_grad(lambda pp:objective(pp,mx.array(q),mx.array(y),mx.array(anc),mx,.25 if mode.endswith("_edit") else 0.))(p);mx.eval(l,g);assert np.isfinite(float(l.item())) and all(np.isfinite(np.asarray(v)).all() for v in g.values());result[mode]=float(l.item())
   elif kind=='baseline':
    a.ADDRESS_MODE='both';p,sha=load(spec,mx);result={'source_sha256':sha,'test':score(p,mx),'position_audit':audit_position(p,mx,ARM)}
   else:result=fit(mx,*spec,steps,prog)
   r['runs'].append({'kind':kind,'spec':spec,'result':result});save();pr.emit('LAB_PROGRESS',{'step':cap,'steps':cap,'overall_completed':i+1,'overall_planned':len(JOBS),'overall_unit':'Araştırma'})
   if technical:r['state']='technical_only';save();return
  r['state']='complete';save()
 except BaseException:r['state']='error';r['error']=traceback.format_exc();save();raise
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('mode',nargs='?',default='fresh');ap.add_argument('--steps',type=int,default=STEPS);ap.add_argument('--output',required=True);ap.add_argument('--technical',action='store_true');ar=ap.parse_args();main(ar.output,ar.steps,ar.technical,ar.mode=='resume')
