import argparse,base64,hashlib,io,json,os,time,traceback,random,itertools,collections
from pathlib import Path
import numpy as np
import data as d, model as m
from meta import adam,state,realize
ID='orman-anlamin-izinde-01'; STEPS=4500; BATCH=12
ARMS=list(itertools.product((2,6),('surface','slots','contrast'),('none','literal','address','edit')))
JOBS=[('preflight',None)]+[('train',[k,a,c,s]) for k,a,c in ARMS for s in d.SEEDS]+[('lock',None)]+[('final',[group,s]) for group in ('chosen','control') for s in d.SEEDS]+[('finish',None)]

def emit(tag,obj):print(tag+' '+json.dumps(obj,ensure_ascii=False,allow_nan=False),flush=True)
def sha(b):return hashlib.sha256(b).hexdigest()
def name(spec):return '-'.join(map(str,spec))
def pack(p):
 b=io.BytesIO();np.savez_compressed(b,**{k:np.asarray(v) for k,v in p.items()});raw=b.getvalue();return {'sha256':sha(raw),'weights':base64.b64encode(raw).decode()}
def unpack(obj,mx):
 raw=base64.b64decode(obj['weights'],validate=True);assert sha(raw)==obj['sha256'];
 with np.load(io.BytesIO(raw),allow_pickle=False) as z:return {k:mx.array(z[k]) for k in z.files}
def batch(rows,x):
 q,y=d.encode([(r[0],r[1]) for r in rows]);pos,_=d.encode([(r[2],r[1]) for r in rows]);neg,_=d.encode([(r[3],r[1]) for r in rows]);return tuple(x.array(v) for v in (q,y,pos,neg))
def evaluate(p,rows,x,mech,copy,chunk=24):
 records=[]
 for j in range(0,len(rows),chunk):
  rr=rows[j:j+chunk];q,_=d.encode([(r['q'],'') for r in rr]);q=x.array(q);ys=np.full((len(rr),1),d.TOK.ahraz,np.int32);done=np.zeros(len(rr),bool);outs=[[] for _ in rr]
  for _ in range(d.A-1):
   z,_=m.forward(p,q,x.array(ys),x,mech,copy);z=np.array(z[:,-1,:]);z[:,:3]=-np.inf;ids=z.argmax(-1);ids=np.where(done,d.TOK.end,ids)
   for i,v in enumerate(ids):
    if not done[i] and v!=d.TOK.end:outs[i].append(int(v))
   done|=ids==d.TOK.end;ys=np.concatenate([ys,ids[:,None].astype(np.int32)],1)
   if done.all():break
  flat=[(r['q'],a) for r in rr for a in r['options']];losses=[]
  for t in range(0,len(flat),chunk):
   q2,y=d.encode(flat[t:t+chunk]);q2,y=x.array(q2),x.array(y);z,_=m.forward(p,q2,y[:,:-1],x,mech,copy);lab=y[:,1:];mask=lab!=0;ce=-x.take_along_axis(z,lab[:,:,None],axis=-1)[:,:,0];losses.extend(np.array((ce*mask).sum(1)/x.maximum(mask.sum(1),1)).tolist())
  at=0
  for i,r in enumerate(rr):
   out=d.TOK.decode(outs[i]);n=len(r['options']);rank=losses[at:at+n];at+=n;pred=r['options'][int(np.argmin(rank))];records.append({**r,'output':out,'ended':bool(done[i]),'correct':out==r['a'] and bool(done[i]),'rank_correct':pred==r['a'],'rank_scores':rank})
 cells={}
 for r in records:
  c=cells.setdefault(r['cell'],{'n':0,'correct':0,'rank_correct':0,'chance_sum':0.});c['n']+=1;c['correct']+=int(r['correct']);c['rank_correct']+=int(r['rank_correct']);c['chance_sum']+=1/len(r['options'])
 return {'cells':cells,'records':records}
def score(res):
 c=res['cells'];targets=['morph/known/unseen','morph/far/seen','role/near/unseen','role/far/unseen','fact/far/unseen'];return sum(c[k]['correct']/c[k]['n'] for k in targets)/len(targets)
def fit(mx,spec,steps,progress):
 k,mech,copy,seed=spec;params=m.init(seed,mech,copy);p={k:mx.array(v) for k,v in params.items()};s=state(p,mx);rng=random.Random(seed+490);history=[];t=time.monotonic()
 grad=mx.value_and_grad(lambda pp,q,y,pos,neg:m.loss(pp,q,y,pos,neg,mx,mech,copy),argnums=0)
 for i in range(1,steps+1):
  b=batch(d.training_batch(rng,k,BATCH),mx);loss,g=grad(p,*b);p,s=adam(p,g,s,mx,.001);realize(mx,p,s)
  if i==1 or i%100==0 or i==steps:
   val=float(loss.item());assert np.isfinite(val);history.append([i,val]);progress(i)
 val=evaluate(p,d.exam('val',k),mx,mech,copy);return {'checkpoint':pack(p),'config':{'spec':spec,'dim':d.D,'tokenizer':d.TOK.config(),'parameters':sum(v.size for v in params.values()),'train_steps':steps,'batch':BATCH},'val':val,'selection_score':score(val),'loss':history,'seconds':time.monotonic()-t}
def preflight(mx):
 out={};
 for mech,copy in itertools.product(('surface','slots','contrast'),('none','literal','address','edit')):
  p={k:mx.array(v) for k,v in m.init(42,mech,copy).items()};b=batch(d.training_batch(random.Random(5),2,3),mx);l,g=mx.value_and_grad(lambda pp:m.loss(pp,*b,mx,mech,copy))(p);mx.eval(l,g);assert np.isfinite(float(l.item())) and all(np.isfinite(np.array(v)).all() for v in g.values());z,_=m.forward(p,b[0],b[1][:,:-1],mx,mech,copy);assert np.max(np.abs(np.exp(np.array(z)).sum(-1)-1))<1e-4; p2=unpack(pack(p),mx);assert all(np.array_equal(np.array(p[k]),np.array(p2[k])) for k in p);out[mech+'/'+copy]=float(l.item())
 return out

def main(output,steps,technical=False,resume=False):
 import mlx.core as mx
 if not mx.metal.is_available():raise RuntimeError('Apple Silicon Metal gerekli')
 mx.set_default_device(mx.gpu);out=Path(output);ts=time.monotonic();r={'version':ID,'state':'running','plan':JOBS,'runs':[],'brain_reads':0,'brain_writes':0,'steps_per_train':steps,'dataset':d.audit(),'limitations':['Synthetic controlled Turkish, not general natural-language understanding. No historical corpus exposure claim: fresh random weights and isolated data only. Templates share explicit case vocabulary; role wording shares named-person marker; root spelling and generated inflection are simplified. No lexical exceptions, no meta-learning training in this package. Equal optimizer updates and batch size, not equal parameters/FLOPs. Copy address and shift bundled; edit isolated relative to address. Final known-root seen-template cells may overlap training, are diagnostic not OOD. Final frozen by code/selection lock, not secret cryptographic vault.']}
 if resume and out.exists():
  old=json.loads(out.read_text());assert old['version']==ID and old['steps_per_train']==steps and old['dataset']==r['dataset'] and old['plan']==json.loads(json.dumps(JOBS));r=old;r['state']='running';r.pop('error',None)
 previous=float(r.get('elapsed_seconds',0))
 def save():
  r['elapsed_seconds']=previous+time.monotonic()-ts;out.parent.mkdir(parents=True,exist_ok=True);tmp=out.with_suffix('.tmp');tmp.write_text(json.dumps(r,ensure_ascii=False,allow_nan=False));os.replace(tmp,out)
 try:
  for i,(kind,spec) in enumerate(JOBS):
   if i<len(r['runs']):assert r['runs'][i]['kind']==kind and r['runs'][i]['spec']==spec;continue
   cap=steps if kind=='train' else 1
   def prog(n):emit('LAB_PROGRESS',{'step':n,'steps':cap,'overall_completed':i,'overall_planned':len(JOBS),'overall_unit':'Araştırma'})
   emit('LAB_RUN',{'index':i+1,'total':len(JOBS),'arm':name(spec) if spec else kind});prog(0)
   if kind=='preflight':result={'gradients':preflight(mx),'data_audit':r['dataset']}
   elif kind=='train':result=fit(mx,spec,steps,prog)
   elif kind=='lock':
    groups={}
    for run in r['runs']:
     if run['kind']=='train':groups.setdefault(tuple(run['spec'][:3]),[]).append(run['result'])
    assert len(groups)==len(ARMS) and all(len(v)==3 for v in groups.values());means={name(k):float(np.mean([v['selection_score'] for v in vs])) for k,vs in groups.items()};chosen=max(ARMS,key=lambda k:(means[name(k)],-sum(v['config']['parameters'] for v in groups[k]),name(k)));control=(chosen[0],'surface','none');selected=[run for run in r['runs'] if run['kind']=='train' and tuple(run['spec'][:3]) in (chosen,control)];lock={'chosen':list(chosen),'control':list(control),'val_scores':means,'checkpoints':{name(v['spec']):v['result']['checkpoint']['sha256'] for v in selected}};lock['sha256']=sha(json.dumps(lock,sort_keys=True).encode());result=lock;r['selection_lock']=lock
   elif kind=='final':
    lock=r['selection_lock'];group,seed=spec;key=lock[group]+[seed];run=next(v for v in r['runs'] if v['kind']=='train' and v['spec']==key);ck=run['result']['checkpoint'];assert ck['sha256']==lock['checkpoints'][name(key)];p=unpack(ck,mx);k,a,c,_=key;result={'source_spec':key,'source_sha256':ck['sha256'],'test':evaluate(p,d.exam('final',k),mx,a,c)}
   else:
    agg={}
    for run in r['runs']:
     if run['kind']=='final':
      group=run['spec'][0];dest=agg.setdefault(group,{})
      for key,vals in run['result']['test']['cells'].items():
       v=dest.setdefault(key,collections.Counter());v.update(vals)
    c=agg['chosen'];targets={'morph/known/unseen':.65,'morph/far/seen':.75,'role/near/unseen':.65,'role/far/unseen':.65};gate={k:{'rate':c[k]['correct']/c[k]['n'],'target':v,'passed':c[k]['correct']/c[k]['n']>=v} for k,v in targets.items()};result={'final':agg,'gate':gate,'gate_passed':all(v['passed'] for v in gate.values()),'next':'If gate fails, diagnose before meta-training. Otherwise review transfer to selective binding; no automatic promotion.'};r['state']='complete'
   r['runs'].append({'kind':kind,'spec':spec,'result':result});save();emit('LAB_PROGRESS',{'step':cap,'steps':cap,'overall_completed':i+1,'overall_planned':len(JOBS),'overall_unit':'Araştırma'})
   if technical:r['state']='technical_only';save();return
 except BaseException:r['state']='error';r['error']=traceback.format_exc();save();raise
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('mode',nargs='?',default='fresh');ap.add_argument('--steps',type=int,default=STEPS);ap.add_argument('--output',required=True);ap.add_argument('--technical',action='store_true');a=ap.parse_args();main(a.output,a.steps,a.technical,a.mode=='resume')
