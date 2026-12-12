import argparse,collections,hashlib,json,os,random,time,traceback
from pathlib import Path
import numpy as np
import data as d, dual_data as dd, relative as a, binding as b, parent_run as pr, model as old
from meta import adam,state,realize
ID='orman-cift-hat-01'; STEPS=4500; BATCH=12; SEEDS=d.SEEDS
JOBS=[('preflight',None)]+[('language',[arm,s]) for arm in a.ARMS for s in SEEDS]+[('binding',[arm,s]) for arm in b.ARMS for s in SEEDS]+[('select',None)]+[('bridge',[mode,s]) for mode in ('fresh','warm') for s in SEEDS]+[('bridge_select',None)]+[('final_language',[mode,s]) for mode in ('control','winner') for s in SEEDS]+[('final_binding',[mode,s]) for mode in ('global','winner') for s in SEEDS]+[('final_bridge',s) for s in SEEDS]+[('finish',None)]

def evaluate(p,rows,x,arm,chunk=24):
 rec=[]
 for i in range(0,len(rows),chunk):
  rr=rows[i:i+chunk];q,_=d.encode([(r['q'],'') for r in rr]);q=x.array(q);ys=np.full((len(rr),1),d.TOK.ahraz,np.int32);done=np.zeros(len(rr),bool);out=[[] for _ in rr]
  for _ in range(d.A-1):
   z,_=a.forward(p,q,x.array(ys),x,arm);v=np.array(z[:,-1,:]);v[:,:3]=-np.inf;ids=np.where(done,d.TOK.end,v.argmax(-1))
   for j,k in enumerate(ids):
    if not done[j] and k!=d.TOK.end:out[j].append(int(k))
   done|=ids==d.TOK.end;ys=np.concatenate([ys,ids[:,None].astype(np.int32)],1)
   if done.all():break
  for j,r in enumerate(rr):
   y=d.TOK.decode(out[j]);rec.append({**r,'output':y,'correct':bool(done[j] and y==r['a'])})
 return rec

def cells(rows,keys=('cell',)):
 out={}
 for r in rows:
  k='/'.join(str(r[i]) for i in keys);v=out.setdefault(k,{'n':0,'correct':0,'hijack':0,'ghost':0});v['n']+=1;v['correct']+=int(r['correct']);v['hijack']+=int(r.get('hijack',False));v['ghost']+=int(r.get('ghost',False))
 return out

def rate(rows,pred):
 z=[r for r in rows if pred(r)];return sum(r['correct'] for r in z)/max(len(z),1)
def langmetrics(rows):
 return {'far_base':rate(rows,lambda r:r['cell']=='morph/far/base'),'prefix':rate(rows,lambda r:r['cell'].startswith('morph/') and r['cell'].endswith('/prefix')),'wording':rate(rows,lambda r:r['cell'].startswith('morph/') and r['cell'].endswith('/wording')),'far_role':rate(rows,lambda r:r['cell']=='role/far/both'),'all':rate(rows,lambda r:True)}
def bindmetrics(rows):
 def r(phase,labels):return rate(rows,lambda x:x['phase']==phase and x['cell'] in labels)
 protected=[x for x in rows if x['phase']==1 and x['cell'] in ('same_entity','other_entity')];return {'acquisition':r(0,('revision','same_entity','other_entity')),'revision':r(1,('revision',)),'same_entity':r(1,('same_entity',)),'other_entity':r(1,('other_entity',)),'unknown':r(1,('partial_unknown','new_unknown')),'hijack':sum(x['hijack'] for x in protected)/max(len(protected),1),'false_unknown':sum(x['output']==b.UNKNOWN for x in protected)/max(len(protected),1),'all':rate(rows,lambda x:True)}

def audit_position(p,x,arm):
 rr=[r for r in dd.exam('val') if r['cell']=='morph/far/base'][:12];q,y=d.encode([(r['q'],r['a']) for r in rr]);q,y=x.array(q),x.array(y[:,:-1]);pos=x.broadcast_to(x.arange(q.shape[1])[None,:],q.shape);z=np.asarray(a.forward(p,q,y,x,arm,pos)[0]);results={}
 for shift in (7,15,31,63,127):
  zz=np.asarray(a.forward(p,q,y,x,arm,pos+shift)[0]);results[str(shift)]=float(np.abs(np.exp(z)-np.exp(zz)).max())
 # Oracle isolates ONLY the raw local copy branch, with identical prior output characters.
 if arm!='abs_old':
  raw=[d.TOK.encode(r['q']) for r in rr];starts=[r['q'].index(r['root']) for r in rr];n=q.shape[1];anchor=x.array(np.eye(n,dtype=np.float32)[starts]);p0,_=a.local_execute(p,q,y,anchor,x);qq=x.array(np.concatenate([np.tile(np.asarray(d.TOK.encode(dd.longprefix(90)),np.int32),(len(rr),1)),np.array(q)],1));anc=x.array(np.eye(n+90,dtype=np.float32)[np.asarray(starts)+90]);p1,_=a.local_execute(p,qq,y,anc,x);results['oracle_copy_distribution_max_delta']=float(np.abs(np.asarray(p0)-np.asarray(p1)).max());results['oracle_scope']='local copy distribution, gold preceding characters; not complete decoder or free generation'
 return results

def episodes(split,n=6,count=20,top='star',cross=False):
 r=random.Random((8901 if split=='val' else 9901)+n*37+(0 if top=='star' else 1000)+int(cross)*2000);return [b.episode(r,split,n,top,cross) for _ in range(count)]
def b_validation(p,parent,x,arm,geom=None,split='val',full=False):
 rows=[]
 for n in ((2,4,8,16,32) if full else (6,12)):
  for top in ('wide','star'):
   for cross in (False,True):rows+=b.eval_records(p,parent,episodes(split,n,12 if full else 8,top,cross),x,arm,geom)
 return {'records':rows,'cells':cells(rows,('n','top','cross','phase','cell')),'metrics':bindmetrics(rows)}
def language_fit(mx,arm,seed,steps,progress):
 p={k:mx.array(v) for k,v in a.init(seed,arm).items()};s=state(p,mx);rng=random.Random(seed+812);hist=[];char_count=0
 grad=mx.value_and_grad(lambda pp,q,y:a.loss(pp,q,y,mx,arm));n2=max(1,steps//3);total=steps+n2
 for phase,n in [('canonical',steps),('varied',n2)]:
  for i in range(1,n+1):
   rows=dd.train(rng,BATCH,phase);q,y=d.encode(rows);char_count+=int((q!=0).sum()+(y!=0).sum());l,g=grad(p,mx.array(q),mx.array(y));p,s=adam(p,g,s,mx,.001 if phase=='canonical' else .00025);realize(mx,p,s)
   if i==1 or i%100==0 or i==n:
    val=float(l.item());assert np.isfinite(val);hist.append([phase,i,val]);progress(i+(0 if phase=='canonical' else steps))
  if phase=='canonical':can=pr.pack(p);cv=evaluate(p,dd.exam('val'),mx,arm);cmetrics=langmetrics(cv);ca=audit_position(p,mx,arm)
 vr=evaluate(p,dd.exam('val'),mx,arm);return {'checkpoint':pr.pack(p),'canonical_checkpoint':can,'canonical_val':cmetrics,'canonical_cells':cells(cv),'canonical_audit':ca,'val':langmetrics(vr),'val_cells':cells(vr),'audit':audit_position(p,mx,arm),'history':hist,'train_chars':char_count,'steps':total,'params':sum(v.size for v in p.values()),'optimizer':pr.pack({**{'m_'+k:v for k,v in s[0].items()},**{'v_'+k:v for k,v in s[1].items()},'t':mx.array(s[2])})}

def binding_fit(mx,arm,seed,parent,steps,progress,geom=None,initial=None):
 p={k:mx.array(v) for k,v in b.init(seed,arm).items()} if initial is None else initial;st=state(p,mx);rng=random.Random(seed+1672);hist=[];char_count=0
 grad=mx.value_and_grad(lambda pp,h,mask,y:b.loss(pp,(h,mask,h.shape[1]-y.shape[2],y.shape[2],h.shape[1]-y.shape[2]-1),y,mx,arm));
 for i in range(1,steps+1):
  n=(4,6,8)[(i-1)%3];top=('wide' if i%2 else 'star');es=[b.episode(rng,'train',n,top,False) for _ in range(3)];char_count+=sum(sum(map(len,e['writes']+e['queries'])) for e in es);f,y=b.batch(parent,es,mx,geom);mx.eval(f[0],f[1],y);l,g=grad(p,f[0],f[1],y);p,st=adam(p,g,st,mx,.001);realize(mx,p,st)
  if i==1 or i%100==0 or i==steps:
   val=float(l.item());assert np.isfinite(val);hist.append([i,val]);progress(i)
 return {'checkpoint':pr.pack(p),'val':b_validation(p,parent,mx,arm,geom),'history':hist,'steps':steps,'train_chars':char_count,'head_params':sum(v.size for v in p.values()),'fast_state_floats':b.K*b.K*(2 if arm=='product_checksum' else 1),'optimizer':pr.pack({**{'m_'+k:v for k,v in st[0].items()},**{'v_'+k:v for k,v in st[1].items()},'t':mx.array(st[2])})}

def preflight(mx,parent):
 report={}
 for arm in a.ARMS:
  p={k:mx.array(v) for k,v in a.init(42,arm).items()};q,y=d.encode(dd.train(random.Random(31),3,'canonical'));q,y=mx.array(q),mx.array(y);l,g=mx.value_and_grad(lambda pp:a.loss(pp,q,y,mx,arm))(p);mx.eval(l,g);assert np.isfinite(float(l.item())) and all(np.isfinite(np.asarray(v)).all() for v in g.values());z,_=a.forward(p,q,y[:,:-1],mx,arm);assert np.max(np.abs(np.exp(np.asarray(z)).sum(-1)-1))<1e-4;report['A/'+arm]=float(l.item())
 for arm in b.ARMS:
  p={k:mx.array(v) for k,v in b.init(42,arm).items()};f,y=b.batch(parent,[b.episode(random.Random(21),'train')],mx);l,g=mx.value_and_grad(lambda pp:b.loss(pp,f,y,mx,arm))(p);mx.eval(l,g);assert np.isfinite(float(l.item())) and all(np.isfinite(np.asarray(v)).all() for v in g.values());report['B/'+arm]=float(l.item())
 return report

def main(output,steps,technical=False,resume=False):
 import mlx.core as mx
 if not mx.metal.is_available():raise RuntimeError('Apple Silicon Metal gerekli')
 mx.set_default_device(mx.gpu);out=Path(output);src=json.loads(Path(__file__).with_name('binding_parents.json').read_text());parents=src['checkpoints'];t0=time.monotonic();bs=max(1,steps//2);bridge_steps=max(1,steps//3);r={'version':ID,'state':'running','plan':JOBS,'runs':[],'steps_per_train':steps,'dataset':dd.audit(),'parent_hashes':{k:v['sha256'] for k,v in parents.items()},'source':{k:v for k,v in src.items() if k!='checkpoints'},'brain_reads':0,'brain_writes':0,'limitations':['Oracle prefix changes local boundary and can change local distribution; only pure index shift is required invariant. A uses synthetic regular roots and explicit task words. RelBias fixed slope, not learned per head. No full Morph-Edit transition matrix: local copy mixes learned character output and literal copy. Oracle tests local copy distribution only, not full decoder. Equal update budgets within track, not exact FLOPs. B trains a differentiable episodic head on frozen parent features, not full Meta-SGD/k-WTA/Fast-LoRA. B support/query schedule externally supplied; unknown target supervised through output string, not autonomous Dream. B values are limited to known semantic value families, no novel arbitrary value spelling; output is unrestricted per-position character generation with EOS, not autoregressive. Single key may encode both entity and attribute. Checksum is occupancy matrix, not independent random checksum; gate+checksum compared to gate alone. Frozen body is unchanged; adding head can still change answers. Bridge compares fresh vs warm port, no Procrustes or joint fine-tuning. Final split is code-isolated, not secret or historical corpus audited. No automatic production model promotion.']}
 if resume and out.exists():
  oldr=json.loads(out.read_text());assert oldr['version']==ID and oldr['steps_per_train']==steps and oldr['dataset']==r['dataset'] and oldr['parent_hashes']==r['parent_hashes'] and oldr['plan']==json.loads(json.dumps(JOBS));r=oldr;r['state']='running';r.pop('error',None)
 elapsed=float(r.get('elapsed_seconds',0))
 def save():
  r['elapsed_seconds']=elapsed+time.monotonic()-t0;out.parent.mkdir(parents=True,exist_ok=True);tmp=out.with_suffix('.tmp');tmp.write_text(json.dumps(r,ensure_ascii=False,allow_nan=False));os.replace(tmp,out)
 def parent(s):return pr.unpack(parents[str(s)],mx)
 def find(kind,spec):return next(v['result'] for v in r['runs'] if v['kind']==kind and v['spec']==spec)
 def checkpoint(kind,spec):return pr.unpack(find(kind,spec)['checkpoint'],mx)
 def select(kind,arms,key):
  m={arm:{k:float(np.mean([key(find(kind,[arm,s]))[k] for s in SEEDS])) for k in key(find(kind,[arm,SEEDS[0]]))} for arm in arms};return m
 try:
  for i,(kind,spec) in enumerate(JOBS):
   if i<len(r['runs']):assert r['runs'][i]['kind']==kind and r['runs'][i]['spec']==spec;continue
   cap=steps+max(1,steps//3) if kind=='language' else bs if kind=='binding' else bridge_steps if kind=='bridge' else 1
   def prog(n):pr.emit('LAB_PROGRESS',{'step':n,'steps':cap,'overall_completed':i,'overall_planned':len(JOBS),'overall_unit':'Araştırma'})
   pr.emit('LAB_RUN',{'index':i+1,'total':len(JOBS),'arm':str(spec) if spec is not None else kind});prog(0)
   if kind=='preflight':result={'gradients':preflight(mx,parent(SEEDS[0])),'data':r['dataset']}
   elif kind=='language':result=language_fit(mx,*spec,steps,prog)
   elif kind=='binding':result=binding_fit(mx,*spec,parent(spec[1]),bs,prog);result['parent_sha256']=parents[str(spec[1])]['sha256']
   elif kind=='select':
    am=select('language',a.ARMS,lambda z:z['val']);bm=select('binding',b.ARMS,lambda z:z['val']['metrics']);aw=max(a.ARMS,key=lambda k:np.mean([am[k][v] for v in ('far_base','prefix','wording','far_role')]));bw=max(b.ARMS,key=lambda k:np.mean([bm[k][v] for v in ('acquisition','revision','same_entity','other_entity','unknown')])-bm[k]['hijack']);ag={k:am[aw][k]>=v for k,v in {'far_base':.75,'prefix':.65,'wording':.65,'far_role':.65}.items()};ag['index_invariance']=all(max(find('language',[aw,s])['audit'][str(z)] for z in (7,15,31,63,127))<=1e-5 for s in SEEDS);bg={k:bm[bw][k]>=v for k,v in {'acquisition':.80,'revision':.80,'same_entity':.80,'other_entity':.80,'unknown':.80}.items()};bg['hijack']=bm[bw]['hijack']<=.03;result={'A':aw,'B':bw,'A_metrics':am,'B_metrics':bm,'A_gate':ag,'B_gate':bg,'bridge_allowed':all(ag.values()) and all(bg.values()),'A_hashes':{str(s):find('language',[aw,s])['checkpoint']['sha256'] for s in SEEDS},'B_hashes':{str(s):find('binding',[bw,s])['checkpoint']['sha256'] for s in SEEDS}};result['lock_sha256']=dd.digest(result);r['selection_lock']=result
   elif kind=='bridge':
    lock=r['selection_lock'];mode,s=spec
    if not lock['bridge_allowed']:result={'skipped':True,'reason':'Independent validation gates not both passed; no forced merge.'}
    else:
     pa=checkpoint('language',[lock['A'],s]);init=checkpoint('binding',[lock['B'],s]) if mode=='warm' else None;result=binding_fit(mx,lock['B'],s,pa,bridge_steps,prog,lock['A'],init);result['source_A_sha256']=lock['A_hashes'][str(s)];result['source_B_sha256']=lock['B_hashes'][str(s)] if mode=='warm' else None
   elif kind=='bridge_select':
    if not r['selection_lock']['bridge_allowed']:result={'skipped':True}
    else:
     ms=select('bridge',('fresh','warm'),lambda z:z['val']['metrics']);win=max(ms,key=lambda k:ms[k]['all']-ms[k]['hijack']);result={'winner':win,'metrics':ms,'hashes':{str(s):find('bridge',[win,s])['checkpoint']['sha256'] for s in SEEDS}}
    r['bridge_lock']=result
   elif kind=='final_language':
    mode,s=spec;arm='abs_old' if mode=='control' else r['selection_lock']['A'];p=checkpoint('language',[arm,s]);rr=evaluate(p,dd.exam('final'),mx,arm);result={'source':arm,'metrics':langmetrics(rr),'cells':cells(rr),'records':rr,'audit':audit_position(p,mx,arm),'source_sha256':find('language',[arm,s])['checkpoint']['sha256']}
   elif kind=='final_binding':
    mode,s=spec;arm='global' if mode=='global' else r['selection_lock']['B'];p=checkpoint('binding',[arm,s]);result=b_validation(p,parent(s),mx,arm,split='final',full=True);result['source_sha256']=find('binding',[arm,s])['checkpoint']['sha256']
   elif kind=='final_bridge':
    if r['bridge_lock'].get('skipped'):result={'skipped':True}
    else:
     lock=r['selection_lock'];s=spec;p=checkpoint('bridge',[r['bridge_lock']['winner'],s]);pa=checkpoint('language',[lock['A'],s]);result=b_validation(p,pa,mx,lock['B'],lock['A'],'final',True);result['source_sha256']=r['bridge_lock']['hashes'][str(s)]
   else:result={'selection':r['selection_lock'],'bridge':r['bridge_lock'],'next':'Review independent final, capacity, unknown and per-seed retention. No promotion or Brain write.'};r['state']='complete'
   r['runs'].append({'kind':kind,'spec':spec,'result':result});save();pr.emit('LAB_PROGRESS',{'step':cap,'steps':cap,'overall_completed':i+1,'overall_planned':len(JOBS),'overall_unit':'Araştırma'})
   if technical:r['state']='technical_only';save();return
 except BaseException:r['state']='error';r['error']=traceback.format_exc();save();raise
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('mode',nargs='?',default='fresh');ap.add_argument('--steps',type=int,default=STEPS);ap.add_argument('--output',required=True);ap.add_argument('--technical',action='store_true');ar=ap.parse_args();main(ar.output,ar.steps,ar.technical,ar.mode=='resume')
