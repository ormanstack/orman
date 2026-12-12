import argparse,hashlib,json,os,time,traceback,random
from pathlib import Path
import numpy as np
import data as d,meeting_data as w,meeting_model as m,parent_run as pr
from meta import adam,state,realize
import ring_data as ring
ID='orman-ogretimin-dengesi-smoke-01';STEPS=1200
JOBS=[('preflight',None)]+[('baseline',[a,s]) for a in ('varied25',) for s in d.SEEDS]+[('train',[a,s]) for a in ring.ARMS for s in d.SEEDS]
def arch(arm):return 'experienced'

def load(seed,x,arm):
 obj=json.loads(Path(__file__).with_name('parents.json').read_text());ck=obj['parents'][f'{arch(arm)}/{seed}'];return pr.unpack(ck,x),ck['sha256']

def evaluate(p,x,arm,rows=None):
 rows=ring.exam() if rows is None else rows;out=[]
 for i in range(0,len(rows),24):
  rr=rows[i:i+24];q,y=d.encode([(v['q'],v['a']) for v in rr]);q=x.array(q);ys=np.full((len(rr),1),d.TOK.ahraz,np.int32);done=np.zeros(len(rr),bool);pred=[[] for _ in rr]
  z=m.forward(p,q,x.array(y[:,:-1]),x,arch(arm));labels=y[:,1:];ce=-np.take_along_axis(np.asarray(z),labels[:,:,None],axis=-1)[:,:,0];mask=labels!=0
  for _ in range(d.A-1):
   v=np.asarray(m.forward(p,q,x.array(ys),x,arch(arm))[:,-1,:]).copy();v[:,:3]=-np.inf;ids=np.where(done,d.TOK.end,v.argmax(-1))
   for j,k in enumerate(ids):
    if not done[j] and k!=d.TOK.end:pred[j].append(int(k))
   done|=ids==d.TOK.end;ys=np.concatenate([ys,ids[:,None].astype(np.int32)],1)
   if done.all():break
  for j,r in enumerate(rr):
   a=d.TOK.decode(pred[j]);out.append({**r,'output':a,'ended':bool(done[j]),'correct':bool(done[j] and a==r['a']),'nll_sum':float((ce[j]*mask[j]).sum()),'target_tokens':int(mask[j].sum())})
 cells={}
 for v in out:
  c=cells.setdefault(v['cell'],{'n':0,'correct':0,'nll_sum':0.,'target_tokens':0});c['n']+=1;c['correct']+=v['correct'];c['nll_sum']+=v['nll_sum'];c['target_tokens']+=v['target_tokens']
 for c in cells.values():c['bits_per_target_char_including_eos']=c['nll_sum']/max(c['target_tokens'],1)/np.log(2)
 return {'records':out,'cells':cells}

def regression(p,x,arm):
 return evaluate(p,x,arm,json.loads(Path(__file__).with_name('regression.json').read_text()))

def position(p,x,arm):
 q,y=d.encode([(r['q'],r['a']) for r in w.exam()[:8]]);q=x.array(q);y=x.array(y[:,:-1]);pos=x.broadcast_to(x.arange(q.shape[1])[None,:],q.shape);base=np.asarray(m.forward(p,q,y,x,arch(arm),pos));return {str(k):float(np.max(np.abs(np.exp(base)-np.exp(np.asarray(m.forward(p,q,y,x,arch(arm),pos+k))))) ) for k in (15,63,127)}

def fit(x,arm,seed,steps,prog):
 p,sha=load(seed,x,arm);opt=state(p,x);gfn=x.value_and_grad(lambda pp,q,y:m.loss(pp,q,y,x,arch(arm)));hist=[];chars=0;padded=0
 for i in range(1,steps+1):
  q,y=d.encode(ring.batch(seed,i,arm));chars+=int((q!=0).sum()+(y!=0).sum());padded+=q.size+y.size;l,g=gfn(p,x.array(q),x.array(y));lr=.0001;p,opt=adam(p,g,opt,x,lr*min(i/50,1));realize(x,p,opt)
  if i==1 or i%100==0 or i==steps:
   v=float(l.item());assert np.isfinite(v);hist.append([i,v]);prog(i)
 return {'source_sha256':sha,'checkpoint':pr.pack(p),'parameter_count':sum(v.size for v in p.values()),'test':evaluate(p,x,arm),'regression':regression(p,x,arm),'meeting':evaluate(p,x,arm,w.exam()),'position_audit':position(p,x,arm),'train_chars':chars,'padded_chars':padded,'loss':hist,'steps':steps,'lr':lr}

def main(output,steps,technical=False,resume=False):
 import mlx.core as mx
 if not mx.metal.is_available():raise RuntimeError('Apple Silicon Metal gerekli')
 mx.set_default_device(mx.gpu);out=Path(output);ts=time.monotonic();src=json.loads(Path(__file__).with_name('parents.json').read_text());assert steps>0
 r={'version':ID,'state':'running','plan':JOBS,'runs':[],'steps_per_train':steps,'source_sha256':src['source_sha256'],'prior_report_sha256':src['prior_report_sha256'],'dataset':ring.audit(steps),'brain_reads':0,'brain_writes':0,'limitations':['Reused development exams, no sealed final. Same original parents, restarted Adam, same 1200 steps. Wording probability and replay share factorial; replay replaces new examples; character and FLOP budgets differ. Historical overlap not excluded. No promotion or Brain access.']}
 if resume and out.exists():
  old=json.loads(out.read_text());assert old['version']==ID and old['steps_per_train']==steps and old['dataset']==r['dataset'] and old['plan']==json.loads(json.dumps(JOBS)) and old['source_sha256']==r['source_sha256'] and old['prior_report_sha256']==r['prior_report_sha256'];r=old;r['state']='running';r.pop('error',None)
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
    for arm in ring.ARMS:
     for seed in d.SEEDS:
      p,sha=load(seed,mx,arm);q,y=d.encode(ring.batch(seed,1,arm));l,g=mx.value_and_grad(lambda pp:m.loss(pp,mx.array(q),mx.array(y),mx,arch(arm)))(p);mx.eval(l,g);assert np.isfinite(float(l.item())) and all(np.isfinite(np.asarray(v)).all() for v in g.values());result[f'{arm}/{seed}']={'loss':float(l.item()),'parameters':sum(v.size for v in p.values()),'source_sha256':sha}
   elif kind=='baseline':
    arm,seed=spec;p,sha=load(seed,mx,arm);result={'source_sha256':sha,'test':evaluate(p,mx,arm),'regression':regression(p,mx,arm),'meeting':evaluate(p,mx,arm,w.exam()),'position_audit':position(p,mx,arm)}
   else:
    result=fit(mx,*spec,steps,prog);stream=r['dataset']['streams'][f'{spec[0]}/{spec[1]}'];assert result['train_chars']==stream['chars'] and result['padded_chars']==stream['padded']
   r['runs'].append({'kind':kind,'spec':spec,'result':result});save();pr.emit('LAB_PROGRESS',{'step':cap,'steps':cap,'overall_completed':i+1,'overall_planned':len(JOBS),'overall_unit':'Araştırma'})
   if technical:r['state']='technical_only';save();return
  r['comparison']={};
  for arm in ring.ARMS:
   rr=[v['result'] for v in r['runs'] if v['kind']=='train' and v['spec'][0]==arm];r['comparison'][arm]={'familiar':sum(v['correct'] for t in rr for v in t['test']['records'] if v['cell'].endswith('/familiar')),'new_wording':sum(v['correct'] for t in rr for v in t['test']['records'] if v['cell'].endswith('/new_wording')),'old':sum(v['correct'] for t in rr for v in t['regression']['records']),'meeting':sum(v['correct'] for t in rr for v in t['meeting']['records'])}
  # Fixed exploratory gates against prior single arm, and matched varied25 control.
  control=r['comparison']['varied25'];r['decision']={}
  for arm,t in r['comparison'].items():
   per=[]
   for seed in d.SEEDS:
    by={v['spec'][0]:v['result'] for v in r['runs'] if v['kind']=='train' and v['spec'][1]==seed}
    def counts(t):return {'familiar':sum(v['correct'] for v in t['test']['records'] if v['cell'].endswith('/familiar')),'new_wording':sum(v['correct'] for v in t['test']['records'] if v['cell'].endswith('/new_wording')),'old':sum(v['correct'] for v in t['regression']['records'])}
    aa,bb=counts(by[arm]),counts(by['varied25']);per.append({'seed':seed,**{k:aa[k]-bb[k] for k in aa}})
   r['decision'][arm]={'versus_varied25':{k:t[k]-control[k] for k in control},'per_seed':per,'historical_gate_passed':t['new_wording']>=169 and t['familiar']>=211 and t['old']>=212,'stronger_balance_gate':t['new_wording']>=control['new_wording']-21 and t['familiar']>=control['familiar'] and t['old']>=control['old']+20 and sum(v['old']>0 for v in per)>=2}
  r['state']='complete';save()
 except BaseException:r['state']='error';r['error']=traceback.format_exc();save();raise
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('mode',nargs='?',default='fresh');ap.add_argument('--steps',type=int,default=STEPS);ap.add_argument('--output',required=True);ap.add_argument('--technical',action='store_true');a=ap.parse_args();main(a.output,a.steps,a.technical,a.mode=='resume')
