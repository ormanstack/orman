import argparse,json,os,time,traceback
from pathlib import Path
import numpy as np
import data as d, relative as a, edit_data as w, parent_run as pr
import dual_data as dd
ID='orman-harfin-karari-smoke-01'; ARM='rope_gated'; JOBS=[('preflight',None)]+[('diagnose',[m,s]) for m in w.ARMS for s in d.SEEDS]
def load(m,s,x):
 ck=json.loads(Path(__file__).with_name('parents.json').read_text())['parents'][f'{m}/{s}'];return pr.unpack(ck,x),ck['sha256']
def rows():
 return [r for r in w.exam() if r['cell'].startswith('reverse/') or (r['cell'].startswith('role/') and r['cell'].endswith('/1') and '/phrase/' not in r['cell'])]
def diagnose(p,rr,x):
 a.ADDRESS_MODE='both';qn,yn=d.encode([(r['q'],r['a']) for r in rr]);n=len(rr);q=x.array(qn);y=x.array(yn[:,:-1]);j=np.array([r['anchor'] for r in rr]);one=lambda at:x.array(np.eye(qn.shape[1],dtype=np.float32)[at]);anc=one(j)
 free=a.forward(p,q,y,x,ARM,trace='branches'); forced=a.forward(p,q,y,x,ARM,anchor=anc,trace='branches')
 def prob(z):return np.asarray(z)
 f,_,fp,fg,fv,fc=free;z,_,ptr,g,v,cp=forced
 # Each correct output prefix is supplied, including for unrestricted branch. No free-generation claim.
 f=prob(x.exp(f));z=prob(x.exp(z));fp=prob(fp);ptr=prob(ptr);g=prob(g);v=prob(v);cp=prob(cp)
 out=[]
 for t in range(5):
  # Point exactly at the aligned input character. Independently evaluate same local edit network.
  exact,_,edit,gate,literal=a.local_execute(p,q,y[:,t:t+1],one(j+t),x,parts=True)
  exact,edit,gate,literal=[prob(u)[:,0,:] for u in (exact,edit,gate,literal)];mix=g[:,t,:]*v[:,t,:]+(1-g[:,t,:])*exact
  for i,r in enumerate(rr):
   gold=int(yn[i,t+1]); target=int(j[i]+t); dist={'unrestricted':f[i,t],'start_oracle':z[i,t],'start_local':cp[i,t],'global':v[i,t],'aligned_local':exact[i],'aligned_edit':edit[i],'aligned_mixture':mix[i],'literal':literal[i]}
   out.append(dict(cell=r['cell'],q=r['q'],a=r['a'],t=t,input_char=d.TOK.decode([int(qn[i,target])]),gold=d.TOK.decode([gold]),free_pointer_gold=float(fp[i,t,target]),start_pointer_gold=float(ptr[i,t,target]),global_gate=float(g[i,t,0]),local_edit_gate=float(gate[i,0]),branches={k:{'gold_p':float(u[gold]),'top':d.TOK.decode([int(u.argmax())]),'correct':bool(u.argmax()==gold)} for k,u in dist.items()}))
 return out
def summary(rec):
 groups={}
 for r in rec:
  c=r['cell'].split('/');key='/'.join([c[0],*c[2:], 'final' if r['t']==4 else 'prefix']);v=groups.setdefault(key,{'n':0,'sum':{},'correct':{}});v['n']+=1
  for k,b in r['branches'].items():v['sum'][k]=v['sum'].get(k,0)+b['gold_p'];v['correct'][k]=v['correct'].get(k,0)+int(b['correct'])
  for k in ('free_pointer_gold','start_pointer_gold','global_gate','local_edit_gate'):v['sum'][k]=v['sum'].get(k,0)+r[k]
 for v in groups.values():v['mean']={k:n/v['n'] for k,n in v.pop('sum').items()}
 return groups
def audit():
 rr=rows();assert len(rr)==216 and len({r['q'] for r in rr})==len(rr)
 for r in rr:
  assert len(r['a'])==5 and r['q'][r['anchor']:r['anchor']+4]==r['a'][:4]
  assert r['q'][r['anchor']+4]==(d.soften(r['a'])[-1] if '/soft/' in r['cell'] else r['a'][-1])
 return {'count':len(rr),'sha256':dd.digest(rr),'scope':'Previously evaluated development questions; gold prefixes and interventions only; not free production.'}
def main(output,steps,technical=False,resume=False):
 import mlx.core as mx
 if not mx.metal.is_available():raise RuntimeError('Apple Silicon Metal gerekli')
 mx.set_default_device(mx.gpu);out=Path(output);ts=time.monotonic();src=json.loads(Path(__file__).with_name('parents.json').read_text());r={'version':ID,'state':'running','plan':JOBS,'runs':[],'source_sha256':src['source_sha256'],'dataset':audit(),'brain_reads':0,'brain_writes':0,'limitations':['Teacher-forced diagnostic only; no training and no free-generation claim. Exact start intervention also removes sink. Exact per-character alignment bypasses learned shift state; local edit and global output are observed separately; no causal proof of training bottleneck. Reuses prior development data. No promotion.']}
 if resume and out.exists():
  old=json.loads(out.read_text());assert old['version']==ID and old['dataset']==r['dataset'] and old['plan']==json.loads(json.dumps(JOBS)) and old['source_sha256']==r['source_sha256'];r=old;r['state']='running';r.pop('error',None)
 prev=float(r.get('elapsed_seconds',0))
 def save():
  r['elapsed_seconds']=prev+time.monotonic()-ts;out.parent.mkdir(parents=True,exist_ok=True);tmp=out.with_suffix('.tmp');tmp.write_text(json.dumps(r,ensure_ascii=False,allow_nan=False));os.replace(tmp,out)
 try:
  for i,(kind,spec) in enumerate(JOBS):
   if i<len(r['runs']):assert r['runs'][i]['kind']==kind and r['runs'][i]['spec']==spec;continue
   pr.emit('LAB_RUN',{'index':i+1,'total':len(JOBS),'arm':str(spec) if spec else kind});pr.emit('LAB_PROGRESS',{'step':0,'steps':1,'overall_completed':i,'overall_planned':len(JOBS),'overall_unit':'Araştırma'})
   if kind=='preflight':
    p,h=load('balanced',42,mx);rr=diagnose(p,rows()[:6],mx);assert len(rr)==30;result={'records':len(rr),'sha256':h}
   else:
    p,h=load(*spec,mx);rec=[];rr=rows()
    for j in range(0,len(rr),24):rec+=diagnose(p,rr[j:j+24],mx)
    result={'source_sha256':h,'records':rec,'summary':summary(rec)}
   r['runs'].append({'kind':kind,'spec':spec,'result':result});save();pr.emit('LAB_PROGRESS',{'step':1,'steps':1,'overall_completed':i+1,'overall_planned':len(JOBS),'overall_unit':'Araştırma'})
   if technical:r['state']='technical_only';save();return
  r['state']='complete';save()
 except BaseException:r['state']='error';r['error']=traceback.format_exc();save();raise
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('mode',nargs='?',default='fresh');ap.add_argument('--steps',type=int,default=1);ap.add_argument('--output',required=True);ap.add_argument('--technical',action='store_true');ar=ap.parse_args();main(ar.output,ar.steps,ar.technical,ar.mode=='resume')
