import numpy as np, json, hashlib, base64, io, time, argparse, os, traceback
from pathlib import Path
import new_world as w, generation as gen
from ahraz_transformer import forward,shapes
from tokenizer import restore_tokenizer
ID='orman-unutmanin-anatomisi-smoke-01';ROOT=Path(__file__).parent

def unpack(obj):
 raw=base64.b64decode(obj['weights']);assert hashlib.sha256(raw).hexdigest()==obj['sha256']
 with np.load(io.BytesIO(raw),allow_pickle=False) as z:return {k:z[k] for k in z.files}
def batch(rows,t):return gen.batch(gen.encode(rows,t),np.arange(len(rows)),t,'ar',64,np.random.default_rng(0))
def scores(p,c,t,l,rows):
 x,y,m=batch(rows,t);z=forward(p,x,c,np,loops=l);z=z-z.max(-1,keepdims=True);lp=np.take_along_axis(z,y[...,None],-1)[...,0]-np.log(np.exp(z).sum(-1));return (lp*m).sum(-1),m.sum(-1)
def measure(p,c,t,l,qs):
 rows=[(q,v,'meta') for q,a,k in qs for v in w.COLORS];s,n=scores(p,c,t,l,rows);s=s.reshape(len(qs),-1);n=n.reshape(s.shape);rank=(s/n).argmax(-1);return [{'q':q,'target':a,'choice':w.COLORS[rank[i]],'target_logp':float(s[i,w.COLORS.index(a)]),'target_mean_logp':float(s[i,w.COLORS.index(a)]/n[i,w.COLORS.index(a)]),'candidate_logp':s[i].tolist()} for i,(q,a,k) in enumerate(qs)]
def emit(tag,d):print(tag+' '+json.dumps(d,ensure_ascii=False),flush=True)
def main(output,technical=False,resume=False):
 import mlx.core as mx
 assert mx.metal.is_available();mx.set_default_device(mx.gpu)
 src=json.loads((ROOT/'selected.json').read_text());out=Path(output);start=time.monotonic();jobs=src['models'];r={'version':ID,'state':'running','source_sha256':src['source_sha256'],'plan':[x['name'] for x in jobs],'runs':[],'brain_reads':0,'brain_writes':0,'limitations':['Development-root episodes, not independent final; first-order original 3-step adaptation; candidate ranking length-normalized, teacher-forced sequence log probability including EOS. Probability trace is not proof of storage or causal retrieval. Unwritten controls match query forms and colors but not exact entities. No new outer training.']}
 if resume and out.exists():
  r=json.loads(out.read_text());assert r['version']==ID and r['source_sha256']==src['source_sha256'] and r['plan']==[x['name'] for x in jobs];r['state']='running';r.pop('error',None)
 elapsed=r.get('elapsed_seconds',0)
 def save():
  r['elapsed_seconds']=elapsed+time.monotonic()-start;out.parent.mkdir(parents=True,exist_ok=True);tmp=out.with_suffix('.tmp');tmp.write_text(json.dumps(r,ensure_ascii=False,allow_nan=False));os.replace(tmp,out)
 try:
  for j,obj in enumerate(jobs):
   if j<len(r['runs']):assert r['runs'][j]['name']==obj['name'];continue
   md=obj['metadata'];c=md['config'];t=gen.Text(restore_tokenizer(md['tokenizer']));l=md['loops'];p0=unpack(obj['checkpoint']);alpha=unpack(obj['alpha']);assert set(p0)==set(alpha)==set(shapes(c));assert all(p0[k].shape==shapes(c)[k] and np.isfinite(p0[k]).all() and np.isfinite(alpha[k]).all() for k in p0);p0m={k:mx.array(v) for k,v in p0.items()};al={k:mx.array(v) for k,v in alpha.items()};records=[];rng=np.random.default_rng(c['seed']+88315)
   def adapt(p,rows):
    bb=tuple(mx.array(x) for x in batch(rows,t));grad=mx.grad(lambda q:gen.loss(q,bb,c,mx,'ar',l))
    for _ in range(3):
     g=grad(p);p={k:p[k]-al[k]*mx.stop_gradient(g[k]) for k in p};mx.eval(p)
    return p
   emit('LAB_RUN',{'index':j+1,'total':len(jobs),'arm':obj['name']})
   for i,ep in enumerate(w.episodes('val',c['seed']+731,1 if technical else 12)):
    # Four taught queries, one revised target and two unrelated values. Controls use different roots.
    roots={q.split()[0] for q,a,k in ep['support']+ep['other_support']};available=[x for x in w.ROOTS['val'] if x not in roots];assert available
    controls=[]
    for q,a,k in ep['other_query']:
     root=q.split()[1];assert q.startswith('Peki ');new=str(rng.choice(available));controls.append((q.replace(root,new,1),a,k))
    qs=ep['query']+ep['other_query']+controls;pa=adapt(p0m,ep['support']+ep['other_support']);pc=adapt(pa,ep['correction']);phases=[measure(p,c,t,l,qs) for p in (p0,{k:np.array(v) for k,v in pa.items()},{k:np.array(v) for k,v in pc.items()})];rev=ep['revised'][0][1];rows=[]
    for k in range(len(qs)):
     a,b,d=[v[k] for v in phases];rows.append({'kind':'target' if k<2 else 'unrelated' if k<4 else 'control','before':a,'acquired':b,'after':d,'last_taught':rev,'gain':b['target_logp']-a['target_logp'],'remaining_gain':d['target_logp']-a['target_logp']})
    records.append({'episode':i,'rows':rows,'revised':measure({k:np.array(v) for k,v in pc.items()},c,t,l,ep['revised'])});emit('LAB_PROGRESS',{'step':i+1,'steps':1 if technical else 12,'overall_completed':j,'overall_planned':len(jobs),'overall_unit':'Araştırma'})
   r['runs'].append({'name':obj['name'],'checkpoint_sha256':obj['checkpoint']['sha256'],'alpha_sha256':obj['alpha']['sha256'],'records':records});save();emit('LAB_PROGRESS',{'step':12,'steps':12,'overall_completed':j+1,'overall_planned':len(jobs),'overall_unit':'Araştırma'})
   if technical:break
  r['state']='technical_only' if technical else 'complete';save()
 except BaseException:r['state']='error';r['error']=traceback.format_exc();save();raise
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('mode',nargs='?',default='fresh');ap.add_argument('--output',required=True);ap.add_argument('--steps',type=int,default=12);ap.add_argument('--technical',action='store_true');a=ap.parse_args();main(a.output,a.technical,a.mode=='resume')
