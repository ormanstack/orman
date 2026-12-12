import numpy as np, json, hashlib, time, argparse, os, traceback
from pathlib import Path
from diagnose_forget import unpack,batch,measure,emit
import new_world as w, generation as gen
from ahraz_transformer import shapes
from tokenizer import restore_tokenizer
ID='orman-ogrenmenin-yonu-smoke-01';ROOT=Path(__file__).parent
ARMS=['full','half','replay','project_joint','project_each','norm_matched']

def dot(x,y,xp):
 return sum(xp.sum(x[k]*y[k]) for k in x)
def project(delta,guards,xp):
 # Project the actual alpha-scaled parameter displacement, not the raw gradient.
 # For a loss gradient g, g dot delta > 0 predicts a first-order loss increase.
 out=delta
 for _ in range(2):
  for g in guards:
   coefficient=xp.maximum(dot(out,g,xp),0.)/(dot(g,g,xp)+1e-12)
   out={k:out[k]-coefficient*g[k] for k in out}
 return out

def summary(rows):
 out={}
 for arm in ARMS:
  rr=[x for x in rows if x['arm']==arm];a=[q for x in rr for q in x['acquired']];b=[q for x in rr for q in x['after']];rev=[q for x in rr for q in x['revised']];lost=[(x,y) for x,y in zip(a,b) if x['choice']==x['target'] and y['choice']!=y['target']];out[arm]={'unrelated_n':len(a),'before_correction_correct':sum(x['choice']==x['target'] for x in a),'after_correct':sum(x['choice']==x['target'] for x in b),'lost':len(lost),'lost_to_last':sum(y['choice']==y['last_taught'] for x,y in lost),'revised_correct':sum(x['choice']==x['target'] for x in rev),'revised_n':len(rev),'support_chars':sum(x['support_chars'] for x in rr),'free_unrelated_correct':sum(x['free_unrelated_correct'] for x in rr),'free_revised_correct':sum(x['free_revised_correct'] for x in rr),'free_before_correct':sum(x['free_before_correct'] for x in rr),'free_lost':sum(x['free_lost'] for x in rr),'free_gained':sum(x['free_gained'] for x in rr),'mean_step_norm_ratio':float(np.mean([z for x in rr for z in x['norm_ratios']])) if rr else None}
 return out

def free(p,c,t,l,qs):
 return [gen.decode(np,p,c,t,q,'ar',16,l)['text'] for q,a,k in qs]

def main(output,technical=False,resume=False):
 import mlx.core as mx
 assert mx.metal.is_available();mx.set_default_device(mx.gpu)
 src=json.loads((ROOT/'selected.json').read_text());out=Path(output);start=time.monotonic();jobs=src['models'];r={'version':ID,'state':'running','source_sha256':src['source_sha256'],'plan':[x['name'] for x in jobs],'arms':ARMS,'runs':[],'brain_reads':0,'brain_writes':0,'limitations':['Development episodes only, two matched seed sets (one previously used, one new episode draw from same validation roots). Replay and projection access previously presented other_support examples, never query labels. This is an assisted rehearsal intervention, not autonomous selective learning or permanent memory. Equal correction steps, unequal gradient/compute budgets. Projection only first-order local constraint, not exact nonlinear preservation. No outer training.']}
 if resume and out.exists():
  r=json.loads(out.read_text());assert r['version']==ID and r['source_sha256']==src['source_sha256'] and r['plan']==[x['name'] for x in jobs] and r['arms']==ARMS;r['state']='running';r.pop('error',None)
 elapsed=r.get('elapsed_seconds',0)
 def save():
  r['elapsed_seconds']=elapsed+time.monotonic()-start;out.parent.mkdir(parents=True,exist_ok=True);tmp=out.with_suffix('.tmp');tmp.write_text(json.dumps(r,ensure_ascii=False,allow_nan=False));os.replace(tmp,out)
 try:
  for j,obj in enumerate(jobs):
   if j<len(r['runs']):assert r['runs'][j]['name']==obj['name'];continue
   md=obj['metadata'];c=md['config'];t=gen.Text(restore_tokenizer(md['tokenizer']));l=md['loops'];p0=unpack(obj['checkpoint']);alpha=unpack(obj['alpha']);assert set(p0)==set(alpha)==set(shapes(c));p0m={k:mx.array(v) for k,v in p0.items()};al={k:mx.array(v) for k,v in alpha.items()};records=[]
   def adapt(p,rows,scale=1.):
    bb=tuple(mx.array(x) for x in batch(rows,t));grad=mx.grad(lambda q:gen.loss(q,bb,c,mx,'ar',l))
    for _ in range(3):
     g=grad(p);p={k:p[k]-scale*al[k]*mx.stop_gradient(g[k]) for k in p};mx.eval(p)
    return p
   def correction(p,ep,arm):
    def make_grad(rows):
     bb=tuple(mx.array(x) for x in batch(rows,t));return mx.grad(lambda q:gen.loss(q,bb,c,mx,'ar',l))
    target=make_grad(ep['correction']+(ep['other_support'] if arm=='replay' else []))
    guards=[make_grad(ep['other_support'])] if arm=='project_joint' else [make_grad([row]) for row in ep['other_support']] if arm in ('project_each','norm_matched') else []
    ratios=[]
    for _ in range(3):
     g=target(p);delta={k:-al[k]*mx.stop_gradient(g[k]) for k in p};base=dot(delta,delta,mx)
     if arm=='half':d={k:.5*v for k,v in delta.items()}
     elif guards:
      gs=[{k:mx.stop_gradient(v) for k,v in f(p).items()} for f in guards];d=project(delta,gs,mx)
      if arm=='norm_matched':
       ratio=mx.sqrt(dot(d,d,mx)/(base+1e-12));d={k:v*ratio for k,v in delta.items()}
     else:d=delta
     ratio=mx.sqrt(dot(d,d,mx)/(base+1e-12));p={k:p[k]+d[k] for k in p};mx.eval(p,ratio);ratios.append(float(ratio.item()))
    return p,ratios
   emit('LAB_RUN',{'index':j+1,'total':len(jobs),'arm':obj['name']})
   episodes=[(label,ep) for label,offset in [('previous_draw',731),('new_draw',1731)] for ep in w.episodes('val',c['seed']+offset,1 if technical else 12)]
   for i,(split,ep) in enumerate(episodes):
    pa=adapt(p0m,ep['support']+ep['other_support']);pan={k:np.array(v) for k,v in pa.items()};acq=measure(pan,c,t,l,ep['other_query']);fb=free(pan,c,t,l,ep['other_query']);last=ep['revised'][0][1];truth=[x[1] for x in ep['other_query']]
    for arm in ARMS:
     pc,ratios=correction(pa,ep,arm);p={k:np.array(v) for k,v in pc.items()};after=measure(p,c,t,l,ep['other_query']);rev=measure(p,c,t,l,ep['revised']);fa=free(p,c,t,l,ep['other_query']);fr=free(p,c,t,l,ep['revised']);s=ep['correction']+(ep['other_support'] if arm=='replay' else [])
     for q in after:q['last_taught']=last
     records.append({'episode':i,'split':split,'arm':arm,'support':s,'guard_support':ep['other_support'] if arm in ('project_joint','project_each','norm_matched') else [],'support_chars':3*sum(len(q)+len(a) for q,a,k in s),'norm_ratios':ratios,'acquired':acq,'after':after,'revised':rev,'free_before':fb,'free_unrelated':fa,'free_revised':fr,'free_before_correct':sum(x==y for x,y in zip(fb,truth)),'free_lost':sum(x==z and y!=z for x,y,z in zip(fb,fa,truth)),'free_gained':sum(x!=z and y==z for x,y,z in zip(fb,fa,truth)),'free_unrelated_correct':sum(x==y for x,y in zip(fa,truth)),'free_revised_correct':sum(x==y[1] for x,y in zip(fr,ep['revised']))})
    emit('LAB_PROGRESS',{'step':i+1,'steps':len(episodes),'overall_completed':j,'overall_planned':len(jobs),'overall_unit':'Araştırma'})
   r['runs'].append({'name':obj['name'],'checkpoint_sha256':obj['checkpoint']['sha256'],'alpha_sha256':obj['alpha']['sha256'],'records':records,'summary':summary(records)});r['summary']=summary([x for run in r['runs'] for x in run['records']]);r['by_draw']={sp:summary([x for run in r['runs'] for x in run['records'] if x['split']==sp]) for sp in ('previous_draw','new_draw')};save();emit('LAB_PROGRESS',{'step':24,'steps':24,'overall_completed':j+1,'overall_planned':len(jobs),'overall_unit':'Araştırma'})
   if technical:break
  r['state']='technical_only' if technical else 'complete';save()
 except BaseException:r['state']='error';r['error']=traceback.format_exc();save();raise
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('mode',nargs='?',default='fresh');ap.add_argument('--output',required=True);ap.add_argument('--steps',type=int,default=24);ap.add_argument('--technical',action='store_true');a=ap.parse_args();main(a.output,a.technical,a.mode=='resume')
