import numpy as np, json, hashlib, time, argparse, os, traceback
from pathlib import Path
from diagnose_forget import unpack,batch,measure,emit
import new_world as w, generation as gen
from ahraz_transformer import shapes
from tokenizer import restore_tokenizer
ID='orman-ogretmenin-bicimi-smoke-01';ROOT=Path(__file__).parent
ARMS=['diverse','repeat_0','repeat_1','repeat_2','diverse_half','diverse_fifth']

def supports(ep,arm):
 s=ep['correction'];return [s[int(arm[-1])]]*3 if arm.startswith('repeat_') else s

def summary(rows):
 out={}
 for arm in ARMS:
  rr=[x for x in rows if x['arm']==arm];a=[q for x in rr for q in x['acquired']];b=[q for x in rr for q in x['after']];rev=[q for x in rr for q in x['revised']];lost=[(x,y) for x,y in zip(a,b) if x['choice']==x['target'] and y['choice']!=y['target']];out[arm]={'unrelated_n':len(a),'before_correction_correct':sum(x['choice']==x['target'] for x in a),'after_correct':sum(x['choice']==x['target'] for x in b),'lost':len(lost),'lost_to_last':sum(y['choice']==y['last_taught'] for x,y in lost),'revised_correct':sum(x['choice']==x['target'] for x in rev),'revised_n':len(rev),'support_chars':sum(x['support_chars'] for x in rr),'free_unrelated_correct':sum(x['free_unrelated_correct'] for x in rr),'free_revised_correct':sum(x['free_revised_correct'] for x in rr)}
 return out

def free(p,c,t,l,qs):
 return [gen.decode(np,p,c,t,q,'ar',16,l)['text'] for q,a,k in qs]

def main(output,technical=False,resume=False):
 import mlx.core as mx
 assert mx.metal.is_available();mx.set_default_device(mx.gpu)
 src=json.loads((ROOT/'selected.json').read_text());out=Path(output);start=time.monotonic();jobs=src['models'];r={'version':ID,'state':'running','source_sha256':src['source_sha256'],'plan':[x['name'] for x in jobs],'arms':ARMS,'runs':[],'brain_reads':0,'brain_writes':0,'limitations':['Development episodes; not independent final. Three original distinct correction templates versus repeated single template, equal update count but not equal character/FLOP budgets. Joint support batches repeated three times. Alpha scaling is not a learned new mechanism. No outer training.']}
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
   emit('LAB_RUN',{'index':j+1,'total':len(jobs),'arm':obj['name']})
   for i,ep in enumerate(w.episodes('val',c['seed']+731,1 if technical else 12)):
    pa=adapt(p0m,ep['support']+ep['other_support']);acq=measure({k:np.array(v) for k,v in pa.items()},c,t,l,ep['other_query']);last=ep['revised'][0][1]
    for arm in ARMS:
     s=supports(ep,arm);scale=.5 if arm=='diverse_half' else .2 if arm=='diverse_fifth' else 1.;pc=adapt(pa,s,scale);p={k:np.array(v) for k,v in pc.items()};after=measure(p,c,t,l,ep['other_query']);rev=measure(p,c,t,l,ep['revised']);fa=free(p,c,t,l,ep['other_query']);fr=free(p,c,t,l,ep['revised']);
     for q in after:q['last_taught']=last
     records.append({'episode':i,'arm':arm,'scale':scale,'support':s,'support_chars':3*sum(len(q)+len(a) for q,a,k in s),'acquired':acq,'after':after,'revised':rev,'free_unrelated':fa,'free_revised':fr,'free_unrelated_correct':sum(x==y[1] for x,y in zip(fa,ep['other_query'])),'free_revised_correct':sum(x==y[1] for x,y in zip(fr,ep['revised']))})
    emit('LAB_PROGRESS',{'step':i+1,'steps':1 if technical else 12,'overall_completed':j,'overall_planned':len(jobs),'overall_unit':'Araştırma'})
   r['runs'].append({'name':obj['name'],'checkpoint_sha256':obj['checkpoint']['sha256'],'alpha_sha256':obj['alpha']['sha256'],'records':records,'summary':summary(records)});r['summary']=summary([x for run in r['runs'] for x in run['records']]);save();emit('LAB_PROGRESS',{'step':12,'steps':12,'overall_completed':j+1,'overall_planned':len(jobs),'overall_unit':'Araştırma'})
   if technical:break
  r['state']='technical_only' if technical else 'complete';save()
 except BaseException:r['state']='error';r['error']=traceback.format_exc();save();raise
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('mode',nargs='?',default='fresh');ap.add_argument('--output',required=True);ap.add_argument('--steps',type=int,default=12);ap.add_argument('--technical',action='store_true');a=ap.parse_args();main(a.output,a.technical,a.mode=='resume')
