import argparse,json,time,os,traceback
from pathlib import Path
import numpy as np
import parent_run as pr, diagnose as dg, binding as b
ID='orman-bilginin-adresi-smoke-01'; JOBS=[(a,s) for a in b.ARMS for s in (42,83,121)]
def main(output,steps,resume=False,technical=False):
 out=Path(output);here=Path(__file__).parent;src=json.loads((here/'heads.json').read_text());parents=json.loads((here/'binding_parents.json').read_text())['checkpoints']; r={'version':ID,'state':'running','plan':JOBS,'runs':[],'brain_reads':0,'brain_writes':0,'source_sha256':src['source_sha256'],'limitations':['NumPy evaluation only; no MLX training. Ridge value probe trained on separately generated train-root examples, development roots evaluated; not final. Oracle labels are evaluator-only. Oracle key also removes filler, so key/filler effects are confounded. Oracle value uses a controlled one-hot class, not learned natural language. Probe is an eight-choice diagnostic given gold attribute, not free generation. Oracle value rows do not measure original head output. No permanent memory or Brain changes.']};t=time.monotonic()
 if resume and out.exists():
  prev=json.loads(out.read_text());assert prev['version']==ID and prev['source_sha256']==src['source_sha256'];r=prev;r['state']='running';r.pop('error',None)
 elapsed=r.get('elapsed_seconds',0)
 def save():
  r['elapsed_seconds']=elapsed+time.monotonic()-t;out.parent.mkdir(parents=True,exist_ok=True);tmp=out.with_suffix('.tmp');tmp.write_text(json.dumps(r,ensure_ascii=False,allow_nan=False));os.replace(tmp,out)
 try:
  for i,(arm,s) in enumerate(JOBS):
   if i<len(r['runs']):assert r['runs'][i]['spec']==[arm,s];continue
   pr.emit('LAB_RUN',{'index':i+1,'total':len(JOBS),'arm':f'{arm}/{s}'});pr.emit('LAB_PROGRESS',{'step':0,'steps':1,'overall_completed':i,'overall_planned':len(JOBS),'overall_unit':'Araştırma'});head=src['heads'][f'{arm}/{s}'];p=pr.unpack(head,np);pa=pr.unpack(parents[str(s)],np);rows=dg.run(pa,p,arm,s,2 if technical else 8);r['runs'].append({'spec':[arm,s],'head_sha256':head['sha256'],'parent_sha256':parents[str(s)]['sha256'],'summary':dg.summarize(rows),'records':rows});save();pr.emit('LAB_PROGRESS',{'step':1,'steps':1,'overall_completed':i+1,'overall_planned':len(JOBS),'overall_unit':'Araştırma'})
   if technical:r['state']='technical_only';save();return
  r['state']='complete';save()
 except BaseException:r['state']='error';r['error']=traceback.format_exc();save();raise
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('mode',nargs='?',default='fresh');ap.add_argument('--output',required=True);ap.add_argument('--steps',type=int,default=1);ap.add_argument('--technical',action='store_true');a=ap.parse_args();main(a.output,a.steps,a.mode=='resume',a.technical)
