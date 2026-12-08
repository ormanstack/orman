import argparse,hashlib,json,time,os,tempfile
from pathlib import Path
import numpy as np
from bank import build,audit,audit_calls,encode,score,call,serialize
HERE=Path(__file__).parent;STEPS=240;BATCH=32;SEED=42
ARMS=[('Konumcu','fixed'),('Seçici','pointer')]
def emit(k,**v):print(k+' '+json.dumps(v,ensure_ascii=False),flush=True)
def save(path,obj):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);fd,tmp=tempfile.mkstemp(dir=path.parent)
 try:
  with os.fdopen(fd,'w') as f:json.dump(obj,f,ensure_ascii=False,allow_nan=False)
  os.replace(tmp,path)
 finally:
  if os.path.exists(tmp):os.unlink(tmp)
def main():
 p=argparse.ArgumentParser();p.add_argument('model',nargs='?',default='fresh');p.add_argument('--steps',type=int,required=True);p.add_argument('--output',required=True);a=p.parse_args();assert a.steps==STEPS
 rows=build();meta=audit(rows);audit_calls(rows);assert meta==json.loads((HERE/'bank-lock.json').read_text());enc={k:encode(v) for k,v in rows.items()};dev=[r for k in ('new_values','new_forms','both') for r in rows[k]];enc['dev']=encode(dev);rows['dev']=dev
 import mlx.core as mx
 import mlx.nn as nn
 import mlx.optimizers as opt
 from model import Model,signature
 mx.set_default_device(mx.gpu);order=np.random.default_rng(SEED).integers(len(rows['train']),size=(STEPS,BATCH));started=time.monotonic()
 report={'state':'running','version':'is-basinda-smoke','display_name':'İş Başında — İlk Alet Çantası','device':str(mx.default_device()),'config':{'seed':SEED,'steps':STEPS,'batch':BATCH},'bank_validation':meta,'primary':'Exact action and parameter call match; synthetic development only; no real tool execution or free-form response generation. Both arms share word/character encoder.','runs':[]};save(a.output,report)
 initial=None
 for index,(arm,mode) in enumerate(ARMS,1):
  mx.random.seed(SEED);m=Model();n,h=signature(m);assert initial in (None,h);initial=h
  emit('LAB_RUN',index=index,total=len(ARMS),arm=arm,seed=SEED);emit('LAB_ELI5',text=arm+' — isteği anla, doğru aracı ve girdideki değerleri seç.')
  def loss(model,x,y):
   logits=model(x,mode);terms=[]
   for i,l in enumerate(logits):
    mask=y[:,i]>=0;ce=nn.losses.cross_entropy(l,mx.maximum(y[:,i],0),reduction='none');terms.append(mx.sum(mx.where(mask,ce,0.))/mx.maximum(mx.sum(mask),1))
   return sum(terms)/len(terms)
  grad=nn.value_and_grad(m,loss);optimizer=opt.AdamW(learning_rate=.001,weight_decay=.01)
  def evaluate(split):
   pred=[];x,y=enc[split]
   for i in range(0,len(x),64):
    logits=m(mx.array(x[i:i+64]),mode);v=mx.stack([mx.argmax(l,axis=-1) for l in logits],axis=1);mx.eval(v);pred.extend(np.asarray(v).tolist())
   result=score(rows[split],pred);g=result['groups']['all'];result.update(correct=g['correct'],total=g['total'],accuracy=g['correct']/g['total']);return result
  history=[]
  def check(step,v=None):
   d=evaluate('dev');g=d['groups']['all'];history.append({'step':step,'accuracy':d['accuracy'],'groups':d['groups'],'pair_correct':d['pair_correct'],'pair_total':d['pair_total']});emit('LAB_PROGRESS',step=step,steps=STEPS,transfer_correct=g['correct'],transfer_total=g['total'],**({'loss':v} if v is not None else {}))
  check(0)
  for step,ids in enumerate(order,1):
   x,y=enc['train'];v,g=grad(m,mx.array(x[ids]),mx.array(y[ids]));optimizer.update(m,g);mx.eval(m.parameters(),optimizer.state,v)
   if not np.isfinite(float(v)):raise FloatingPointError('nonfinite loss')
   if step in (10,30,60,120,180,240):check(step,float(v))
  tests={k:evaluate(k) for k in ('train','new_values','new_forms','both','dev')};report['runs'].append({'arm':arm,'seed':SEED,'parameters':n,'initial_hash':h,'order_hash':hashlib.sha256(order.tobytes()).hexdigest(),'examples_seen':STEPS*BATCH,'history':history,'tests':{'validation':tests['dev'],'training':tests['train'],**{k:tests[k] for k in ('new_values','new_forms','both')}}});save(a.output,report)
 report.update(state='complete',seconds=time.monotonic()-started,interpretation_gate='One seed and synthetic development set; no independent final, no general language claim.');save(a.output,report)
if __name__=='__main__':main()
