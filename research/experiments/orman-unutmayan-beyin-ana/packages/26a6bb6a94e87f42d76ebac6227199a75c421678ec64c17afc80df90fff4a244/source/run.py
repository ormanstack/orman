import argparse,hashlib,json,time,os,tempfile
from pathlib import Path
import numpy as np
from bank import encode,score
from retention_bank import make
HERE=Path(__file__).parent;PRE=600;DOWN=400;BATCH=32;REPLAY=8;SEEDS=(42,137,271,509)
ARMS=[('Serbest / Hatırlatmasız',False,False),('Serbest / Hatırlatan',False,True),('Korunan / Hatırlatmasız',True,False),('Korunan / Hatırlatan',True,True),('Serbest / Ek OCR',False,'extra_new')]
def emit(k,**v):print(k+' '+json.dumps(v,ensure_ascii=False),flush=True)
def save(path,obj):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);fd,tmp=tempfile.mkstemp(dir=path.parent)
 try:
  with os.fdopen(fd,'w') as f:json.dump(obj,f,ensure_ascii=False,allow_nan=False)
  os.replace(tmp,path)
 finally:
  if os.path.exists(tmp):os.unlink(tmp)
def orders(rows,seed):
 rng=np.random.default_rng(seed)
 return (rng.integers(len(rows['old_train']),size=(PRE,BATCH)),rng.integers(len(rows['new_train']),size=(DOWN,BATCH)),rng.integers(len(rows['old_train']),size=(DOWN,REPLAY)),rng.integers(len(rows['new_train']),size=(DOWN,REPLAY)))
def digest(x):return hashlib.sha256(x.tobytes()).hexdigest()
def main():
 p=argparse.ArgumentParser();p.add_argument('model',nargs='?',default='fresh');p.add_argument('--steps',type=int,required=True);p.add_argument('--output',required=True);a=p.parse_args();assert a.steps==PRE+DOWN
 rows,meta=make();assert meta==json.loads((HERE/'bank-lock.json').read_text());enc={k:encode(v) for k,v in rows.items()}
 import mlx.core as mx
 import mlx.nn as nn
 import mlx.optimizers as opt
 from mlx.utils import tree_flatten
 from model import Model,signature,snapshot
 mx.set_default_device(mx.gpu);started=time.monotonic()
 def evaluate(m,split):
  x,y=enc[split];pred=[]
  for i in range(0,len(x),64):
   v=mx.stack([mx.argmax(l,axis=-1) for l in m(mx.array(x[i:i+64]))],axis=1);mx.eval(v);pred.extend(np.asarray(v).tolist())
  d=score(rows[split],pred);g=d['groups'];forced=[([r['labels'][0]]+list(p[1:])) for r,p in zip(rows[split],pred)];fg=score(rows[split],forced)['groups'];d['oracle_route_diagnostic']={k:{'correct':v['correct'],'total':v['total']} for k,v in fg.items() if k in ('calculate','ocr')};main=g['calculate' if split.startswith('old') else 'ocr'];d.update(correct=main['correct'],total=main['total'],accuracy=main['correct']/main['total'],all_accuracy=g['all']['correct']/g['all']['total']);return d
 def loss(m,x,y):
  terms=[]
  for i,l in enumerate(m(x)):
   mask=y[:,i]>=0;ce=nn.losses.cross_entropy(l,mx.maximum(y[:,i],0),reduction='none');terms.append(mx.sum(mx.where(mask,ce,0.))/mx.maximum(mx.sum(mask),1))
  return sum(terms)/len(terms)
 def fit(m,split,order,callback,replay=False):
  optimizer=opt.AdamW(learning_rate=.001,weight_decay=.01);grad=nn.value_and_grad(m,loss)
  for step,ids in enumerate(order,1):
   x,y=[v[ids] for v in enc[split]]
   if replay:
    extra_split,extra_order=('new_train',extraorder) if replay=='extra_new' else ('old_train',replayorder)
    rx,ry=[v[extra_order[step-1]] for v in enc[extra_split]];x=np.concatenate([x,rx]);y=np.concatenate([y,ry])
   v,g=grad(m,mx.array(x),mx.array(y));optimizer.update(m,g);mx.eval(m.parameters(),optimizer.state,v)
   if not np.isfinite(float(v)):raise FloatingPointError('nonfinite loss')
   callback(step,float(v))
 report={'state':'running','version':'unutmayan-beyin-ana','display_name':'Unutmayan Beyin — Hatırlayan Ahraz','device':str(mx.default_device()),'config':{'seeds':SEEDS,'pretrain_steps':PRE,'target_steps':DOWN,'new_batch':BATCH,'extra_replay_batch':REPLAY,'actual_optimizer_steps':len(SEEDS)*(PRE+len(ARMS)*DOWN)},'bank_validation':meta,'primary':'Old math exact ordered call retention and new OCR exact call. Shared action head, no task identity at inference. Replay adds 8 old samples per update; extra OCR control adds 8 new samples. Equal base new examples, and equal total sample budget for these extra-sample arms. Final synthetic new forms and values; old final of previous research diagnostic only.','runs':[],'sources':[]};save(a.output,report)
 for seed_i,seed in enumerate(SEEDS):
  offset=seed_i*len(ARMS);preorder,neworder,replayorder,extraorder=orders(rows,seed)
  mx.random.seed(seed);m=Model();n,initial=signature(m)
  emit('LAB_RUN',index=offset+1,total=len(ARMS)*len(SEEDS),arm=ARMS[0][0],seed=seed);emit('LAB_ELI5',text='Ortak matematik eğitimi — beş öğrenci aynı öğrenilmiş beyinle başlayacak.')
  source_history=[]
  def precheck(step,v):
   if step in (60,120,240,400,600):
    d=evaluate(m,'old_dev');source_history.append({'step':step,'accuracy':d['accuracy']});emit('LAB_PROGRESS',step=step,steps=PRE+DOWN,phase='source',loss=v,transfer_correct=d['correct'],transfer_total=d['total'])
  fit(m,'old_train',preorder,precheck)
  # New OCR pointer is reset once, identical across all arms; shared action head is not reset.
  mx.random.seed(seed+1000);m.file_pointer=Model().file_pointer
  weights=snapshot(m);_,source_hash=signature(m);before={k:evaluate(m,k) for k in ('old_train','old_dev','old_diagnostic','old_final','new_dev','new_final')}
  report['sources'].append({'seed':seed,'before':before,'history':source_history,'source_hash':source_hash,'initial_hash':initial,'order_hash':digest(preorder)});save(a.output,report)
  for idx,(arm,protected,replay) in enumerate(ARMS,1):
   if idx!=1:emit('LAB_RUN',index=offset+idx,total=len(ARMS)*len(SEEDS),arm=arm,seed=seed)
   emit('LAB_ELI5',text=arm+' — yeni OCR çağrısını öğrenirken eski matematik çağrısını korumaya çalışıyor.')
   m=Model();m.load_weights([(k,mx.array(v)) for k,v in weights],strict=True);assert signature(m)[1]==source_hash
   core_before=signature(m.core)[1];math_before=(signature(m.operation)[1],signature(m.math_pointer)[1])
   if protected:
    m.protect();keys=[k for k,v in tree_flatten(m.trainable_parameters())];assert keys and all(k.startswith(('action.','file_pointer.')) for k in keys),keys
   history=[]
   def check(step,v=None):
    if step not in (0,20,40,80,120,200,300,400):return
    old=evaluate(m,'old_dev');new=evaluate(m,'new_dev');history.append({'step':step,'old_correct':old['correct'],'old_total':old['total'],'new_correct':new['correct'],'new_total':new['total'],'old_accuracy':old['accuracy'],'new_accuracy':new['accuracy'],'correct':old['correct']+new['correct'],'total':old['total']+new['total']});emit('LAB_PROGRESS',step=PRE+step,steps=PRE+DOWN,phase='target',transfer_correct=old['correct']+new['correct'],transfer_total=old['total']+new['total'],**({'loss':v} if v is not None else {}))
   check(0);fit(m,'new_train',neworder,check,replay);core_after=signature(m.core)[1];math_after=(signature(m.operation)[1],signature(m.math_pointer)[1]);
   if protected:assert core_before==core_after and math_before==math_after,'protected weights changed'
   tests={k:evaluate(m,k) for k in rows};old=tests['old_final'];new=tests['new_final'];joint={'correct':old['correct']+new['correct'],'total':old['total']+new['total'],'accuracy':(old['correct']+new['correct'])/(old['total']+new['total'])}
   report['runs'].append({'arm':arm,'seed':seed,'parameters':n,'initial_hash':initial,'source_hash':source_hash,'core_before':core_before,'core_after':core_after,'math_heads_before':math_before,'math_heads_after':math_after,'examples_seen':DOWN*BATCH,'replay_examples':DOWN*REPLAY if replay is True else 0,'order_hash':digest(neworder),'replay_order_hash':digest(replayorder) if replay is True else None,'extra_new_examples':DOWN*REPLAY if replay=='extra_new' else 0,'extra_new_order_hash':digest(extraorder) if replay=='extra_new' else None,'history':history,'tests':{'final':joint,**tests},'retention_delta':old['accuracy']-before['old_final']['accuracy']});save(a.output,report)
 report.update(state='complete',seconds=time.monotonic()-started,interpretation='Four paired seeds, source may be incomplete. Compare old absolute accuracy, retention delta and new accuracy together. Frozen core does not freeze shared tool router. Oracle route diagnostic is not autonomous tool choice. Replay and extra OCR have matched sample counts; no actual tool execution or natural language generation.');save(a.output,report)
if __name__=='__main__':main()
