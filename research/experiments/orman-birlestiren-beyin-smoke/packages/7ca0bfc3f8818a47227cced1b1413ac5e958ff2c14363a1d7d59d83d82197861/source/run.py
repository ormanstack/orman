import argparse,json,hashlib,time,os,tempfile
from pathlib import Path
import numpy as np
from combine_bank import make,encode,score
HERE=Path(__file__).parent;PRE=300;DOWN=240;SEED=42;ARMS=('Tekli Tekrar','Birleşik Ders')
def emit(k,**v):print(k+' '+json.dumps(v,ensure_ascii=False),flush=True)
def save(path,obj):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);fd,tmp=tempfile.mkstemp(dir=path.parent)
 try:
  with os.fdopen(fd,'w') as f:json.dump(obj,f,ensure_ascii=False,allow_nan=False)
  os.replace(tmp,path)
 finally:
  if os.path.exists(tmp):os.unlink(tmp)
def orders(rows):
 rng=np.random.default_rng(SEED);pre=rng.integers(len(rows['single_train']),size=(PRE,32));pairs=rng.integers(len(rows['pair_train']),size=(DOWN,16));controls=[i for i,r in enumerate(rows['single_train']) if r['labels'][0]>=2];extra=rng.choice(controls,size=(DOWN,8));lookup={r['text']:i for i,r in enumerate(rows['single_train'])};parts=np.array([[[lookup[t] for t in rows['pair_train'][i]['parts']] for i in step] for step in pairs]).reshape(DOWN,32)
 return pre,pairs,extra,parts
def main():
 p=argparse.ArgumentParser();p.add_argument('model',nargs='?',default='fresh');p.add_argument('--steps',type=int,required=True);p.add_argument('--output',required=True);a=p.parse_args();assert a.steps==PRE+DOWN
 rows,meta=make();assert meta==json.loads((HERE/'bank-lock.json').read_text());enc={k:encode(v) for k,v in rows.items()};pre,pairs,extra,parts=orders(rows)
 import mlx.core as mx
 import mlx.nn as nn
 import mlx.optimizers as opt
 from model import TwoCalls,signature,snapshot
 mx.set_default_device(mx.gpu);started=time.monotonic();mx.random.seed(SEED);m=TwoCalls();n,initial=signature(m)
 def evaluate(m,k):
  x,y=enc[k];pred=[]
  for i in range(0,len(x),64):
   v=mx.stack([mx.argmax(l,axis=-1) for l in m(mx.array(x[i:i+64]))],axis=1);mx.eval(v);pred.extend(np.asarray(v).tolist())
  return score(rows[k],pred)
 def loss(m,x,y):
  terms=[]
  for i,l in enumerate(m(x)):
   mask=y[:,i]>=0;ce=nn.losses.cross_entropy(l,mx.maximum(y[:,i],0),reduction='none');terms.append(mx.sum(mx.where(mask,ce,0.))/mx.maximum(mx.sum(mask),1))
  return sum(terms)/len(terms)
 def batch(k,ids):return [v[ids] for v in enc[k]]
 def fit(m,steps,make_batch,cb):
  optimizer=opt.AdamW(learning_rate=.001,weight_decay=.01);grad=nn.value_and_grad(m,loss)
  for i in range(steps):
   x,y=make_batch(i);v,g=grad(m,mx.array(x),mx.array(y));optimizer.update(m,g);mx.eval(m.parameters(),optimizer.state,v)
   if not np.isfinite(float(v)):raise FloatingPointError('nonfinite loss')
   cb(i+1,float(v))
 def check(m,step,phase,history,v=None):
  if step not in ((60,120,240,300) if phase=='source' else (0,20,40,80,120,180,240)):return
  d=evaluate(m,'pair_dev');s=evaluate(m,'single_dev');history.append({'step':step,'phase':phase,'correct':d['correct'],'total':d['total'],'pair_accuracy':d['accuracy'],'single_accuracy':s['accuracy']});emit('LAB_PROGRESS',step=step if phase=='source' else PRE+step,steps=PRE+DOWN,phase=phase,transfer_correct=d['correct'],transfer_total=d['total'],**({'loss':v} if v is not None else {}))
 report={'state':'running','version':'birlestiren-beyin-smoke','display_name':'Birleştiren Beyin — İki İş Bir Arada','device':str(mx.default_device()),'config':{'seed':SEED,'pretrain_steps':PRE,'target_steps':DOWN,'paired_batch':16,'controls_batch':8,'single_commands_per_step':32,'actual_optimizer_steps':PRE+2*DOWN,'total_component_presentations':PRE*32+2*DOWN*40},'bank_validation':meta,'primary':'Exact ordered two independent calls. Both arms see the same component commands and controls, but input sequence count and loss structure differ. No final independent generalization claim; paired diagnostic uses prior evaluated component templates.','runs':[]};save(a.output,report)
 emit('LAB_RUN',index=1,total=2,arm=ARMS[0],seed=SEED);emit('LAB_ELI5',text='Önce iki aracı tek tek öğreniyoruz; sonra aynı beyni iki öğrenciye kopyalayacağız.')
 history=[];fit(m,PRE,lambda i:batch('single_train',pre[i]),lambda step,v:check(m,step,'source',history,v));weights=snapshot(m);source=signature(m)[1];report['source']={'history':history,'tests':{k:evaluate(m,k) for k in ('single_dev','pair_known','pair_dev','pair_diagnostic')},'source_hash':source,'initial_hash':initial};save(a.output,report)
 for j,arm in enumerate(ARMS):
  if j:emit('LAB_RUN',index=j+1,total=2,arm=arm,seed=SEED)
  emit('LAB_ELI5',text=arm+' — aynı komutları tek tek veya iki komutluk bir istek halinde görüyor.')
  m=TwoCalls();m.load_weights([(k,mx.array(v)) for k,v in weights],strict=True);assert signature(m)[1]==source
  hist=[];check(m,0,'target',hist)
  def target(i):
   x,y=batch('pair_train',pairs[i]) if j else batch('single_train',parts[i]);cx,cy=batch('single_train',extra[i]);return np.concatenate([x,cx]),np.concatenate([y,cy])
  fit(m,DOWN,target,lambda step,v:check(m,step,'target',hist,v));tests={k:evaluate(m,k) for k in ('single_train','single_dev','pair_train','pair_known','pair_dev','pair_diagnostic')};tests['final']=tests['pair_diagnostic'];report['runs'].append({'arm':arm,'seed':SEED,'parameters':n,'source_hash':source,'component_order_hash':hashlib.sha256(parts.tobytes()+extra.tobytes()).hexdigest(),'examples_seen':DOWN*40,'input_sequences_seen':DOWN*(24 if j else 40),'history':hist,'tests':tests});save(a.output,report)
 report.update(state='complete',seconds=time.monotonic()-started,interpretation='Single seed smoke. Exact call order, no tool executions. The second output slot is trained to stop on single requests, so zero-shot paired performance is a limitation of this output/training design, not a proof against compositional cognition.');save(a.output,report)
if __name__=='__main__':main()
