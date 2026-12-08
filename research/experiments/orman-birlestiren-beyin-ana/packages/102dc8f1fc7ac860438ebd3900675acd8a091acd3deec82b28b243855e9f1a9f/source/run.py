import argparse,json,hashlib,time,os,tempfile
from pathlib import Path
import numpy as np
from final_bank import make,encode,detailed
HERE=Path(__file__).parent;PRE=300;DOWN=480;SEEDS=(42,73,101,137);ARMS=('Tekli Tekrar','Birleşik Ders','Karışık Ders')
def emit(k,**v):print(k+' '+json.dumps(v,ensure_ascii=False),flush=True)
def save(path,obj):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);fd,tmp=tempfile.mkstemp(dir=path.parent)
 try:
  with os.fdopen(fd,'w') as f:json.dump(obj,f,ensure_ascii=False,allow_nan=False)
  os.replace(tmp,path)
 finally:
  if os.path.exists(tmp):os.unlink(tmp)
def orders(rows,seed):
 rng=np.random.default_rng(seed);pre=rng.integers(len(rows['single_train']),size=(PRE,32));pairs=rng.integers(len(rows['pair_train']),size=(DOWN,16));controls=[i for i,r in enumerate(rows['single_train']) if r['labels'][0]>=2];extra=rng.choice(controls,size=(DOWN,8));lookup={r['text']:i for i,r in enumerate(rows['single_train'])};parts=np.array([[[lookup[t] for t in rows['pair_train'][i]['parts']] for i in step] for step in pairs]);return pre,pairs,extra,parts

def target_batch(enc,pairs,extra,parts,i,arm):
 pieces=[]
 def add(k,idx):pieces.append(tuple(v[idx] for v in enc[k]))
 if arm==0:add('single_train',parts[i].reshape(-1))
 elif arm==1:add('pair_train',pairs[i])
 elif arm==2:
  # Alternate which half stays paired; no component is omitted or duplicated.
  a,b=(slice(0,8),slice(8,16)) if i%2==0 else (slice(8,16),slice(0,8))
  add('pair_train',pairs[i,a]);add('single_train',parts[i,b].reshape(-1))
 else:raise ValueError(arm)
 add('single_train',extra[i]);return tuple(np.concatenate([p[j] for p in pieces]) for j in range(2))
def main():
 p=argparse.ArgumentParser();p.add_argument('model',nargs='?',default='fresh');p.add_argument('--steps',type=int,required=True);p.add_argument('--output',required=True);a=p.parse_args();assert a.steps==PRE+DOWN
 rows,meta=make();assert meta==json.loads((HERE/'bank-lock.json').read_text());enc={k:encode(v) for k,v in rows.items()}
 import mlx.core as mx
 import mlx.nn as nn
 import mlx.optimizers as opt
 from model import TwoCalls,signature,snapshot
 mx.set_default_device(mx.gpu);started=time.monotonic()
 def evaluate(m,k):
  x,y=enc[k];pred=[]
  for i in range(0,len(x),64):
   v=mx.stack([mx.argmax(l,axis=-1) for l in m(mx.array(x[i:i+64]))],axis=1);mx.eval(v);pred.extend(np.asarray(v).tolist())
  return detailed(rows[k],pred)
 def loss(m,x,y):
  terms=[]
  for i,l in enumerate(m(x)):
   mask=y[:,i]>=0;ce=nn.losses.cross_entropy(l,mx.maximum(y[:,i],0),reduction='none');terms.append(mx.sum(mx.where(mask,ce,0.))/mx.maximum(mx.sum(mask),1))
  return sum(terms)/len(terms)
 def fit(m,steps,make_batch,cb):
  optimizer=opt.AdamW(learning_rate=.001,weight_decay=.01);grad=nn.value_and_grad(m,loss)
  for i in range(steps):
   x,y=make_batch(i);v,g=grad(m,mx.array(x),mx.array(y));optimizer.update(m,g);mx.eval(m.parameters(),optimizer.state,v)
   if not np.isfinite(float(v)):raise FloatingPointError('nonfinite loss')
   cb(i+1,float(v))
 def check(m,step,phase,history,v=None):
  if step not in ((60,120,240,300) if phase=='source' else (0,20,40,80,120,180,240,360,480)):return
  d=evaluate(m,'pair_dev');s=evaluate(m,'single_dev');history.append({'step':step,'phase':phase,'correct':d['correct'],'total':d['total'],'pair_accuracy':d['accuracy'],'single_accuracy':s['accuracy'],'single_slot_diagnostics':s['slot_diagnostics'],'pair_slot_diagnostics':d['slot_diagnostics']});emit('LAB_PROGRESS',step=step if phase=='source' else PRE+step,steps=PRE+DOWN,phase=phase,transfer_correct=d['correct'],transfer_total=d['total'],**({'loss':v} if v is not None else {}))
 report={'state':'running','version':'birlestiren-beyin-ana','display_name':'Birleştiren Beyin — Birlikte Hatırla','device':str(mx.default_device()),'config':{'seeds':SEEDS,'pretrain_steps':PRE,'target_steps':DOWN,'paired_batch':16,'controls_batch':8,'actual_optimizer_steps':len(SEEDS)*(PRE+len(ARMS)*DOWN),'total_component_presentations':len(SEEDS)*(PRE*32+len(ARMS)*DOWN*40)},'bank_validation':meta,'primary':'Ordered exact pair and single scores on fresh synthetic template and value banks; compare paired versus separated presentations of identical components. Sequence counts and loss weighting differ.','runs':[],'sources':[]};save(a.output,report)
 for si,seed in enumerate(SEEDS):
  pre,pairs,extra,parts=orders(rows,seed);mx.random.seed(seed);m=TwoCalls();n,initial=signature(m)
  emit('LAB_RUN',index=si*3+1,total=12,arm=ARMS[0],seed=seed);emit('LAB_ELI5',text='Ortak tekli eğitim; aynı beyin üç öğrenciye kopyalanacak.')
  hist=[];fit(m,PRE,lambda i:tuple(v[pre[i]] for v in enc['single_train']),lambda step,v:check(m,step,'source',hist,v));weights=snapshot(m);source=signature(m)[1]
  report['sources'].append({'seed':seed,'history':hist,'source_hash':source,'initial_hash':initial,'tests':{k:evaluate(m,k) for k in ('single_dev','pair_dev','single_final','pair_final')}});save(a.output,report)
  for j,arm in enumerate(ARMS):
   if j:emit('LAB_RUN',index=si*3+j+1,total=12,arm=arm,seed=seed)
   emit('LAB_ELI5',text=arm+' — aynı komutlar ayrı, birleşik veya her iki biçimde.')
   m=TwoCalls();m.load_weights([(k,mx.array(v)) for k,v in weights],strict=True);assert signature(m)[1]==source
   hist=[];check(m,0,'target',hist);fit(m,DOWN,lambda i:target_batch(enc,pairs,extra,parts,i,j),lambda step,v:check(m,step,'target',hist,v));tests={k:evaluate(m,k) for k in ('single_train','single_dev','pair_train','pair_known','pair_dev','pair_diagnostic','single_final','pair_final')};tests['final']=tests['pair_final']
   report['runs'].append({'arm':arm,'seed':seed,'parameters':n,'source_hash':source,'component_order_hash':hashlib.sha256(parts.tobytes()+extra.tobytes()).hexdigest(),'examples_seen':DOWN*40,'input_sequences_seen':DOWN*(40,24,32)[j],'history':hist,'tests':tests});save(a.output,report)
 report.update(state='complete',seconds=time.monotonic()-started,interpretation='Four paired seeds. Same component exposure; distinct packing and loss weights. Final banks synthetic and not used for training or pacing. Deterministic serialization, no actual OCR, no dependent chaining. Two slots: a zero-shot stop failure is not evidence against general cognition.');save(a.output,report)
if __name__=='__main__':main()
