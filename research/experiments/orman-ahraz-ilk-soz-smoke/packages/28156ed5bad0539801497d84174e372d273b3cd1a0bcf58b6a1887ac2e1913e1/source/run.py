import argparse,json,time,os,tempfile,hashlib
from pathlib import Path
import numpy as np
from speech_bank import make,encode,score,BOS,EOS,PAD,MAX_OUT,V
HERE=Path(__file__).parent;STEPS=600;SEED=42;ARM='İlk Söz — Seçici Metin'
def emit(k,**v):print(k+' '+json.dumps(v,ensure_ascii=False),flush=True)
def save(path,obj):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);fd,tmp=tempfile.mkstemp(dir=path.parent)
 try:
  with os.fdopen(fd,'w') as f:json.dump(obj,f,ensure_ascii=False,allow_nan=False)
  os.replace(tmp,path)
 finally:
  if os.path.exists(tmp):os.unlink(tmp)
def order(rows,steps=STEPS,seed=SEED):
 rng=np.random.default_rng(seed);sing=rows['single_train'];pools={k:[i for i,r in enumerate(sing) if r['action']==k] for k in ('calculate','ocr','none','clarify')};pairs={k:[i for i,r in enumerate(rows['pair_train']) if r['kind']==k] for k in ('MM','MO','OM','OO')}
 out=[]
 for _ in range(steps):
  a=np.concatenate([rng.choice(pools[k],size=n) for k,n in [('calculate',12),('ocr',5),('none',2),('clarify',1)]])
  b=np.concatenate([rng.choice(pairs[k],size=2) for k in pairs]);c=rng.choice(len(rows['chat_train']),size=4)
  out.append((a,b,c,rng.permutation(32)))
 return out
def batch(enc,item):
 a,b,c,p=item;chunks=[tuple(v[idx] for v in enc[k]) for k,idx in [('single_train',a),('pair_train',b),('chat_train',c)]]
 return tuple(np.concatenate([v[j] for v in chunks],axis=0)[p] for j in range(2))
def main():
 p=argparse.ArgumentParser();p.add_argument('model',nargs='?',default='fresh');p.add_argument('--steps',type=int,required=True);p.add_argument('--output',required=True);a=p.parse_args();assert a.steps==STEPS
 rows,meta=make();assert meta==json.loads((HERE/'bank-lock.json').read_text());enc={k:encode(v) for k,v in rows.items()};schedule=order(rows)
 import mlx.core as mx
 import mlx.nn as nn
 import mlx.optimizers as opt
 from speech_model import Speech
 from model import signature
 mx.set_default_device(mx.gpu);mx.random.seed(SEED);m=Speech();n,initial=signature(m);start=time.monotonic()
 def loss(model,x,y):
  prev=mx.concatenate([mx.full((y.shape[0],1),BOS,dtype=mx.int32),y[:,:-1]],axis=1);logits=model(x,prev);mask=y!=PAD
  ce=nn.losses.cross_entropy(logits,y,reduction='none');return mx.sum(mx.where(mask,ce,0.))/mx.maximum(mx.sum(mask),1)
 def generate(x):
  h,valid=m.encode(mx.array(x));mx.eval(h,valid);prev=mx.full((len(x),1),BOS,dtype=mx.int32);ended=np.zeros(len(x),bool);pred=[]
  for _ in range(MAX_OUT):
   nxt=mx.argmax(m.decode(h,valid,prev)[:,-1,:],axis=-1).astype(mx.int32);mx.eval(nxt);v=np.asarray(nxt);pred.append(v);ended|=v==EOS
   if ended.all():break
   prev=mx.concatenate([prev,nxt[:,None]],axis=1)
  return np.stack(pred,axis=1).tolist()
 def evaluate(k,limit=None):
  rs=rows[k];x,_=enc[k]
  if limit is not None and len(rs)>limit:
   indices=np.random.default_rng(987).choice(len(rs),limit,replace=False);rs=[rs[i] for i in indices];x=x[indices]
  pred=[]
  for i in range(0,len(x),64):pred.extend(generate(x[i:i+64]))
  return score(rs,pred)
 # Forward shape and causal-mask test on actual MLX before training.
 x,y=batch(enc,schedule[0]);px=mx.array(x[:2]);prev=mx.array(np.concatenate([np.full((2,1),BOS,np.int32),y[:2,:-1]],axis=1));l=m(px,prev);assert l.shape==(2,MAX_OUT,V+x.shape[1]);changed=np.array(prev);changed[:,10:]=EOS;l2=m(px,mx.array(changed));mx.eval(l,l2);assert np.max(np.abs(np.asarray(l[:,:10,:])-np.asarray(l2[:,:10,:])))<1e-4
 report={'state':'running','version':'ahraz-ilk-soz-smoke','display_name':'Ahraz — İlk Söz','device':str(mx.default_device()),'config':{'seed':SEED,'steps':STEPS,'batch':32,'components_per_step':40,'total_input_presentations':STEPS*32,'output_vocabulary':V,'max_output_tokens':MAX_OUT,'initial_hash':initial},'bank_validation':meta,'primary':'Free-running generated text; ordered strict call exactness, EOS and invalid markers; earlier tool exams are diagnostic, not independent final. No real tools executed.','runs':[]};save(a.output,report)
 emit('LAB_RUN',index=1,total=1,arm=ARM,seed=SEED);emit('LAB_ELI5',text='Ahraz kelimeleri, araç etiketlerini ve işlem işaretlerini kendisi üretir; değerleri girdiden seçebilir.')
 optimizer=opt.AdamW(learning_rate=.001,weight_decay=.01);grad=nn.value_and_grad(m,loss);hist=[]
 def check(step,v=None):
  s=evaluate('single_dev',128);b=evaluate('pair_dev',128);c=evaluate('chat_dev');hist.append({'step':step,'correct':s['correct']+b['correct'],'total':s['total']+b['total'],'single_accuracy':s['accuracy'],'pair_accuracy':b['accuracy'],'single_groups':s['groups'],'pair_groups':b['groups'],'chat':c,'loss':v});emit('LAB_PROGRESS',step=step,steps=STEPS,transfer_correct=hist[-1]['correct'],transfer_total=hist[-1]['total'],**({'loss':v} if v is not None else {}))
 check(0)
 for i,item in enumerate(schedule):
  x,y=batch(enc,item);v,g=grad(m,mx.array(x),mx.array(y));optimizer.update(m,g);mx.eval(m.parameters(),optimizer.state,v);v=float(v)
  if not np.isfinite(v):raise FloatingPointError('nonfinite loss')
  if (i+1)%20==0:emit('LAB_PROGRESS',step=i+1,steps=STEPS,loss=v,transfer_correct=hist[-1]['correct'],transfer_total=hist[-1]['total'])
  if i+1 in (60,120,240,400,600):check(i+1,v)
 tests={k:evaluate(k,256 if k in ('single_train','pair_train') else None) for k in rows};tests['final']=tests['single_final'];report['runs'].append({'arm':ARM,'seed':SEED,'parameters':n,'initial_hash':initial,'examples_seen':STEPS*32,'history':hist,'tests':tests});report.update(state='complete',seconds=time.monotonic()-start,interpretation='Smoke only. Calls are generated token by token, copied values are learned source-position selections; parser only measures outputs. Short fixed prose targets and eight chat probes are not evidence of general conversational quality. No tool results or dependent chaining.');save(a.output,report)
if __name__=='__main__':main()
