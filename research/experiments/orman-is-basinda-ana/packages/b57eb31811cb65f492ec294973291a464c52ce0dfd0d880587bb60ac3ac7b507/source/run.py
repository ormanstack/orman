import argparse,hashlib,json,time,os,tempfile
from pathlib import Path
from collections import defaultdict
import numpy as np
from bank import audit,audit_calls,encode,score,call,serialize
from extra import banks
HERE=Path(__file__).parent;STEPS=600;BATCH=32;SEEDS=(42,73,101,137)
ARMS=[('Konumcu / Temel','fixed',False),('Konumcu / Çeşitli','fixed',True),('Seçici / Temel','pointer',False),('Seçici / Çeşitli','pointer',True)]
# Same class/operator distribution and presentation budget in both data conditions.
# 85% actionable requests, 10% no-action, 5% incomplete.
BUCKETS=[(0,i) for i in range(4)]+[(1,-1),(2,-1),(3,-1)]
PROBS=[.15,.15,.15,.15,.25,.10,.05]
def plan(rows,seed):
 rng=np.random.default_rng(seed);schedule=rng.choice(len(BUCKETS),size=(STEPS,BATCH),p=PROBS)
 index=defaultdict(list)
 for i,r in enumerate(rows):index[tuple(r['labels'][:2])].append(i)
 assert all(index[k] for k in BUCKETS)
 rng=np.random.default_rng(seed+10000)
 order=np.empty_like(schedule)
 for j,k in enumerate(BUCKETS):
  mask=schedule==j;order[mask]=rng.choice(index[k],size=int(mask.sum()))
 return schedule,order

def emit(k,**v):print(k+' '+json.dumps(v,ensure_ascii=False),flush=True)
def save(path,obj):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);fd,tmp=tempfile.mkstemp(dir=path.parent)
 try:
  with os.fdopen(fd,'w') as f:json.dump(obj,f,ensure_ascii=False,allow_nan=False)
  os.replace(tmp,path)
 finally:
  if os.path.exists(tmp):os.unlink(tmp)
def hash_array(x):return hashlib.sha256(x.tobytes()).hexdigest()
def result_score(rows,pred):
 result=score(rows,pred);g=result['groups']['all'];pos=[i for i,r in enumerate(rows) if r['labels'][0]<2]
 exact=semantic=0;math_total=math_semantic=0
 for i in pos:
  r=rows[i];gold=call(r['words'],r['labels']);got=call(r['words'],pred[i]);ok=gold==got;exact+=ok
  equivalent=ok
  if gold[0]=='calculate':
   math_total+=1
   if got and got[0]=='calculate' and r['labels'][1] in (0,2):
    from bank import OPS
    a,op,b=r['words'][r['labels'][2]],OPS[r['labels'][1]],r['words'][r['labels'][3]]
    equivalent=ok or got[1]==f'{int(b)}{op}{int(a)}'
   math_semantic+=equivalent
  semantic+=equivalent
 result.update(correct=int(exact),total=len(pos),accuracy=exact/len(pos),all_correct=g['correct'],all_total=g['total'],all_accuracy=g['correct']/g['total'],command_semantic_correct=int(semantic),math_semantic_correct=int(math_semantic),math_total=math_total)
 return result

def main():
 p=argparse.ArgumentParser();p.add_argument('model',nargs='?',default='fresh');p.add_argument('--steps',type=int,required=True);p.add_argument('--output',required=True);a=p.parse_args();assert a.steps==STEPS
 rows=banks();meta=audit(rows);audit_calls(rows);assert meta==json.loads((HERE/'bank-lock.json').read_text())
 rows['diverse']=rows['train']+rows['rich'];rows['dev']=[r for k in ('new_values','new_forms','both') for r in rows[k]];enc={k:encode(v) for k,v in rows.items()}
 import mlx.core as mx
 import mlx.nn as nn
 import mlx.optimizers as opt
 from model import Model,signature
 mx.set_default_device(mx.gpu);started=time.monotonic();report={'state':'running','version':'is-basinda-ana','display_name':'İş Başında — Binbir Komut','device':str(mx.default_device()),'config':{'seeds':SEEDS,'steps':STEPS,'batch':BATCH,'bucket_probs':PROBS},'bank_validation':meta,'primary':'Exact action and ordered parameter match on actionable requests; all-request and no-action/clarify diagnostics separate. No tool execution or free-form response.','runs':[]};save(a.output,report)
 for si,seed in enumerate(SEEDS):
  initial=None;plans={k:plan(rows[k],seed) for k in ('train','diverse')};assert np.array_equal(plans['train'][0],plans['diverse'][0])
  for ai,(arm,mode,diverse) in enumerate(ARMS):
   split='diverse' if diverse else 'train';schedule,order=plans[split];mx.random.seed(seed);m=Model();n,h=signature(m);assert initial in (None,h);initial=h
   emit('LAB_RUN',index=si*len(ARMS)+ai+1,total=len(ARMS)*len(SEEDS),arm=arm,seed=seed);emit('LAB_ELI5',text=arm+' — doğrudan istekleri anla ve doğru değerleri seç.')
   def loss(model,x,y):
    logits=model(x,mode);terms=[]
    for i,l in enumerate(logits):
     mask=y[:,i]>=0;ce=nn.losses.cross_entropy(l,mx.maximum(y[:,i],0),reduction='none');terms.append(mx.sum(mx.where(mask,ce,0.))/mx.maximum(mx.sum(mask),1))
    return sum(terms)/len(terms)
   grad=nn.value_and_grad(m,loss);optimizer=opt.AdamW(learning_rate=.001,weight_decay=.01)
   def evaluate(k):
    pred=[];x,y=enc[k]
    for i in range(0,len(x),64):
     logits=m(mx.array(x[i:i+64]),mode);v=mx.stack([mx.argmax(l,axis=-1) for l in logits],axis=1);mx.eval(v);pred.extend(np.asarray(v).tolist())
    return result_score(rows[k],pred)
   history=[]
   def check(step,v=None):
    d=evaluate('dev');history.append({'step':step,**{k:d[k] for k in ('correct','total','accuracy','all_accuracy','groups','pair_correct','pair_total','command_semantic_correct')}});emit('LAB_PROGRESS',step=step,steps=STEPS,transfer_correct=d['correct'],transfer_total=d['total'],**({'loss':v} if v is not None else {}))
   check(0)
   for step,ids in enumerate(order,1):
    x,y=enc[split];v,g=grad(m,mx.array(x[ids]),mx.array(y[ids]));optimizer.update(m,g);mx.eval(m.parameters(),optimizer.state,v)
    if not np.isfinite(float(v)):raise FloatingPointError('nonfinite loss')
    if step in (30,60,120,240,400,600):check(step,float(v))
   tests={k:evaluate(k) for k in (split,'new_values','new_forms','both','dev','final')};report['runs'].append({'arm':arm,'seed':seed,'parameters':n,'initial_hash':h,'order_hash':hash_array(order),'schedule_hash':hash_array(schedule),'examples_seen':STEPS*BATCH,'distinct_seen':int(np.unique(order).size),'history':history,'tests':{'validation':tests['dev'],'training':tests[split],**{k:tests[k] for k in ('new_values','new_forms','both','final')}}});save(a.output,report)
 report.update(state='complete',seconds=time.monotonic()-started,interpretation_gate='Four seeds; held-out synthetic templates and values; no natural conversation, actual OCR, or generative calls.');save(a.output,report)
if __name__=='__main__':main()
