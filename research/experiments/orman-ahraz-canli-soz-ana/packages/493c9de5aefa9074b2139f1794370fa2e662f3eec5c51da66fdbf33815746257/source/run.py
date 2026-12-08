import argparse,json,time,os,tempfile,hashlib
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
from speech_bank import *
from live import Session
HERE=Path(__file__).parent;STEPS=1000;SEEDS=(42,73,113,197);ARMS=[('Temel / Sonucu Gören','base',False),('Çeşitli / Sonucu Gören','diverse',False),('Çeşitli / Sonucu Görmeyen','diverse',True)]
def emit(k,**v):print(k+' '+json.dumps(v,ensure_ascii=False),flush=True)
def save(path,obj):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);fd,tmp=tempfile.mkstemp(dir=path.parent)
 try:
  with os.fdopen(fd,'w') as f:json.dump(obj,f,ensure_ascii=False,allow_nan=False)
  os.replace(tmp,path)
 finally:
  if os.path.exists(tmp):os.unlink(tmp)
def batches(rows,steps=STEPS,seed=42):
 rng=np.random.default_rng(seed);pools={k:[i for i,r in enumerate(rows) if r['kind']==k] for k in FORMS}
 for _ in range(steps):
  ids=np.concatenate([rng.choice(pools[k],size=6 if k in '+-*/' else 4) for k in FORMS]);yield rng.permutation(ids)
def expected_visible(r):
 prefix=''.join(token_text(t,r['words']) for t in r['call'][:r['call'].index(CALC)])
 return prefix+r['value']+''.join(token_text(t,r['words']) for t in r['tail'])
def assess(rs,pred):
 g=defaultdict(Counter);good=[];bad=[]
 for r,p in zip(rs,pred):
  # Normalized whitespace is immaterial, but expressions are not accepted merely for equal numeric results.
  c=p['calls'];call=len(c)==1 and c[0]['expression'].replace(' ','')==r['expression'];ok=call and p['ended'] and p['visible']==expected_visible(r)
  for k in ('all',r['kind'])+((r['axis'],r['axis']+':'+r['kind']) if 'axis' in r else ()):
   z=g[k];z['total']+=1;z['correct']+=int(ok);z['call_exact']+=int(call);z['ended']+=int(p['ended']);z['invalid']+=int(p['error'] is not None);z['value_exact']+=int(len(c)==1 and c[0]['result']==r['value']);z['suffix_total']+=int(r['suffix'] is not None and call);z['suffix_correct']+=int(r['suffix'] is not None and call and p['tail']==r['suffix']+'.' and p['ended'])
  e={'text':r['text'],'expected':expected_visible(r),'expected_expression':r['expression'],**p}
  if ok and len(good)<12:good.append(e)
  if not ok and len(bad)<20:bad.append(e)
 a=g['all'];return {'correct':a['correct'],'total':a['total'],'accuracy':a['correct']/a['total'],'groups':dict(g),'examples':good,'examples_wrong':bad}
def alternative(v):
 # Match length/sign; change only least significant digit (or two if needed).
 for k in range(1,100):
  n=str(int(v)+k)
  if len(n)==len(v) and n.startswith('-')==v.startswith('-') and suffix(n)!=suffix(v):return n
 for k in range(1,100):
  n=str(int(v)-k)
  if len(n)==len(v) and n.startswith('-')==v.startswith('-') and suffix(n)!=suffix(v):return n
 raise ValueError(v)
def main():
 p=argparse.ArgumentParser();p.add_argument('model',nargs='?',default='fresh');p.add_argument('--steps',type=int,required=True);p.add_argument('--output',required=True);a=p.parse_args();assert a.steps==STEPS
 rows,meta=main_banks();assert meta==json.loads((HERE/'bank-lock.json').read_text());enc={k:encode(v) for k,v in rows.items()}
 import mlx.core as mx
 import mlx.nn as nn
 import mlx.optimizers as opt
 from speech_model import Speech
 from model import signature
 mx.set_default_device(mx.gpu);start=time.monotonic()
 report={'state':'running','version':'ahraz-canli-soz-ana','display_name':'Ahraz — Sayıyı Gören','device':str(mx.default_device()),'config':{'seeds':SEEDS,'steps':STEPS,'batch':32,'runs':len(SEEDS)*len(ARMS),'max_output_tokens':MAX_OUT,'output_vocabulary':V},'bank_validation':meta,'primary':'Free live call and exact visible answer. Same-length zero-masked result control. Fresh final with known and novel forms; old final diagnostic only.','runs':[]};save(a.output,report)
 for seed in SEEDS:
  for arm,bank,hidden in ARMS:
   mx.random.seed(seed);m=Speech();n,initial=signature(m)
   run_one(m,n,initial,seed,arm,bank,hidden,rows,enc,report,a.output,start,mx,nn,opt)
 report.update(state='complete',seconds=time.monotonic()-start);save(a.output,report)
def run_one(m,n,initial,seed,arm,bank,hidden,rows,enc,report,output,start,mx,nn,opt):
 def ids(v):
  z=result_ids(v);return hide_result(z) if hidden else z
 def loss(model,x,y,mask):
  prev=mx.concatenate([mx.full((y.shape[0],1),BOS,dtype=mx.int32),y[:,:-1]],axis=1);logits=model(x,prev)
  ce=nn.losses.cross_entropy(logits,y,reduction='none');return mx.sum(ce*mask)/mx.maximum(mx.sum(mask),1)
 def next_ids(h,valid,prefixes):
  width=max(map(len,prefixes));prev=np.zeros((len(prefixes),width),np.int32)
  for i,v in enumerate(prefixes):prev[i,:len(v)]=v
  logits=m.decode(h,valid,mx.array(prev));mx.eval(logits);arr=np.asarray(logits)
  return arr[np.arange(len(prefixes)),np.array(list(map(len,prefixes)))-1,:].argmax(axis=-1)
 def generate(rs,x):
  h,valid=m.encode(mx.array(x));mx.eval(h,valid);sessions=[Session(r['words'],hidden) for r in rs]
  for _ in range(MAX_OUT):
   if all(s.done for s in sessions):break
   nxt=next_ids(h,valid,[s.prefix if not s.done else [BOS] for s in sessions])
   for s,t in zip(sessions,nxt):s.step(t)
  return [s.finish() for s in sessions]
 def evaluate(k,limit=None):
  rs=rows[k];x=enc[k][0]
  if limit and len(rs)>limit:
   ii=np.random.default_rng(19).choice(len(rs),limit,replace=False);rs=[rs[i] for i in ii];x=x[ii]
  pred=[]
  for i in range(0,len(rs),32):pred.extend(generate(rs[i:i+32],x[i:i+32]))
  return assess(rs,pred)
 def suffix_probe(k):
  # Gold call prefix ONLY in this diagnostic; alternative numeric result is not a valid tool outcome and never displayed to user.
  rs=[r for r in rows[k] if r['suffix']];x=encode(rs)[0];out=Counter();examples=[]
  for i in range(0,len(rs),32):
   chunk=rs[i:i+32];h,valid=m.encode(mx.array(x[i:i+32]));mx.eval(h,valid);alt=[alternative(r['value']) for r in chunk]
   actual=next_ids(h,valid,[[BOS]+r['call']+ids(r['value']) for r in chunk]);other=next_ids(h,valid,[[BOS]+r['call']+ids(v) for r,v in zip(chunk,alt)])
   for r,v,p,q in zip(chunk,alt,actual,other):
    a=int(p)==ID[r['suffix']];b=int(q)==ID[suffix(v)];out.update({'total':1,'correct':int(a),'counterfactual_correct':int(b),'both_correct':int(a and b),'changed_prediction':int(p!=q)})
    if len(examples)<12:examples.append({'text':r['text'],'value':r['value'],'expected_suffix':r['suffix'],'predicted_token':int(p),'alternative_value':v,'alternative_expected_suffix':suffix(v),'alternative_predicted_token':int(q)})
  return {**out,'accuracy':out['correct']/out['total'],'examples':examples,'note':'Diagnostic forced correct call; hypothetical injected result changes only value, no tool executes it.'}
 x,y,mask=enc[bank];y=hide_training(y) if hidden else y;prev=np.concatenate([np.full((2,1),BOS,np.int32),y[:2,:-1]],axis=1);l=m(mx.array(x[:2]),mx.array(prev));changed=prev.copy();changed[:,10:]=EOS;l2=m(mx.array(x[:2]),mx.array(changed));mx.eval(l,l2);assert l.shape==(2,MAX_OUT,V+W);assert np.max(np.abs(np.asarray(l[:,:10,:])-np.asarray(l2[:,:10,:])))<1e-4
 emit('LAB_RUN',index=len(report['runs'])+1,total=len(SEEDS)*len(ARMS),arm=arm,seed=seed);emit('LAB_ELI5',text='Aynı matematik derslerinde gerçek sonucu görmenin ve farklı anlatımların etkisini karşılaştırıyoruz.')
 optimizer=opt.AdamW(learning_rate=.001,weight_decay=.01);grad=nn.value_and_grad(m,loss);hist=[]
 def check(step,v=None):
  s=evaluate('dev',96);hist.append({'step':step,'correct':s['correct'],'total':s['total'],'groups':s['groups'],'loss':v});emit('LAB_PROGRESS',step=step,steps=STEPS,transfer_correct=s['correct'],transfer_total=s['total'],**({'loss':v} if v is not None else {}))
 check(0)
 for i,idx in enumerate(batches(rows[bank],STEPS,seed)):
  v,g=grad(m,mx.array(x[idx]),mx.array(y[idx]),mx.array(mask[idx]));optimizer.update(m,g);mx.eval(m.parameters(),optimizer.state,v);v=float(v)
  if not np.isfinite(v):raise FloatingPointError('nonfinite loss')
  if (i+1)%20==0:emit('LAB_PROGRESS',step=i+1,steps=STEPS,loss=v,transfer_correct=hist[-1]['correct'],transfer_total=hist[-1]['total'])
  if i+1 in (80,160,320,560,800,1000):check(i+1,v)
 tests={k:evaluate(k) for k in ('dev','diagnostic_old','final')};tests['train']=evaluate(bank,128);tests['suffix_probe']=suffix_probe('final');report['runs'].append({'arm':arm,'seed':seed,'parameters':n,'initial_hash':initial,'examples_seen':STEPS*32,'history':hist,'tests':tests,'training_bank':bank,'hidden_result':hidden});report['seconds']=time.monotonic()-start;save(output,report)
if __name__=='__main__':main()
