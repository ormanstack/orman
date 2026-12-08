import argparse,os,tempfile,time,ast
from pathlib import Path
from collections import defaultdict,Counter
from speech_bank import *
from live import Session
from holdout import new_banks
def make_all():
 banks,meta=make()
 for k,rs in new_banks().items():
  banks[k]=rs;meta[k]={"rows":len(rs),"kinds":dict(Counter(r["kind"] for r in rs)),"source_tokens":sum(len(r["words"]) for r in rs),"supervised_tokens":sum(sum(r["mask"]) for r in rs),"sha256":hashlib.sha256(json.dumps(rs,ensure_ascii=False,sort_keys=True).encode()).hexdigest()}
 return banks,meta
STEPS=600;BATCH=24;SEEDS=(42,123,314,777);TOTAL=16;ARMS={'A':'Klasik','B':'Gündelik','C':'Deneyimsel','D':'Karma'};HERE=Path(__file__).parent

def emit(k,**v):print(k+' '+json.dumps(v,ensure_ascii=False),flush=True)
def save(path,obj):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);fd,tmp=tempfile.mkstemp(dir=path.parent)
 try:
  with os.fdopen(fd,'w') as f:json.dump(obj,f,ensure_ascii=False,allow_nan=False)
  os.replace(tmp,path)
 finally:
  if os.path.exists(tmp):os.unlink(tmp)
def canonical(s):
 def walk(n):
  if isinstance(n,ast.Constant) and type(n.value)==int:return ('n',n.value)
  if isinstance(n,ast.BinOp):
   op=type(n.op).__name__;l,r=walk(n.left),walk(n.right)
   if op in ('Add','Mult'):
    a=[]
    for z in (l,r):a.extend(z[1:]) if z[0]==op else a.append(z)
    return (op,*sorted(a,key=repr))
   return (op,l,r)
  if isinstance(n,ast.UnaryOp):return(type(n.op).__name__,walk(n.operand))
  raise ValueError('unsupported')
 return walk(ast.parse(s.strip(),mode='eval').body)
def assess(rs,ps):
 g=defaultdict(Counter);examples=[]
 for r,p in zip(rs,ps):
  calls=p['calls'];valid=p['ended'];kind=r['kind'];expected=r['expression'];action=valid and len(calls)==(1 if expected else 0)
  if expected:
   action=action and calls[0]['kind']==kind
   if action:
    if kind=='calc':
     try:action=canonical(calls[0]['argument'])==canonical(expected)
     except (ValueError,SyntaxError):action=False
    else:action=calls[0]['argument']==expected
  outcome=valid and len(calls)==1 and calls[0]['kind']==kind and calls[0]['result']==r['value'] if expected else False
  # No-call is not equivalent to correct chat/clarification. Keep independent text metric.
  exact=valid and p['visible']==r['visible']
  for k in ('all',kind,'turn_'+str(r['turn']),kind+'_turn_'+str(r['turn']),r.get('wording','unknown')):
   z=g[k];z.update(total=1,correct=int(action and expected is not None),call_total=int(expected is not None),call_correct=int(action and expected is not None),result_correct=int(outcome),no_call_correct=int(expected is None and action),no_call_total=int(expected is None),exact_text=int(exact),invalid=int(not valid))
  if len(examples)<48 or (not action and len(examples)<72):examples.append({'episode':r['episode'],'turn':r['turn'],'input':r['text'],'expected_call':expected,'expected_answer':r['visible'],**p})
 a=g['all'];return {'correct':a['call_correct'],'total':a['call_total'],'accuracy':a['call_correct']/max(1,a['call_total']),'groups':dict(g),'examples':examples}
def main():
 p=argparse.ArgumentParser();p.add_argument('model',nargs='?',default='fresh');p.add_argument('--steps',type=int,required=True);p.add_argument('--output',required=True);a=p.parse_args();assert a.steps==STEPS
 banks,meta=make_all();assert meta==json.loads((HERE/'bank-lock.json').read_text());enc={k:encode(rs) for k,rs in banks.items()}
 import mlx.core as mx
 import mlx.nn as nn
 import mlx.optimizers as opt
 from speech_model import Speech
 from model import signature
 mx.set_default_device(mx.gpu);start=time.monotonic();report={'state':'running','version':'yasayan-turkce-ana','display_name':'Yaşayan Türkçe — Karma Öğretmen','device':str(mx.default_device()),'config':{'seeds':list(SEEDS),'steps':STEPS,'batch':BATCH,'runs':TOTAL,'source_words':W,'output_tokens':MAX_OUT},'bank_validation':meta,'primary':'new_A/B/C are newly worded held-out evaluations; final_A/B/C are reused diagnostics. Exact structured call up to associative/commutative + and *. Text match, tool outcome and no-call separate. Gold-history C test plus free rollout. Same event indices; source token budgets differ. OCR and transcribe are simulated attachment dispatch only; no result injection or file names. Math result injection only.','runs':[]};save(a.output,report)
 for SEED,s,arm in [(seed,s,arm) for seed in SEEDS for s,arm in ARMS.items()]:
  mx.random.seed(SEED);m=Speech();n,initial=signature(m);optimizer=opt.AdamW(learning_rate=.001,weight_decay=.01)
  def loss(model,x,y,mask):
   prev=mx.concatenate([mx.full((y.shape[0],1),BOS,dtype=mx.int32),y[:,:-1]],axis=1);return mx.sum(nn.losses.cross_entropy(model(x,prev),y,reduction='none')*mask)/mx.maximum(mx.sum(mask),1)
  grad=nn.value_and_grad(m,loss)
  def generate(rs,x):
   h,valid=m.encode(mx.array(x));mx.eval(h,valid);sessions=[Session(r) for r in rs]
   for _ in range(MAX_OUT):
    if all(z.done for z in sessions):break
    ps=[z.prefix if not z.done else [BOS] for z in sessions];prev=np.zeros((len(ps),max(map(len,ps))),np.int32)
    for i,v in enumerate(ps):prev[i,:len(v)]=v
    l=m.decode(h,valid,mx.array(prev));mx.eval(l);nxt=np.asarray(l)[np.arange(len(ps)),np.array(list(map(len,ps)))-1,:].argmax(axis=-1)
    for z,t in zip(sessions,nxt):z.step(t)
   return [z.finish() for z in sessions]
  def evaluate(k,limit=None):
   rs=banks[k];x=enc[k][0]
   if limit:
    ix=np.random.default_rng(19).choice(len(rs),limit,replace=False);rs=[rs[i] for i in ix];x=x[ix]
   ps=[]
   for i in range(0,len(rs),BATCH):ps.extend(generate(rs[i:i+BATCH],x[i:i+BATCH]))
   return assess(rs,ps)
  def rollout(key):
   # First response genuinely generated; no oracle answer in the second-turn input.
   rs=banks[key];first=rs[::2];second=rs[1::2];ps=[]
   for i in range(0,len(first),BATCH):ps.extend(generate(first[i:i+BATCH],encode(first[i:i+BATCH])[0]))
   updated=[]
   for r,p in zip(second,ps):
    history=[(r['history'][0][0],p['visible'])];text=(('Ek türü: '+', '.join(r['inventory'])+'. ') if r['inventory'] else '')+'Kullanıcı: '+history[0][0]+' Ahraz: '+history[0][1]+' Kullanıcı: '+r['user']
    try:w=words(text)
    except AssertionError:w=words(('Ek türü: '+', '.join(r['inventory'])+'. ' if r['inventory'] else '')+'Kullanıcı: '+r['user']);text='[history invalid] '+text
    updated.append({**r,'text':text,'words':w})
   preds=[]
   for i in range(0,len(updated),BATCH):
    chunk=updated[i:i+BATCH];x=np.zeros((len(chunk),W,C),np.int32)
    for j,r in enumerate(chunk):
     for k,w in enumerate(r['words']):
      for h,c in enumerate(w):x[j,k,h]=VOC[c]
    preds.extend(generate(chunk,x))
   return {'first':assess(first,ps),'second':assess(updated,preds)}
  emit('LAB_RUN',index=len(report['runs'])+1,total=TOTAL,arm=arm,seed=SEED);emit('LAB_ELI5',text='Aynı işler farklı anlatımlarla ve geçmiş konuşma kullanılarak öğreniliyor.')
  x,y,mask=enc['train_'+s];rng=np.random.default_rng(SEED);hist=[];budget=Counter();idxhash=hashlib.sha256()
  def check(step,v=None):
   z={k:evaluate('dev_'+k,48) for k in 'ABC'};c=sum(r['correct'] for r in z.values());t=sum(r['total'] for r in z.values());hist.append({'step':step,'correct':c,'total':t,'by_style':{k:{'correct':r['correct'],'total':r['total']} for k,r in z.items()},'loss':v});emit('LAB_PROGRESS',step=step,steps=STEPS,transfer_correct=c,transfer_total=t,**({'loss':v} if v is not None else {}))
  check(0)
  for i in range(STEPS):
   ix=rng.integers(0,len(x),size=BATCH);idxhash.update(ix.tobytes());budget.update(examples=BATCH,source_tokens=sum(len(banks['train_'+s][int(j)]['words']) for j in ix),supervised_tokens=int(mask[ix].sum()),injected_tokens=sum(len(banks['train_'+s][int(j)]['target'])-sum(banks['train_'+s][int(j)]['mask']) for j in ix));v,g=grad(m,mx.array(x[ix]),mx.array(y[ix]),mx.array(mask[ix]));optimizer.update(m,g);mx.eval(m.parameters(),optimizer.state,v);v=float(v)
   if not np.isfinite(v):raise FloatingPointError('nonfinite loss')
   if (i+1)%20==0:emit('LAB_PROGRESS',step=i+1,steps=STEPS,loss=v,transfer_correct=hist[-1]['correct'],transfer_total=hist[-1]['total'])
   if i+1 in (100,300,600):check(i+1,v)
  tests={k:evaluate(k) for k in ('new_A','new_B','new_C','final_A','final_B','final_C','type_swap')};tests['rollout_C']=rollout('final_C');tests['rollout_new_C']=rollout('new_C');report['runs'].append({'arm':arm,'seed':SEED,'parameters':n,'initial_hash':initial,'batch_hash':idxhash.hexdigest(),'budget':dict(budget),'history':hist,'tests':tests});report['seconds']=time.monotonic()-start;save(a.output,report)
 report.update(state='complete',seconds=time.monotonic()-start);save(a.output,report)
if __name__=='__main__':main()
