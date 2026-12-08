import argparse,ast,os,tempfile,time
from collections import defaultdict,Counter
from speech_bank import *
from exam import load
from live import Session
STEPS=2400;BATCH=8;SEED=42;CHECKPOINTS=(240,1200,2400)

def save(p,obj):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);fd,tmp=tempfile.mkstemp(dir=p.parent)
 try:
  with os.fdopen(fd,'w') as f:json.dump(obj,f,ensure_ascii=False,allow_nan=False)
  os.replace(tmp,p)
 finally:
  if os.path.exists(tmp):os.unlink(tmp)
def emit(k,**v):print(k+' '+json.dumps(v,ensure_ascii=False),flush=True)
def canonical(s):
 def walk(n):
  if isinstance(n,ast.Constant) and type(n.value) in (int,float):return ('n',str(Fraction(ast.get_source_segment(s,n))))
  if isinstance(n,ast.UnaryOp):return (type(n.op).__name__,walk(n.operand))
  if isinstance(n,ast.BinOp):
   op=type(n.op).__name__;l,r=walk(n.left),walk(n.right)
   if op in ('Add','Mult'):
    a=[]
    for z in (l,r):a.extend(z[1:] if z[0]==op else [z])
    return (op,*sorted(a,key=repr))
   return (op,l,r)
  raise ValueError('unsupported')
 s=s.strip();calculate(s);return walk(ast.parse(s,mode='eval').body)
def judge(r,p):
 c=p['calls'];wanted=r['tool'];ok=p['ended'] and len(c)==(0 if wanted=='none' else 1)
 if wanted!='none':ok=ok and c[0]['kind']==wanted
 if wanted=='calc' and ok:
  try:ok=any(canonical(c[0]['argument'])==canonical(x) for x in r['alternatives'])
  except (ValueError,SyntaxError,ZeroDivisionError):ok=False
 # A correct no-call is only a routing decision, not proof of adequate dialogue.
 return {**p,'id':r['id'],'skill':r['skill'],'input':r['text'],'expected':r['expected'],'expected_tool':wanted,'hold':r['hold'],'action_correct':bool(ok),'human_review_needed':wanted=='none' or wanted=='calc'}
def summarize(xs):
 groups=defaultdict(Counter)
 for x in xs:
  if x['hold']:continue
  for key in ('all',x['skill'],'tool_'+x['expected_tool']):
   groups[key].update(total=1,correct=int(x['action_correct']),invalid=int(not x['ended']))
 a=groups['all'];return dict(correct=a['correct'],total=a['total'],accuracy=a['correct']/max(1,a['total']),groups=dict(groups),examples=xs)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('model',nargs='?',default='fresh');ap.add_argument('--steps',type=int,required=True);ap.add_argument('--output',required=True);a=ap.parse_args();assert a.steps==STEPS
 rs=training();es=load();assert hashlib.sha256((HERE/'train-source.txt').read_bytes()).hexdigest()==BANK['source_sha256'];assert len(rs)==91
 import mlx.core as mx
 import mlx.nn as nn
 import mlx.optimizers as opt
 from speech_model import Speech
 from model import signature
 mx.set_default_device(mx.gpu);mx.random.seed(SEED);start=time.monotonic();m=Speech();n,initial=signature(m);optimizer=opt.AdamW(learning_rate=.001,weight_decay=.01)
 x,y,mask=encode(rs,True);maxlen=max(len(r['target']) for r in rs);y=y[:,:maxlen];mask=mask[:,:maxlen]
 report={'state':'running','version':'grow-sabirli-ogrenci-smoke','display_name':'Grow — Sabırlı Öğrenci','config':{'steps':STEPS,'batch':BATCH,'seed':SEED,'checkpoints':CHECKPOINTS},'bank_validation':{'training_experiences':len(train),'training_turns':len(rs),'held_training':8,'exam_experiences':len(es),'exam_strict':sum(not r['hold'] for r in es),'train_sha256':hashlib.sha256((HERE/'train.json').read_bytes()).hexdigest(),'exam_sha256':hashlib.sha256((HERE/'exam-source.txt').read_bytes()).hexdigest(),'vocabulary':V},'primary':'Training recall at predeclared checkpoints on one uninterrupted trajectory. Previously inspected held-out exam is a repeated descriptive benchmark, not fresh confirmation or a selection set. No new examples, no tuning, no early stopping. No-call is not dialogue correctness. File dispatch simulated.','checkpoints':[],'runs':[]};save(a.output,report)
 def loss(model,x,y,mask):
  prev=mx.concatenate([mx.full((y.shape[0],1),BOS,dtype=mx.int32),y[:,:-1]],axis=1)
  return mx.sum(nn.losses.cross_entropy(model(x,prev),y,reduction='none')*mask)/mx.maximum(mx.sum(mask),1)
 grad=nn.value_and_grad(m,loss)
 def generate(rows):
  outputs=[]
  for i in range(0,len(rows),BATCH):
   chunk=rows[i:i+BATCH];h,valid=m.encode(mx.array(encode(chunk)[0]));mx.eval(h,valid);sessions=[Session(r) for r in chunk]
   for _ in range(MAX_OUT):
    if all(z.done for z in sessions):break
    ps=[z.prefix if not z.done else [BOS] for z in sessions];prev=np.zeros((len(ps),max(map(len,ps))),np.int32)
    for j,v in enumerate(ps):prev[j,:len(v)]=v
    logits=m.decode(h,valid,mx.array(prev));mx.eval(logits);nxt=np.asarray(logits)[np.arange(len(ps)),np.array(list(map(len,ps)))-1,:].argmax(axis=-1)
    for z,t in zip(sessions,nxt):z.step(t)
   outputs.extend(z.finish() for z in sessions)
  return outputs
 def evaluate_checkpoint(step):
  gold=summarize([judge(r,p) for r,p in zip(es,generate(es))]);multi=[r for r in es if len(r['turns'])>1];roll=[]
  for r in multi:
   hist=[];errors=[]
   for t in r['turns'][:-1]:
    try:z=row(t['user'],t['attachment'],hist);p=generate([z])[0]
    except ValueError:p=dict(raw='',visible='',memory='',calls=[],error='history overflow',ended=False)
    hist.append((t['user'],p['memory']));errors.append(p)
   t=r['turns'][-1]
   try:z={**r,**row(t['user'],t['attachment'],hist)};p=generate([z])[0]
   except ValueError:z=r;p=dict(raw='',visible='',memory='',calls=[],error='history overflow',ended=False)
   q=judge(z,p);q['previous_outputs']=errors;roll.append(q)
  free=summarize(roll);train_pred=generate(rs);exact=sum(p['ended'] and p['memory']==r['memory'] for p,r in zip(train_pred,rs))
  by_skill=defaultdict(Counter)
  for p,r in zip(train_pred,rs):
   by_skill[r['skill']].update(total=1,correct=int(p['ended'] and p['memory']==r['memory']))
  chats=[p['visible'] for p,r in zip(gold['examples'],es) if r['skill']=='chat' and not r['hold']]
  return dict(step=step,budget=dict(budget),training_recall={'correct':exact,'total':len(rs),'groups':dict(by_skill)},independent_exam=gold,rollout=free,chat_diagnostic={'unique_visible':len(set(chats)),'total':len(chats),'most_common':Counter(chats).most_common(5)})
 emit('LAB_RUN',index=1,total=1,arm='Sabit dersler / 2400 adım',seed=SEED);emit('LAB_ELI5',text='Aynı 91 yanıt, aynı başlangıç ve aynı eğitim sırası. 240, 1200 ve 2400 adımda öğrenmeyi ölçüyorum.')
 rng=np.random.default_rng(SEED);history=[];budget=Counter()
 for i in range(STEPS):
  ix=rng.integers(0,len(rs),size=BATCH);budget.update(examples=BATCH,supervised_tokens=int(mask[ix].sum()));v,g=grad(m,mx.array(x[ix]),mx.array(y[ix]),mx.array(mask[ix]));optimizer.update(m,g);mx.eval(m.parameters(),optimizer.state,v);v=float(v)
  if not np.isfinite(v):raise FloatingPointError('nonfinite loss')
  if (i+1)%20==0:
   history.append(dict(step=i+1,loss=v));emit('LAB_PROGRESS',step=i+1,steps=STEPS,loss=v)
  if i+1 in CHECKPOINTS:
   emit('LAB_ELI5',text=f'{i+1} adım tamamlandı. Aynı derslerin öğrenilmesini ve sabit karşılaştırma sınavını ölçüyorum.')
   check=evaluate_checkpoint(i+1);report['checkpoints'].append(check);save(a.output,report)
   r=check['training_recall'];emit('LAB_PROGRESS',step=i+1,steps=STEPS,transfer_correct=r['correct'],transfer_total=r['total'],loss=v)
 final=report['checkpoints'][-1]
 report['runs'].append(dict(arm='Sabit dersler / 2400 adım',seed=SEED,parameters=n,initial_hash=initial,budget=dict(budget),history=history,tests={k:final[k] for k in ('independent_exam','rollout','training_recall')},checkpoint_steps=list(CHECKPOINTS)))
 report.update(state='complete',seconds=time.monotonic()-start);save(a.output,report)
if __name__=='__main__':main()
