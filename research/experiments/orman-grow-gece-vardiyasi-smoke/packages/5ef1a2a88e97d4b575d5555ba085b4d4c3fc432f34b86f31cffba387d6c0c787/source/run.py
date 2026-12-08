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
from night_schedule import CONDITIONS, staged, PracticeTeacher
STEPS=60
ARMS=[c[0] for c in CONDITIONS]

def schedule(base,fam,trans):
 # Four shared replay rows, four skill-matched lesson rows (two chat, two calc).
 # Cyclic balanced sampling covers all eligible rows; token budgets logged.
 rng=np.random.default_rng(SEED)
 shared=rng.integers(0,len(base),size=(STEPS,4))
 def kind(r):return 'calc' if 'calc' in r['calls'] else 'chat' if not r['calls'] and r['skill'] in ('chat','calc') else 'other'
 groups=[base,fam,trans];offset=[0,len(base),len(base)+len(fam)]
 def draw(g,k):
  pool=np.array([i+offset[g] for i,r in enumerate(groups[g]) if kind(r)==k]);assert len(pool)
  return np.concatenate([rng.permutation(pool) for _ in range((STEPS+len(pool)-1)//len(pool))])[:STEPS]
 old={k:[draw(0,k),draw(0,k)] for k in ('chat','calc')}
 fresh={k:[draw(1,k),draw(1,k)] for k in ('chat','calc')}
 extra={k:draw(2,k) for k in ('chat','calc')}
 take=np.arange(STEPS)%5==0
 return [np.column_stack([shared,*old['chat'],*old['calc']]),np.column_stack([shared,*fresh['chat'],*fresh['calc']]),np.column_stack([shared,fresh['chat'][0],np.where(take,extra['chat'],fresh['chat'][1]),fresh['calc'][0],np.where(take,extra['calc'],fresh['calc'][1])])]

def new_exam():
 out=[]
 for e in json.loads((HERE/'validation.json').read_text()):
  r=row(e['user'],None,[]);r.update(e,skill=e['family'],turns=[{'user':e['user'],'attachment':None}]);out.append(r)
 return out

def main():
 ap=argparse.ArgumentParser();ap.add_argument('model',nargs='?',default='fresh');ap.add_argument('--steps',type=int,required=True);ap.add_argument('--output',required=True);a=ap.parse_args();assert a.steps==STEPS
 rs=training()+training(micro);extra=training(families);tr=training(transfer);es=load();fresh_exam=new_exam();assert len(rs)==108 and len(extra)==168 and len(tr)==20 and len(fresh_exam)==20
 assert hashlib.sha256((HERE/'train-source.txt').read_bytes()).hexdigest()==BANK['source_sha256']
 import mlx.core as mx
 import mlx.nn as nn
 import mlx.optimizers as opt
 from speech_model import Speech
 from model import signature
 mx.set_default_device(mx.gpu);start=time.monotonic()
 all_rows=rs+extra+tr;x,y,mask=encode(all_rows,True);maxlen=max(len(r['target']) for r in all_rows);y=y[:,:maxlen];mask=mask[:,:maxlen]
 schedules=schedule(rs,extra,tr)
 report={'state':'running','version':'grow-gece-vardiyasi-smoke','display_name':'Grow — Gece Vardiyası (Teknik Smoke)','config':{'steps':STEPS,'batch':BATCH,'seed':SEED,'arms':ARMS,'base_slots':4,'chat_slots':2,'calc_slots':2,'transfer_fraction_of_lesson_slots':0.10,'loss_normalization':'per_response','conditions':CONDITIONS,'practice_probe_only':True},'bank_validation':{'training_experiences':len(train)+len(micro),'training_turns':len(rs),'micro_experiences':len(micro),'family_experiences':len(families),'family_held':len(families_all)-len(families),'family_turns':len(extra),'transfer_experiences':len(transfer),'transfer_turns':len(tr),'new_validation':len(fresh_exam),'family_sha256':hashlib.sha256((HERE/'family-source.txt').read_bytes()).hexdigest(),'exam_experiences':len(es),'exam_strict':sum(not r['hold'] for r in es),'train_sha256':hashlib.sha256((HERE/'train.json').read_bytes()).hexdigest(),'micro_sha256':hashlib.sha256((HERE/'micro.json').read_bytes()).hexdigest(),'exam_sha256':hashlib.sha256((HERE/'exam-source.txt').read_bytes()).hexdigest(),'vocabulary':V,'family_hold':[{k:e[k] for k in ('id','review_note')} for e in families_all if e['review']!='candidate'],'validation_sha256':hashlib.sha256((HERE/'validation.json').read_bytes()).hexdigest()},'primary':'Technical calibration only: model widths and lesson policies; reused old diagnostic and 20 validation questions never used for adaptive choices. Adaptive policy uses in-training exact-recall probes, not semantic mastery. No new examples, no permanent weights, equal row count not token count.','runs':[]};save(a.output,report)
 initial_ref={}
 for idx,(arm,width,policy) in enumerate(CONDITIONS,1):
  run_start=time.monotonic()
  indices=schedules[{'old':0,'family':1,'transfer':2}.get(policy,1)].copy()
  if policy in ('staged_no_replay','staged_replay'):indices=staged(rs,extra,STEPS,SEED,policy=='staged_replay',schedules[0],schedules[1])
  teacher=PracticeTeacher(rs,extra,SEED) if policy=='adaptive' else None
  mx.random.seed(SEED);m=Speech(d=width);n,initial=signature(m);optimizer=opt.AdamW(learning_rate=.001,weight_decay=.01)
  if width not in initial_ref:initial_ref[width]=initial
  assert initial==initial_ref[width]
  def loss(model,x,y,mask):
   prev=mx.concatenate([mx.full((y.shape[0],1),BOS,dtype=mx.int32),y[:,:-1]],axis=1)
   return mx.mean(mx.sum(nn.losses.cross_entropy(model(x,prev),y,reduction='none')*mask,axis=1)/mx.maximum(mx.sum(mask,axis=1),1))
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
  emit('LAB_RUN',index=idx,total=len(ARMS),arm=arm,seed=SEED);emit('LAB_ELI5',text=f'{arm}: ortak eski dersler ve beceri eşleşmeli dört ders yuvası ile öğretimi karşılaştırıyorum.')
  history=[];budget=Counter();decisions=[];train_start=time.monotonic()
  for i,ix in enumerate(indices):
   if teacher is not None:
    if i in (20,40):
     probe_indices=teacher.probes();probe_rows=[all_rows[j] for j in probe_indices];preds=generate(probe_rows)
     decisions.append({'step':i,'practice':teacher.update(probe_indices,[p['ended'] and p['memory']==r['memory'] for p,r in zip(preds,probe_rows)])})
    ix=teacher.lesson(ix)
   budget.update(examples=BATCH,supervised_tokens=int(mask[ix].sum()),family_examples=int(np.sum((ix>=len(rs))&(ix<len(rs)+len(extra)))),transfer_examples=int(np.sum(ix>=len(rs)+len(extra))))
   v,g=grad(m,mx.array(x[ix]),mx.array(y[ix]),mx.array(mask[ix]));optimizer.update(m,g);mx.eval(m.parameters(),optimizer.state,v);v=float(v)
   if not np.isfinite(v):raise FloatingPointError('nonfinite loss')
   if (i+1)%20==0:
    history.append(dict(step=i+1,loss=v));emit('LAB_PROGRESS',step=i+1,steps=STEPS,loss=v)
  training_seconds=time.monotonic()-train_start;eval_start=time.monotonic()
  check=evaluate_checkpoint(STEPS);fresh=summarize([judge(r,p) for r,p in zip(fresh_exam,generate(fresh_exam))]);micro_pred=generate(extra+tr)
  micro_recall=defaultdict(Counter)
  for r,p in zip(extra+tr,micro_pred):micro_recall[r['family']].update(total=1,correct=int(p['ended'] and p['memory']==r['memory']))
  report['runs'].append(dict(arm=arm,width=width,policy=policy,seed=SEED,parameters=n,initial_hash=initial,budget=dict(budget),history=history,teacher_decisions=decisions,training_seconds=training_seconds,evaluation_seconds=time.monotonic()-eval_start,run_seconds=time.monotonic()-run_start,tests={**{k:check[k] for k in ('independent_exam','rollout','training_recall')},'new_validation':fresh},chat_diagnostic=check['chat_diagnostic'],new_lesson_recall=dict(micro_recall),new_lesson_outputs=[dict(id=r['episode'],input=r['text'],expected=r['memory'],**p) for r,p in zip(extra+tr,micro_pred)]));save(a.output,report)
  e=check['independent_exam'];emit('LAB_PROGRESS',step=STEPS,steps=STEPS,transfer_correct=e['correct'],transfer_total=e['total'],loss=v)
  del grad,optimizer,m
  import gc;gc.collect()
  if hasattr(mx,'clear_cache'):mx.clear_cache()
 report.update(state='complete',seconds=time.monotonic()-start);save(a.output,report)
if __name__=='__main__':main()
