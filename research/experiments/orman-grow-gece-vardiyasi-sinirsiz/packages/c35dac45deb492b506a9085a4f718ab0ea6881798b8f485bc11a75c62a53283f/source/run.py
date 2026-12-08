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
def factors(r):
 # Only tags of existing human-authored examples; no generated sentences.
 exp=r.get('alternatives',[])
 ops='none'
 if exp:
  tree=ast.parse(exp[0],mode='eval')
  names=sorted({type(n.op).__name__ for n in ast.walk(tree) if isinstance(n,ast.BinOp)})
  ops='+'.join(names) or 'literal'
 return {'attachment':r.get('attachment') or 'none','history':str(len(r.get('history',[]))),'operation_ast':ops,'expected_tool':r['tool']}
def judge(r,p):
 c=p['calls'];wanted=r['tool'];ok=p['ended'] and len(c)==(0 if wanted=='none' else 1)
 if wanted!='none':ok=ok and c[0]['kind']==wanted
 route_ok=bool(ok)
 if wanted=='calc' and ok:
  try:ok=any(canonical(c[0]['argument'])==canonical(x) for x in r['alternatives'])
  except (ValueError,SyntaxError,ZeroDivisionError):ok=False
 call_ok=bool(ok)
 nonempty=bool(p['visible'].strip())
 if wanted=='none':ok=ok and nonempty
 # Nonempty no-call is necessary, not proof of conversational meaning.
 return {**p,'id':r['id'],'skill':r['skill'],'input':r['text'],'expected':r['expected'],'expected_tool':wanted,'hold':r['hold'],'action_correct':bool(ok),'route_correct':route_ok,'call_correct':call_ok,'error_category':('invalid_generation' if not p['ended'] else 'wrong_route' if not route_ok else 'wrong_expression' if not call_ok else 'blank_response' if not ok else 'none'),'nonempty_visible':nonempty,'human_review_needed':wanted=='none' or wanted=='calc','factors':factors(r)}
def summarize(xs):
 groups=defaultdict(Counter)
 for x in xs:
  if x['hold']:continue
  for key in dict.fromkeys(('all',x['skill'],'tool_'+x['expected_tool'],*(f'factor:{k}={v}' for k,v in x['factors'].items()))):
   groups[key].update(total=1,correct=int(x['action_correct']),route_correct=int(x['route_correct']),call_correct=int(x['call_correct']),blank_no_call=int(x['expected_tool']=='none' and not x['nonempty_visible']),invalid=int(not x['ended']))
 a=groups['all'];return dict(correct=a['correct'],total=a['total'],accuracy=a['correct']/max(1,a['total']),groups=dict(groups),examples=xs)
from night_schedule import CONDITIONS, staged, PracticeTeacher
from extra_schedule import STAGES, JOBS, annotations
import traceback
STEPS=4800
SEEDS=(42,43,44,45,46)
ARMS=[c[0] for _,conds in STAGES for c in conds]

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
 global SEED
 ap=argparse.ArgumentParser();ap.add_argument('model',nargs='?',default='fresh');ap.add_argument('--steps',type=int,required=True);ap.add_argument('--output',required=True);a=ap.parse_args();assert a.steps==STEPS
 rs=training()+training(micro);extra=training(families);tr=training(transfer);es=load();fresh_exam=new_exam();assert len(rs)==108 and len(extra)==168 and len(tr)==20 and len(fresh_exam)==20
 assert hashlib.sha256((HERE/'train-source.txt').read_bytes()).hexdigest()==BANK['source_sha256']
 import mlx.core as mx
 import mlx.nn as nn
 import mlx.optimizers as opt
 from research_models import build, FactorPointer
 from model import signature
 mx.set_default_device(mx.gpu);start=time.monotonic()
 all_rows=rs+extra+tr;x,y,mask=encode(all_rows,True);maxlen=max(len(r['target']) for r in all_rows);y=y[:,:maxlen];mask=mask[:,:maxlen]
 route_labels,op_labels,op_active,weighted_mask=annotations(all_rows,y,mask)
 report={'state':'running','version':'grow-gece-vardiyasi-sinirsiz','display_name':'Grow — Gece Vardiyası / Sınırsız','config':{'steps':STEPS,'batch':BATCH,'seeds':SEEDS,'arms':ARMS,'deadline_seconds':None,'planned_runs':len(JOBS),'stages':STAGES,'aux_route_weight':0.25,'aux_operation_weight':0.25,'call_token_weight':2.0,'adaptive_warmup':1200,'adaptive_interval':600,'base_slots':4,'chat_slots':2,'calc_slots':2,'transfer_fraction_of_lesson_slots':0.10,'loss_normalization':'per_response','conditions':CONDITIONS,'practice_probe_only':True},'bank_validation':{'training_experiences':len(train)+len(micro),'training_turns':len(rs),'micro_experiences':len(micro),'family_experiences':len(families),'family_held':len(families_all)-len(families),'family_turns':len(extra),'transfer_experiences':len(transfer),'transfer_turns':len(tr),'new_validation':len(fresh_exam),'family_sha256':hashlib.sha256((HERE/'family-source.txt').read_bytes()).hexdigest(),'exam_experiences':len(es),'exam_strict':sum(not r['hold'] for r in es),'train_sha256':hashlib.sha256((HERE/'train.json').read_bytes()).hexdigest(),'micro_sha256':hashlib.sha256((HERE/'micro.json').read_bytes()).hexdigest(),'exam_sha256':hashlib.sha256((HERE/'exam-source.txt').read_bytes()).hexdigest(),'vocabulary':V,'family_hold':[{k:e[k] for k in ('id','review_note')} for e in families_all if e['review']!='candidate'],'validation_sha256':hashlib.sha256((HERE/'validation.json').read_bytes()).hexdigest()},'primary':'Sequential capacity/teacher, auxiliary loss, depth sharing, and factored pointer comparisons. Same approved training data. Repeated diagnostics, not a fresh independent test. No permanent weights. Equal rows/steps, not equal token count or FLOPs. Nonempty no-call is not semantic chat success. Numeric copy mask restricts candidates, not inferred intent. Auxiliary labels derived from existing training calls only.','runs':[],'failed_conditions':[],'stage_results':{},'completed_runs':0,'planned_runs':len(JOBS)};save(a.output,report)
 initial_ref={}
 jobs=JOBS
 failed=set()
 for idx,(stage,SEED,(arm,width,policy,variant)) in enumerate(jobs,1):
  if idx==1 or jobs[idx-2][0]!=stage:
   print('STAGE_START '+stage,flush=True)
  emit('LAB_RUN',index=idx,total=len(jobs),arm=f'{stage} · {arm}',stage=stage,method=arm,seed=SEED)
  emit('LAB_ELI5',text=f'{stage}: {arm}. Aynı insan kaynaklı derslerle öğrenmeyi ölçüyorum.')
  if (stage,variant) in failed:
   report['runs'].append(dict(stage=stage,arm=arm,seed=SEED,variant=variant,status='skipped_after_preflight_failure'));save(a.output,report);continue
  m=optimizer=grad=g=v=None
  try:
   run_start=time.monotonic();schedules=schedule(rs,extra,tr)
   indices=schedules[{'old':0,'family':1,'transfer':2}.get(policy,1)].copy()
   if policy in ('staged_no_replay','staged_replay'):indices=staged(rs,extra,STEPS,SEED,policy=='staged_replay',schedules[0],schedules[1])
   teacher=PracticeTeacher(rs,extra,SEED) if policy=='adaptive' else None
   mx.random.seed(SEED);m=build(width,variant);n,initial=signature(m);optimizer=opt.AdamW(learning_rate=.001,weight_decay=.01)
   if (SEED,width,variant) not in initial_ref:initial_ref[SEED,width,variant]=initial
   assert initial==initial_ref[SEED,width,variant]
   def loss(model,x,y,mask,route,oplabel,opmask):
    prev=mx.concatenate([mx.full((y.shape[0],1),BOS,dtype=mx.int32),y[:,:-1]],axis=1)
    if variant=='auxiliary':
     logits,rlog,olog=model.auxiliary(x,prev)
     aux=.25*mx.mean(nn.losses.cross_entropy(rlog,route,reduction='none'))+.25*mx.sum(nn.losses.cross_entropy(olog,oplabel,reduction='none')*opmask)/mx.maximum(mx.sum(opmask),1)
    else:logits=model(x,prev);aux=0.
    return mx.mean(mx.sum(nn.losses.cross_entropy(logits,y,reduction='none')*mask,axis=1)/mx.maximum(mx.sum(mask,axis=1),1))+aux
   grad=nn.value_and_grad(m,loss)
   def generate(rows):
    outputs=[]
    for i in range(0,len(rows),BATCH):
     chunk=rows[i:i+BATCH];src=mx.array(encode(chunk)[0]);h,valid=m.encode(src);mx.eval(h,valid);sessions=[Session(r) for r in chunk]
     candidates=m.candidates(src,valid) if isinstance(m,FactorPointer) else None
     for _ in range(MAX_OUT):
      if all(z.done for z in sessions):break
      ps=[z.prefix if not z.done else [BOS] for z in sessions];prev=np.zeros((len(ps),max(map(len,ps))),np.int32)
      for j,v in enumerate(ps):prev[j,:len(v)]=v
      logits=m.decode(h,valid,mx.array(prev),candidates) if isinstance(m,FactorPointer) else m.decode(h,valid,mx.array(prev));mx.eval(logits);nxt=np.asarray(logits)[np.arange(len(ps)),np.array(list(map(len,ps)))-1,:].argmax(axis=-1)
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
   # The first full run of each experimental configuration is gated by an actual forward,
   # gradient, optimizer update and decode on Mac. The smoke uses a disposable model.
   if stage!='Gece Vardiyası I' and SEED==SEEDS[0]:
    try:
     ix=indices[0];mm=weighted_mask if variant=='weighted' else mask
     for _ in range(2):
      testval,testgrad=grad(m,mx.array(x[ix]),mx.array(y[ix]),mx.array(mm[ix]),mx.array(route_labels[ix]),mx.array(op_labels[ix]),mx.array(op_active[ix]));optimizer.update(m,testgrad);mx.eval(m.parameters(),optimizer.state,testval)
      if not np.isfinite(float(testval)):raise FloatingPointError('preflight nonfinite loss')
     probe=generate([all_rows[int(ix[0])]])
     assert len(probe)==1 and 'ended' in probe[0]
     del testgrad,grad,optimizer,m
     mx.random.seed(SEED);m=build(width,variant);n,reset_hash=signature(m);assert reset_hash==initial
     optimizer=opt.AdamW(learning_rate=.001,weight_decay=.01);grad=nn.value_and_grad(m,loss)
     print('PREFLIGHT_OK '+stage+' / '+variant,flush=True)
    except Exception as exc:
     failed.add((stage,variant));report['failed_conditions'].append(dict(stage=stage,variant=variant,error=str(exc),traceback=traceback.format_exc()))
     report['runs'].append(dict(stage=stage,arm=arm,variant=variant,seed=SEED,status='preflight_failed',error=str(exc)));save(a.output,report)
     print(traceback.format_exc(),flush=True)
     continue
   history=[];budget=Counter();decisions=[];checkpoints=[];train_start=time.monotonic()
   for i,ix in enumerate(indices):
    if teacher is not None and i>=1200:
     if (i-1200)%600==0:
      probe_indices=teacher.probes();probe_rows=[all_rows[j] for j in probe_indices];preds=generate(probe_rows)
      decisions.append({'step':i,'practice':teacher.update(probe_indices,[p['ended'] and p['memory']==r['memory'] for p,r in zip(preds,probe_rows)])})
     ix=teacher.lesson(ix)
    budget.update(examples=BATCH,supervised_tokens=int(mask[ix].sum()),family_examples=int(np.sum((ix>=len(rs))&(ix<len(rs)+len(extra)))),transfer_examples=int(np.sum(ix>=len(rs)+len(extra))))
    mm=weighted_mask if variant=='weighted' else mask
    v,g=grad(m,mx.array(x[ix]),mx.array(y[ix]),mx.array(mm[ix]),mx.array(route_labels[ix]),mx.array(op_labels[ix]),mx.array(op_active[ix]));optimizer.update(m,g);mx.eval(m.parameters(),optimizer.state,v);v=float(v)
    if not np.isfinite(v):raise FloatingPointError('nonfinite loss')
    if (i+1)%120==0:
     history.append(dict(step=i+1,loss=v));emit('LAB_PROGRESS',step=i+1,steps=STEPS,loss=v)
    if i+1 in (1200,2400,3600):
     # Reused diagnostic only; never changes training schedule or model.
     t0=time.monotonic()
     probe=summarize([judge(r,p) for r,p in zip(es+fresh_exam,generate(es+fresh_exam))])
     checkpoints.append({'step':i+1,'correct':probe['correct'],'total':probe['total'],'groups':probe['groups'],'seconds':time.monotonic()-t0})
     emit('LAB_PROGRESS',step=i+1,steps=STEPS,loss=v,transfer_correct=probe['correct'],transfer_total=probe['total'])
   training_seconds=time.monotonic()-train_start;eval_start=time.monotonic()
   emit('LAB_PROGRESS',step=STEPS,steps=STEPS,loss=v)
   check=evaluate_checkpoint(STEPS);fresh=summarize([judge(r,p) for r,p in zip(fresh_exam,generate(fresh_exam))]);micro_pred=generate(extra+tr)
   micro_recall=defaultdict(Counter)
   for r,p in zip(extra+tr,micro_pred):micro_recall[r['family']].update(total=1,correct=int(p['ended'] and p['memory']==r['memory']))
   report['runs'].append(dict(stage=stage,arm=arm,variant=variant,status='complete',width=width,policy=policy,seed=SEED,parameters=n,initial_hash=initial,budget=dict(budget),history=history,checkpoints=checkpoints,teacher_decisions=decisions,training_seconds=training_seconds,evaluation_seconds=time.monotonic()-eval_start,run_seconds=time.monotonic()-run_start,tests={**{k:check[k] for k in ('independent_exam','rollout','training_recall')},'new_validation':fresh},chat_diagnostic=check['chat_diagnostic'],new_lesson_recall=dict(micro_recall),new_lesson_outputs=[dict(id=r['episode'],input=r['text'],expected=r['memory'],**p) for r,p in zip(extra+tr,micro_pred)]));report['completed_runs']=sum(r.get('status')=='complete' for r in report['runs']);save(a.output,report)
   e=check['independent_exam'];emit('LAB_PROGRESS',step=STEPS,steps=STEPS,transfer_correct=e['correct'],transfer_total=e['total'],loss=v)
   grad=None;optimizer=None;m=None;g=None;v=None
  except Exception as exc:
   if not any(r.get('stage')==stage and r.get('seed')==SEED and r.get('arm')==arm for r in report['runs']):
    report['runs'].append(dict(stage=stage,arm=arm,variant=variant,seed=SEED,status='failed',error=str(exc),traceback=traceback.format_exc()))
   print(traceback.format_exc(),flush=True);save(a.output,report)
  finally:
   m=optimizer=grad=g=v=None
   import gc;gc.collect()
   if hasattr(mx,'clear_cache'):mx.clear_cache()

 completed=[r for r in report['runs'] if r.get('status')=='complete']
 report['stage_results']={stage:{'planned':len(conds)*len(SEEDS),'completed':sum(r['stage']==stage for r in completed),'complete_seed_blocks':[seed for seed in SEEDS if sum(r['stage']==stage and r['seed']==seed for r in completed)==len(conds)]} for stage,conds in STAGES}
 report.update(state='complete',seconds=time.monotonic()-start,completed_runs=len(completed),planned_runs=len(jobs),failed_runs=sum(r.get('status')!='complete' for r in report['runs']),completion_reason='all_runs' if len(completed)==len(jobs) else 'technical_failures',complete_seed_blocks=report['stage_results']['Gece Vardiyası I']['complete_seed_blocks']);save(a.output,report)
if __name__=='__main__':main()
