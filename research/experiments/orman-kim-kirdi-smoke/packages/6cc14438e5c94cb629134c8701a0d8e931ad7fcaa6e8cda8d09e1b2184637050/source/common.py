import argparse,collections,hashlib,json,os,tempfile,time
from pathlib import Path
import numpy as np
from bank import build,validate,AXES,LABELS
from lessons import build_lessons,validate_lessons,orders_with_replay,REPLAY_MATRIX
from fresh import build_fresh,external,validate_fresh,text_order
HERE=Path(__file__).parent
ARMS={f'{mode}:{schedule}':f'{name} / {label}' for mode,name in [('hybrid','Çift Göz'),('pointer','Bağ Avcısı')] for schedule,label in [('mixed','Karışık'),('staged','Kademeli'),('replay','Hatırlatan')]}
ALPHABET=" abcçdefgğhıijklmnoöprsştuüvyz.,?!âîûqwx'"; VOC={c:i+2 for i,c in enumerate(ALPHABET)}; CONTEXT=128

def encode(rows):
 x=np.zeros((len(rows),CONTEXT),np.int32);word=x.copy();pos=x.copy();target=x.copy();candidates=np.zeros((len(rows),2,CONTEXT),np.int32);y=np.array([r['label'] for r in rows],np.int32)
 for i,r in enumerate(rows):
  wi=0;pi=0
  assert len(r['text'])<=CONTEXT
  for j,c in enumerate(r['text']):
   assert c in VOC,c
   if c==' ':wi+=1;pi=0;continue
   # Spaces remain masked. Target punctuation is not in target, and is isolated from its word.
   if c in '.,?!':word[i,j]=wi+40;pos[i,j]=0
   else:word[i,j]=wi;pos[i,j]=pi;pi+=1
   x[i,j]=VOC[c];target[i,j]=int(r['start']<=j<r['end'])
  for k,(p,c) in enumerate(zip(r['candidate_starts'],r['candidates'])):candidates[i,k,p:p+len(c)]=1
 return x,word,pos,target,candidates,y

def score(rows,pred):
 buckets=collections.defaultdict(list)
 for i,r in enumerate(rows):
  for k in ('all','axis:'+r['axis'],'family:'+r['family']):buckets[k].append(i)
 gs={}
 for k,ids in buckets.items():
  g=collections.defaultdict(list)
  for i in ids:g[rows[i]['group']].append(i)
  ok=lambda i:int(pred[i])==rows[i]['label'];gs[k]={'exact':sum(ok(i) for i in ids),'total':len(ids),'pair_correct':sum(all(ok(i) for i in v) for v in g.values()),'pair_total':len(g)}
 axes=[gs['axis:'+a] for a in (*AXES,'structural') if 'axis:'+a in gs];macro=float(np.mean([g['pair_correct']/g['pair_total'] for g in axes])) if axes else None
 return {'groups':gs,'macro_pair_accuracy':macro,'label_accuracy':{LABELS[k]:{'correct':sum(int(pred[i])==k for i,r in enumerate(rows) if r['label']==k),'total':sum(r['label']==k for r in rows)} for k in range(len(LABELS))}}

def baseline(train,rows):
 # Nearest candidate, and train-only multinomial char ngram classifier.
 def feats(s):return collections.Counter(s[i:i+n] for n in (1,2,3,4) for i in range(len(s)-n+1))
 vocab=set();counts=[collections.Counter() for _ in LABELS];prior=np.zeros(len(LABELS))
 for r in train:
  f=feats(r['text']);vocab.update(f);counts[r['label']].update(f);prior[r['label']]+=1
 totals=[sum(c.values())+len(vocab) for c in counts];pred=[];near=[]
 for r in rows:
  f=feats(r['text']);pred.append(max(range(len(LABELS)),key=lambda k:np.log(prior[k])+sum(n*np.log((counts[k][w]+1)/totals[k]) for w,n in f.items() if w in vocab)));near.append(min(range(2),key=lambda k:abs(r['start']-r['candidate_starts'][k])))
 # Train-only positional features; no word identity or grammatical tags.
 def posfeat(r):
  p=r['start']; a,b=r['candidate_starts']; words=r['text'].split(); pre=r['text'][:p].split(); between=r['text'][a:b].split(); after=r['text'][b:p].split() if p>b else []
  return [str(len(pre)),str(len(words)),str(p>b),str(len(between)),str(len(after)),str(pre[-1].endswith(',')),str(',' in r['text']),str(r['text'][:p].count(',')),str(r['text'][a:b].count(',')),str(r['text'][b:p].count(',') if p>b else 0)]
 def learn(feat):
  cc=[collections.Counter() for _ in LABELS]; vv=set();tot=[0]*len(LABELS)
  for r in train:
   f=[(i,v) for i,v in enumerate(feat(r))];cc[r['label']].update(f);vv.update(f);tot[r['label']]+=1
  return [max(range(len(LABELS)),key=lambda k:sum(np.log((cc[k][(i,v)]+1)/(tot[k]+len(vv))) for i,v in enumerate(feat(r)))) for r in rows]
 old=[next((k for k,c in enumerate(r['candidates']) if r['text'][:r['start']].split()[-1].rstrip(',')==c),0) for r in rows]
 # A simple surface closure heuristic, not a gold parser: genitive immediately followed by a location-form word.
 def closure(r):
  open_=[]
  for k,(p,c) in enumerate(zip(r['candidate_starts'],r['candidates'])):
   tail=r['text'][p+len(c):].lstrip(', ').split(); nxt=tail[0].rstrip(',') if tail else ''
   if not nxt.endswith(('ında','inde','unda','ünde','ındaki','indeki','undaki','ündeki','ının','inin','unun','ünün','ına','ine','una','üne')) or nxt==r['target']:open_.append(k)
  return open_[0] if len(open_)==1 else 2
 # Train-only control using exact word bag; A/B are identical by construction.
 def bagfeat(r):return sorted(r['text'].split())
 # A/B also share the immediate right neighbors of both candidate names.
 def rightfeat(r):return [r['text'][p+len(c):].split()[0] for p,c in zip(r['candidate_starts'],r['candidates'])]
 def charposfeat(r):return [str(r['start']),str(len(r['text'])),str(r['candidate_starts'][1]),str(r['start']-r['candidate_starts'][1])]
 # Stronger diagnostic: inspect the whole short block, with hand-coded surface cues.
 # This is not a parser and is not supplied to the neural models.
 def blockscan(r):
  a,b=r['candidate_starts']; l=r['text'][a+len(r['candidates'][0]):b].strip().split(); rr=r['text'][b+len(r['candidates'][1]):r['start']].strip().split()[:-1]
  def closed(w):return any(t.endswith(('ında','inde','unda','ünde','sında','sinde','rasında','rasında','rasında')) or t=='üzerine' for t in w)
  ids=[i for i,w in enumerate([l,rr]) if not closed(w)]
  return ids[0] if len(ids)==1 else 2
 return {'word_bag':score(rows,learn(bagfeat)),'right_neighbor':score(rows,learn(rightfeat)),'char_position':score(rows,learn(charposfeat)),'block_scan':score(rows,[blockscan(r) for r in rows]),'sentence_ngram':score(rows,pred),'nearest':score(rows,near),'old_shortcut':score(rows,old),'position_only':score(rows,learn(posfeat)),'surface_closure':score(rows,[closure(r) for r in rows])}
def emit(k,**v):print(k+' '+json.dumps(v,ensure_ascii=False),flush=True)
def save(path,obj):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);fd,tmp=tempfile.mkstemp(dir=path.parent)
 try:
  with os.fdopen(fd,'w') as f:json.dump(obj,f,ensure_ascii=False,allow_nan=False,separators=(',',':'))
  os.replace(tmp,path)
 finally:
  if os.path.exists(tmp):os.unlink(tmp)

def main():
 p=argparse.ArgumentParser();p.add_argument('model',nargs='?',default='fresh');p.add_argument('--steps',type=int,required=True);p.add_argument('--output',required=True);a=p.parse_args();cfg=json.loads((HERE/'config.json').read_text());assert a.steps==cfg['steps'];b=build();meta=validate(b);assert meta==json.loads((HERE/'bank-lock.json').read_text());levels=build_lessons(b['train']);lesson_meta=validate_lessons(levels,b['dev'],b['test']);assert lesson_meta==json.loads((HERE/'lesson-lock.json').read_text());b['fresh']=build_fresh();fresh_meta=validate_fresh(b['fresh'],b['train']+b['dev']+b['test']+[r for level in levels for r in level]);assert fresh_meta==json.loads((HERE/'fresh-lock.json').read_text());b['fresh_text_order']=text_order(b['fresh']);b['external']=external();b['lessons']=[r for level in levels for r in level];b.update({f'lesson{i+1}':rows for i,rows in enumerate(levels)});enc={k:encode(v) for k,v in b.items()};batch=32
 import mlx.core as mx
 import mlx.nn as nn
 import mlx.optimizers as opt
 from model import Model,signature
 mx.set_default_device(mx.gpu)
 def evaluate(m,split,mode):
  pred=[]
  for i in range(0,len(b[split]),64):
   x,w,p,t,c,y=map(mx.array,[z[i:i+64] for z in enc[split]]);v=mx.argmax(m(x,w,p,t,c,mode),axis=-1);mx.eval(v);pred.extend(np.asarray(v).tolist())
  s=score(b[split],pred);s['predictions']=pred;return s
 start=time.monotonic();total=len(cfg['seeds'])*len(ARMS);report={'state':'running','version':'bag-okulu-02','display_name':'Bağ Okulu — Hatırlayan Öğrenci','config':cfg,'bank_validation':meta,'device':str(mx.default_device()),'batch_size':batch,'labels':LABELS,'primary':'New structural challenge: fraction of complete correct triplets with stable candidate slots across name swaps; text-order candidate results separately. Old V3 diagnostic only. External seven examples reported separately as exact accuracy; not independent natural-language benchmark.','language_review':'V3 challenge bank reused for diagnosis. New generated final templates and new roots not used in training or tuning; independent linguistic annotation pending. External seven examples selected from consultant report; not a blind test. Explicit direct genitive only.','lesson_validation':lesson_meta,'fresh_validation':fresh_meta,'replay_matrix':REPLAY_MATRIX.tolist(),'baseline_scope':'Controls trained on original v3 training rows, not extra scaffolds; contextual reference only.','baseline_dev':baseline(b['train'],b['dev']),'runs':[]};save(a.output,report);finals=[]
 for seed in cfg['seeds']:
  schedules=orders_with_replay(levels,a.steps,batch,seed);initial=None
  for key in ARMS:
   mode,schedule=key.split(':');order=schedules[schedule];oh=hashlib.sha256(order.astype('<i4').tobytes()).hexdigest();exposure_hash=hashlib.sha256(np.sort(order.ravel()).astype('<i4').tobytes()).hexdigest()
   arm=ARMS[key];emit('LAB_RUN',index=len(report['runs'])+1,total=total,arm=arm,seed=seed);emit('LAB_ELI5',text=arm+' hedef nesneyi doğru tamlayana bağlamayı öğreniyor.');mx.random.seed(seed);m=Model(max(VOC.values())+1,CONTEXT);n,h=signature(m);assert initial in (None,h);initial=h;optimizer=opt.AdamW(learning_rate=.001,weight_decay=.01)
   def loss(m,x,w,p,t,c,y):return nn.losses.cross_entropy(m(x,w,p,t,c,mode),y,reduction='mean')
   grad=nn.value_and_grad(m,loss);hist=[]
   def check(step):
    dev=evaluate(m,'dev',mode);train=evaluate(m,'train',mode);hist.append({'step':step,'macro_pair_accuracy':dev['macro_pair_accuracy'],'groups':dev['groups'],'train_groups':train['groups'],'lesson_scores':{f'lesson{i}':evaluate(m,f'lesson{i}',mode)['groups']['all'] for i in (1,2,3)}});g=dev['groups']['all'];emit('LAB_PROGRESS',step=step,steps=a.steps,transfer_correct=g['pair_correct'],transfer_total=g['pair_total']);return dev,train
   dev,tr=check(0)
   for step,ids in enumerate(order,1):
    v,g=grad(m,*map(mx.array,[z[ids] for z in enc['lessons']]));optimizer.update(m,g);mx.eval(m.parameters(),optimizer.state,v)
    if not np.isfinite(float(v)):raise FloatingPointError('nonfinite loss')
    if step in cfg['checkpoints']:dev,tr=check(step)
    elif step%50==0:emit('LAB_PROGRESS',step=step,steps=a.steps,loss=float(v))
   finals.append((evaluate(m,'test',mode),evaluate(m,'fresh',mode),evaluate(m,'external',mode),evaluate(m,'fresh_text_order',mode)));report['runs'].append({'arm':arm,'mode':mode,'schedule':schedule,'exposure_hash':exposure_hash,'seed':seed,'parameters':n,'initial_hash':h,'order_hash':oh,'examples_seen':a.steps*batch,'history':hist,'tests':{'validation':dev,'training':tr}});save(a.output,report)
   del m,optimizer,grad
 for r,(f,new,ext,ordered) in zip(report['runs'],finals):
  r['diagnostic']=f;r['final']=new;r['external']=ext;r['fresh_text_order']=ordered;g=new['groups']['all'];new['macro_pair_accuracy']=g['pair_correct']/g['pair_total']
 report['baseline_diagnostic']=baseline(b['train'],b['test']);report['baseline_final']=baseline(b['train'],b['fresh']);report['aggregate']={arm:{'final_macro':float(np.mean([r['final']['macro_pair_accuracy'] for r in report['runs'] if r['arm']==arm])),'final_seed_scores':[r['final']['macro_pair_accuracy'] for r in report['runs'] if r['arm']==arm]} for arm in ARMS.values()};report.update(state='complete',seconds=time.monotonic()-start);save(a.output,report)
if __name__=='__main__':main()
