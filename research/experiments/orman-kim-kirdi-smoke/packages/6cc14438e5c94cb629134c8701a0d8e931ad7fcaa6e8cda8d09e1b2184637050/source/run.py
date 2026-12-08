import argparse,time,hashlib,json
from pathlib import Path
import numpy as np
from common import encode,score,emit,save,VOC,CONTEXT
from bank import build
from lessons import build_lessons
from fresh import build_fresh
from transfer_bank import build_target,validate,balanced
ARMS=['Sıfırdan','Bağ deneyimli','Karışık etiket kontrolü']
HERE=Path(__file__).parent
PRE=200;DOWN=120;BATCH=32

def source_rows():
 b=build();levels=build_lessons(b['train']);return balanced([r for level in levels for r in level]),balanced(b['dev']),balanced(build_fresh())
def prepare():
 b=build_target();meta=validate(b);src,sd,sf=source_rows();rows={'source':src,'source_dev':sd,'source_fresh':sf,'target_train':balanced(b['train']),'target_dev':balanced(b['dev'])};return meta,rows,{k:encode(v) for k,v in rows.items()}
def main():
 p=argparse.ArgumentParser();p.add_argument('model',nargs='?',default='fresh');p.add_argument('--steps',type=int,required=True);p.add_argument('--output',required=True);a=p.parse_args();assert a.steps==PRE+DOWN
 meta,rows,enc=prepare();assert meta==json.loads((HERE/'bank-lock.json').read_text())
 import mlx.core as mx
 import mlx.nn as nn
 import mlx.optimizers as opt
 from model import Model,signature
 mx.set_default_device(mx.gpu)
 seed=42;rng=np.random.default_rng(seed);preorder=rng.integers(len(rows['source']),size=(PRE,BATCH));downorder=rng.integers(len(rows['target_train']),size=(DOWN,BATCH));shuffled=rng.permutation(enc['source'][-1]);
 def evaluate(m,split):
  pred=[]
  for i in range(0,len(rows[split]),64):
   x,w,p,t,c,y=map(mx.array,[z[i:i+64] for z in enc[split]]);v=mx.argmax(m(x,w,p,t,c,'pointer'),axis=-1);mx.eval(v);pred.extend(np.asarray(v).tolist())
  s=score(rows[split],pred);s['predictions']=pred;
  if split.startswith('target'):s['label_accuracy']={k:v for k,v in zip(('aday 1','aday 2','açık ana özne yok'),s['label_accuracy'].values())}
  g=s['groups']['all'];s['macro_pair_accuracy']=g['pair_correct']/g['pair_total'];return s
 def loss(m,x,w,p,t,c,y):return nn.losses.cross_entropy(m(x,w,p,t,c,'pointer'),y,reduction='mean')
 def fit(m,split,order,labels=None,callback=None):
  optimizer=opt.AdamW(learning_rate=.001,weight_decay=.01);grad=nn.value_and_grad(m,loss)
  for step,ids in enumerate(order,1):
   arrays=[z[ids] for z in enc[split]]
   if labels is not None:arrays[-1]=labels[ids]
   v,g=grad(m,*map(mx.array,arrays));optimizer.update(m,g);mx.eval(m.parameters(),optimizer.state,v)
   if not np.isfinite(float(v)):raise FloatingPointError('nonfinite loss')
   if callback:callback(step,float(v))
 start=time.monotonic();report={'state':'running','version':'kim-kirdi-01-smoke','display_name':'Kim Kırdı? — Bilgi Köprüsü','device':str(mx.default_device()),'config':{'seed':seed,'pretrain_steps':PRE,'target_steps':DOWN,'batch':BATCH},'bank_validation':meta,'primary':'Target dev, complete triplets, both candidate orders evaluated separately and pooled. Diagnostic only, not final.','language_review':'Generated Turkish, independent annotation pending. Explicit matrix subject only.','runs':[]};save(a.output,report)
 for idx,arm in enumerate(ARMS,1):
  emit('LAB_RUN',index=idx,total=len(ARMS),arm=arm,seed=seed);mx.random.seed(seed);m=Model(max(VOC.values())+1,CONTEXT);n,h=signature(m)
  emit('LAB_ELI5',text=arm+' önce sahiplik deneyimi alıyor veya sıfırdan başlıyor; sonra eylemin açık öznesini öğreniyor.')
  def precheck(step,v):
   if step%50==0:emit('LAB_PROGRESS',step=step,steps=PRE+DOWN,loss=v)
  if idx!=1:fit(m,'source',preorder,shuffled if idx==3 else None,precheck)
  pre_source=evaluate(m,'source_dev');pre_fresh=evaluate(m,'source_fresh')
  # Preserve source head for a retention probe; reset target head identically.
  old_head=(m.shared1,m.shared2,m.null)
  mx.random.seed(seed);fresh=Model(max(VOC.values())+1,CONTEXT);m.shared1=fresh.shared1;m.shared2=fresh.shared2;m.null=fresh.null;del fresh
  history=[]
  def check(step,v=None):
   if step not in (0,10,20,40,60,90,120):return
   d=evaluate(m,'target_dev');g=d['groups']['all'];history.append({'step':step,'macro_pair_accuracy':d['macro_pair_accuracy'],'groups':d['groups']});emit('LAB_PROGRESS',step=PRE+step,steps=PRE+DOWN,transfer_correct=g['pair_correct'],transfer_total=g['pair_total']);
  check(0);fit(m,'target_train',downorder,callback=check);d=evaluate(m,'target_dev');tr=evaluate(m,'target_train');m.shared1,m.shared2,m.null=old_head;after=evaluate(m,'source_dev');after_fresh=evaluate(m,'source_fresh')
  report['runs'].append({'arm':arm,'seed':seed,'parameters':n,'initial_hash':h,'source_steps':0 if idx==1 else PRE,'examples_seen':DOWN*BATCH,'source_order_hash':hashlib.sha256(preorder.tobytes()).hexdigest() if idx!=1 else None,'order_hash':hashlib.sha256(downorder.tobytes()).hexdigest(),'history':history,'source_before':pre_source,'source_fresh_before':pre_fresh,'source_after_transfer_original_head':after,'source_fresh_after_transfer_original_head':after_fresh,'tests':{'validation':d,'training':tr}});save(a.output,report)
 report.update(state='complete',seconds=time.monotonic()-start);save(a.output,report)
if __name__=='__main__':main()
