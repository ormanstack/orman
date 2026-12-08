import argparse,json,time,os,hashlib
from pathlib import Path
import numpy as np
from fixtures import build,validate,digest
from audit import score
from data import Codec,order,order_hash,summary
from audit_run import emit,save
HERE=Path(__file__).resolve().parent
ARMS=[('micro03_small',32,4,0.),('micro03_medium',64,4,0.),('micro03_a001',64,4,.01),('micro03_a003',64,4,.03),('micro03_a010',64,4,.10)]
AXES=('cell','wrapper','joint')
def macro(groups):return sum(groups['axis:'+a]['pair_correct']/groups['axis:'+a]['pair_total'] for a in AXES)/len(AXES)
def evaluate(model,rows,encoded,mx,losses,details=False):
    x,l,y=encoded;pred=[];dc=lc=0.;chars=0
    for start in range(0,len(rows),32):
        xx,ll,yy=map(mx.array,(x[start:start+32],l[start:start+32],y[start:start+32]));logits,_=model(xx,ll,False);d,c=losses(model,xx,ll,yy,True);p=mx.argmax(logits,axis=-1);mx.eval(p,d,c);pred.extend(np.array(p).tolist());n=len(yy);q=int(np.sum(l[start:start+32]-1));dc+=float(d)*n;lc+=float(c)*q;chars+=q
    g=score(rows,pred);a={'groups':g,'macro_pair_accuracy':macro(g),'decision_ce':dc/len(rows),'character_ce':lc/chars,'worst_axis_family_pair_accuracy':min(v['pair_correct']/v['pair_total'] for k,v in g.items() if k.startswith('axis_family:'))}
    if details:a['predictions']=[{'id':r['id'],'prediction':int(p)} for r,p in zip(rows,pred)]
    return a

def main():
    p=argparse.ArgumentParser();p.add_argument('model',nargs='?',default='fresh');p.add_argument('--steps',type=int,required=True);p.add_argument('--output',required=True);args=p.parse_args()
    config=json.loads((HERE/'config.json').read_text());assert args.steps==config['steps'];smoke=config['smoke'];seeds=config['seeds'];batch=16
    t=time.monotonic();b=build();assert validate(b)==json.loads((HERE/'bank-lock.json').read_text());codec=Codec(b['train']); enc={};encmeta={}
    for k in ('train','dev') if smoke else ('train','dev','test'):
        enc[k],encmeta[k]=codec.encode(b[k]);assert encmeta[k]['unknown']==0,(k,encmeta[k])
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    from model import Model,losses,signature
    mx.set_default_device(mx.gpu)
    # A real GPU computation, never fallback to CPU training.
    probe=mx.ones((16,16));mx.eval(probe@probe)
    total=len(seeds)*len(ARMS);rep={'version':'learning-micro-03-v2','state':'running','smoke':smoke,'language_review':'v1 48/48 labels matched; 36/48 unnatural; v2 revised but not independently re-reviewed','config':config,'arms':[dict(name=n,d=d,heads=h,alpha=a) for n,d,h,a in ARMS],'bank_validation':validate(b),'encoding':encmeta,'tokenizer':{'kind':'character train-only Turkish lowercase','tokens':codec.tokens,'context':codec.context},'batch_size':batch,'optimizer':{'name':'AdamW','lr':.001,'weight_decay':.01},'runs':[],'primary':'macro-average of cell, expression form (wrapper), joint pair accuracy; equal axes','final_policy':'no final scoring for smoke; full fixed checkpoint only, after all training','device':str(mx.default_device()),'budget_note':'equal row order and character exposure per seed; FLOPs not equal, no measured FLOPs'}
    save(args.output,rep);pending=[];initial={}
    emit('LAB_ELI5',text='Aynı sözcüklerden farklı anlam çıkarabilmeyi, sıfırdan öğrenen beş model kolunda ölçüyoruz.')
    for seed in seeds:
        schedule=order(len(b['train']),args.steps,batch,seed);oh=order_hash(schedule);seen_chars=int(np.sum(enc['train'][1][schedule]-1));
        for name,d,heads,alpha in ARMS:
            idx=len(rep['runs'])+1;emit('LAB_RUN',index=idx,total=total,arm=name,seed=seed);rt=time.monotonic();mx.random.seed(seed);model=Model(codec.size,codec.context,d,heads);params,init=signature(model)
            key=(seed,d);assert initial.setdefault(key,init)==init,'Same-width initialization differs'
            optimizer=optim.AdamW(learning_rate=.001,weight_decay=.01)
            def objective(m,x,l,y):
                dc,lc=losses(m,x,l,y,alpha>0);return dc+alpha*lc
            grad=nn.value_and_grad(model,objective);history=[];last=None
            def checkpoint(step):
                nonlocal last
                last=evaluate(model,b['dev'],enc['dev'],mx,losses,details=(step==args.steps));g=last['groups'];entry={'step':step,'macro_pair_accuracy':last['macro_pair_accuracy'],'decision_ce':last['decision_ce'],'character_ce':last['character_ce'],'groups':g};history.append(entry)
                q=g['transfer'];emit('LAB_PROGRESS',step=step,steps=args.steps,transfer_correct=q['pair_correct'],transfer_total=q['pair_total'],validation_loss=last['decision_ce'])
            checkpoint(0)
            for step,ids in enumerate(schedule,1):
                x,l,y=map(mx.array,(enc['train'][0][ids],enc['train'][1][ids],enc['train'][2][ids]));value,grads=grad(model,x,l,y);optimizer.update(model,grads);mx.eval(model.parameters(),optimizer.state,value)
                if not np.isfinite(float(value)):raise FloatingPointError('Nonfinite loss')
                if step%config['eval_every']==0 or step==args.steps:checkpoint(step)
            r={'arm':name,'seed':seed,'parameters':params,'alpha':alpha,'initial_hash':init,'order_hash':oh,'examples_seen':args.steps*batch,'character_targets_seen':seen_chars,'history':history,'learning':summary(history),'tests':{'validation':last},'training_seconds':time.monotonic()-rt}
            rep['runs'].append(r);save(args.output,rep);pending.append((model,r)) if not smoke else None
    if not smoke:
        emit('LAB_ELI5',text='Tüm eğitimler bitti. Dondurulmuş final bankası ilk kez puanlanıyor.')
        for model,r in pending:r['final']=evaluate(model,b['test'],enc['test'],mx,losses,details=True)
        rep['aggregate']={}
        for name,_,_,_ in ARMS:
            rs=[r for r in rep['runs'] if r['arm']==name];rep['aggregate'][name]={'seed_macro':[r['final']['macro_pair_accuracy'] for r in rs],'mean_macro':float(np.mean([r['final']['macro_pair_accuracy'] for r in rs])),'axis_pairs':{a:{'correct':sum(r['final']['groups']['axis:'+a]['pair_correct'] for r in rs),'total':sum(r['final']['groups']['axis:'+a]['pair_total'] for r in rs)} for a in AXES}}
    assert len(rep['runs'])==total;rep.update(state='complete',seconds=time.monotonic()-t);save(args.output,rep)
if __name__=='__main__':main()
