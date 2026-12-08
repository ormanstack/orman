import argparse,json,time,os,tempfile,hashlib
from pathlib import Path
import numpy as np
from fixtures import build,validate
from data import Codec,order,order_hash
from metrics import score,shortcut,AXES
HERE=Path(__file__).resolve().parent
ARMS=(('Soldan sağa',False),('İki yönlü',True))

def emit(k,**p):print(k+' '+json.dumps(p,ensure_ascii=False),flush=True)
def save(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(dir=path.parent,prefix='.lego-')
    try:
        with os.fdopen(fd,'w',encoding='utf-8') as f:json.dump(obj,f,ensure_ascii=False,allow_nan=False)
        os.replace(tmp,path)
    finally:
        if os.path.exists(tmp):os.unlink(tmp)

def encode(codec,rows):
    (x,l,_),meta=codec.encode(rows);assert meta['unknown']==0
    return (x,l,np.asarray([r['roles'] for r in rows],dtype=np.int32)),meta

def evaluate(model,rows,encoded,mx,bidir,details=False):
    x,l,y=encoded;pred=[];cost=0.
    import mlx.nn as nn
    for start in range(0,len(rows),64):
        xx,ll,yy=map(mx.array,(x[start:start+64],l[start:start+64],y[start:start+64]));z=model(xx,ll,bidir);p=mx.argmax(z,axis=-1);ce=nn.losses.cross_entropy(z.reshape(-1,4),yy.reshape(-1),reduction='mean');mx.eval(p,ce);pred.extend(np.asarray(p).tolist());cost+=float(ce)*len(yy)
    result=score(rows,pred);result['decision_ce']=cost/len(rows)
    if details:result['predictions']=[{'id':r['id'],'roles':p} for r,p in zip(rows,pred)]
    return result

def main():
    p=argparse.ArgumentParser();p.add_argument('model',nargs='?',default='fresh');p.add_argument('--steps',type=int,required=True);p.add_argument('--output',required=True);args=p.parse_args()
    cfg=json.loads((HERE/'config.json').read_text());assert args.steps==cfg['steps'];batch=32;seeds=cfg['seeds'];checks=cfg['checkpoints'];assert checks[0]==0 and checks[-1]==args.steps
    b=build();meta=validate(b);assert meta==json.loads((HERE/'bank-lock.json').read_text());codec=Codec(b['train'],context=80);enc={};encoding={}
    for k in ('train','dev','test'):enc[k],encoding[k]=encode(codec,b[k])
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    from model import Model,losses,signature
    mx.set_default_device(mx.gpu);mx.eval(mx.ones((16,16))@mx.ones((16,16)))
    # A real forward/backward/update preflight, with separate seed and throwaway weights.
    for _,bi in ARMS:
        mx.random.seed(999);m=Model(codec.size,codec.context,64,4);x,l,y=map(mx.array,[a[:4] for a in enc['train']]);opt=optim.AdamW(learning_rate=.001,weight_decay=.01)
        def objective(m,x,l,y):return losses(m,x,l,y,bi)
        v,g=nn.value_and_grad(m,objective)(m,x,l,y);opt.update(m,g);mx.eval(m.parameters(),opt.state,v);assert np.isfinite(float(v))
    del m,opt,g,v
    total=len(seeds)*len(ARMS);t=time.monotonic();rep={'version':'lego-binding-01','display_name':'Lego Çalıştayı','state':'running','config':cfg,'device':str(mx.default_device()),'bank_validation':meta,'encoding':encoding,'tokenizer':{'kind':'character train-only','tokens':codec.tokens,'context':codec.context},'batch_size':batch,'optimizer':{'name':'AdamW','lr':.001,'weight_decay':.01},'arms':[{'name':n,'bidirectional':bi} for n,bi in ARMS],'primary':'mean of three axis pair exact scores; all four roles correct in both sentences','role_names':['renk','nesne','kaynak','hedef'],'language_review':'synthetic Turkish; not independently reviewed','baseline_dev':{'oracle_first':shortcut(b['dev'],True),'oracle_last':shortcut(b['dev'],False)},'final_policy':'fixed terminal checkpoint; no test-driven selection or adaptive changes; final hidden from dashboard until all runs finish','runs':[]}
    save(args.output,rep);initial={};finals=[]
    for seed in seeds:
        schedule=order(len(b['train']),args.steps,batch,seed);oh=order_hash(schedule)
        for name,bi in ARMS:
            emit('LAB_RUN',index=len(rep['runs'])+1,total=total,arm=name,seed=seed);emit('LAB_ELI5',text='Renk, nesne, başlangıç ve hedefi birlikte buluyoruz.');rt=time.monotonic();mx.random.seed(seed);m=Model(codec.size,codec.context,64,4);params,init=signature(m);assert initial.setdefault(seed,init)==init
            opt=optim.AdamW(learning_rate=.001,weight_decay=.01)
            def objective(m,x,l,y):return losses(m,x,l,y,bi)
            grad=nn.value_and_grad(m,objective);history=[]
            def checkpoint(step):
                dev=evaluate(m,b['dev'],enc['dev'],mx,bi,step==args.steps);train=evaluate(m,b['train'],enc['train'],mx,bi,False);history.append({'step':step,'macro_pair_accuracy':dev['macro_pair_accuracy'],'decision_ce':dev['decision_ce'],'groups':dev['groups'],'train_groups':train['groups']});q=dev['groups']['all'];emit('LAB_PROGRESS',step=step,steps=args.steps,transfer_correct=q['pair_correct'],transfer_total=q['pair_total'],validation_loss=dev['decision_ce']);emit('LAB_ELI5',text=f"Yeni karşıt çiftler: {q['pair_correct']}/{q['pair_total']}; üç aktarım türü ortalaması %{100*dev['macro_pair_accuracy']:.1f}.");return dev,train
            last,tr=checkpoint(0)
            for step,ids in enumerate(schedule,1):
                x,l,y=map(mx.array,[a[ids] for a in enc['train']]);v,g=grad(m,x,l,y);opt.update(m,g);mx.eval(m.parameters(),opt.state,v)
                if not np.isfinite(float(v)):raise FloatingPointError('Nonfinite loss')
                if step in checks:last,tr=checkpoint(step)
            # No final scores exposed to the controller until every predetermined run completes.
            finals.append(evaluate(m,b['test'],enc['test'],mx,bi,True))
            rep['runs'].append({'arm':name,'seed':seed,'parameters':params,'initial_hash':init,'order_hash':oh,'examples_seen':args.steps*batch,'history':history,'tests':{'validation':last,'training':tr},'training_seconds':time.monotonic()-rt});save(args.output,rep)
    assert len(rep['runs'])==total
    for r,f in zip(rep['runs'],finals):r['final']=f
    rep['aggregate']={}
    for name,_ in ARMS:
        rs=[r for r in rep['runs'] if r['arm']==name];rep['aggregate'][name]={'dev_curve':[{'step':s,'macro':float(np.mean([r['history'][i]['macro_pair_accuracy'] for r in rs]))} for i,s in enumerate(checks)],'final_macro':float(np.mean([r['final']['macro_pair_accuracy'] for r in rs])),'final_axes':{a:{'correct':sum(r['final']['groups']['axis:'+a]['pair_correct'] for r in rs),'total':sum(r['final']['groups']['axis:'+a]['pair_total'] for r in rs)} for a in AXES}}
    rep.update(state='complete',seconds=time.monotonic()-t);save(args.output,rep)
if __name__=='__main__':main()
