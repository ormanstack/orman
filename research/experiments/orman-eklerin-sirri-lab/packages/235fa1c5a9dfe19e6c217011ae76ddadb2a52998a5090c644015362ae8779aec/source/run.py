import argparse,json,time,os,tempfile,hashlib,collections,itertools
from pathlib import Path
import numpy as np
from bank import build,validate,AXES
from codec import Codec,schedule,hash_order
from metrics import score,suffix_baseline
HERE=Path(__file__).resolve().parent
REPS={'character':'Harf','bpe':'BPE'}
MODES={'global_abs':'Cümle / Genel konum','global_rel':'Cümle / Kelime içi konum','local_abs':'Kelime / Genel konum','local_rel':'Kelime / Kelime içi konum'}
ARMS=list(itertools.product(REPS,MODES))
def name(rep,mode):return REPS[rep]+' / '+MODES[mode]
def emit(k,**p):print(k+' '+json.dumps(p,ensure_ascii=False),flush=True)
def save(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);fd,tmp=tempfile.mkstemp(dir=path.parent,prefix='.gece-')
    try:
        with os.fdopen(fd,'w',encoding='utf-8') as f:json.dump(obj,f,ensure_ascii=False,allow_nan=False,separators=(',',':'))
        os.replace(tmp,path)
    finally:
        if os.path.exists(tmp):os.unlink(tmp)
def evaluate(model,rows,encoded,mx,shared,details=False):
    import mlx.nn as nn
    x,l,y=encoded;pred=[];cost=0.
    for start in range(0,len(rows),128):
        xx,ll,yy=map(mx.array,(x[start:start+128],l[start:start+128],y[start:start+128]));z=model(xx,ll,shared);p=mx.argmax(z,axis=-1);ce=nn.losses.cross_entropy(z.reshape(-1,3),yy.reshape(-1),reduction='mean');mx.eval(p,ce);pred.extend(np.asarray(p).tolist());cost+=float(ce)*len(yy)
    result=score(rows,pred);result['decision_ce']=cost/len(rows)
    if details:result['predictions']=pred
    return result
def main():
    p=argparse.ArgumentParser();p.add_argument('model',nargs='?',default='fresh');p.add_argument('--steps',type=int,required=True);p.add_argument('--output',required=True);args=p.parse_args();cfg=json.loads((HERE/'config.json').read_text());assert args.steps==cfg['steps'];batch=32;seeds=cfg['seeds'];checks=cfg['checkpoints'];assert checks[0]==0 and checks[-1]==args.steps
    b=build();meta=validate(b);assert meta==json.loads((HERE/'bank-lock.json').read_text());codec=Codec(b['train']);enc={};encoding={}
    for kind in REPS:
        enc[kind]={};encoding[kind]={}
        for k in b:
            enc[kind][k],encoding[kind][k]=codec.encode(b[k],kind);assert encoding[kind][k]['unknown']==0
    base=suffix_baseline(b['train'],b['dev']);print('Train-only suffix baseline dev:',base['macro_pair_accuracy'],flush=True)
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    from model import Model,losses,signature
    mx.set_default_device(mx.gpu);mx.eval(mx.ones((16,16))@mx.ones((16,16)))
    for kind in REPS:
        for sh in MODES:
            mx.random.seed(999);m=Model(codec.size,codec.context,64,4,codec.tokens[' ']);x,l,y=map(mx.array,[a[:4] for a in enc[kind]['train']]);opt=optim.AdamW(learning_rate=.001,weight_decay=.01)
            def objective(m,x,l,y):return losses(m,x,l,y,sh)
            v,g=nn.value_and_grad(m,objective)(m,x,l,y);opt.update(m,g);mx.eval(m.parameters(),opt.state,v);assert np.isfinite(float(v))
    # Local relative branch must be invariant to moving the same word to another mention position.
    # The target prediction head indexes mention positions; compare corresponding columns.
    row=b['train'][0]; perm=[2,0,1]; moved=dict(row,text=' '.join([row['words'][i] for i in perm]+[row['verb']])+'.')
    for kind in REPS:
        (xx,ll,_),_=codec.encode([row,moved],kind);pred=m(mx.array(xx),mx.array(ll),'local_rel');mx.eval(pred);arr=np.asarray(pred);assert np.allclose(arr[0][:,perm],arr[1],atol=2e-5,rtol=2e-5),'Local relative position invariance failed'
    del m,opt,g,v
    total=len(seeds)*len(ARMS);t=time.monotonic();rep={'version':'eklerin-sirri-01','display_name':'Eklerin Sırrı — Yerini Unut','state':'running','config':cfg,'device':str(mx.default_device()),'bank_validation':meta,'encoding':encoding,'tokenizer':{'kind':'common allocated vocabulary; BPE train-only; raw text only','tokens':codec.tokens,'merges':codec.merges,'context':codec.context},'batch_size':batch,'optimizer':{'name':'AdamW','lr':.001,'weight_decay':.01},'arms':[{'name':name(k,s),'representation':k,'mode':s,'privileged':False} for k,s in ARMS],'primary':'equal mean of five axis pair exact scores; all three roles correct in both sentences','role_names':['kim','kimi','kime'],'language_review':'new bank not independently reviewed; artificial root identities are synthetic; fixed narrow case-role mapping','baseline_dev':base,'final_policy':'fixed terminal checkpoint; all arms predefined; no adaptive changes; test hidden until all runs complete','runs':[]}
    save(args.output,rep);initial={};finals=[]
    emit('LAB_ELI5',text='Yeni kelimelerde eklerin işlevini öğrenirken cümledeki konumun etkisini araştırıyoruz.')
    for seed in seeds:
        order=schedule(b['train'],args.steps,batch,seed,False)
        # Rotate a fixed arm order per seed to reduce thermal/time confounding.
        arms=ARMS[(seed%len(ARMS)):]+ARMS[:seed%len(ARMS)]
        for kind,sh in arms:
            arm=name(kind,sh);emit('LAB_RUN',index=len(rep['runs'])+1,total=total,arm=arm,seed=seed);emit('LAB_ELI5',text=arm+' yöntemiyle aynı dersler gösteriliyor.');rt=time.monotonic();mx.random.seed(seed);m=Model(codec.size,codec.context,64,4,codec.tokens[' ']);params,init=signature(m);assert initial.setdefault(seed,init)==init
            opt=optim.AdamW(learning_rate=.001,weight_decay=.01)
            def objective(m,x,l,y):return losses(m,x,l,y,sh)
            grad=nn.value_and_grad(m,objective);history=[];oh=hash_order(order);dose_hash=hash_order(np.bincount(order.ravel(),minlength=len(b['train'])));tokens_seen=int(enc[kind]['train'][1][order].sum())
            def checkpoint(step):
                dev=evaluate(m,b['dev'],enc[kind]['dev'],mx,sh);train=evaluate(m,b['train'],enc[kind]['train'],mx,sh);history.append({'step':step,'macro_pair_accuracy':dev['macro_pair_accuracy'],'decision_ce':dev['decision_ce'],'groups':dev['groups'],'train_groups':train['groups']});q=dev['groups']['all'];emit('LAB_PROGRESS',step=step,steps=args.steps,transfer_correct=q['pair_correct'],transfer_total=q['pair_total'],validation_loss=dev['decision_ce']);return dev,train
            last,tr=checkpoint(0)
            for step,ids in enumerate(order,1):
                x,l,y=map(mx.array,[a[ids] for a in enc[kind]['train']]);v,g=grad(m,x,l,y);opt.update(m,g);mx.eval(m.parameters(),opt.state,v)
                if not np.isfinite(float(v)):raise FloatingPointError('Nonfinite loss')
                if step in checks:last,tr=checkpoint(step)
                elif step%100==0:emit('LAB_PROGRESS',step=step,steps=args.steps,loss=float(v))
            emit('LAB_ELI5',text='Ders bitti; yeni sorular ölçülüyor.')
            finals.append(evaluate(m,b['test'],enc[kind]['test'],mx,sh,True))
            rep['runs'].append({'arm':arm,'representation':kind,'mode':sh,'seed':seed,'parameters':params,'initial_hash':init,'order_hash':oh,'dose_hash':dose_hash,'examples_seen':args.steps*batch,'nonpadding_tokens_seen':tokens_seen,'history':history,'tests':{'validation':last,'training':tr},'training_seconds':time.monotonic()-rt});save(args.output,rep)
            del m,opt,grad,g,v
    assert len(rep['runs'])==total
    for r,f in zip(rep['runs'],finals):r['final']=f
    rep['aggregate']={}
    for kind,sh in ARMS:
        arm=name(kind,sh);rs=[r for r in rep['runs'] if r['arm']==arm];rep['aggregate'][arm]={'dev_curve':[{'step':s,'macro':float(np.mean([r['history'][i]['macro_pair_accuracy'] for r in rs]))} for i,s in enumerate(checks)],'final_macro':float(np.mean([r['final']['macro_pair_accuracy'] for r in rs])),'final_seed_scores':[r['final']['macro_pair_accuracy'] for r in rs],'final_axes':{a:{'correct':sum(r['final']['groups']['axis:'+a]['pair_correct'] for r in rs),'total':sum(r['final']['groups']['axis:'+a]['pair_total'] for r in rs)} for a in AXES}}
    rep['baseline_final']=suffix_baseline(b['train'],b['test']);rep.update(state='complete',seconds=time.monotonic()-t);save(args.output,rep)
if __name__=='__main__':main()
