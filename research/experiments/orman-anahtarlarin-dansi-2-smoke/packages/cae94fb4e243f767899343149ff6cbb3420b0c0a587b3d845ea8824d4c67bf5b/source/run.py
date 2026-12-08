import argparse,hashlib,json,time,os,tempfile
from pathlib import Path
import numpy as np
from bank import bank,validate,encode,score,solve
HERE=Path(__file__).parent
PRE=1500;DOWN=400;BATCH=32;SEED=42
ARMS=[('Sıfırdan / Serbest',None,False),('Sıfırdan / Donuk',None,True),('Tek kullanım / Donuk','source1',True),('Tek kullanım / Serbest','source1',False),('Çift kullanım / Donuk','source2',True)]
def emit(k,**v):print(k+' '+json.dumps(v,ensure_ascii=False),flush=True)
def save(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);fd,tmp=tempfile.mkstemp(dir=path.parent)
    try:
        with os.fdopen(fd,'w') as f:json.dump(obj,f,ensure_ascii=False,allow_nan=False,separators=(',',':'))
        os.replace(tmp,path)
    finally:
        if os.path.exists(tmp):os.unlink(tmp)

def main():
    p=argparse.ArgumentParser();p.add_argument('model',nargs='?',default='fresh');p.add_argument('--steps',type=int,required=True);p.add_argument('--output',required=True);a=p.parse_args();assert a.steps==PRE+DOWN
    rows=bank();meta=validate(rows);assert meta==json.loads((HERE/'bank-lock.json').read_text());enc={k:encode(v,'target' if k.startswith('target') else 'source') for k,v in rows.items()}
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as opt
    from model import Model,signature
    from mlx.utils import tree_flatten
    mx.set_default_device(mx.gpu)
    rng=np.random.default_rng(SEED);preorder=rng.integers(len(rows['source1_train']),size=(PRE,BATCH));downorder=rng.integers(len(rows['target_train']),size=(DOWN,BATCH))
    def evaluate(m,split):
        pred=[]
        for i in range(0,len(rows[split]),64):
            x,s,t,c,y=map(mx.array,[z[i:i+64] for z in enc[split]]);v=mx.argmax(m(x,s,t,c),axis=-1);mx.eval(v);pred.extend(np.asarray(v).tolist())
        return score(rows[split],pred)
    def loss(m,x,s,t,c,y):return nn.losses.cross_entropy(m(x,s,t,c),y,reduction='mean')
    def fit(m,split,order,callback):
        optimizer=opt.AdamW(learning_rate=.001,weight_decay=.01);grad=nn.value_and_grad(m,loss)
        for step,ids in enumerate(order,1):
            v,g=grad(m,*map(mx.array,[z[ids] for z in enc[split]]));optimizer.update(m,g);mx.eval(m.parameters(),optimizer.state,v)
            if not np.isfinite(float(v)):raise FloatingPointError('nonfinite loss')
            callback(step,float(v))
    started=time.monotonic();report={'state':'running','version':'anahtarlarin-dansi-03-smoke','display_name':'Anahtarların Dansı II — İkinci Şans','device':str(mx.default_device()),'config':{'seed':SEED,'pretrain_steps':PRE,'target_steps':DOWN,'batch':BATCH,'source_gate':.9},'bank_validation':meta,'primary':'Diagnostic smoke: compare cap-1 pretrained frozen vs random frozen on cap-2 target, including rows whose correct answers differ under cap-1. Cap-2 pretrained frozen is same-rule reference; cap-1 pretrained free and scratch free are adaptation references. One seed; no final.', 'old_rule_control': {k:score(rows[k],[solve(r['events'],r['candidates'],1) for r in rows[k]]) for k in ('target_dev','target_long')},'runs':[]};save(a.output,report)
    initial_core=None;initial_target=None
    for idx,(arm,source,frozen) in enumerate(ARMS,1):
        emit('LAB_RUN',index=idx,total=len(ARMS),arm=arm,seed=SEED);emit('LAB_ELI5',text=arm+' — iki kullanımlık yeni dünya.')
        mx.random.seed(SEED);m=Model();n,h=signature(m);core_initial=signature(m.core)[1];assert initial_core in (None,core_initial);initial_core=core_initial
        src=None;gate=None;source_history=[]
        emit('LAB_PROGRESS',step=0 if source else PRE,steps=PRE+DOWN,phase='source' if source else 'target')
        if source:
            def precheck(step,v):
                if step%100==0:
                    d=evaluate(m,source+'_dev');g=d['groups']['all'];source_history.append({'step':step,'macro_pair_accuracy':d['macro_pair_accuracy']});emit('LAB_PROGRESS',step=step,steps=PRE+DOWN,transfer_correct=g['pair_correct'],transfer_total=g['pair_total'],loss=v)
            fit(m,source+'_train',preorder,precheck);src={k:evaluate(m,source+'_'+k) for k in ('train','dev','long')};gate=src['dev']['macro_pair_accuracy']>=.9
        # Reset target adapters and head identically in ALL conditions, without resetting core.
        mx.random.seed(SEED+1000);target=Model();m.adapter=target.adapter;m.head=target.head;del target
        target_init=(signature(m.adapter)[1],signature(m.head)[1]);assert initial_target in (None,target_init);initial_target=target_init
        core_before=signature(m.core)[1]
        if frozen:
            m.core.freeze();train_keys=[k for k,v in tree_flatten(m.trainable_parameters())];assert train_keys and all(not k.startswith('core.') for k in train_keys),train_keys
        history=[]
        def check(step,v=None):
            if step not in (0,10,20,40,80,120,160,250,400):return
            d=evaluate(m,'target_dev');g=d['groups']['all'];history.append({'step':step,'macro_pair_accuracy':d['macro_pair_accuracy'],'groups':d['groups'],'rule_change':d['rule_change']});emit('LAB_PROGRESS',step=PRE+step,steps=PRE+DOWN,transfer_correct=g['pair_correct'],transfer_total=g['pair_total'],**({'loss':v} if v is not None else {}))
        check(0);fit(m,'target_train',downorder,check);core_after=signature(m.core)[1]
        if frozen:assert core_before==core_after,'frozen core changed'
        tests={k:evaluate(m,k) for k in ('target_train','target_dev','target_long')}
        report['runs'].append({'arm':arm,'seed':SEED,'parameters':n,'initial_hash':h,'core_initial_hash':core_initial,'core_before_target':core_before,'core_after_target':core_after,'target_adapter_head_initial_hashes':target_init,'source_steps':PRE if source else 0,'source_rule':source,'source_gate_passed':gate,'source_before':src,'source_history':source_history,'examples_seen':DOWN*BATCH,'order_hash':hashlib.sha256(downorder.tobytes()).hexdigest(),'history':history,'tests':{'validation':tests['target_dev'],'training':tests['target_train'],'long':tests['target_long']}});save(a.output,report)
    report.update(state='complete',seconds=time.monotonic()-started,interpretation_gate='Single seed, diagnostic only. Source mastery is descriptive. Compare rule-change subset and triplets; no universal-transfer claim.');save(a.output,report)
if __name__=='__main__':main()
