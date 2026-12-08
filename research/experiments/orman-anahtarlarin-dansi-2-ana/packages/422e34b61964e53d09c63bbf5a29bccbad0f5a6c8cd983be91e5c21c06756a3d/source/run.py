import argparse,hashlib,json,time,os,tempfile
from pathlib import Path
import numpy as np
from bank import bank,validate,encode,score,solve
HERE=Path(__file__).parent
PRE=1500;DOWN=400;BATCH=32;SEEDS=(42,137,271,509)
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
    started=time.monotonic()
    report={'state':'running','version':'anahtarlarin-dansi-03-ana','display_name':'Anahtarların Dansı II — İkinci Şans / Ana araştırma','device':str(mx.default_device()),'config':{'seeds':SEEDS,'pretrain_steps':PRE,'target_steps':DOWN,'batch':BATCH,'actual_optimizer_steps':len(SEEDS)*(2*PRE+len(ARMS)*DOWN),'source_gate':.9},'bank_validation':meta,'primary':'Paired seed effects on fresh target_final rule-change exact accuracy: cap1 frozen vs random frozen; also vs scratch free and same-rule frozen. Complete triplets and stable subset secondary. Same cap1 weights cloned for frozen/free; source retention measured with original adapter/head. No source mastery exclusion.','old_rule_control':{k:score(rows[k],[solve(r['events'],r['candidates'],1) for r in rows[k]]) for k in ('target_dev','target_long','target_final','target_final_long')},'runs':[]}
    save(a.output,report)
    idx=0
    for seed in SEEDS:
        rng=np.random.default_rng(seed)
        preorder=rng.integers(len(rows['source1_train']),size=(PRE,BATCH))
        downorder=rng.integers(len(rows['target_train']),size=(DOWN,BATCH))
        initial_core=None;initial_target=None;cache={};paired_core=None
        for arm,source,frozen in ARMS:
            idx+=1
            emit('LAB_RUN',index=idx,total=len(ARMS)*len(SEEDS),arm=arm,seed=seed)
            emit('LAB_ELI5',text=arm+' — değişen kuralı öğreniyor; eski kuralın geçersiz olduğu sorular ayrı ölçülüyor.')
            mx.random.seed(seed);m=Model();n,h=signature(m);core_initial=signature(m.core)[1]
            assert initial_core in (None,core_initial);initial_core=core_initial
            src=None;gate=None;source_history=[];trained_here=0
            emit('LAB_PROGRESS',step=0 if source and source not in cache else PRE,steps=PRE+DOWN,phase='source' if source and source not in cache else 'target')
            if source:
                if source in cache:
                    weights,src,source_history,expected=cache[source]
                    m.load_weights([(k,mx.array(v)) for k,v in weights],strict=True)
                    assert signature(m)[1]==expected,'source clone mismatch'
                else:
                    def precheck(step,v):
                        if step%100==0:
                            d=evaluate(m,source+'_dev');g=d['groups']['all'];source_history.append({'step':step,'macro_pair_accuracy':d['macro_pair_accuracy']});emit('LAB_PROGRESS',step=step,steps=PRE+DOWN,phase='source',loss=v,transfer_correct=g['pair_correct'],transfer_total=g['pair_total'])
                    fit(m,source+'_train',preorder,precheck);trained_here=PRE
                    src={k:evaluate(m,source+'_'+k) for k in ('train','dev','long','final','final_long')}
                    # Deep host copies; never retain mutable training arrays for the paired condition.
                    cache[source]=([(k,np.array(v,copy=True)) for k,v in tree_flatten(m.parameters())],src,source_history,signature(m)[1])
                gate=src['dev']['macro_pair_accuracy']>=.9
            old_adapter=m.adapter;old_head=m.head
            mx.random.seed(seed+1000);target=Model();m.adapter=target.adapter;m.head=target.head;del target
            target_init=(signature(m.adapter)[1],signature(m.head)[1]);assert initial_target in (None,target_init);initial_target=target_init
            core_before=signature(m.core)[1]
            if source=='source1':
                assert paired_core in (None,core_before),'cap1 pair not identical'
                paired_core=core_before
            if frozen:
                m.core.freeze();train_keys=[k for k,v in tree_flatten(m.trainable_parameters())];assert train_keys and all(not k.startswith('core.') for k in train_keys),train_keys
            history=[]
            def check(step,v=None):
                if step not in (0,10,20,40,80,120,160,250,400):return
                d=evaluate(m,'target_dev');g=d['groups']['all'];history.append({'step':step,'macro_pair_accuracy':d['macro_pair_accuracy'],'groups':d['groups'],'rule_change':d['rule_change'],'rule_stable':d['rule_stable']});emit('LAB_PROGRESS',step=PRE+step,steps=PRE+DOWN,phase='target',transfer_correct=g['pair_correct'],transfer_total=g['pair_total'],**({'loss':v} if v is not None else {}))
            check(0);fit(m,'target_train',downorder,check);core_after=signature(m.core)[1]
            if frozen:assert core_before==core_after,'frozen core changed'
            tests={k:evaluate(m,'target_'+k) for k in ('train','dev','long','final','final_long')}
            retention=None
            if source:
                m.adapter=old_adapter;m.head=old_head
                retention={k:evaluate(m,source+'_'+k) for k in ('dev','final','final_long')}
                if frozen:
                    assert all(retention[k]['predictions']==src[k]['predictions'] for k in retention),'frozen source predictions changed'
            report['runs'].append({'arm':arm,'seed':seed,'parameters':n,'initial_hash':h,'core_initial_hash':core_initial,'core_before_target':core_before,'core_after_target':core_after,'target_adapter_head_initial_hashes':target_init,'source_steps':PRE if source else 0,'actual_source_steps':trained_here,'source_rule':source,'source_gate_passed':gate,'source_before':src,'source_after':retention,'source_history':source_history,'source_order_hash':hashlib.sha256(preorder.tobytes()).hexdigest() if source else None,'examples_seen':DOWN*BATCH,'order_hash':hashlib.sha256(downorder.tobytes()).hexdigest(),'history':history,'tests':{'validation':tests['dev'],'training':tests['train'],'long':tests['long'],'final':tests['final'],'final_long':tests['final_long']}});save(a.output,report)
    pairs=[]
    for seed in SEEDS:
        rr={r['arm']:r for r in report['runs'] if r['seed']==seed}
        a1=rr['Tek kullanım / Donuk']['tests']['final']
        for arm in ('Sıfırdan / Donuk','Sıfırdan / Serbest','Tek kullanım / Serbest','Çift kullanım / Donuk'):
            b=rr[arm]['tests']['final']
            pairs.append({'seed':seed,'comparison':arm,'triplet_difference':a1['macro_pair_accuracy']-b['macro_pair_accuracy'],'rule_change_exact_difference':a1['rule_change']['exact']/a1['rule_change']['total']-b['rule_change']['exact']/b['rule_change']['total']})
    report.update(state='complete',seconds=time.monotonic()-started,paired_differences=pairs,interpretation='Compare paired seed effects on fresh finals; no automatic claim of new-rule reasoning. Retention with old adapter/head tests separate routed tasks, not autonomous rule selection.');save(a.output,report)
if __name__=='__main__':main()
