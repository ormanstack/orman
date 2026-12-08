import argparse,hashlib,json,time,os,tempfile
from pathlib import Path
import numpy as np
from bank import bank,validate,encode,score
HERE=Path(__file__).parent
DOWN=400; MAX_PRE=3000; BATCH=32; SEEDS=(42,137,271,509)
ARMS=[('Sıfırdan / Serbest',0,False),('Sıfırdan / Donuk',0,True),('400 adım / Donuk',400,True),('1500 adım / Donuk',1500,True),('3000 adım / Donuk',3000,True)]
CHECKS=(0,10,20,40,80,120,160,250,400)
def emit(k,**v):print(k+' '+json.dumps(v,ensure_ascii=False),flush=True)
def save(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);fd,tmp=tempfile.mkstemp(dir=path.parent)
    try:
        with os.fdopen(fd,'w') as f:json.dump(obj,f,ensure_ascii=False,allow_nan=False,separators=(',',':'))
        os.replace(tmp,path)
    finally:
        if os.path.exists(tmp):os.unlink(tmp)

def main():
    p=argparse.ArgumentParser();p.add_argument('model',nargs='?',default='fresh');p.add_argument('--steps',type=int,required=True);p.add_argument('--output',required=True);a=p.parse_args();assert a.steps==MAX_PRE+DOWN
    rows=bank();meta=validate(rows);assert meta==json.loads((HERE/'bank-lock.json').read_text());enc={k:encode(v,k.split('_')[0]) for k,v in rows.items()}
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
    started=time.monotonic();report={'state':'running','version':'anahtarlarin-dansi-02-ana','display_name':'Anahtarların Dansı — Sembol Köprüsü / Ana araştırma','device':str(mx.default_device()),'config':{'seeds':SEEDS,'pretrain_steps':[0,400,1500,3000],'target_steps':DOWN,'batch':BATCH,'source_reference_threshold':.9,'actual_optimizer_steps':len(SEEDS)*(sum(x[1] for x in ARMS)+len(ARMS)*DOWN),'progress_slots_per_run':MAX_PRE+DOWN},'bank_validation':meta,'primary':'Paired seed difference: 3000-step frozen pretrained minus frozen random on fresh target_final complete triplets after 400 target steps. 400 and 1500 dose comparisons, source proficiency, single accuracy, dev curves and long sequences secondary. Same rules, symbol relabeling only. No source mastery exclusion; 90% descriptive threshold. New final not used for optimization or selection.','runs':[]};save(a.output,report)
    idx=0
    for seed in SEEDS:
        rng=np.random.default_rng(seed);preorder=rng.integers(len(rows['source_train']),size=(MAX_PRE,BATCH));downorder=rng.integers(len(rows['target_train']),size=(DOWN,BATCH))
        initial_core=None;initial_target=None;prefix_hashes={}
        for arm,pre,frozen in ARMS:
            idx+=1;emit('LAB_RUN',index=idx,total=len(ARMS)*len(SEEDS),arm=arm,seed=seed);emit('LAB_ELI5',text=arm+' — aynı yeni dersleri alan öğrenciler; ön eğitim miktarı değişiyor.')
            mx.random.seed(seed);m=Model();n,h=signature(m);core_initial=signature(m.core)[1];assert initial_core in (None,core_initial);initial_core=core_initial
            src=None;gate=None;source_history=[]
            # Common dashboard budget; unused pretraining slots are skipped, not trained.
            emit('LAB_PROGRESS',step=MAX_PRE-pre,steps=MAX_PRE+DOWN,phase='source' if pre else 'target',actual_pre_steps=0)
            if pre:
                def precheck(step,v):
                    if step%100==0 or step==pre:
                        emit('LAB_PROGRESS',step=MAX_PRE-pre+step,steps=MAX_PRE+DOWN,phase='source',actual_pre_steps=step,loss=v)
                    if step in (100,200,400,750,1000,1500,2000,2500,3000) or step==pre:
                        d=evaluate(m,'source_dev');source_history.append({'step':step,'macro_pair_accuracy':d['macro_pair_accuracy'],'groups':d['groups']})
                        core_hash=signature(m.core)[1];source_history[-1]['core_hash']=core_hash;source_history[-1]['matches_previous_prefix']=prefix_hashes.get(step,core_hash)==core_hash;prefix_hashes[step]=core_hash
                fit(m,'source_train',preorder[:pre],precheck);src={k:evaluate(m,k) for k in ('source_train','source_dev','source_long','source_final')};gate=src['source_dev']['macro_pair_accuracy']>=.9
            mx.random.seed(seed+1000);target=Model();m.adapter=target.adapter;m.head=target.head;del target
            target_init=(signature(m.adapter)[1],signature(m.head)[1]);assert initial_target in (None,target_init);initial_target=target_init
            core_before=signature(m.core)[1]
            if frozen:
                m.core.freeze();train_keys=[k for k,v in tree_flatten(m.trainable_parameters())];assert train_keys and all(not k.startswith('core.') for k in train_keys),train_keys
            history=[]
            def check(step,v=None):
                if step not in CHECKS:
                    if step%50==0:emit('LAB_PROGRESS',step=MAX_PRE+step,steps=MAX_PRE+DOWN,phase='target',actual_target_steps=step,loss=v)
                    return
                d=evaluate(m,'target_dev');g=d['groups']['all'];history.append({'step':step,'macro_pair_accuracy':d['macro_pair_accuracy'],'groups':d['groups']});emit('LAB_PROGRESS',step=MAX_PRE+step,steps=MAX_PRE+DOWN,phase='target',actual_target_steps=step,transfer_correct=g['pair_correct'],transfer_total=g['pair_total'],**({'loss':v} if v is not None else {}))
            check(0);fit(m,'target_train',downorder,check);core_after=signature(m.core)[1]
            if frozen:assert core_before==core_after,'frozen core changed'
            tests={k:evaluate(m,k) for k in ('target_train','target_dev','target_long','target_final','target_final_long')}
            report['runs'].append({'arm':arm,'seed':seed,'parameters':n,'initial_hash':h,'core_initial_hash':core_initial,'core_before_target':core_before,'core_after_target':core_after,'target_adapter_head_initial_hashes':target_init,'source_steps':pre,'source_gate_passed':gate,'source_before':src,'source_history':source_history,'source_order_hash':hashlib.sha256(preorder[:pre].tobytes()).hexdigest(),'examples_seen':DOWN*BATCH,'order_hash':hashlib.sha256(downorder.tobytes()).hexdigest(),'history':history,'tests':{'validation':tests['target_dev'],'training':tests['target_train'],'long':tests['target_long'],'final':tests['target_final'],'final_long':tests['target_final_long']}});save(a.output,report)
    pairs=[]
    for seed in SEEDS:
        rr={r['source_steps']:r for r in report['runs'] if r['seed']==seed and r['arm'].endswith('Donuk')}
        base=rr[0]['tests']['final']['macro_pair_accuracy']
        for pre in (400,1500,3000):
            r=rr[pre];pairs.append({'seed':seed,'pretrain_steps':pre,'source_dev':r['source_before']['source_dev']['macro_pair_accuracy'],'source_final':r['source_before']['source_final']['macro_pair_accuracy'],'target_final':r['tests']['final']['macro_pair_accuracy'],'random_frozen_final':base,'difference':r['tests']['final']['macro_pair_accuracy']-base})
    report.update(state='complete',seconds=time.monotonic()-started,paired_differences=pairs,interpretation='Compare matched seeds and report individual effects, means and source proficiency; no automatic claim of universal transfer. Identical transition rules, new codebook and examples only.');save(a.output,report)
if __name__=='__main__':main()
