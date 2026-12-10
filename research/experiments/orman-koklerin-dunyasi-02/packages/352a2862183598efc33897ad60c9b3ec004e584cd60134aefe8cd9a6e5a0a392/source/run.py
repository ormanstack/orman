import base as b
import argparse, hashlib, json, math, time, traceback, platform
from pathlib import Path
import numpy as np
from ahraz_transformer import initialize, forward, shapes
ID='orman-koklerin-dunyasi-02'; STEPS=600; SEEDS=b.SEEDS

def count(c): return sum(math.prod(s) for s in shapes(c).values())
class Realizer:
    def __init__(self, rows):
        chars=sorted(set(''.join(r['root']+r['reference'] for r in rows)))
        self.tokens=['<PAD>','<BOS>','<SEP>','<END>']+list(b.TAGS)+chars
        self.ids={x:i for i,x in enumerate(self.tokens)};self.end=3
    def prefix(self,root,case):return [1]+[self.ids[c] for c in root]+[self.ids[b.TAGS[case]],2]
    def sequence(self,r,ctx):
        a=self.prefix(r['root'],r['case']); y=[self.ids[c] for c in r['reference']]+[3];s=a+y;n=len(s)-1
        assert n<=ctx
        return s[:-1]+[0]*(ctx-n),s[1:]+[0]*(ctx-n),[0]*(len(a)-1)+[1]*len(y)+[0]*(ctx-n)
    def generate(self,p,c,root,case,xp):
        a=self.prefix(root,case); out=[]
        for _ in range(c['context']-len(a)+1):
            z=np.array(forward(p,xp.array([a],dtype=xp.int32),c,xp)[0,-1]);z[:3]=-np.inf;z[4:10]=-np.inf;k=int(z.argmax())
            if k==3:return dict(text=''.join(out),ended=True)
            out.append(self.tokens[k]);a.append(k)
        return dict(text=''.join(out),ended=False)

def setup():
    tr,te,toks,V=b.setup(); unique=[r for r in tr if r['frame']==0]; rt=Realizer(unique)
    assert len(unique)==36 and len({(r['root'],r['case']) for r in unique})==36
    assert not {(r['root'],r['case']) for r in unique}&{(r['root'],r['case']) for r in te}
    # All evaluation surfaces use training alphabet; do not extend alphabet with exam.
    assert all(ch in rt.ids for r in te for ch in r['reference'])
    rc=dict(vocab=len(rt.tokens),context=24,dim=32,heads=4,layers=1,seed=42,ff=64)
    pc=b.config(V,42);baseline=count(pc)
    # FF width changes 2*2*d parameters per unit, choose nearest total.
    pc['ff']=round((baseline-count(rc)-count({**pc,'ff':0}))/(4*pc['dim']))
    assert pc['ff']>0 and abs(count(pc)+count(rc)-baseline)<=128
    x,y,m=zip(*(rt.sequence(r,rc['context']) for r in unique)); ra=(np.array(x,np.int32),np.array(y,np.int32),np.array(m,np.float32))
    return tr,te,toks[-1],rt,pc,rc,ra

def evaluate(p,pc,t,q,rc,rt,rows,xp):
    cache={};out=[]
    def realize(root,case):
        k=(root,case)
        if k not in cache:cache[k]=rt.generate(q,rc,root,case,xp)
        return cache[k]
    for r in rows:
        plan=b.infer(p,pc,t,r,xp);pair=plan['canonical_pair'];valid=bool(plan['ended'] and pair is not None)
        # b.infer renders the table as a diagnostic only; its string is NEVER input to realizer.
        pred=realize(*pair) if valid else dict(text=None,ended=False)
        gold=realize(r['root'],r['case']); ref=r['reference']
        out.append({**r,'predicted_plan':pair,'plan_exact':bool(plan['canonical_exact']), 'table_text':plan['generated'] if valid else None,'table_exact':bool(plan['exact']), 'gold_plan_realizer':gold,'gold_plan_exact':bool(gold['ended'] and gold['text']==ref),'predicted_plan_realizer':pred,'end_to_end_exact':bool(pred['ended'] and pred['text']==ref)})
    keys=('plan_exact','table_exact','gold_plan_exact','end_to_end_exact')
    def summary(rs):return {'n':len(rs),**{k:sum(r[k] for r in rs) for k in keys}}
    return {**summary(out),'unique_gold_plan':summary([r for r in out if r['frame']==0]),'groups':{g:summary([r for r in out if r['group']==g]) for g in sorted({r['group'] for r in out})},'records':out}

def train(initial,c,arr,n,seed,idx,arm,mx,nn,optim):
    x,y,m=arr; xx,yy,mm=map(mx.array,arr);mx.eval(xx,yy,mm)
    p={k:mx.array(v) for k,v in initial.items()};opt=optim.AdamW(learning_rate=.001,weight_decay=.01,bias_correction=True);rng=np.random.default_rng(seed+10000)
    def loss_fn(p,x,y,m):
        z=forward(p,x,c,mx)[...,:c['active_vocab']] if 'active_vocab' in c else forward(p,x,c,mx)
        return (nn.losses.cross_entropy(z,y,reduction='none')*m).sum()/m.sum()
    step=mx.value_and_grad(loss_fn);curve=[]
    b.emit('LAB_RUN',{'index':idx+1,'total':6,'arm':arm});b.emit('LAB_ELI5',{'text':'Önce hangi kök ve ek gerektiğini, sonra doğru harfleri üretmeyi ayrı ayrı öğreniyoruz.'})
    for s in range(1,n+1):
        ix=mx.array(rng.integers(0,len(x),size=b.BATCH).astype(np.int32));l,g=step(p,xx[ix],yy[ix],mm[ix]);p=opt.apply_gradients(g,p);mx.eval(p,opt.state,l);v=float(l.item());assert np.isfinite(v)
        if s%25==0 or s==n:b.emit('LAB_PROGRESS',{'step':s,'steps':n,'overall_completed':idx*n+s,'overall_planned':6*n,'overall_unit':'güncelleme'})
        if s%100==0 or s==n:curve.append({'step':s,'batch_nll_per_token':v})
    return p,curve

def main(out,quick=False,technical=False):
    start=time.monotonic(); rep=dict(version=ID,state='running',quick=quick,technical=technical,brain_writes=0,tool_calls=0,eligible_for_gate_decision=False,runs=[])
    try:
        tr,te,t,rt,pc,rc,ra=setup();pa=b.arrays(t,tr)
        rep.update(dataset={'train':tr,'holdout':te,'sha256':hashlib.sha256(json.dumps([tr,te],ensure_ascii=False,sort_keys=True).encode()).hexdigest(),'realizer_training_unique_pairs':36},config={'planner':pc,'realizer':rc,'planner_parameters':count(pc),'realizer_parameters':count(rc),'total_parameters':count(pc)+count(rc),'previous_parameters':125486,'seeds':SEEDS,'steps_per_stage':STEPS,'realizer_tokens':rt.tokens,'planner_active_vocab':t.vocab_size()})
        if technical:
            p,q=initialize(pc),initialize(rc)
            for params,c,a in ((p,pc,pa),(q,rc,ra)):
                z=forward(params,a[0][:2],c); assert np.isfinite(z).all();xx=a[0][:2].copy();xx[:,-1]=(xx[:,-1]+1)%c['vocab'];assert np.allclose(z[:,:-1],forward(params,xx,c)[:,:-1]);assert a[2].sum()>0
            assert len(evaluate(p,pc,t,q,rc,rt,te,np)['records'])==24
            # A table-shaped perfect plan cannot turn a deliberately wrong realizer into success.
            from unittest.mock import patch
            with patch.object(b,'infer',side_effect=lambda p,c,t,r,xp:dict(canonical_pair=(r['root'],r['case']),ended=True,canonical_exact=True,generated=r['reference'],exact=True)),patch.object(rt,'generate',return_value=dict(text='?',ended=True)):
                e=evaluate(p,pc,t,q,rc,rt,te,np);assert e['plan_exact']==24 and e['end_to_end_exact']==0 and e['gold_plan_exact']==0
            rep['state']='technical_only';return
        import mlx.core as mx
        import mlx.nn as nn
        import mlx.optimizers as optim
        if platform.system()!='Darwin' or platform.machine()!='arm64' or not mx.metal.is_available():raise RuntimeError('Apple Silicon Metal ve MLX gerekli.')
        mx.set_default_device(mx.gpu);rep['device']=str(mx.default_device());n=2 if quick else STEPS
        for i,seed in enumerate(SEEDS):
            pc={**pc,'seed':seed};rc={**rc,'seed':seed+1}
            p,cp=train(initialize(pc),{**pc,'active_vocab':t.vocab_size()},pa,n,seed,2*i,'Kanonik planlayıcı',mx,nn,optim)
            q,cq=train(initialize(rc),rc,ra,n,seed+1,2*i+1,'Karakter çözücü',mx,nn,optim)
            rep['runs'].append(dict(seed=seed,planner_curve=cp,realizer_curve=cq,train=evaluate(p,pc,t,q,rc,rt,tr,mx),holdout=evaluate(p,pc,t,q,rc,rt,te,mx)))
            Path(out).write_text(json.dumps(rep,ensure_ascii=False,indent=2),encoding='utf-8')
        keys=('plan_exact','table_exact','gold_plan_exact','end_to_end_exact')
        rep['summary']={k:sum(r['holdout'][k] for r in rep['runs']) for k in keys};rep['summary']['dolap']={k:sum(r['holdout']['groups']['unseen_soft_stem'][k] for r in rep['runs']) for k in keys};rep['summary']['n']=72;rep['summary']['dolap']['n']=12
        rep['state']='technical_only' if quick else 'complete'
    except BaseException:
        rep['state']='error';rep['error']=traceback.format_exc();raise
    finally:
        rep['limitations']='Explicit supervised root/case labels; no latent morphology or natural dialogue. Decoder trained separately on 36 distinct surface pairs, no test table in training or generation. Oracle table diagnostic only. Historical baselines not retrained, same split already inspected; not fresh confirmation. Near-matched parameter count, unequal compute and per-module update counts, reduced planner FF width, different loss/architecture. Repeated prompts/seeds are correlated. No model registration or Brain writes.';rep['elapsed_seconds']=time.monotonic()-start;Path(out).write_text(json.dumps(rep,ensure_ascii=False,indent=2),encoding='utf-8')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',nargs='?',default='fresh');p.add_argument('--steps',type=int,default=STEPS);p.add_argument('--output',required=True);p.add_argument('--quick',action='store_true');p.add_argument('--technical',action='store_true');a=p.parse_args();assert a.steps==STEPS;main(a.output,a.quick,a.technical)
