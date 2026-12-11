"""Orman API 1. Isolated inflection experiment, no network/database access."""
import base as b
import argparse, hashlib, json, math, platform, time, traceback
from pathlib import Path
from collections import Counter
import numpy as np
from tokenizer import CharacterTokenizer, BPETokenizer
from ahraz_transformer import initialize, forward, shapes
ID='orman-kurallar-ve-istisnalar-01'; STEPS=600; SEEDS=b.SEEDS; TOTAL=12
ARMS=('character','bpe','hierarchical')

def count(c):return sum(math.prod(s) for s in shapes(c).values())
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
        a=self.prefix(root,case);out=[]
        for _ in range(c['context']-len(a)+1):
            z=np.array(forward(p,xp.array([a],dtype=xp.int32),c,xp)[0,-1]);z[:3]=-np.inf;z[4:4+len(b.TAGS)]=-np.inf;k=int(z.argmax())
            if k==3:return dict(text=''.join(out),ended=True)
            out.append(self.tokens[k]);a.append(k)
        return dict(text=''.join(out),ended=False)

def setup():
    tr,te=b.rows(); unique=[r for r in tr if r['frame']==0];tc={(r['root'],r['case']) for r in tr};ec={(r['root'],r['case']) for r in te}
    assert len(tc)==52 and len(ec)==48 and not tc&ec and len(tr)==104 and len(te)==96
    assert not {r['prompt'] for r in tr}&{r['prompt'] for r in te}
    assert not {r['reference'] for r in tr}&{r['reference'] for r in te}
    assert Counter(r['group'] for r in te if r['frame']==0)=={'regular':24,'exception':8,'bare_only':16}
    assert all((r,0) in tc for r in b.FORMS)
    toks=[CharacterTokenizer(),BPETokenizer.fit([s for r in tr for s in (r['prompt'],r['reference'])]),b.Oracle(tr,True)]
    rt=Realizer(unique); assert all(ch in rt.ids for r in te for ch in r['reference'])
    V=max(t.vocab_size() for t in toks);fc=b.config(V,42);rc=dict(vocab=len(rt.tokens),context=32,dim=32,heads=4,layers=1,seed=42,ff=64);pc=dict(fc)
    pc['ff']=round((count(fc)-count(rc)-count({**pc,'ff':0}))/(4*pc['dim']))
    assert pc['ff']>0 and abs(count(pc)+count(rc)-count(fc))<=128
    for t in toks:
        for r in tr+te:
            b.seq(t,r)
            if not isinstance(t,b.Oracle):assert t.decode(t.encode(r['reference']))==r['reference']
    ra=tuple(np.array(x,dtype=d) for x,d in zip(zip(*(rt.sequence(r,rc['context']) for r in unique)),(np.int32,np.int32,np.float32)))
    return tr,te,toks,rt,fc,pc,rc,ra

def train(c,a,v,n,seed,idx,label,mx,nn,optim):
    x,y,m=a;xx,yy,mm=map(mx.array,a);p={k:mx.array(v) for k,v in initialize(c).items()};opt=optim.AdamW(learning_rate=.001,weight_decay=.01,bias_correction=True);rng=np.random.default_rng(seed+10000)
    def loss(p,x,y,m):return (nn.losses.cross_entropy(forward(p,x,c,mx)[...,:v],y,reduction='none')*m).sum()/m.sum()
    step=mx.value_and_grad(loss);curve=[]
    b.emit('LAB_RUN',{'index':idx+1,'total':TOTAL,'arm':label});b.emit('LAB_ELI5',{'text':'Yeni çekimleri ve daha önce öğrenilen istisnaları ayrı ayrı ölçüyoruz.'})
    for s in range(1,n+1):
        ix=mx.array(rng.integers(0,len(x),size=b.BATCH).astype(np.int32));l,g=step(p,xx[ix],yy[ix],mm[ix]);p=opt.apply_gradients(g,p);mx.eval(p,opt.state,l);val=float(l.item());assert math.isfinite(val)
        if s%25==0 or s==n:b.emit('LAB_PROGRESS',{'step':s,'steps':n,'overall_completed':idx*n+s,'overall_planned':TOTAL*n,'overall_unit':'güncelleme'})
        if s%100==0 or s==n:curve.append({'step':s,'batch_nll_per_token':val})
    return p,curve

def generate(p,c,t,r,xp):
    a=b.prefix(t,r);out=[];ended=False
    for _ in range(min(32,c['context']-len(a)+1)):
        z=np.array(forward(p,xp.array([a],dtype=xp.int32),c,xp)[0,-1,:t.vocab_size()]);z[:3]=-np.inf;k=int(z.argmax())
        if k==t.end:ended=True;break
        out.append(k);a.append(k)
    if isinstance(t,b.Oracle):
        tokens=[t.tokens[k] for k in out];pair=None
        if ended and len(tokens)==2 and tokens[0] in b.FORMS and tokens[1] in b.TAGS:pair=(tokens[0],b.TAGS.index(tokens[1]))
        return pair,ended
    return t.decode(out),ended

def evaluate(p,c,t,rows,xp,q=None,rc=None,rt=None):
    cache={};records=[]
    def realize(pair):
        if pair is None:return {'text':None,'ended':False}
        if pair not in cache:cache[pair]=rt.generate(q,rc,*pair,xp)
        return cache[pair]
    for r in rows:
        result,ended=generate(p,c,t,r,xp);record=dict(r)
        if q is None:record.update(generated=result,ended=ended,exact=bool(ended and result==r['reference']))
        else:
            gold=(r['root'],r['case']);pred=realize(result);g=realize(gold)
            record.update(predicted_plan=result,plan_exact=bool(ended and result==gold),gold_plan_generated=g['text'],gold_plan_exact=bool(g['ended'] and g['text']==r['reference']),generated=pred['text'],ended=pred['ended'],exact=bool(pred['ended'] and pred['text']==r['reference']))
        records.append(record)
    def summarize(rs):return {'n':len(rs),'exact':sum(r['exact'] for r in rs),**({k:sum(r[k] for r in rs) for k in ('plan_exact','gold_plan_exact')} if q is not None else {})}
    return {**summarize(records),'groups':{g:summarize([r for r in records if r['group']==g]) for g in sorted({r['group'] for r in records})},'frame0':summarize([r for r in records if r['frame']==0]),'records':records}

def main(out,quick=False,technical=False):
    start=time.monotonic();rep=dict(version=ID,state='running',quick=quick,technical=technical,brain_writes=0,tool_calls=0,eligible_for_gate_decision=False,runs=[])
    try:
        tr,te,toks,rt,fc,pc,rc,ra=setup();arr=[b.arrays(t,tr) for t in toks]
        rep['dataset']={'train':tr,'holdout':te,'sha256':hashlib.sha256(json.dumps([tr,te],ensure_ascii=False,sort_keys=True).encode()).hexdigest(),'train_cells':52,'holdout_cells':48,'frames_per_cell':2,'realizer_training_unique_pairs':52}
        rep['config']={'flat':fc,'planner':pc,'realizer':rc,'flat_parameters':count(fc),'hierarchical_parameters':count(pc)+count(rc),'realizer_parameters':count(rc),'seeds':SEEDS,'steps_per_stage':STEPS,'flat_updates':STEPS,'hierarchical_updates':2*STEPS,'tokenizers':[t.config() for t in toks],'realizer_tokens':rt.tokens}
        if technical:
            for c,a in [(fc,arr[0]),(fc,arr[1]),(pc,arr[2]),(rc,ra)]:
                p=initialize(c);z=forward(p,a[0][:2],c);xx=a[0][:2].copy();xx[:,-1]=(xx[:,-1]+1)%c['vocab'];assert np.isfinite(z).all() and np.allclose(z[:,:-1],forward(p,xx,c)[:,:-1]);assert a[2].sum()>0
            for i in range(2):assert len(evaluate(initialize(fc),fc,toks[i],te[:2],np)['records'])==2
            from unittest.mock import patch
            with patch(__name__+'.generate',side_effect=lambda p,c,t,r,xp:((r['root'],r['case']),True)),patch.object(rt,'generate',return_value={'text':'?', 'ended':True}):
                e=evaluate(initialize(pc),pc,toks[2],te[:2],np,initialize(rc),rc,rt);assert e['plan_exact']==2 and e['exact']==0 and e['gold_plan_exact']==0
            rep['state']='technical_only';return
        import mlx.core as mx
        import mlx.nn as nn
        import mlx.optimizers as optim
        if platform.system()!='Darwin' or platform.machine()!='arm64' or not mx.metal.is_available():raise RuntimeError('Apple Silicon Metal ve MLX gerekli.')
        mx.set_default_device(mx.gpu);rep['device']=str(mx.default_device());n=2 if quick else STEPS;idx=0
        for arm_i,arm in enumerate(ARMS):
            t=toks[arm_i]
            for seed in SEEDS:
                c={**(pc if arm_i==2 else fc),'seed':seed};p,curve=train(c,arr[arm_i],t.vocab_size(),n,seed,idx,arm+' '+str(seed),mx,nn,optim);idx+=1
                q=None;qc=None;qcurve=None
                if arm_i==2:
                    qc={**rc,'seed':seed+1};q,qcurve=train(qc,ra,len(rt.tokens),n,seed+1,idx,'Karakter çözücü '+str(seed),mx,nn,optim);idx+=1
                rep['runs'].append(dict(arm=arm,seed=seed,curve=curve,realizer_curve=qcurve,train=evaluate(p,c,t,tr,mx,q,qc,rt),holdout=evaluate(p,c,t,te,mx,q,qc,rt)))
                Path(out).write_text(json.dumps(rep,ensure_ascii=False,indent=2),encoding='utf-8')
        assert idx==TOTAL
        rep['summary']={a:{'overall':{'n':sum(r['holdout']['n'] for r in rep['runs'] if r['arm']==a),'exact':sum(r['holdout']['exact'] for r in rep['runs'] if r['arm']==a)},'groups':{g:{k:sum(r['holdout']['groups'][g][k] for r in rep['runs'] if r['arm']==a) for k in ('n','exact')} for g in ('regular','exception','bare_only')},'per_seed':[{'seed':r['seed'],'exact':r['holdout']['exact'],'groups':r['holdout']['groups']} for r in rep['runs'] if r['arm']==a]} for a in ARMS}
        rep['state']='technical_only' if quick else 'complete'
        rep['interpretation_rule']='Keşif ölçütü: iki aşamalı sistemin her üç grupta en iyi düz kola göre avantajı ve seed tutarlılığı; bir grupta gerileme varsa genelleme üstünlüğü iddia edilmez. Sonuç yeni deney gerektirir; otomatik mimari seçimi yok.'
    except BaseException:
        rep['state']='error';rep['error']=traceback.format_exc();raise
    finally:
        rep['limitations']='Explicit root and case task, not natural conversation. Bare-only real roots, not Wug; novel stem behavior is not logically determined from spelling. Some roots overlap old experiments, but matrix is new and no weights reused. All arms receive same surface pairs; hierarchical gets extra supervised root/case labels and separate optimization (600+600 vs 600), not equal compute. Repeated frames/seeds correlated. Training vocabulary only, fixed character alphabet. No runtime surface table; reference forms human-authored. No Brain or Models writes; no claim of general Turkish grammar.';rep['elapsed_seconds']=time.monotonic()-start;Path(out).write_text(json.dumps(rep,ensure_ascii=False,indent=2),encoding='utf-8')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',nargs='?',default='fresh');p.add_argument('--steps',type=int,default=STEPS);p.add_argument('--output',required=True);p.add_argument('--quick',action='store_true');p.add_argument('--technical',action='store_true');a=p.parse_args();assert a.steps==STEPS;main(a.output,a.quick,a.technical)
