import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import argparse, json, hashlib, math, platform, time, traceback
from pathlib import Path
import numpy as np
import base as b
from previous import Realizer, count
from ahraz_transformer import initialize, forward
ID='orman-koklerin-dunyasi-03'; STEPS=600; SEEDS=b.SEEDS
ARMS=[('baseline',False,False),('tag',True,False),('evidence',False,True),('both',True,True)]
KEDI=('kedi','kediyi','kediye','kedide','kediden','kediler')
TARGETS={('ev',4):('evde','n'),('ev',5):('evle','r'),('oda',1):('oda','y'),('dolap',1):('dola','b'),('dolap',2):('dola','b')}
COMMON=None

def data():
    tr,te=b.rows();tr=[r for r in tr if r['frame']==0];te=[r for r in te if r['frame']==0]
    rt=Realizer(tr)
    def swap(rows):
        return [{**r,'root':'kedi','reference':KEDI[r['case']], 'prompt':''.join(b.frames('kedi',r['case'])[0]),'fragments':b.frames('kedi',r['case'])[0]} if r['root']=='okul' else dict(r) for r in rows]
    tr2,te2=swap(tr),swap(te)
    for a,e in ((tr,te),(tr2,te2)):
        assert len(a)==36 and len(e)==12
        assert not {(r['root'],r['case']) for r in a}&{(r['root'],r['case']) for r in e}
        assert all(ch in rt.ids for r in a+e for ch in r['root']+r['reference'])
    common={(r['root'],r['case']) for r in te}&{(r['root'],r['case']) for r in te2}
    assert len(common)==11 and set(TARGETS)<=common
    return tr,te,tr2,te2,rt,common

def pack(rt,rows,c):
    x,y,m=zip(*(rt.sequence(r,c['context']) for r in rows));return np.array(x,np.int32),np.array(y,np.int32),np.array(m,np.float32),np.array([rt.ids[b.TAGS[r['case']]] for r in rows],np.int32)

def logits(p,c,rt,root,case,out,xp,inject,override=None):
    seq=rt.prefix(root,case)+[rt.ids[ch] for ch in out]
    tags=xp.array([rt.ids[b.TAGS[case if override is None else override]]],dtype=xp.int32) if inject else None
    return np.array(forward(p,xp.array([seq],dtype=xp.int32),c,xp,tag_ids=tags)[0,-1],dtype=np.float64)

def dist(z,masked):
    z=z.copy()
    if masked:z[:3]=-np.inf;z[4:10]=-np.inf
    e=np.exp(z-z.max());return e/e.sum()

def generate(p,c,rt,r,xp,inject):
    out='';ended=False
    for _ in range(c['context']-len(rt.prefix(r['root'],r['case']))+1):
        z=logits(p,c,rt,r['root'],r['case'],out,xp,inject);k=int(dist(z,True).argmax())
        if k==rt.end:ended=True;break
        out+=rt.tokens[k]
    return out,ended

def probes(p,c,rt,xp,inject):
    results=[]
    specs=[('ev',4,'evde','n'),('ev',5,'evle','r'),('oda',1,'oda','y'),('oda',1,'oday','ı'),('dolap',1,'dola','b'),('dolap',2,'dola','b')]
    for root,case,pre,want in specs:
        alt=[]
        for tag in range(6):
            z=logits(p,c,rt,root,tag,pre,xp,inject);raw=dist(z,False);a=dist(z,True);i=rt.ids[want];j=rt.end
            alt.append({'case':tag,'desired_probability':float(a[i]),'desired_rank':int(1+(a>a[i]).sum()),'end_probability':float(a[j]),'end_rank':int(1+(a>a[j]).sum()),'raw_desired_probability':float(raw[i]),'raw_end_probability':float(raw[j]),'top5':[{'token':rt.tokens[k],'p':float(a[k])} for k in np.argsort(-a)[:5]]})
        results.append({'root':root,'case':case,'prefix':pre,'desired':want,'actual':alt[case],'counterfactual_tags':alt})
    return results

def evaluate(p,c,rt,rows,xp,inject,common):
    out=[]
    for r in rows:
        text,end=generate(p,c,rt,r,xp,inject);out.append({'root':r['root'],'case':r['case'],'reference':r['reference'],'generated':text,'ended':end,'exact':bool(end and text==r['reference'])})
    subset=[r for r in out if (r['root'],r['case']) in common]; targets=[r for r in out if (r['root'],r['case']) in TARGETS]; old_errors=[r for r in out if (r['root'],r['case']) in {('ev',4),('ev',5),('oda',1)}];dolap=[r for r in out if r['root']=='dolap' and r['case'] in (1,2)]
    summ=lambda rs:{'n':len(rs),'exact':sum(r['exact'] for r in rs)}
    return {**summ(out),'common':summ(subset),'targets':summ(targets),'old_errors':summ(old_errors),'dolap':summ(dolap),'records':out}

def main(out,quick=False,technical=False):
    start=time.monotonic();rep={'version':ID,'state':'running','quick':quick,'technical':technical,'eligible_for_gate_decision':False,'brain_writes':0,'tool_calls':0,'runs':[]}
    try:
        tr,te,tr2,te2,rt,common=data();rep['dataset']={'original_train':tr,'original_holdout':te,'substituted_train':tr2,'substituted_holdout':te2,'common_holdout':sorted(common),'sha256':hashlib.sha256(json.dumps([tr,te,tr2,te2],ensure_ascii=False,sort_keys=True).encode()).hexdigest()};c=dict(vocab=len(rt.tokens),context=24,dim=32,heads=4,layers=1,seed=43,ff=64);assert count(c)==11232
        rep['config']={'realizer':c,'parameters':count(c),'steps':STEPS,'seeds':SEEDS,'tokens':rt.tokens,'arms':ARMS,'previous_report_sha256':'48b9f85e6f242a1eb39eb158be26178ca956bd618e588f252e938ff66796254b','note':'previous weights not saved; baseline retrained with same seed and minibatches; no planner used (gold plans). Only tag injection, not suffix-first or dropout.'}
        if technical:
            for inj in (False,True):
                p=initialize(c);x,y,m,t=pack(rt,tr,c);z=forward(p,x[:2],c,np,t[:2] if inj else None);assert np.isfinite(z).all();xx=x[:2].copy();xx[:,-1]=(xx[:,-1]+1)%c['vocab'];assert np.allclose(z[:,:-1],forward(p,xx,c,np,t[:2] if inj else None)[:,:-1]);assert len(probes(p,c,rt,np,inj))==6;assert evaluate(p,c,rt,te,np,inj,common)['common']['n']==11
                if inj:
                    other=(t[:2]+1-4)%6+4;z2=forward(p,x[:2],c,np,other);sep=int(np.where(x[0]==2)[0][0]);assert np.allclose(z[0,:sep],z2[0,:sep]);assert not np.allclose(z[0,sep:],z2[0,sep:])
            assert len(pack(rt,tr2,c)[0])==36;rep['state']='technical_only';return
        import mlx.core as mx
        import mlx.nn as nn
        import mlx.optimizers as optim
        if platform.system()!='Darwin' or platform.machine()!='arm64' or not mx.metal.is_available():raise RuntimeError('Apple Silicon Metal ve MLX gerekli.')
        mx.set_default_device(mx.gpu);rep['device']=str(mx.default_device());n=2 if quick else STEPS
        for ai,(arm,inj,swap) in enumerate(ARMS):
            a,e=(tr2,te2) if swap else (tr,te);x,y,m,t=pack(rt,a,c);xx,yy,mm,tt=map(mx.array,(x,y,m,t));mx.eval(xx,yy,mm,tt)
            for si,seed in enumerate(SEEDS):
                idx=ai*3+si;cfg={**c,'seed':seed+1};p={k:mx.array(v) for k,v in initialize(cfg).items()};opt=optim.AdamW(learning_rate=.001,weight_decay=.01,bias_correction=True);rng=np.random.default_rng(seed+1+10000)
                def loss_fn(p,x,y,m,t):
                    z=forward(p,x,cfg,mx,tag_ids=t if inj else None);return (nn.losses.cross_entropy(z,y,reduction='none')*m).sum()/m.sum()
                step=mx.value_and_grad(loss_fn);curve=[];b.emit('LAB_RUN',{'index':idx+1,'total':12,'arm':arm+' · '+str(seed)});b.emit('LAB_ELI5',{'text':'Ek bilgisini daha görünür yapmanın ve eksik örneği eklemenin etkisini ayrı ayrı ölçüyoruz.'})
                for s in range(1,n+1):
                    ix=mx.array(rng.integers(0,len(x),size=b.BATCH).astype(np.int32));l,g=step(p,xx[ix],yy[ix],mm[ix],tt[ix]);p=opt.apply_gradients(g,p);mx.eval(p,opt.state,l);v=float(l.item());assert np.isfinite(v)
                    if s%25==0 or s==n:b.emit('LAB_PROGRESS',{'step':s,'steps':n,'overall_completed':idx*n+s,'overall_planned':12*n,'overall_unit':'güncelleme'})
                    if s%100==0 or s==n:curve.append({'step':s,'batch_nll':v})
                pp={k:np.array(v) for k,v in p.items()};rep['runs'].append({'arm':arm,'seed':seed,'curve':curve,'train':evaluate(pp,cfg,rt,a,np,inj,common),'holdout':evaluate(pp,cfg,rt,e,np,inj,common),'probes':probes(pp,cfg,rt,np,inj)})
                Path(out).write_text(json.dumps(rep,ensure_ascii=False,indent=2),encoding='utf-8')
        rep['summary']={arm:{k:{'n':sum(r['holdout'][k]['n'] for r in rep['runs'] if r['arm']==arm),'exact':sum(r['holdout'][k]['exact'] for r in rep['runs'] if r['arm']==arm)} for k in ('common','old_errors','dolap')} for arm,_,_ in ARMS};rep['state']='technical_only' if quick else 'complete'
    except BaseException:
        rep['state']='error';rep['error']=traceback.format_exc();raise
    finally:
        rep['limitations']='Exploratory reused split. Gold root/case supplied; not end-to-end language understanding. Same 36 pairs, 12 test cells but one test cell changes; compare 11 common cells (33 decisions across 3 seeds). Replacement changes several properties together, not proof of missing evidence alone. Injection shares existing tag embedding; does not test dropout or prefix reordering. Previous weights unavailable; reproduced baseline, not original logits. No new word generalization claim or exception test. No Brain or Models writes.';rep['elapsed_seconds']=time.monotonic()-start;Path(out).write_text(json.dumps(rep,ensure_ascii=False,indent=2),encoding='utf-8')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',nargs='?',default='fresh');p.add_argument('--steps',type=int,default=STEPS);p.add_argument('--output',required=True);p.add_argument('--quick',action='store_true');p.add_argument('--technical',action='store_true');a=p.parse_args();assert a.steps==STEPS;main(a.output,a.quick,a.technical)
