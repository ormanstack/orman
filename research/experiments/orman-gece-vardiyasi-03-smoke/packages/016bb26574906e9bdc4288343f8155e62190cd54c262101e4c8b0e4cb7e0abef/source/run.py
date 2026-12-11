import os,sys,time,json,traceback,argparse,math,hashlib,platform
from pathlib import Path
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np
from protocol import JOBS,STEPS,gate,choose,transfer,schedule,audit
from tokenizer import BPETokenizer,restore_tokenizer
from ahraz_transformer import initialize,forward,TransformerLM
from local_brain import snapshot
ID='orman-gece-vardiyasi-03-smoke'
def emit(k,d):print(k+' '+json.dumps(d,ensure_ascii=False,allow_nan=False),flush=True)
def digest(p):
    h=hashlib.sha256()
    for k,v in sorted(p.items()):h.update(k.encode());h.update(np.asarray(v).tobytes())
    return h.hexdigest()
def frozen(p):return {k:np.array(v).copy() for k,v in p.items()}
def rows():
    # Disjoint lexical groups, each task balanced. Deliberately synthetic and no Brain writes.
    words=[('elma','meyve'),('armut','meyve'),('kiraz','meyve'),('muz','meyve'),('erik','meyve'),('ayva','meyve'),('çekiç','alet'),('testere','alet'),('pense','alet'),('matkap','alet'),('makas','alet'),('keser','alet')]
    def group(ix):
        out=[]
        for i in ix:
            w,c=words[i];out.extend([(f'{i}-c','kavram',f'{w} hangi grupta?',c),(f'{i}-d','dil',f'{w} burada. Eksik: {w} ...', 'burada'),(f'{i}-s','sohbet',f'Bir {w} gösterdim. Ne gösterdim?',w)])
        return out
    return {'train':group([0,1,2,6,7,8]),'diag':group([3,9]),'val':group([4,10]),'final':group([5,11])}
def batch(rs,tok):
    seq=[];m=[]
    for _,_,q,a in rs:
        u=[tok.user]+tok.encode(q)+[tok.end,tok.ahraz];v=tok.encode(a)+[tok.end];seq.append(u+v);m.append([0]*(len(u)-1)+[1]*len(v))
    n=max(len(x)-1 for x in seq);assert n<=192
    return np.asarray([x[:-1]+[0]*(n-len(x)+1) for x in seq],np.int32),np.asarray([x[1:]+[0]*(n-len(x)+1) for x in seq],np.int32),np.asarray([x+[0]*(n-len(x)) for x in m],np.float32)
def main(output,technical=False):
    out=Path(output);start=time.monotonic();r={'version':ID,'state':'running','checks':[],'runs':[],'models':[],'brain_writes':0,'eligible_for_gate_decision':False,'limitations':'Smoke checks execution only, no scientific conclusions; synthetic task families share templates; no final exam accessed before lock. SGD shadows intentionally not described as AdamW. Full Lab not implemented.'}
    def save():
        r['elapsed_seconds']=time.monotonic()-start;tmp=out.with_suffix('.tmp');tmp.write_text(json.dumps(r,ensure_ascii=False,allow_nan=False));os.replace(tmp,out)
    def begin(i):
        emit('LAB_RUN',{'index':i+1,'total':len(JOBS),'arm':JOBS[i]});emit('LAB_PROGRESS',{'step':0,'steps':STEPS,'overall_completed':i,'overall_planned':len(JOBS),'overall_unit':'Kontrol'})
    def done(i,d):
        r['checks'].append({'name':JOBS[i],'status':'pass','detail':d});r['runs'].append({'id':str(i+1),'status':'complete','stage':JOBS[i]});save();emit('LAB_PROGRESS',{'step':STEPS,'steps':STEPS,'overall_completed':i+1,'overall_planned':len(JOBS),'overall_unit':'Kontrol'})
    try:
        s=rows();counts=audit(s);tok=BPETokenizer.fit([z for row in s['train'] for z in row[2:]],limit=100,min_count=2);c=dict(vocab=tok.vocab_size(),context=192,dim=48,heads=4,layers=2,seed=42);p0=initialize(c)
        if technical:
            assert choose([dict(step=0,old=2,new=3),dict(step=1,old=2.01,new=2.9)],2)[1]=='ACCEPTED';assert choose([dict(step=0,old=2,new=3),dict(step=1,old=2.1,new=2.9)],2)[1]=='FAIL_STABILITY'
            assert choose([dict(step=0,old=2,new=3),dict(step=1,old=2,new=3)],2)[1]=='FAIL_PLASTICITY'
            new=BPETokenizer.fit(['elma elma elma','armut armut'],limit=100,min_count=2);q,cc=transfer(p0,c,tok,new,initialize);assert np.array_equal(q['E'][new.ids['e']],p0['E'][tok.ids['e']]);assert np.array_equal(q['O'][:,new.ids['e']],p0['O'][:,tok.ids['e']]);assert np.isfinite(forward(q,batch(s['val'],new)[0],cc)).all();assert schedule([1,1,1],[0,8,1],[0,0,0],[1,1,1],[0,0,0],1)==(1,'coverage');assert restore_tokenizer(tok.config()).config()==tok.config();r['state']='technical_only';r['checks']=['split','gate accept/reject','embedding/output remap','numpy forward','scheduler','tokenizer'];return
        import mlx.core as mx
        import mlx.nn as nn
        import mlx.optimizers as optim
        begin(0);assert platform.system()=='Darwin' and platform.machine()=='arm64' and mx.metal.is_available(),'Apple Silicon MLX Metal gerekli';mx.set_default_device(mx.gpu);p={k:mx.array(v) for k,v in p0.items()};mx.eval(p);done(0,{'device':'Metal','parameters':sum(v.size for v in p.values())})
        begin(1);real=snapshot(os.environ['ORMAN_DATA']);assert real,'Onaylanmış sohbet bulunamadı';done(1,{'synthetic':counts,'approved_conversations_readonly':len(real),'real_text_exported':False})
        def loss(pp,x,y,m,cc=c):
            ce=nn.losses.cross_entropy(forward(pp,x,cc,mx),y,reduction='none');return (ce*m).sum()/m.sum()
        def data(rs,t=tok):return tuple(mx.array(z) for z in batch(rs,t))
        def ev(pp,rs,cc=c,t=tok):return float(loss(pp,*data(rs,t),cc).item())
        vg=mx.value_and_grad(loss);train=s['train'];diag=s['diag'];val=s['val'];opt=optim.AdamW(learning_rate=.001,weight_decay=.01,bias_correction=True)
        def update(pp,rs,op=opt):
            l,g=vg(pp,*data(rs));q=op.apply_gradients(g,pp);mx.eval(q,op.state,l);assert math.isfinite(float(l.item()));return q
        begin(2);before=ev(p,val)
        for j in range(STEPS):p=update(p,train[j%len(train):j%len(train)+1]);emit('LAB_PROGRESS',{'step':j+1,'steps':STEPS,'overall_completed':2,'overall_planned':len(JOBS),'overall_unit':'Kontrol'})
        assert digest(p)!=digest(p0);done(2,{'val_before':before,'val_after':ev(p,val)})
        begin(3);anchor=digest(p);state_hash=digest({k:v for k,v in __import__('mlx.utils',fromlist=['tree_flatten']).tree_flatten(opt.state) if hasattr(v,'shape')});base=ev(p,diag);gains=[];gs=[]
        for z in train[:8]:
            l,g=vg(p,*data([z]));tmp={k:p[k]-.001*g[k] for k in p};mx.eval(tmp,g);gains.append(base-ev(tmp,diag));gs.append(g)
        assert digest(p)==anchor and digest({k:v for k,v in __import__('mlx.utils',fromlist=['tree_flatten']).tree_flatten(opt.state) if hasattr(v,'shape')})==state_hash;done(3,{'shadow':'SGD','gains':gains,'main_and_optimizer_unchanged':True})
        begin(4);order=np.argsort(gains)[::-1];pick=[train[int(i)] for i in order[:2]];_,g=vg(p,*data(pick));tmp={k:p[k]-.001*g[k] for k in p};mx.eval(tmp);gg=base-ev(tmp,diag);assert digest(p)==anchor;done(4,{'selected':[z[0] for z in pick],'batch_gain':gg,'note':'single batch mean; not sum of single gains'})
        begin(5);old=[z for z in val if z[1]=='kavram'];new=[z for z in val if z[1]!='kavram'];o=ev(p,old)/math.log(2);n=ev(p,new)/math.log(2);points=[dict(step=0,old=o,new=n)];pp=p;op=optim.AdamW(learning_rate=.0003,weight_decay=.01)
        for j in range(1,5):
            pp=update(pp,train,op);points.append(dict(step=j,old=ev(pp,old)/math.log(2),new=ev(pp,new)/math.log(2)))
        sel,reason=choose(points,o);assert (sel['step']>0)==(reason=='ACCEPTED');done(5,{'points':points,'decision':reason,'selected_step':sel['step'],'units':'bits per target token, smoke only; thresholds not BPC calibration'})
        begin(6);tasks=['kavram','dil','sohbet'];age=[0]*3;lp=[0.]*3;ls=[ev(p,[z for z in diag if z[1]==t]) for t in tasks];ref=ls[:];cool=[0]*3;choices=[]
        for j in range(6):
            i,reason=schedule(ls,age,lp,ref,cool,j);p=update(p,[z for z in train if z[1]==tasks[i]]);after=[ev(p,[z for z in diag if z[1]==t]) for t in tasks];lp[i]=(ls[i]-after[i])/max(ls[i],1e-6);ls=after;age=[0 if k==i else x+1 for k,x in enumerate(age)];choices.append([tasks[i],reason])
        done(6,{'choices':choices,'note':'minimal scheduler; full hysteresis/cooldown not implemented'})
        begin(7);_,a=vg(p,*data([z for z in train if z[1]=='sohbet']));_,b=vg(p,*data([z for z in train if z[1]=='kavram']));dot=sum(mx.sum(a[k]*b[k]) for k in p);norm=sum(mx.sum(a[k]**2) for k in p)+1e-12;coef=mx.minimum(dot/norm,0.);fix={k:b[k]-coef*a[k] for k in p};dot2=sum(mx.sum(a[k]*fix[k]) for k in p);mx.eval(dot,dot2);assert float(dot2.item())>=-1e-4*max(1,abs(float(dot.item())));done(7,{'before':float(dot.item()),'after':float(dot2.item()),'note':'two LM tasks; category auxiliary head not implemented'})
        begin(8);expanded=BPETokenizer.fit([z for row in train for z in row[2:]],limit=150,min_count=1);q,cc=transfer(frozen(p),c,tok,expanded,initialize);assert all(np.array_equal(q['E'][expanded.ids[t]],np.array(p['E'])[tok.ids[t]]) for t in set(tok.tokens)&set(expanded.tokens));qq={k:mx.array(v) for k,v in q.items()};z=forward(qq,data(val,expanded)[0],cc,mx);mx.eval(z);assert np.isfinite(np.array(z)).all();done(8,{'old_vocab':tok.vocab_size(),'new_vocab':expanded.vocab_size(),'new_tokens':len(set(expanded.tokens)-set(tok.tokens)),'old_common_rows_exact':True})
        begin(9);x,y,m=batch(val,tok);z=np.array(forward(p,mx.array(x),c,mx));assert np.isfinite(z).all();m=m.astype(bool);acc=float((z.argmax(-1)[m]==y[m]).mean());model=TransformerLM(c,frozen(p),backend='mlx');row=val[0];prefix=[tok.user]+tok.encode(row[2])+[tok.end,tok.ahraz];answer=tok.encode(row[3]);done(9,{'teacher_forced_accuracy':acc,'free':model.generate(prefix,tok,12),'oracle':model.generate(prefix+answer[:1],tok,12),'note':'not a frozen probe or causal intervention'})
        begin(10);curves=[]
        for wd in (.01,.5):
            qq={k:mx.array(v) for k,v in p0.items()};oo=optim.AdamW(learning_rate=.001,weight_decay=wd)
            for j in range(1,13):
                qq=update(qq,train,oo)
                if j in (1,3,6,12):curves.append([wd,j,ev(qq,val)])
        done(10,{'curves':curves,'note':'12-step plumbing only; not Grokking evidence'})
        begin(11);r['selection_lock']=digest(p);r['final_synthetic_loss']=ev(p,s['final']);r['state']='complete';r['checks'].append({'name':JOBS[11],'status':'pass','detail':'final opened after lock; report saved before 100%'});r['runs'].append({'id':'12','status':'complete','stage':JOBS[11]});assert len(r['runs'])==len(JOBS);save();emit('LAB_PROGRESS',{'step':STEPS,'steps':STEPS,'overall_completed':len(JOBS),'overall_planned':len(JOBS),'overall_unit':'Kontrol'})
    except BaseException:
        r['state']='error';r['error']=traceback.format_exc();raise
    finally:save()
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('mode',nargs='?',default='fresh');ap.add_argument('--steps',type=int,default=STEPS);ap.add_argument('--output',required=True);ap.add_argument('--technical',action='store_true');a=ap.parse_args();assert a.steps==STEPS;main(a.output,a.technical)
