import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'): os.environ[k]='1'
import argparse,json,time,math,hashlib,platform,traceback
from pathlib import Path
from collections import Counter
import numpy as np
from tokenizer import CharacterTokenizer,BPETokenizer
from ahraz_transformer import initialize,forward,shapes
ID='orman-koklerin-dunyasi-01'; STEPS=600; SEEDS=(42,83,121); ARMS=('character','bpe','oracle-surface','oracle-canonical'); CTX=64; BATCH=8
CASES=('yalın','belirtme','yönelme','bulunma','ayrılma','çoğul')
# Explicit human-authored surface forms. Only the canonical diagnostic renderer sees the full table.
FORMS={
'ev':('ev','ev+i','ev+e','ev+de','ev+den','ev+ler'),
'okul':('okul','okul+u','okul+a','okul+da','okul+dan','okul+lar'),
'köy':('köy','köy+ü','köy+e','köy+de','köy+den','köy+ler'),
'oda':('oda','oda+yı','oda+ya','oda+da','oda+dan','oda+lar'),
'kitap':('kitap','kitab+ı','kitab+a','kitap+ta','kitap+tan','kitap+lar'),
'sokak':('sokak','sokağ+ı','sokağ+a','sokak+ta','sokak+tan','sokak+lar'),
'ağaç':('ağaç','ağac+ı','ağac+a','ağaç+ta','ağaç+tan','ağaç+lar'),
'dolap':('dolap','dolab+ı','dolab+a','dolap+ta','dolap+tan','dolap+lar')}
HOLD={'ev':(4,5),'okul':(2,), 'köy':(0,3),'oda':(1,), 'kitap':(5,), 'sokak':(3,), 'ağaç':(0,4),'dolap':(1,2)}
TAGS=tuple('<CASE_'+str(i)+'>' for i in range(6))
def emit(k,v): print(k+' '+json.dumps(v,ensure_ascii=False),flush=True)
def parts(root,case): return FORMS[root][case].split('+')
def surface(root,case): return ''.join(parts(root,case))
def frames(root,case): return [(CASES[case]+': ',root,''),('',root,' — '+CASES[case])]
def rows():
    train=[];test=[]
    for root in FORMS:
        for case in range(6):
            for frame,f in enumerate(frames(root,case)):
                r=dict(root=root,case=case,frame=frame,fragments=f,prompt=''.join(f),reference=surface(root,case),group=('unseen_soft_stem' if root=='dolap' and case in (1,2) else 'unchanged_stem' if root in ('ev','okul','köy','oda') else 'alternating_root'))
                (test if case in HOLD[root] else train).append(r)
    return train,test
class Oracle(CharacterTokenizer):
    def __init__(self,train,canonical):
        super().__init__(); self.canonical=canonical
        extras={r['root'] for r in train}
        if canonical: extras.update(TAGS[r['case']] for r in train)
        else: extras.update(p for r in train for p in parts(r['root'],r['case']))
        for p in sorted(extras):
            if p not in self.ids:self.ids[p]=len(self.tokens);self.tokens.append(p)
    def pieces(self,ps):
        out=[]
        for p in ps: out.extend([self.ids[p]] if p in self.ids else self.encode(p))
        return out
    def prompt(self,r):
        a,b,c=r['fragments'];return self.encode(a)+self.pieces([b])+self.encode(c)
    def target(self,root,case):return self.pieces([root,TAGS[case]] if self.canonical else parts(root,case))
    def render(self,ids):
        if not self.canonical:return self.decode(ids),None
        if len(ids)!=2:return None,None
        a,b=[self.tokens[i] for i in ids]
        if a not in FORMS or b not in TAGS:return None,None
        c=TAGS.index(b);return surface(a,c),(a,c)
def prefix(t,r):return [t.user]+(t.prompt(r) if isinstance(t,Oracle) else t.encode(r['prompt']))+[t.end,t.ahraz]
def target(t,root,c):return (t.target(root,c) if isinstance(t,Oracle) else t.encode(surface(root,c)))+[t.end]
def seq(t,r,c=None):
    a=prefix(t,r);b=target(t,r['root'],r['case'] if c is None else c);s=a+b;n=len(s)-1;assert n<=CTX
    return s[:-1]+[0]*(CTX-n),s[1:]+[0]*(CTX-n),[0]*(len(a)-1)+[1]*len(b)+[0]*(CTX-n)
def arrays(t,rr):
    x,y,m=zip(*(seq(t,r) for r in rr));return np.array(x,np.int32),np.array(y,np.int32),np.array(m,np.float32)
def setup():
    tr,te=rows();assert len(tr)==72 and len(te)==24
    tc={(r['root'],r['case']) for r in tr};ec={(r['root'],r['case']) for r in te};assert len(tc)==36 and len(ec)==12 and not tc&ec
    assert set(r for r,c in tc)==set(FORMS) and set(c for r,c in tc)==set(range(6));assert Counter(c for r,c in ec)==dict.fromkeys(range(6),2)
    toks=[CharacterTokenizer(),BPETokenizer.fit([s for r in tr for s in (r['prompt'],r['reference'])]),Oracle(tr,False),Oracle(tr,True)]
    # All candidate surface pieces and prompts must be representable; unknown surface pieces fall back to characters.
    for t in toks:
        for r in tr+te:
            for c in range(6):
                ids=target(t,r['root'],c)[:-1]
                if isinstance(t,Oracle) and t.canonical: assert t.render(ids)==(surface(r['root'],c),(r['root'],c))
                else:assert t.decode(ids)==surface(r['root'],c)
                seq(t,r,c)
    assert 'dolab' not in toks[2].ids and 'dolab' not in toks[3].ids
    V=max(t.vocab_size() for t in toks);assert V<=256
    return tr,te,toks,V

def config(V,seed):return dict(vocab=V,context=CTX,dim=64,heads=4,layers=2,seed=seed)
def infer(p,c,t,r,xp):
    ids=prefix(t,r);out=[];ended=False
    for _ in range(32):
        z=np.array(forward(p,xp.array([ids],dtype=xp.int32),c,xp)[0,-1,:t.vocab_size()]);z[:3]=-np.inf;k=int(z.argmax());ids.append(k)
        if k==t.end:ended=True;break
        out.append(k)
        if len(ids)>CTX:break
    if isinstance(t,Oracle):text,pair=t.render(out)
    else:text,pair=t.decode(out),None
    return dict(generated=text,generated_tokens=[t.tokens[k] for k in out],ended=ended,canonical_pair=pair,exact=ended and text==r['reference'],canonical_exact=(ended and pair==(r['root'],r['case'])) if isinstance(t,Oracle) and t.canonical else None)
def score(p,c,t,rr,xp):
    # Batched teacher-forced log P of every real inflection of the same root, including EOS.
    items=[seq(t,r,k) for r in rr for k in range(6)];out=[]
    for start in range(0,len(items),24):
        x,y,m=zip(*items[start:start+24]);y=np.array(y,np.int32);m=np.array(m,np.float32);z=np.array(forward(p,xp.array(np.array(x,np.int32)),c,xp))[...,:t.vocab_size()];z=z-z.max(-1,keepdims=True);lp=z-np.log(np.exp(z).sum(-1,keepdims=True));out.extend((np.take_along_axis(lp,y[...,None],axis=-1)[...,0]*m).sum(-1).tolist())
    return np.array(out).reshape(len(rr),6)
def assess(p,c,t,rr,xp):
    scores=score(p,c,t,rr,xp);records=[]
    for r,sc in zip(rr,scores):
        k=r['case'];other=max(sc[j] for j in range(6) if j!=k);g=infer(p,c,t,r,xp);records.append({**r,**g,'case_logprobs':{CASES[i]:float(sc[i]) for i in range(6)},'correct_logprob':float(sc[k]),'margin':float(sc[k]-other),'contrast_correct':bool(sc[k]>other+1e-6),'pairwise_wins':sum(bool(sc[k]>sc[j]+1e-6) for j in range(6) if j!=k)})
    return dict(n=len(records),exact=sum(r['exact'] for r in records),contrast_correct=sum(r['contrast_correct'] for r in records),pairwise_wins=sum(r['pairwise_wins'] for r in records),target_bits_per_character_including_eos=None if isinstance(t,Oracle) and t.canonical else -sum(r['correct_logprob'] for r in records)/(math.log(2)*sum(len(r['reference']) for r in records)),groups={g:{'n':len([r for r in records if r['group']==g]),'exact':sum(r['exact'] for r in records if r['group']==g),'contrast_correct':sum(r['contrast_correct'] for r in records if r['group']==g)} for g in sorted(set(r['group'] for r in records))},records=records)
def main(out,quick=False,technical=False):
    start=time.monotonic();rep=dict(version=ID,state='running',quick=quick,technical=technical,brain_writes=0,tool_calls=0,eligible_for_gate_decision=False,runs=[])
    try:
        tr,te,toks,V=setup();rep['dataset']={'train':tr,'holdout':te,'sha256':hashlib.sha256(json.dumps([tr,te],ensure_ascii=False,sort_keys=True).encode()).hexdigest(),'train_cells':36,'holdout_cells':12,'frames_per_cell':2};rep['config']={'steps':STEPS,'seeds':SEEDS,'context':CTX,'batch':BATCH,'padded_vocab':V,'parameters':sum(math.prod(s) for s in shapes(config(V,42)).values())}
        if technical:
            for name,t in zip(ARMS,toks):
                c=config(V,42);p=initialize(c);x,y,m=arrays(t,tr);a=forward(p,x[:1],c);xx=x[:1].copy();xx[0,-1]=(xx[0,-1]+1)%V;assert np.allclose(a[:,:-1],forward(p,xx,c)[:,:-1]);assert np.isfinite(score(p,c,t,te[:2],np)).all();assert len(assess(p,c,t,te[:2],np)['records'])==2
            rep['state']='technical_only';return
        import mlx.core as mx
        import mlx.nn as nn
        import mlx.optimizers as optim
        if platform.system()!='Darwin' or platform.machine()!='arm64' or not mx.metal.is_available():raise RuntimeError('Apple Silicon Metal ve MLX gerekli.')
        mx.set_default_device(mx.gpu);rep['device']=str(mx.default_device());n=2 if quick else STEPS
        for ai,(name,t) in enumerate(zip(ARMS,toks)):
            x,y,m=arrays(t,tr);mx_x,mx_y,mx_m=map(mx.array,(x,y,m));mx.eval(mx_x,mx_y,mx_m)
            for si,seed in enumerate(SEEDS):
                idx=ai*len(SEEDS)+si;label=f'{name} · {seed}';emit('LAB_RUN',{'index':idx+1,'total':12,'arm':label});emit('LAB_ELI5',{'text':'Kökleri ve ekleri ayrı ayrı görmüş modelin yeni birleşimleri üretip üretemediğini ölçüyoruz.'});c=config(V,seed);p={k:mx.array(v) for k,v in initialize(c).items()};opt=optim.AdamW(learning_rate=.001,weight_decay=.01,bias_correction=True);rng=np.random.default_rng(seed+10000)
                def loss_fn(params,xx,yy,mm):
                    z=forward(params,xx,c,mx)[...,:t.vocab_size()];ce=nn.losses.cross_entropy(z,yy,reduction='none');return (ce*mm).sum()/mm.sum()
                step=mx.value_and_grad(loss_fn);curve=[];seen=0
                for s in range(1,n+1):
                    ix=rng.integers(0,len(x),size=BATCH);mi=mx.array(ix.astype(np.int32));l,g=step(p,mx_x[mi],mx_y[mi],mx_m[mi]);p=opt.apply_gradients(g,p);mx.eval(p,opt.state,l);loss=float(l.item());assert np.isfinite(loss);seen+=int(m[ix].sum())
                    if s%25==0 or s==n:emit('LAB_PROGRESS',{'step':s,'steps':n,'overall_completed':idx*n+s,'overall_planned':12*n,'overall_unit':'güncelleme'})
                    if s%100==0 or s==n:curve.append({'step':s,'batch_nll_per_token':loss})
                train=assess(p,c,t,tr,mx);exam=assess(p,c,t,te,mx);rep['runs'].append(dict(arm=name,seed=seed,active_vocab=t.vocab_size(),parameters=rep['config']['parameters'],sampled_target_tokens=seen,curve=curve,train=train,holdout=exam));rep['state']='running'
        rep['summary']={a:{'seeds':len([r for r in rep['runs'] if r['arm']==a]),'train_exact':[r['train']['exact'] for r in rep['runs'] if r['arm']==a],'holdout_exact':[r['holdout']['exact'] for r in rep['runs'] if r['arm']==a],'holdout_contrast':[r['holdout']['contrast_correct'] for r in rep['runs'] if r['arm']==a]} for a in ARMS};rep['state']='technical_only' if quick else 'complete'
    except BaseException:
        rep['state']='error';rep['error']=traceback.format_exc();raise
    finally:
        rep['limitations']='Isolated explicit inflection task, not dialogue semantics. Two shared prompt templates per cell; correlated scores; 12 independent held-out root/case cells. Canonical oracle has hand-authored external surface renderer; success measures root/tag selection, not learned phonology. Surface oracle uses manually supplied boundaries, fallback characters for unseen pieces. Equal padded parameter count, not equal active vocab, token loss, compute or LR optimality. Contrast tests six real forms, not malformed harmony negatives. No model registration or Brain writes. BPC includes EOS, canonical not comparable.';rep['elapsed_seconds']=time.monotonic()-start;Path(out).write_text(json.dumps(rep,ensure_ascii=False,indent=2),encoding='utf-8')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',nargs='?',default='fresh');p.add_argument('--steps',type=int,default=STEPS);p.add_argument('--output',required=True);p.add_argument('--quick',action='store_true');p.add_argument('--technical',action='store_true');a=p.parse_args();assert a.steps==STEPS;main(a.output,a.quick,a.technical)
