"""Night chain wiring smoke. No model promotion, no scientific ranking claim."""
import os,sys,math,json,time,hashlib,traceback,platform,argparse
from pathlib import Path
import numpy as np
from baseline import emit
from local_brain import snapshot
from ezber_base import eligible_short,DropoutView
from transformer_train import prov,CTX
from tokenizer import BPETokenizer,CharacterTokenizer,restore_tokenizer
from ahraz_transformer import initialize,forward,TransformerLM
import exam_bank as bank
ROOT=Path(__file__).resolve().parent
ID='orman-gece-vardiyasi-smoke-01';N=8;SEED=42;BATCH=4;ARMS=('answer_only','weighted_joint','full_joint','two_phase');BRANCHES=('naive','replay','ewc','scratch_union')

def users(r):return {bank.norm(m['text']) for m in r['messages'] if m['role']=='user'}
def key(r):return (r['source_id'],r['source_revision'],r['source_hash'])
def groups(rs):
    gs=[]
    for r in rs:
        u=users(r);joined=[i for i,(v,_) in enumerate(gs) if u&v];members=[r]
        for i in reversed(joined):
            v,g=gs.pop(i);u|=v;members+=g
        gs.append((u,members))
    return [g for _,g in gs]

def partition(rows,old):
    akeys={key(r) for r in old['train']};vkeys={key(r) for r in old['validation']};oldids={r['source_id'] for k in ('train','validation','excluded') for r in old[k]};a=[];av=[];new=[];sk=[]
    for r in rows:
        if key(r) in akeys:a.append(r)
        elif key(r) in vkeys:av.append(r)
        elif r['source_id'] in oldids:sk.append({**prov([r])[0],'reason':'prior_excluded_or_changed_revision'})
        else:new.append(r)
    if not a or not av:raise ValueError('Eski eğitim/doğrulama snapshot kayıtları bulunamadı; yeni/eski ayrımı uydurulmayacak.')
    u=lambda rs:set().union(*(users(r) for r in rs))
    assert not u(a)&u(av)
    olduser=u(a+av);gs=[]
    for g in groups(new):
        if u(g)&olduser:sk.extend({**p,'reason':'new_group_shares_user_with_old'} for p in prov(g))
        else:gs.append(g)
    gs.sort(key=lambda g:hashlib.sha256(('night-split-v1:'+min(r['source_id'] for r in g)).encode()).hexdigest())
    if len(gs)<3:raise ValueError('Yeni, ayrık en az üç sohbet grubu gerekli.')
    n=sum(map(len,gs));bv=[];bt=[];b=[]
    for i,g in enumerate(gs):
        remaining=len(gs)-i
        if len(bv)<max(1,round(n*.2)) and remaining>=3:bv+=g
        elif len(bt)<max(1,round(n*.2)) and remaining>=2:bt+=g
        else:b+=g
    parts={'A_train':a,'A_val':av,'B_train':b,'B_val':bv,'B_test':bt}
    assert all(parts.values())
    for i,x in enumerate(parts.values()):
        for y in list(parts.values())[i+1:]:assert not u(x)&u(y) and not {key(r) for r in x}&{key(r) for r in y}
    return parts,sk

def arrays(rows,tok):
    X=[];Y=[];A=[];U=[]
    for r in rows:
        seq=[];am=[];um=[]
        for m in r['messages']:
            is_a=m['role']=='ahraz';ids=tok.encode(m['text']);seq+=[tok.ahraz if is_a else tok.user]+ids+[tok.end];am += [0]+[int(is_a)]*(len(ids)+1);um += [0]+[int(not is_a)]*(len(ids)+1)
        n=len(seq)-1;pad=CTX-n;assert pad>=0
        X.append(seq[:-1]+[0]*pad);Y.append(seq[1:]+[0]*pad);A.append(am[1:]+[0]*pad);U.append(um[1:]+[0]*pad)
    x,y,a,u=[np.array(z,dtype=np.int32 if i<2 else np.float32) for i,z in enumerate((X,Y,A,U))]
    assert not np.any(a*u) and not np.any((a+u)*np.isin(y,[0,1,2]));lens=np.array([0 if i<4 else len(t) for i,t in enumerate(tok.tokens)])
    for mask,role in [(a,'ahraz'),(u,'user')]:
        assert np.array_equal((lens[y]*mask).sum(1),[sum(len(m['text']) for m in r['messages'] if m['role']==role) for r in rows])
        assert np.array_equal(((y==3)*mask).sum(1),[sum(m['role']==role for m in r['messages']) for r in rows])
    return x,y,a,u

def nll(z,y):
    z=np.array(z,dtype=np.float64);v=z-z.max(-1,keepdims=True);return np.log(np.exp(v).sum(-1))-np.take_along_axis(v,y[...,None],-1)[...,0]
def metric(mx,p,c,data,tok):
    x,y,a,u=data;num=0.;end=0.;lens=np.array([0 if i<4 else len(t) for i,t in enumerate(tok.tokens)]);mask=a*(y!=3);den=int((lens[y]*a).sum());assert den>0
    for i in range(0,len(x),8):
        j=slice(i,i+8);ce=nll(forward(p,mx.array(x[j]),c,mx),y[j]);num+=float((ce*mask[j]).sum());end+=float((ce*a[j]).sum())
    return {'answer_bpc':num/(den*math.log(2)),'answer_bpc_including_end':end/(den*math.log(2)),'chars':den}
def digest(p):
    h=hashlib.sha256()
    for k,v in sorted(p.items()):h.update(k.encode());h.update(np.array(v).tobytes())
    return h.hexdigest()
def freeze(p):return {k:np.array(v).copy() for k,v in p.items()}
def lam(arm,s):return {'answer_only':0.,'weighted_joint':.5,'full_joint':1.,'two_phase':1. if s<=N//2 else 0.}[arm]
def lr(s):return .001 if s<=N//2 else .0003

def ranking(mx,p,c,rs,tok):
    # Four distinct last-turn responses, same question/history; not an understanding proof.
    items=[];seen=set()
    for r in rs:
        m=r['messages'];ref=m[-1]['text'];prefix=[]
        if bank.norm(ref) in seen:continue
        for t in m[:-1]:prefix += [tok.user if t['role']=='user' else tok.ahraz]+tok.encode(t['text'])+[tok.end]
        prefix += [tok.ahraz];seen.add(bank.norm(ref));items.append((prefix,ref))
        if len(items)==4:break
    matrix=[]
    for prefix,_ in items:
        vals=[]
        for _,ref in items:
            ids=tok.encode(ref);seq=prefix+ids
            if len(seq)-1>CTX:vals.append(None);continue
            ce=nll(forward(p,mx.array([seq[:-1]]),c,mx),np.array([seq[1:]]))[0,-len(ids):];vals.append(float(ce.sum()/len(ref)/math.log(2)))
        matrix.append(vals)
    valid=[i for i,v in enumerate(matrix) if all(x is not None for x in v)];return {'pool':len(items),'valid':len(valid),'strict_top1':sum(matrix[i][i]<min(v for j,v in enumerate(matrix[i]) if j!=i) for i in valid if len(items)>1),'matrix':matrix,'chance_note':'uniform rank baseline only; generic answer bias and multiple valid replies possible'}

def main(out,technical=False):
    rep={'version':ID,'state':'running','models':[],'runs':[],'brain_writes':0,'tool_calls':0,'eligible_for_gate_decision':False,'smoke_only':True};start=time.monotonic()
    try:
        old=json.loads((ROOT/'old_snapshot.json').read_text())
        if technical:
            from local_brain import digest as dh
            def row(i,text):
                m=[{'role':'user','text':text},{'role':'ahraz','text':'Evet, güzel.'}];return {'source_id':str(i),'source_revision':1,'source_hash':dh(m),'messages':m}
            rs=[row(i,f'Bir örnek {i}') for i in range(12)];fixture={'train':prov(rs[:3]),'validation':prov(rs[3:5]),'excluded':[]};parts,sk=partition(rs,fixture);tok=BPETokenizer.fit([m['text'] for r in parts['A_train'] for m in r['messages']]);assert restore_tokenizer(tok.config()).config()==tok.config()
            for rows in parts.values():arrays(rows,tok);arrays(rows,DropoutView(tok,np.random.default_rng(1)))
            assert [lam('two_phase',s) for s in range(1,N+1)]==[1.]*4+[0.]*4
            c=dict(vocab=tok.vocab_size(),context=CTX,dim=64,heads=4,layers=2,seed=SEED);p=initialize(c);m=TransformerLM(c,p);assert digest(TransformerLM.restore(c,m.checkpoint()).p)==digest(p)
            rep['checks']=['synthetic_partition','role_masks','dropout_character_roundtrip','phase_schedule','checkpoint_roundtrip'];rep['state']='technical_only';return
        import mlx.core as mx
        import mlx.nn as nn
        import mlx.optimizers as optim
        if platform.system()!='Darwin' or platform.machine()!='arm64' or not mx.metal.is_available():raise RuntimeError('Apple Silicon MLX Metal gerekli.')
        mx.set_default_device(mx.gpu);rows=snapshot(os.environ['ORMAN_DATA']);eligible,excluded=eligible_short(rows);parts,sk=partition(eligible,old)
        a,b,av,bv= [parts[k] for k in ('A_train','B_train','A_val','B_val')]
        tok=BPETokenizer.fit([m['text'] for r in a for m in r['messages']]);assert restore_tokenizer(tok.config()).config()==tok.config();rep['snapshot']={'active':len(rows),'parts':{k:prov(v) for k,v in parts.items()},'counts':{k:len(v) for k,v in parts.items()},'excluded':excluded+sk,'old_missing':len(old['train'])+len(old['validation'])-len(a)-len(av),'source_sha256':hashlib.sha256(json.dumps(rows,sort_keys=True,ensure_ascii=False).encode()).hexdigest()};rep['tokenizer']=tok.config();rep['tokenizer_fit_scope']='A_train only';rep['test_policy']='B_test provenance only, no inference, not used for selection. Old A_val previously used in development.'
        c=dict(vocab=tok.vocab_size(),context=CTX,dim=64,heads=4,layers=2,seed=SEED);init=initialize(c);rep['parameters']=sum(v.size for v in init.values());rep['protocol']={'steps_per_phase':N,'seed':SEED,'batch':BATCH,'lr_schedule':[lr(s) for s in range(1,N+1)],'ewc_strength':10.,'replay_fraction':.25,'dropout':.15,'selection':'A_val answer content BPC; smoke winner only wiring'}
        ca,cb=arrays(av,tok),arrays(bv,tok);rng=np.random.default_rng(SEED+20000);pools={k:[tuple(mx.array(v) for v in arrays(rs,DropoutView(tok,rng))) for _ in range(3)] for k,rs in [('a',a),('b',b),('union',a+b)]};mx.eval(pools)
        def loss(p,x,y,am,um,w):
            ce=nn.losses.cross_entropy(forward(p,x,c,mx),y,reduction='none');mask=am+w*um;return (ce*mask).sum()/mask.sum()
        grad=mx.value_and_grad(loss)
        def train(name,arm,initial,mode,steps=N,fisher=None,anchor=None):
            index=len(rep['runs'])+1;emit('LAB_RUN',{'index':index,'total':8,'arm':name});emit('LAB_ELI5',{'text':'Kısa zincir kontrolü: veri, kayıp maskesi ve ağırlık aktarımı. Başarı testi değil.'});p={k:mx.array(v) for k,v in initial.items()};before=digest(p);opt=optim.AdamW(learning_rate=lr(1),weight_decay=.01,bias_correction=True);rg=np.random.default_rng(SEED+10000);curve=[];best=None;bestp=None;beststep=None;sample_counts={'a':0,'b':0,'union':0}
            def objective(p,x,y,am,um,w):
                v=loss(p,x,y,am,um,w)
                if fisher is not None:v=v+5.*sum((fisher[k]*(p[k]-anchor[k])**2).sum() for k in p)
                return v
            vg=mx.value_and_grad(objective) if fisher is not None else grad
            for s in range(1,steps+1):
                opt.learning_rate=lr((s-1)%N+1);pi=int(rg.integers(3));pool=pools['a' if mode=='a' else 'union' if mode=='union' else 'b'][pi];n=len(pool[0]);ix=mx.array(rg.integers(n,size=BATCH).astype(np.int32));batch=tuple(v[ix] for v in pool);k='a' if mode=='a' else 'union' if mode=='union' else 'b';sample_counts[k]+=BATCH
                if mode=='replay':
                    ap=pools['a'][pi];ix2=mx.array(rg.integers(len(ap[0]),size=1).astype(np.int32));batch=tuple(mx.concatenate([x[:3],y[ix2]],axis=0) for x,y in zip(batch,ap));sample_counts['a']+=1;sample_counts['b']-=1
                w=lam(arm,(s-1)%N+1) if mode in ('a','union') else (0. if arm=='two_phase' else lam(arm,s))
                l,g=vg(p,*batch,mx.array(w));p=opt.apply_gradients(g,p);mx.eval(p,opt.state,l);assert np.isfinite(float(l.item()))
                if s in (N//2,N,steps):
                    va=metric(mx,p,c,ca,tok);vb=metric(mx,p,c,cb,tok) if mode!='a' else None;curve.append({'step':s,'A_val':va,'B_val':vb,'loss':float(l.item())});score=va['answer_bpc']
                    if best is None or score<best:best=score;bestp=freeze(p);beststep=s
                emit('LAB_PROGRESS',{'step':s,'steps':steps,'overall_completed':(index-1)*N+s,'overall_planned':9*N,'overall_unit':'ağırlık güncellemesi'})
            assert digest(p)!=before;selected=bestp if mode=='a' else freeze(p);m=TransformerLM(c,selected);restored=TransformerLM.restore(c,m.checkpoint());assert digest(restored.p)==digest(selected);entry={'name':name,'arm':arm,'mode':mode,'initial_sha':before,'selected_sha':digest(selected),'selected_step':beststep if mode=='a' else steps,'curve':curve,'sample_counts':sample_counts,'checkpoint_roundtrip':True,'A_ranking':ranking(mx,{k:mx.array(v) for k,v in selected.items()},c,av,tok)};rep['runs'].append(entry);return selected,entry
        candidates=[train(arm,arm,init,'a') for arm in ARMS];winner,record=min(candidates,key=lambda v:min(x['A_val']['answer_bpc'] for x in v[1]['curve']));arm=record['arm'];rep['smoke_winner']=arm;rep['winner_sha']=digest(winner)
        anchor={k:mx.array(v) for k,v in winner.items()};fisher={k:mx.zeros_like(v) for k,v in anchor.items()};pool=pools['a'][0];count=min(4,len(pool[0]))
        for i in range(count):
            l,g=grad(anchor,*(v[i:i+1] for v in pool),mx.array(0.));fisher={k:fisher[k]+g[k]**2/count for k in fisher};mx.eval(fisher)
        mass=sum(float(mx.sum(v).item()) for v in fisher.values());assert np.isfinite(mass) and mass>0;rep['fisher']={'samples':count,'mass':mass,'method':'mean squared per-dialogue answer loss gradient; empirical diagonal approximation'}
        for branch in BRANCHES:
            if branch=='scratch_union':_,entry=train(branch,arm,init,'union',steps=N*2)
            else:_,entry=train(branch,arm,winner,branch,fisher=fisher if branch=='ewc' else None,anchor=anchor)
            assert entry['initial_sha']==(digest(init) if branch=='scratch_union' else rep['winner_sha'])
        rep['state']='complete';rep['limitations']='Smoke only: one seed, eight updates per regime, no scientific winner, no early stopping claim, no model archive. New means IDs absent from previous snapshot; no timestamp guarantee. Exact normalized-user grouping only; semantic overlap remains. Scratch union has 16 steps vs 8 additional warm steps; actual winner checkpoint may be earlier. All warm optimizers reset. EWC coefficient not tuned. A_val used for selection, B_test not evaluated. Ranking is diagnostic, not semantic proof.'
    except BaseException:
        rep['state']='error';rep['error']=traceback.format_exc();raise
    finally:
        rep['elapsed_seconds']=time.monotonic()-start;Path(out).write_text(json.dumps(rep,ensure_ascii=False,indent=2),encoding='utf-8')
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('mode',nargs='?',default='fresh');ap.add_argument('--steps',type=int,default=N);ap.add_argument('--output',required=True);ap.add_argument('--technical',action='store_true');args=ap.parse_args();assert args.steps==N;main(args.output,args.technical)
