"""Validation-selected training budget and BPE merge dropout. No Brain writes."""
import argparse,base64,hashlib,json,math,os,platform,time,traceback
from pathlib import Path
import numpy as np
from transformer_train import prepare, windows, evaluate, prov, CTX
from baseline import turns,emit
from local_brain import snapshot
from tokenizer import CharacterTokenizer,BPETokenizer,restore_tokenizer
from ahraz_transformer import initialize,forward,TransformerLM
import exam_bank as bank
ID='orman-ezberin-siniri-01';STEPS=1200;SEEDS=(42,83,121);MILESTONES=(100,300,600,1200);BATCH=8
ARMS=('bpe','bpe-merge-dropout')

def split(rows):
    # Union dialogues sharing any normalized user utterance; deterministic group holdout.
    parent=list(range(len(rows)));seen={}
    def root(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]];i=parent[i]
        return i
    for i,r in enumerate(rows):
        for m in r['messages']:
            if m['role']!='user':continue
            k=bank.norm(m['text'])
            if k in seen:parent[root(i)]=root(seen[k])
            else:seen[k]=i
    groups={}
    for i,r in enumerate(rows):groups.setdefault(root(i),[]).append(r)
    gs=sorted(groups.values(),key=lambda g:hashlib.sha256(('validation-v1:'+min(r['source_id'] for r in g)).encode()).hexdigest())
    val=[];train=[];target=max(1,round(len(rows)*.2))
    for g in gs:
        if len(val)<target and len(rows)-len(val)-len(g)>=max(2,len(rows)//2):val+=g
        else:train+=g
    if not train or not val:raise ValueError('Bağımsız doğrulama için yeterli ayrık sohbet grubu yok.')
    us=lambda rs:{bank.norm(m['text']) for r in rs for m in r['messages'] if m['role']=='user'}
    assert not us(train)&us(val)
    return train,val

class DropoutView:
    """Training-only stochastic merge pass; canonical tokenizer remains unchanged."""
    def __init__(self,tok,rng,p=.15):self.tok=tok;self.rng=rng;self.p=p
    def __getattr__(self,k):return getattr(self.tok,k)
    def encode(self,text):
        CharacterTokenizer().encode(text);s=list(text)
        for a,b in self.tok.merges:
            o=[];i=0
            while i<len(s):
                if i+1<len(s) and s[i]==a and s[i+1]==b and self.rng.random()>=self.p:o.append(a+b);i+=2
                else:o.append(s[i]);i+=1
            s=o
        return [self.tok.ids[t] for t in s]

def eligible_short(rows):
    eligible,skipped=prepare(rows);keep=[]
    for row in eligible:
        if all(len(t['prefix'])+len(t['target'])<=CTX+1 for t in turns([row],CharacterTokenizer())):keep.append(row)
        else:skipped.append({**prov([row])[0],'reason':'full_dialogue_exceeds_shared_character_context'})
    return keep,skipped

def dataset(rows,tok):
    # Exactly one window per assistant turn, full untruncated text for both arms.
    ts=list(turns(rows,tok));X=[];Y=[];M=[]
    for t in ts:
        seq=t['prefix']+t['target'];n=len(seq)-1;pad=CTX-n
        assert pad>=0
        X.append(seq[:-1]+[0]*pad);Y.append(seq[1:]+[0]*pad)
        M.append([0]*(len(t['prefix'])-1)+[1]*len(t['target'])+[0]*pad)
    return ts,(np.array(X,np.int32),np.array(Y,np.int32),np.array(M,np.float32))

def score_np(z,y,m,end=3):
    z=z.astype(np.float64);a=z-z.max(axis=-1,keepdims=True)
    ce=np.log(np.exp(a).sum(axis=-1))-np.take_along_axis(a,y[...,None],axis=-1)[...,0]
    return float((ce*m*(y!=end)).sum()),float((ce*m).sum())

def metric(mx,p,c,arrays,chars):
    x,y,m=arrays;content=total=0.
    for i in range(0,len(x),8):
        z=np.array(forward(p,mx.array(x[i:i+8]),c,mx));a,b=score_np(z,y[i:i+8],m[i:i+8]);content+=a;total+=b
    return {'bpc':content/(math.log(2)*chars),'bits_per_character_including_end':total/(math.log(2)*chars),'target_characters':chars,'target_tokens':int(m.sum())}

def chars(ts):return sum(len(t['reference']) for t in ts)
def main(out,quick=False):
    start=time.monotonic();rep={'version':ID,'state':'running','quick':quick,'models':[],'runs':[],'brain_writes':0,'tool_calls':0,'eligible_for_gate_decision':False}
    try:
        import mlx.core as mx
        import mlx.nn as nn
        import mlx.optimizers as optim
        if platform.system()!='Darwin' or platform.machine()!='arm64' or not mx.metal.is_available():raise RuntimeError('Apple Silicon Metal ve MLX gerekli.')
        mx.set_default_device(mx.gpu);rep['device']=str(mx.default_device())
        rows=snapshot(os.environ['ORMAN_DATA']);eligible,skipped=eligible_short(rows);train,val=split(eligible)
        texts=[m['text'] for r in train for m in r['messages']];bpe=BPETokenizer.fit(texts)
        rep['snapshot']={'active_dialogues':len(rows),'eligible_dialogues':len(eligible),'training_dialogues':len(train),'validation_dialogues':len(val),'train':prov(train),'validation':prov(val),'excluded':skipped,'source_sha256':hashlib.sha256(json.dumps(rows,sort_keys=True,ensure_ascii=False).encode()).hexdigest()}
        rep['protocol']={'arms':list(ARMS),'seeds':list(SEEDS),'steps':STEPS,'milestones':list(MILESTONES),'max_raw_context_units':CTX+1,'batch':BATCH,'dropout_p':.15,'selection':'minimum validation BPC including END, after step 0; tie earliest'}
        rep['selection_metric']='validation bits per reference character including END; lowest at fixed milestones; ties earliest';rep['validation_policy']='User utterance overlap grouped; not a semantic or near-duplicate guarantee. Exam never used in selection.'
        n=2 if quick else STEPS;milestones=(2,) if quick else MILESTONES
        for ai,arm in enumerate(ARMS):
            tok=bpe
            assert restore_tokenizer(tok.config()).config()==tok.config()
            ts,ta=dataset(train,tok);vs,va=dataset(val,tok)
            for si,seed in enumerate(SEEDS):
                index=ai*len(SEEDS)+si;name=f'Ezberin Sınırı · {arm} · {seed}'
                c=dict(vocab=tok.vocab_size(),context=CTX,dim=64,heads=4,layers=2,seed=seed)
                p={k:mx.array(v) for k,v in initialize(c).items()};opt=optim.AdamW(learning_rate=.001,weight_decay=.01,bias_correction=True)
                rng=np.random.default_rng(seed+10000);drng=np.random.default_rng(seed+20000);prng=np.random.default_rng(seed+30000)
                def loss_fn(params,x,y,m):
                    z=forward(params,x,c,mx);ce=nn.losses.cross_entropy(z,y,reduction='none');return (ce*m).sum()/m.sum()
                step=mx.value_and_grad(loss_fn)
                pools=[ta] if ai==0 else [dataset(train,DropoutView(tok,drng))[1] for _ in range(2 if quick else 12)]
                # Each variant represents exactly the same approved target characters.
                for _,yy,mm in pools:
                    lengths=np.array([0 if j<4 else len(s) for j,s in enumerate(tok.tokens)])
                    assert np.array_equal((lengths[yy]*mm).sum(axis=1),np.array([len(t['reference']) for t in ts]))
                mp=[tuple(mx.array(a) for a in pool) for pool in pools];mx.eval(mp)
                curve=[{'step':0,'validation':metric(mx,p,c,va,chars(vs)),'training':metric(mx,p,c,ta,chars(ts)),'sampled_target_tokens':0,'sampled_target_characters':0}];best=None;best_p=None;best_step=None;seen_chars=seen_tokens=0
                emit('LAB_RUN',{'index':index+1,'total':6,'arm':name});emit('LAB_ELI5',{'text':'Ahraz yalnız eğitim sohbetlerinden öğreniyor. Ayrı doğrulama sohbetleri en iyi eğitim adımını seçiyor; Exam bu seçime katılmıyor.'})
                for s in range(1,n+1):
                    pi=int(prng.integers(len(mp))) if ai==1 else 0;x,y,m=mp[pi];ix=rng.integers(0,len(pools[pi][0]),size=BATCH).astype(np.int32);mi=mx.array(ix)
                    loss,g=step(p,x[mi],y[mi],m[mi]);p=opt.apply_gradients(g,p);mx.eval(p,opt.state,loss);assert np.isfinite(float(loss.item()))
                    yy,mm=pools[pi][1][ix],pools[pi][2][ix];seen_tokens+=int(mm.sum());seen_chars+=int((lengths[yy]*mm).sum())
                    if s in milestones:
                        v=metric(mx,p,c,va,chars(vs));t=metric(mx,p,c,ta,chars(ts));value=v['bits_per_character_including_end']
                        curve.append({'step':s,'validation':v,'training':t,'sampled_target_tokens':seen_tokens,'sampled_target_characters':seen_chars})
                        if best is None or value<best:best=value;best_step=s;best_p={k:np.array(a).copy() for k,a in p.items()}
                    if s%50==0 or s==n:emit('LAB_PROGRESS',{'step':s,'steps':n,'overall_completed':index*n+s,'overall_planned':6*n,'overall_unit':'ağırlık güncellemesi'})
                model=TransformerLM(c,best_p,backend='mlx');ck=model.checkpoint();sha=hashlib.sha256(base64.b64decode(ck)).hexdigest();restored=TransformerLM.restore(c,ck,backend='mlx')
                assert np.array_equal(np.array(forward(model.p,mx.array(ta[0][:1,:12]),c,mx)),np.array(forward(restored.p,mx.array(ta[0][:1,:12]),c,mx)))
                def generations(items):
                    result=[]
                    for t in items:
                        g=restored.generate(t['prefix'],tok);result.append(dict(source_id=t['source_id'],turn=t['turn'],user=t['user'],reference=t['reference'],generated=g['text'],ended=g['ended'],exact=g['ended'] and g['text']==t['reference']))
                    return {'turns':len(result),'exact':sum(r['exact'] for r in result),'records':result}
                entry=dict(name=name,architecture='transformer-mlx-v1',seed=seed,model_config=c,tokenizer=tok.config(),parameters=sum(v.size for v in best_p.values()),checkpoint={'format':'numpy-npz-base64-v1','weights':ck,'sha256':sha},provenance={'train':prov(train),'validation':prov(val),'holdout':[r['source_id'] for r in bank.HOLDOUT],'exam_bank_sha256':bank.digest('dialogue-v1'),'transfer_bank_sha256':bank.digest('transfer-v1')},training_dialogues=len(train),training_turns=len(ts),training_target_tokens=int(ta[2].sum()),training_curve=curve,selected_step=best_step,selection_metric=best,training_variant=arm,dropout_probability=.15 if ai==1 else 0.,dropout_variant_count=len(pools),train=generations(ts),validation=generations(vs),serialization_pass=True)
                entry['exam_results']={suite:evaluate(restored,tok,sha,name,train,suite) for suite in bank.SUITES};rep['models'].append(entry);rep['runs'].append({'arm':name,'status':'technical_only' if quick else 'complete'})
        # Check the pairing, including every milestone's character budget.
        for seed in SEEDS:
            a,b=[e for e in rep['models'] if e['seed']==seed]
            assert a['model_config']==b['model_config'] and a['tokenizer']==b['tokenizer']
            assert [x['sampled_target_characters'] for x in a['training_curve']]==[x['sampled_target_characters'] for x in b['training_curve']]
        rep['paired_character_exposure_verified']=True
        rep['state']='technical_only' if quick else 'complete'
        rep['limitations']='Same BPE vocabulary, parameter count, seed, steps and paired target character exposure; identical untruncated raw contexts. Short dialogues only; longer dialogues excluded and reported. Token counts and per-token training loss differ; this is not equal FLOP. Dropout is a simplified stochastic per-occurrence merge pass with 12 precomputed segmentations, not exact published algorithm. BPC uses canonical segmentation likelihood, not marginal string probability. Validation is used for checkpoint selection; fixed exams are development tests, reference histories; no semantic automatic grading. No oracle morphology, external corpus, or new exam. No promotion.'
    except BaseException:
        rep['state']='error';rep['error']=traceback.format_exc();raise
    finally:
        rep['elapsed_seconds']=time.monotonic()-start;Path(out).write_text(json.dumps(rep,ensure_ascii=False,indent=2),encoding='utf-8')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',nargs='?',default='fresh');p.add_argument('--steps',type=int,default=STEPS);p.add_argument('--output',required=True);p.add_argument('--quick',action='store_true');a=p.parse_args();assert a.steps==STEPS;main(a.output,a.quick)
