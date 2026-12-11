import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):os.environ[k]='1'
import argparse,json,time,hashlib,base64,traceback,platform
from pathlib import Path
import numpy as np
from local_brain import snapshot
from tokenizer import CharacterTokenizer,BPETokenizer,restore_tokenizer
from baseline import turns,emit
import exam_bank as bank
from ahraz_transformer import TransformerLM,initialize,forward
ID='orman-ahraz-transformer-01';STEPS=1200;SEEDS=(42,83);CTX=192;BATCH=8
ROOT=Path(__file__).resolve().parent

def prov(rows):return [{k:r[k] for k in ('source_id','source_revision','source_hash')} for r in rows]
def prepare(rows):
    prior=json.loads((ROOT/'prior_split.json').read_text());blocked={r['source_id'] for r in bank.reserved(rows)}|{r['source_id'] for r in prior['excluded']};ok=[];skipped=[];t=CharacterTokenizer()
    for r in rows:
        reason=None
        if r['source_id'] in blocked:reason='exam_or_prior_capability'
        elif sum(len(m['text']) for m in r['messages'])>2000:reason='dialogue_over_2000_characters'
        elif any(ch not in t.ids for m in r['messages'] for ch in m['text']):reason='outside_previous_alphabet'
        if reason:skipped.append({**prov([r])[0],'reason':reason})
        else:ok.append(r)
    if not ok:raise ValueError('Eğitime uygun onaylı sohbet yok.')
    if sum(len(m['text'])+1 for r in ok for m in r['messages'] if m['role']=='ahraz')>100000:raise ValueError('Hedef karakter güvenlik bütçesi aşıldı.')
    return ok,skipped

def windows(ts,context=CTX):
    # Every assistant target is scored once per epoch; earlier tokens are context only.
    X=[];Y=[];M=[]
    for t in ts:
        prior=t['prefix'];target=t['target']
        for start in range(0,len(target),context//2):
            part=target[start:start+context//2];history=(prior+target[:start])[-(context-len(part)+1):]
            seq=history+part;xx=seq[:-1];yy=seq[1:];mask=[0]*(len(history)-1)+[1]*len(part);pad=context-len(xx)
            assert len(xx)==len(yy)==len(mask) and pad>=0
            X.append(xx+[0]*pad);Y.append(yy+[0]*pad);M.append(mask+[0]*pad)
    x,y,m=np.array(X,np.int32),np.array(Y,np.int32),np.array(M,np.float32)
    assert int(m.sum())==sum(len(t['target']) for t in ts)
    return x,y,m

def evaluate(model,tok,h,name,train,suite):
    records=[];start=time.monotonic()
    for r in bank.SUITES[suite]['rows']:
        prefix=[];ms=r['messages']
        for i in range(0,len(ms),2):
            u=ms[i]['text'];prefix += [tok.user]+tok.encode(u)+[tok.end,tok.ahraz];g=model.generate(prefix,tok);ref=ms[i+1]['text'] if i+1<len(ms) else None
            records.append(dict(source_id=r['source_id'],turn=i//2,user=u,reference=ref,rubric=r.get('rubric'),generated=g['text'],ended=g['ended'],exact=(g['ended'] and g['text']==ref) if ref is not None else None))
            if ref is not None:prefix+=tok.encode(ref)+[tok.end]
    return dict(schema='orman-exam-result-v1',model=h,model_name=name,suite=suite,suite_sha256=bank.digest(suite),records=records,total=len(records),exact=sum(r['exact'] is True for r in records) if suite=='dialogue-v1' else None,ended=sum(r['ended'] for r in records),provenance_status='source_split_verified',semantic_status='human_review_required',eligible_for_promotion=False,elapsed_seconds=time.monotonic()-start,limitation='Sabit geliştirme sınavı, referans geçmişi; anlam değerlendirmesi gerekli.')

def main(out,quick=False):
    start=time.monotonic();rep=dict(version=ID,state='running',quick=quick,models=[],runs=[],brain_writes=0,tool_calls=0,eligible_for_gate_decision=False)
    try:
        import mlx.core as mx
        import mlx.nn as nn
        import mlx.optimizers as optim
        if platform.system()!='Darwin' or platform.machine()!='arm64' or not mx.metal.is_available():raise RuntimeError('Bu Lab Apple Silicon Metal ve MLX gerektirir. CPU ile sessizce devam edilmez.')
        mx.set_default_device(mx.gpu);rep['device']=str(mx.default_device());rep['mlx_version']=getattr(mx,'__version__','unknown')
        rows=snapshot(os.environ['ORMAN_DATA']);rs,skipped=prepare(rows);texts=[m['text'] for r in rs for m in r['messages']]
        rep['snapshot']={'active_dialogues':len(rows),'training_dialogues':len(rs),'training_turns':sum(len(r['messages'])//2 for r in rs),'excluded':skipped,'source_sha256':hashlib.sha256(json.dumps(rows,ensure_ascii=False,sort_keys=True).encode()).hexdigest()}
        toks=[CharacterTokenizer(),BPETokenizer.fit(texts)];n=2 if quick else STEPS;checks=0
        for ti,tok in enumerate(toks):
            assert restore_tokenizer(tok.config()).config()==tok.config() and all(tok.decode(tok.encode(s))==s for s in texts);checks+=1
            ts=list(turns(rs,tok));x,y,mask=windows(ts);checks+=1
            mx_x,mx_y,mx_m=mx.array(x),mx.array(y),mx.array(mask);mx.eval(mx_x,mx_y,mx_m)
            weights=np.array([1 if k<4 else len(v) for k,v in enumerate(tok.tokens)])
            for si,seed in enumerate(SEEDS):
                i=ti*len(SEEDS)+si;name=f'Transformer · {tok.kind} · {seed}';c=dict(vocab=tok.vocab_size(),context=CTX,dim=64,heads=4,layers=2,seed=seed)
                p={k:mx.array(v) for k,v in initialize(c).items()};opt=optim.AdamW(learning_rate=.001,weight_decay=.01,bias_correction=True);rng=np.random.default_rng(seed+10000);curve=[];seen_tokens=seen_chars=0
                def loss_fn(params,xx,yy,mm):
                    z=forward(params,xx,c,mx);ce=nn.losses.cross_entropy(z,yy,reduction='none');return (ce*mm).sum()/mm.sum()
                step=mx.value_and_grad(loss_fn)
                # Causal invariance and reference inference agreement before training.
                probe=x[:1,:12];a=np.array(forward(p,mx.array(probe),c,mx));b=forward({k:np.array(v) for k,v in p.items()},probe,c);assert np.allclose(a,b,rtol=2e-3,atol=2e-4);checks+=1
                changed=probe.copy();changed[:,-1]=(changed[:,-1]+1)%c['vocab'];assert np.allclose(a[:,:-1],np.array(forward(p,mx.array(changed),c,mx))[:,:-1],atol=2e-5);checks+=1
                before=np.array(p['O']).copy();emit('LAB_RUN',{'index':i+1,'total':4,'arm':name});emit('LAB_ELI5',{'text':'Ahraz, önceki kelimelere dikkat ederek kendi cevaplarını öğreniyor. Yalnız cevaplar eğitim hedefi.'})
                for s in range(1,n+1):
                    ix=rng.integers(0,len(x),size=BATCH);mi=mx.array(ix.astype(np.int32));l,g=step(p,mx_x[mi],mx_y[mi],mx_m[mi]);p=opt.apply_gradients(g,p);mx.eval(p,opt.state,l);loss=float(l.item());assert np.isfinite(loss)
                    seen_tokens+=int(mask[ix].sum());seen_chars+=int((weights[y[ix]]*mask[ix]).sum())
                    if s%25==0 or s==n:emit('LAB_PROGRESS',{'step':s,'steps':n,'overall_completed':i*n+s,'overall_planned':4*n,'overall_unit':'ağırlık güncellemesi'})
                    if s%100==0 or s==n:curve.append({'step':s,'batch_nll_per_token':loss,'sampled_target_tokens':seen_tokens})
                assert not np.array_equal(before,np.array(p['O']));checks+=1
                model=TransformerLM(c,{k:np.array(v) for k,v in p.items()},backend='mlx');ck=model.checkpoint();sha=hashlib.sha256(base64.b64decode(ck)).hexdigest();restore=TransformerLM.restore(c,ck,backend='mlx');assert np.array_equal(np.array(forward(model.p,mx.array(probe),c,mx)),np.array(forward(restore.p,mx.array(probe),c,mx)));checks+=1
                records=[]
                for t in ts:
                    g=restore.generate(t['prefix'],tok);records.append(dict(source_id=t['source_id'],turn=t['turn'],user=t['user'],reference=t['reference'],generated=g['text'],ended=g['ended'],exact=g['ended'] and g['text']==t['reference']))
                entry=dict(name=name,architecture='transformer-mlx-v1',seed=seed,model_config=c,tokenizer=tok.config(),parameters=sum(v.size for v in model.p.values()),checkpoint={'format':'numpy-npz-base64-v1','weights':ck,'sha256':sha},provenance={'train':prov(rs),'holdout':[r['source_id'] for r in bank.HOLDOUT],'exam_bank_sha256':bank.digest('dialogue-v1'),'transfer_bank_sha256':bank.digest('transfer-v1')},training_dialogues=len(rs),training_turns=len(ts),training_target_tokens=int(mask.sum()),sampled_target_tokens=seen_tokens,sampled_decoded_characters_including_end=seen_chars,training_curve=curve,train={'turns':len(records),'exact':sum(r['exact'] for r in records),'records':records},serialization_pass=True)
                entry['exam_results']={suite:evaluate(restore,tok,sha,name,rs,suite) for suite in bank.SUITES};rep['models'].append(entry);rep['runs'].append({'arm':name,'status':'technical_only' if quick else 'complete'})
        rep['unit_checks']=checks;rep['state']='technical_only' if quick else 'complete'
        rep['limitations']='İki seed; aynı model boyutu ve güncelleme sayısı, eşit FLOP veya hedef token/karakter bütçesi değil. Önceki MLP ile doğrudan nedensel mimari kıyası yapılamaz. 192 token bağlam; eski alfabe dışı kayıtlar ve 2000 karakter üzeri sohbetler raporlanarak dışlanır. Sabit sınavlar geliştirme ölçüsüdür, referans geçmişi kullanılır, anlam doğruluğu insan incelemesi gerektirir. Araç yok. Otomatik terfi yok.'
    except BaseException:
        rep['state']='error';rep['error']=traceback.format_exc();raise
    finally:
        rep['elapsed_seconds']=time.monotonic()-start;Path(out).write_text(json.dumps(rep,ensure_ascii=False,indent=2),encoding='utf-8')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',nargs='?',default='fresh');p.add_argument('--steps',type=int,default=STEPS);p.add_argument('--output',required=True);p.add_argument('--quick',action='store_true');a=p.parse_args();assert a.steps==STEPS;main(a.output,a.quick)
