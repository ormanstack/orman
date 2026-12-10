import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):os.environ[k]='1'
import argparse,json,time,hashlib,base64,traceback
from pathlib import Path
import numpy as np
from model import TinyLM
from tokenizer import CharacterTokenizer,BPETokenizer,restore_tokenizer
from local_brain import snapshot
from baseline import turns,arrays,assess,emit,unit,norm
import exam_bank as bank
from exam_eval import evaluate
ROOT=Path(__file__).resolve().parent
ID='orman-kelimelerin-dunyasi-01';STEPS=600;SEEDS=(42,17,83)
def prov(rows):return [{k:r[k] for k in ('source_id','source_revision','source_hash')} for r in rows]
def prepare(rows):
    prior=json.loads((ROOT/'prior_split.json').read_text()); forbidden={r['source_id'] for r in bank.reserved(rows)}|{r['source_id'] for r in prior['excluded']}
    full=[r for r in rows if r['source_id'] not in forbidden]
    if not full:raise ValueError('Onaylı eğitim sohbeti yok.')
    assert not ({norm(m['text']) for r in full for m in r['messages'] if m['role']=='user'} & {bank.norm(m['text']) for v in bank.SUITES.values() for r in v['rows'] for m in r['messages'] if m['role']=='user'})
    return full,sorted(forbidden)
def token_lengths(tok,texts):
    return {'characters':sum(len(s) for s in texts),'tokens':sum(len(tok.encode(s)) for s in texts),'utf8_bytes':sum(len(s.encode()) for s in texts)}
def main(out,quick=False):
    start=time.monotonic();rep=dict(version=ID,state='running',quick=quick,brain_writes=0,tool_calls=0,eligible_for_gate_decision=False,models=[],runs=[])
    try:
        data=os.environ.get('ORMAN_DATA')
        if not data:raise ValueError('Orman yerel veri yolu eksik; Lab üzerinden başlat.')
        rows=snapshot(data);full,excluded=prepare(rows)
        texts=[m['text'] for r in full for m in r['messages']];testtexts=[m['text'] for suite in bank.SUITES.values() for r in suite['rows'] for m in r['messages']]
        char=CharacterTokenizer();bpe=BPETokenizer.fit(texts);toks=[char,bpe];checks=0
        for t in toks:
            assert all(t.decode(t.encode(s))==s for s in texts+testtexts);checks+=1
            assert restore_tokenizer(t.config()).config()==t.config();checks+=1
            checks+=unit(t)
        assert BPETokenizer.fit(texts).config()==bpe.config();checks+=1
        rep['snapshot']={'active_dialogues':len(rows),'active_turns':sum(len(r['messages'])//2 for r in rows),'training_dialogues':len(full),'training_turns':sum(len(r['messages'])//2 for r in full),'source_sha256':hashlib.sha256(json.dumps(rows,ensure_ascii=False,sort_keys=True).encode()).hexdigest(),'excluded_ids':excluded}
        rep['tokenizer_metrics']={t.kind:{'vocab':t.vocab_size(),'train':token_lengths(t,texts),'exam':token_lengths(t,testtexts),'config':t.config()} for t in toks}
        n=2 if quick else STEPS; total=6
        for i,(seed,tok) in enumerate((s,t) for s in SEEDS for t in toks):
            name=f'{tok.kind} · {seed}';m=TinyLM(tok.vocab_size(),seed=seed);ts=list(turns(full,tok));x,y=arrays(m,ts)
            weights=np.array([len(tok.tokens[k]) if k>=4 else 1 for k in range(tok.vocab_size())]);mass=weights[y];rng=np.random.default_rng(seed+10000);curve=[];seen_tokens=seen_chars=0
            emit('LAB_RUN',{'index':i+1,'total':total,'arm':name});emit('LAB_ELI5',{'text':'Aynı onaylı sohbetlerle karakter ve kelime parçaları karşılaştırılıyor. Sınav sözlüğe veya eğitime girmiyor.'})
            for s in range(1,n+1):
                # Approx. 32 decoded characters per update, EOS counts as one; no more than one token overshoot.
                candidates=rng.integers(0,len(y),size=32);k=int(np.searchsorted(np.cumsum(mass[candidates]),32))+1;ix=candidates[:k];seen_tokens+=len(ix);seen_chars+=int(mass[ix].sum());loss=m.train(x[ix],y[ix]);assert np.isfinite(loss)
                if s%25==0 or s==n:emit('LAB_PROGRESS',{'step':s,'steps':n,'overall_completed':i*n+s,'overall_planned':total*n,'overall_unit':'ağırlık güncellemesi'})
                if s%100==0 or s==n:curve.append({'step':s,'train_nll_per_token':m.loss(x,y)})
            ck=m.checkpoint();sha=hashlib.sha256(base64.b64decode(ck)).hexdigest();r=TinyLM.restore(m.config,ck);assert np.array_equal(m.forward(x[:2])[2],r.forward(x[:2])[2]);checks+=1
            entry=dict(name=name,architecture='mlp-v1',model_config=m.config,tokenizer=tok.config(),parameters=sum(p.size for p in m.p.values()),checkpoint={'format':'numpy-npz-base64-v1','weights':ck,'sha256':sha},provenance={'train':prov(full),'holdout':[r['source_id'] for r in bank.HOLDOUT],'exam_bank_sha256':bank.digest('dialogue-v1'),'transfer_bank_sha256':bank.digest('transfer-v1')},training_dialogues=len(full),training_turns=len(ts),training_target_tokens=len(y),sampled_target_tokens=seen_tokens,sampled_decoded_characters_including_end=seen_chars,training_curve=curve,train=assess(m,tok,ts),serialization_pass=True)
            entry['exam_results']={suite:evaluate(entry,sha,suite) for suite in bank.SUITES};rep['models'].append(entry);rep['runs'].append({'arm':name,'status':'technical_only' if quick else 'complete'})
        rep['unit_checks']=checks;rep['exam_summary']=[{'model':m['name'],'parameters':m['parameters'],'sampled_target_tokens':m['sampled_target_tokens'],'sampled_characters':m['sampled_decoded_characters_including_end'],'suites':{k:{f:v[f] for f in ('suite_sha256','total','exact','ended','provenance_status','semantic_status','eligible_for_promotion')} for k,v in m['exam_results'].items()}} for m in rep['models']]
        rep['state']='technical_only' if quick else 'complete';rep['limitations']='Küçük veri, sabit geliştirme sınavı; insan anlam değerlendirmesi gerekli. Aynı gövde ve 600 adım, yaklaşık eşit örneklenen hedef karakter sayısı; tam eşit FLOP, parametre sayısı, token sayısı veya bağlam karakter uzunluğu değil. Üretim sınırı önceki sınavla aynı 120 token; BPE için daha uzun metin mümkün. Eğitim kaybı tokenlar arasında doğrudan karşılaştırılmaz. Yakın anlam kopyaları tamamen dışlanamaz. BPE yalnız eğitim metinlerinde öğrenilir; mevcut alfabe dışındaki karakterler desteklenmez. Bağımsız Exam 0.9.59 bu deneysel tokenizer ve rapor sürümünü henüz tanımaz; Lab aynı sınav bankasını kendi içinde çalıştırır. Terfi yok.'
    except BaseException:
        rep['state']='error';rep['error']=traceback.format_exc();raise
    finally:
        rep['elapsed_seconds']=time.monotonic()-start;Path(out).write_text(json.dumps(rep,ensure_ascii=False,indent=2),encoding='utf-8')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',nargs='?',default='fresh');p.add_argument('--steps',type=int,default=STEPS);p.add_argument('--output',required=True);p.add_argument('--quick',action='store_true');a=p.parse_args();assert a.steps==STEPS;main(a.output,a.quick)
