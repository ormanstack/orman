import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):os.environ[k]='1'
import argparse,json,time,hashlib,base64,traceback
from pathlib import Path
import numpy as np
from model import TinyLM
from tokenizer import CharacterTokenizer,BPETokenizer,restore_tokenizer
from local_brain import snapshot
from baseline import turns,arrays,assess,emit,unit,norm,batched_loss
import exam_bank as bank
from exam_eval import evaluate
ROOT=Path(__file__).resolve().parent
ID='orman-kelimelerin-dunyasi-02';STEPS=600;SEEDS=(42,17,83)
def prov(rows):return [{k:r[k] for k in ('source_id','source_revision','source_hash')} for r in rows]
def prepare(rows):
    prior=json.loads((ROOT/'prior_split.json').read_text()); forbidden={r['source_id'] for r in bank.reserved(rows)}|{r['source_id'] for r in prior['excluded']}
    full=[r for r in rows if r['source_id'] not in forbidden]
    if not full:raise ValueError('Onaylı eğitim sohbeti yok.')
    assert not ({norm(m['text']) for r in full for m in r['messages'] if m['role']=='user'} & {bank.norm(m['text']) for v in bank.SUITES.values() for r in v['rows'] for m in r['messages'] if m['role']=='user'})
    # Keep the same alphabet, context and merge budget as Lab 01. Do not silently normalize source text.
    accepted=[]; skipped=[]; alphabet=CharacterTokenizer()
    for row in full:
        texts=[m['text'] for m in row['messages']]
        why=None
        if sum(map(len,texts))>2000:why='dialogue_over_2000_characters'
        elif any(c not in alphabet.ids for text in texts for c in text):why='outside_previous_alphabet'
        if why:skipped.append({**prov([row])[0],'reason':why})
        else:accepted.append(row)
    if not accepted:raise ValueError('Önceki tokenizer ile uyumlu onaylı sohbet yok.')
    previous=json.loads((ROOT/'previous_cohort.json').read_text()); current={tuple(x[k] for k in ('source_id','source_revision','source_hash')):x for x in accepted}
    key=lambda x:tuple(x[k] for k in ('source_id','source_revision','source_hash'))
    old=[current[key(x)] for x in previous if key(x) in current]; missing=[x for x in previous if key(x) not in current]
    if not old:raise ValueError('Önceki onaylı veri kohortu artık bulunamadı.')
    oldkeys={key(x) for x in old};new=[x for x in accepted if key(x) not in oldkeys]
    full=old+new
    if sum(len(m['text'])+1 for r in full for m in r['messages'] if m['role']=='ahraz')>100000:raise ValueError('100.000 hedef karakter güvenlik bütçesi aşıldı; daha küçük kontrollü eğitim gerekli.')
    return old,full,sorted(forbidden),skipped,missing
def token_lengths(tok,texts):
    return {'characters':sum(len(s) for s in texts),'tokens':sum(len(tok.encode(s)) for s in texts),'utf8_bytes':sum(len(s.encode()) for s in texts)}
def main(out,quick=False):
    start=time.monotonic();rep=dict(version=ID,state='running',quick=quick,brain_writes=0,tool_calls=0,eligible_for_gate_decision=False,models=[],runs=[])
    try:
        data=os.environ.get('ORMAN_DATA')
        if not data:raise ValueError('Orman yerel veri yolu eksik; Lab üzerinden başlat.')
        rows=snapshot(data);old,full,excluded,skipped,missing=prepare(rows)
        testtexts=[m['text'] for suite in bank.SUITES.values() for r in suite['rows'] for m in r['messages']]
        checks=0; arms=[]; rep['tokenizer_metrics']={}
        rep['snapshot']={'active_dialogues':len(rows),'active_turns':sum(len(r['messages'])//2 for r in rows),'previous_training_dialogues':len(old),'training_dialogues':len(full),'training_turns':sum(len(r['messages'])//2 for r in full),'additional_dialogues':len(full)-len(old),'previous_cohort_exact':not missing,'missing_or_changed_previous':missing,'excluded_exam_or_capability_ids':excluded,'excluded_tokenizer_or_length':skipped,'source_sha256':hashlib.sha256(json.dumps(rows,ensure_ascii=False,sort_keys=True).encode()).hexdigest()}
        for cohort,rs in [('onceki',old),('guncel',full)]:
            texts=[m['text'] for r in rs for m in r['messages']]; char=CharacterTokenizer();bpe=BPETokenizer.fit(texts);toks=[char,bpe]
            for t in toks:
                assert all(t.decode(t.encode(s))==s for s in texts+testtexts);checks+=1
                assert restore_tokenizer(t.config()).config()==t.config();checks+=1
                checks+=unit(t)
            assert BPETokenizer.fit(texts).config()==bpe.config();checks+=1
            rep['tokenizer_metrics'][cohort]={t.kind:{'vocab':t.vocab_size(),'train':token_lengths(t,texts),'exam':token_lengths(t,testtexts),'config':t.config()} for t in toks}
            arms.extend((cohort,rs,seed,tok) for seed in SEEDS for tok in toks)
        n=2 if quick else STEPS;total=len(arms)
        for i,(cohort,rs,seed,tok) in enumerate(arms):
            name=f'{cohort} · {tok.kind} · {seed}';m=TinyLM(tok.vocab_size(),seed=seed);ts=list(turns(rs,tok));x,y=arrays(m,ts)
            weights=np.array([len(tok.tokens[k]) if k>=4 else 1 for k in range(tok.vocab_size())]);mass=weights[y];rng=np.random.default_rng(seed+10000);curve=[];seen_tokens=seen_chars=0
            emit('LAB_RUN',{'index':i+1,'total':total,'arm':name});emit('LAB_ELI5',{'text':'Eski ve güncel onaylı sohbetlerle karakter ve kelime parçaları karşılaştırılıyor. Sınav eğitime girmiyor.'})
            for s in range(1,n+1):
                # Approx. 32 decoded characters per update, EOS counts as one; no more than one token overshoot.
                candidates=rng.integers(0,len(y),size=32);k=int(np.searchsorted(np.cumsum(mass[candidates]),32))+1;ix=candidates[:k];seen_tokens+=len(ix);seen_chars+=int(mass[ix].sum());loss=m.train(x[ix],y[ix]);assert np.isfinite(loss)
                if s%25==0 or s==n:emit('LAB_PROGRESS',{'step':s,'steps':n,'overall_completed':i*n+s,'overall_planned':total*n,'overall_unit':'ağırlık güncellemesi'})
                if s%100==0 or s==n:curve.append({'step':s,'train_nll_per_token':batched_loss(m,x,y)})
            ck=m.checkpoint();sha=hashlib.sha256(base64.b64decode(ck)).hexdigest();r=TinyLM.restore(m.config,ck);assert np.array_equal(m.forward(x[:2])[2],r.forward(x[:2])[2]);checks+=1
            entry=dict(name=name,cohort=cohort,seed=seed,architecture='mlp-v1',model_config=m.config,tokenizer=tok.config(),parameters=sum(p.size for p in m.p.values()),checkpoint={'format':'numpy-npz-base64-v1','weights':ck,'sha256':sha},provenance={'train':prov(rs),'holdout':[r['source_id'] for r in bank.HOLDOUT],'exam_bank_sha256':bank.digest('dialogue-v1'),'transfer_bank_sha256':bank.digest('transfer-v1')},training_dialogues=len(rs),training_turns=len(ts),training_target_tokens=len(y),sampled_target_tokens=seen_tokens,sampled_decoded_characters_including_end=seen_chars,training_curve=curve,train=assess(m,tok,ts),serialization_pass=True)
            entry['exam_results']={suite:evaluate(entry,sha,suite) for suite in bank.SUITES};rep['models'].append(entry);rep['runs'].append({'arm':name,'status':'technical_only' if quick else 'complete'})
        rep['unit_checks']=checks;rep['exam_summary']=[{'model':m['name'],'parameters':m['parameters'],'sampled_target_tokens':m['sampled_target_tokens'],'sampled_characters':m['sampled_decoded_characters_including_end'],'suites':{k:{f:v[f] for f in ('suite_sha256','total','exact','ended','provenance_status','semantic_status','eligible_for_promotion')} for k,v in m['exam_results'].items()}} for m in rep['models']]
        rep['state']='technical_only' if quick else 'complete';rep['limitations']='Önceki kohort yalnız halen onaylı aynı sürümlerden oluşur. Yeni veri yoksa veya eski kayıtlar değiştiyse raporda belirtilir; güncel kohort eski+uygun yeni kayıtlardır. 2000 karakteri aşan veya eski alfabeye uymayan sohbetler raporlanarak dışlanır. 100.000 hedef karakter üstünde deney durur. Aynı adım bütçesi daha çok veride daha az örnek başına tekrar demektir; kaynak kalitesi ve miktarı ayrıştırılamaz. Küçük veri, sabit geliştirme sınavı; insan anlam değerlendirmesi gerekli. Aynı gövde ve 600 adım, yaklaşık eşit örneklenen hedef karakter sayısı; tam eşit FLOP, parametre sayısı, token sayısı veya bağlam karakter uzunluğu değil. Üretim sınırı önceki sınavla aynı 120 token; BPE için daha uzun metin mümkün. Eğitim kaybı tokenlar arasında doğrudan karşılaştırılmaz. Yakın anlam kopyaları tamamen dışlanamaz. BPE yalnız eğitim metinlerinde öğrenilir; mevcut alfabe dışındaki karakterler desteklenmez. Bağımsız Exam 0.9.59 bu deneysel tokenizer ve rapor sürümünü henüz tanımaz; Lab aynı sınav bankasını kendi içinde çalıştırır. Terfi yok.'
    except BaseException:
        rep['state']='error';rep['error']=traceback.format_exc();raise
    finally:
        rep['elapsed_seconds']=time.monotonic()-start;Path(out).write_text(json.dumps(rep,ensure_ascii=False,indent=2),encoding='utf-8')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',nargs='?',default='fresh');p.add_argument('--steps',type=int,default=STEPS);p.add_argument('--output',required=True);p.add_argument('--quick',action='store_true');a=p.parse_args();assert a.steps==STEPS;main(a.output,a.quick)
