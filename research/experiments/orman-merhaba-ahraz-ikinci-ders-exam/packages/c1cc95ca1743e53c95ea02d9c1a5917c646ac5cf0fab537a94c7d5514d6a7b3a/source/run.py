import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):os.environ[k]='1'
import argparse,json,time,hashlib,base64,traceback
from pathlib import Path
import numpy as np
from model import TinyLM
from recurrent import RecurrentLM
from tokenizer import build_tokenizer
from local_brain import snapshot
from baseline import turns,arrays,assess,emit,unit
import exam_bank as bank
from exam_eval import evaluate
ROOT=Path(__file__).resolve().parent
ID='orman-merhaba-ahraz-ikinci-ders';STEPS=600

def provenance(rows):return [{k:r[k] for k in ('source_id','source_revision','source_hash')} for r in rows]
def prepare(rows):
    prior=json.loads((ROOT/'prior_split.json').read_text());byid={r['source_id']:r for r in rows};forbidden={r['source_id'] for r in bank.reserved(rows)}|{r['source_id'] for r in prior['excluded']}
    full=[r for r in rows if r['source_id'] not in forbidden];eligible={r['source_id']:r for r in full}
    old=[]
    for ref in prior['train']:
        r=eligible.get(ref['source_id'])
        if r and all(r[k]==ref[k] for k in ('source_id','source_revision','source_hash')):old.append(r)
    # Do not silently compare a changed/revoked historical training set against old data.
    if len(old)!=len(prior['train']):raise ValueError('Önceki eğitim verisi değiştirilmiş veya onayı geri alınmış. Eski veri kolu aynı tutulamadı; araştırma durduruldu.')
    if not full:raise ValueError('Onaylı eğitim sohbeti yok.')
    return old,full,sorted(forbidden)

def main(out,quick=False):
    start=time.monotonic();rep=dict(version=ID,state='running',quick=quick,brain_writes=0,tool_calls=0,eligible_for_gate_decision=False,models=[],runs=[])
    try:
        data=os.environ.get('ORMAN_DATA')
        if not data:raise ValueError('Orman yerel veri yolu eksik; Lab üzerinden başlat.')
        rows=snapshot(data);old,full,excluded=prepare(rows);tok=build_tokenizer();rep['unit_checks']=unit(tok);rep['snapshot']={'active_dialogues':len(rows),'active_turns':sum(len(r['messages'])//2 for r in rows),'source_sha256':hashlib.sha256(json.dumps(rows,ensure_ascii=False,sort_keys=True).encode()).hexdigest(),'excluded_ids':excluded,'old_dialogues':len(old),'expanded_dialogues':len(full)}
        n=2 if quick else STEPS
        for i,(name,arch,cls,rs) in enumerate([('Eski veri · ilk model','mlp-v1',TinyLM,old),('Yeni veri · ilk model','mlp-v1',TinyLM,full),('Yeni veri · sıralı model','rnn-v1',RecurrentLM,full)]):
            m=cls(tok.vocab_size());ts=list(turns(rs,tok));x,y=arrays(m,ts)
            emit('LAB_RUN',{'index':i+1,'total':3,'arm':name});emit('LAB_ELI5',{'text':'Yalnızca güncel öğretmen onaylı sohbetler kullanılıyor. Ayrı sınav soruları eğitime katılmıyor.'})
            curve=[]
            for s in range(1,n+1):
                ix=m.rng.integers(0,len(y),size=32);loss=m.train(x[ix],y[ix]);assert np.isfinite(loss)
                if s%25==0 or s==n:emit('LAB_PROGRESS',{'step':s,'steps':n,'overall_completed':i*n+s,'overall_planned':3*n,'overall_unit':'ağırlık güncellemesi'})
                if s%100==0 or s==n:curve.append({'step':s,'train_nll':m.loss(x,y)})
            ck=m.checkpoint();sha=hashlib.sha256(base64.b64decode(ck)).hexdigest();r=cls.restore(m.config,ck);assert np.array_equal(m.forward(x[:2])[2],r.forward(x[:2])[2]);rep['unit_checks']+=1
            entry=dict(name=name,architecture=arch,model_config=m.config,tokenizer=tok.config(),parameters=sum(p.size for p in m.p.values()),checkpoint={'format':'numpy-npz-base64-v1','weights':ck,'sha256':sha},provenance={'train':provenance(rs),'holdout':[r['source_id'] for r in bank.HOLDOUT],'exam_bank_sha256':bank.digest('dialogue-v1'),'transfer_bank_sha256':bank.digest('transfer-v1')},training_dialogues=len(rs),training_turns=len(ts),training_target_tokens=len(y),training_curve=curve,train=assess(m,tok,ts),serialization_pass=True)
            rep['models'].append(entry);emit('LAB_ELI5',{'text':'Model kaydedildi. Şimdi aynı iki sabit Exam sınavı, eğitim dışında çalıştırılıyor.'})
            entry['exam_results']={suite:evaluate(entry,sha,suite) for suite in bank.SUITES}
            rep['runs'].append({'arm':name,'status':'complete' if not quick else 'technical_only','training_turns':len(ts)})
        rep['exam_summary']=[{'model':m['name'],'checkpoint_sha256':m['checkpoint']['sha256'],'suites':{k:{f:v[f] for f in ('suite_sha256','total','exact','ended','provenance_status','semantic_status','eligible_for_promotion')} for k,v in m['exam_results'].items()}} for m in rep['models']];rep['exam_protocol']='orman-0.9.59-frozen-exam-v1';rep['state']='technical_only' if quick else 'complete';rep['limitations']='Sıfırdan karşılaştırma; devam eğitimi veya unutmama testi değil. Mimari parametre sayısı eşit değil; sabit ağırlık güncelleme ve hedef token örnekleme bütçesi. Exam eğitimden sonra kaydedilmiş ağırlıklarla çalıştırılır; sınav sonucu eğitime veya model terfisine girmez. Sabit sınav geliştirme ölçüsüdür; anlam doğruluğu insan incelemesi gerektirir. Ham veriler değişmez. Yalnızca tam eşleşen sınav girdisi ve kaynak kimliği izolasyonu; yakın anlam kopyaları tamamen engellenmiş değildir.'
    except BaseException:
        rep['state']='error';rep['error']=traceback.format_exc();raise
    finally:
        rep['elapsed_seconds']=time.monotonic()-start;Path(out).write_text(json.dumps(rep,ensure_ascii=False,indent=2),encoding='utf-8')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',nargs='?',default='fresh');p.add_argument('--steps',type=int,default=STEPS);p.add_argument('--output',required=True);p.add_argument('--quick',action='store_true');a=p.parse_args();assert a.steps==STEPS;main(a.output,a.quick)
