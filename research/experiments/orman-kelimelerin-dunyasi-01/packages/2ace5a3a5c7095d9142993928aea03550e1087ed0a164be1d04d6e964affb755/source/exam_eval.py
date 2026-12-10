"""Pure evaluation from Orman 0.9.59 exam_store; no persistent writes."""
import base64,hashlib,io,time,zipfile
import exam_bank as bank
from model import TinyLM
from recurrent import RecurrentLM
from tokenizer import restore_tokenizer
def restore(m,h):
    t=restore_tokenizer(m['tokenizer']);c=m['model_config'];a=m['architecture']
    if m['tokenizer']!=t.config() or a not in ('mlp-v1','rnn-v1') or set(c)!=set(('vocab','context','dim','hidden','seed')):raise ValueError('Desteklenmeyen model/tokenizer.')
    if c['vocab']!=t.vocab_size() or not all(type(c[k]) is int and 1<=c[k]<=lim for k,lim in [('context',256),('dim',64),('hidden',256)]) or type(c['seed']) is not int:raise ValueError('Model boyutu geçersiz.')
    raw=base64.b64decode(m['checkpoint']['weights'],validate=True)
    if hashlib.sha256(raw).hexdigest()!=h or len(raw)>8*1024*1024:raise ValueError('Ağırlık doğrulaması başarısız.')
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        if sum(x.file_size for x in z.infolist())>20*1024*1024:raise ValueError('Ağırlık boyutu geçersiz.')
    return (TinyLM if a=='mlp-v1' else RecurrentLM).restore(c,m['checkpoint']['weights']),t

def evaluate(m,h,suite):
    if suite not in bank.SUITES:raise ValueError("Unknown exam suite")
    model,t=restore(m,h);records=[];start=time.monotonic()
    # Reference history is intentional teacher forcing; not autonomous multi-turn testing.
    for row in bank.SUITES[suite]['rows']:
        prefix=[];ms=row['messages']
        for i in range(0,len(ms),2):
            u=ms[i]['text'];prefix+=[t.user]+t.encode(u)+[t.end,t.ahraz];g=model.generate(prefix,t)
            ref=ms[i+1]['text'] if i+1<len(ms) else None
            records.append(dict(source_id=row['source_id'],turn=i//2,user=u,reference=ref,rubric=row.get('rubric'),generated=g['text'],ended=g['ended'],exact=(g['ended'] and g['text']==ref) if ref is not None else None))
            if ref is not None:prefix+=t.encode(ref)+[t.end]
    p=m.get('provenance') or {};train=p.get('train',[]);ids={r['source_id'] for r in bank.HOLDOUT};overlap=any(r.get('source_id') in ids for r in train)
    known=bool(train) and not overlap and ((p.get('exam_bank_sha256')==bank.digest('dialogue-v1') or m.get('name')=='İlk Model' and set(p.get('holdout',[]))==ids) if suite=='dialogue-v1' else p.get('transfer_bank_sha256')==bank.digest('transfer-v1'))
    result=dict(schema='orman-exam-result-v1',model=h,model_name=m.get('name'),suite=suite,suite_sha256=bank.digest(suite),records=records,total=len(records),exact=sum(r['exact'] is True for r in records) if suite=='dialogue-v1' else None,ended=sum(r['ended'] for r in records),provenance_status='source_split_verified' if known else 'unverified_or_overlap',semantic_status='human_review_required',eligible_for_promotion=False,elapsed_seconds=time.monotonic()-start,limitation='Sabit sınav geliştirme ölçüsüdür; kör nihai sınav değildir. Exact match anlam doğruluğu değildir. Geçmiş cevaplar referanstan verilir. Yeni ifadeler insan değerlendirmesi gerektirir.')
    return result
