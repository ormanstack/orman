import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):os.environ[key]='1'
import argparse,json,time,hashlib,traceback,unicodedata,math
from pathlib import Path
import numpy as np
from tokenizer import build_tokenizer
from model import TinyLM
ROOT=Path(__file__).resolve().parent
ID='orman-merhaba-ahraz-ilk-model'
STEPS=600
# Grouped by complete dialogue; no normalized user utterance shared across split.
HOLDOUT=(3,8,10,18,20)
EXCLUDED=(1,) # unimplemented capability assertion (math); keep source unchanged.

def emit(k,v):print(k+' '+json.dumps(v,ensure_ascii=False),flush=True)
def norm(s):return ' '.join(unicodedata.normalize('NFC',s).replace('İ','i').replace('I','ı').lower().split())
def turns(rows,tok):
    for row in rows:
        prefix=[];msgs=row['messages']
        for i in range(0,len(msgs),2):
            u,a=msgs[i:i+2];prefix+= [tok.user]+tok.encode(u['text'])+[tok.end,tok.ahraz]
            target=tok.encode(a['text'])+[tok.end]
            yield {'source_id':row['source_id'],'turn':i//2,'prefix':list(prefix),'reference':a['text'],'target':target,'user':u['text']}
            prefix+=target

def arrays(model,ts):
    n=sum(len(t['target']) for t in ts);X=np.empty((n,model.config['context']),dtype=np.int32);Y=np.empty(n,dtype=np.int32);i=0
    for t in ts:
        prefix=t['prefix'][:]
        for y in t['target']:
            X[i]=model.window(prefix);Y[i]=y;prefix.append(y);i+=1
    return X,Y
def batched_loss(m,x,y):
    return sum(m.loss(x[i:i+256],y[i:i+256])*len(y[i:i+256]) for i in range(0,len(y),256))/len(y)
def assess(m,tok,ts):
    x,y=arrays(m,ts); records=[]
    for t in ts:
        g=m.generate(t['prefix'],tok);records.append(dict(source_id=t['source_id'],turn=t['turn'],user=t['user'],reference=t['reference'],generated=g['text'],ended=g['ended'],exact=g['ended'] and g['text']==t['reference']))
    loss=batched_loss(m,x,y);bytes_=sum(len(t['reference'].encode('utf-8')) for t in ts)
    return dict(turns=len(ts),target_tokens=len(y),nll_per_token=loss,bits_per_reference_byte_including_end=loss*len(y)/math.log(2)/bytes_,exact=sum(r['exact'] for r in records),records=records)
def unit(tok):
    for s in ['IŞIK, İyi günler!','çığ öşü','  merhaba\n']:assert tok.decode(tok.encode(s))==s
    m=TinyLM(tok.vocab_size(),context=4,dim=3,hidden=5);x=np.array([[0,0,1,2],[0,1,2,4]]);y=np.array([4,3]);before=m.p['O'].copy();l=m.train(x,y);assert np.isfinite(l) and not np.array_equal(before,m.p['O'])
    r=TinyLM.restore(m.config,m.checkpoint());assert np.array_equal(m.forward(x)[2],r.forward(x)[2]);assert m.window([1,2])==[0,0,1,2]
    return 6

def main(out,quick=False):
    start=time.monotonic();rep={'version':ID,'state':'running','quick':quick,'brain_writes':0,'tool_calls':0,'eligible_for_gate_decision':False}
    try:
        raw=(ROOT/'reviewed.json').read_bytes();data=json.loads(raw);assert data['schema']=='orman-dialogue-reviewed-v1';rows=data['examples'];assert len(rows)==22
        for e in rows:
            assert len(e['messages'])%2==0 and all(m['role']==('user' if i%2==0 else 'ahraz') and m['text'].strip() for i,m in enumerate(e['messages']))
        assert len({r['source_id'] for r in rows})==len(rows)
        train=[r for i,r in enumerate(rows) if i not in HOLDOUT+EXCLUDED];test=[rows[i] for i in HOLDOUT];rep['provenance']={'source_sha256':hashlib.sha256(raw).hexdigest(),'train':[{k:r[k] for k in ('source_id','source_revision','source_hash')} for r in train],'holdout':[r['source_id'] for r in test],'excluded':[{'source_id':rows[i]['source_id'],'reason':'matematik yeteneği iddiası; mevcut sohbet modeline ait değil'} for i in EXCLUDED]}
        u=lambda rs:{norm(m['text']) for r in rs for m in r['messages'] if m['role']=='user'}
        assert not u(train)&u(test)
        tok=build_tokenizer();rep['unit_checks']=unit(tok)+2;m=TinyLM(tok.vocab_size());ts=list(turns(train,tok));vs=list(turns(test,tok));x,y=arrays(m,ts);vx,vy=arrays(m,vs)
        rep.update(tokenizer=tok.config(),model_config=m.config,parameters=sum(p.size for p in m.p.values()),training_dialogues=len(train),training_turns=len(ts),holdout_dialogues=len(test),holdout_turns=len(vs),training_target_tokens=len(y),max_prefix_tokens=max(len(t['prefix']) for t in ts+vs),baseline={'train_nll':m.loss(x,y),'holdout_nll':m.loss(vx,vy)},training_curve=[])
        n=2 if quick else STEPS;emit('LAB_RUN',{'index':1,'total':1,'arm':'Merhaba Ahraz — İlk ağırlık eğitimi'});emit('LAB_ELI5',{'text':'Onaylı sohbetlerden küçük bir sinir ağı sıfırdan cevap üretmeyi öğreniyor. Ayrı tuttuğumuz sohbetleri eğitimde göstermiyoruz.'})
        for s in range(1,n+1):
            ix=m.rng.integers(0,len(y),size=32);l=m.train(x[ix],y[ix]);assert np.isfinite(l)
            if s%25==0 or s==n:
                emit('LAB_PROGRESS',{'step':s,'steps':n,'overall_completed':s,'overall_planned':n,'overall_unit':'ağırlık güncellemesi'})
            if s%100==0 or s==n:rep['training_curve'].append({'step':s,'train_nll':m.loss(x,y)})
        if quick:rep['state']='technical_only';return
        rep['train']=assess(m,tok,ts);rep['holdout']=assess(m,tok,vs)
        rep['probes']=[dict(user=s,**m.generate([tok.user]+tok.encode(s)+[tok.end,tok.ahraz],tok)) for s in ['Selamlar!','Nasılsın bugün?','Teşekkürler Ahraz.','Gecen güzel geçsin.','Işıkları aç.','Mars kaç kilometre uzaklıkta?']]
        rep['checkpoint']={'format':'numpy-npz-base64-v1','weights':m.checkpoint()};rep['checkpoint']['sha256']=hashlib.sha256(__import__('base64').b64decode(rep['checkpoint']['weights'])).hexdigest();restored=TinyLM.restore(m.config,rep['checkpoint']['weights']);assert np.array_equal(m.forward(x[:2])[2],restored.forward(x[:2])[2]);rep['serialization_pass']=True
        rep['runs']=[{'arm':'ilk_model','status':'complete','exact':rep['holdout']['exact'],'total':len(vs)}];rep['limitations']='Çok küçük tek öğretmen veri kümesi. Sabit 192 token bağlamlı basit sinirsel MLP; dil anlama veya güvenli çekimserlik kanıtı değil. Holdout küçük, anlamca yakın örnekler olabilir; exact match semantik kalite değil. Teste göre model seçilmedi. Kullanıcı mesajlarına loss uygulanmaz; test yanıtları yalnız değerlendirme için. Üretim greedy, araç yok; Try entegrasyonu yok.';rep['state']='complete'
    except BaseException:
        rep['state']='error';rep['error']=traceback.format_exc();raise
    finally:
        rep['elapsed_seconds']=time.monotonic()-start;Path(out).write_text(json.dumps(rep,ensure_ascii=False,indent=2),encoding='utf-8')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',nargs='?',default='fresh');p.add_argument('--steps',type=int,default=STEPS);p.add_argument('--output',required=True);p.add_argument('--quick',action='store_true');a=p.parse_args();assert a.steps==STEPS;main(a.output,a.quick)
