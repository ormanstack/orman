"""Controlled Turkish replay experiment. NumPy CPU, no external data or model writes."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'): os.environ[k]='1'
import argparse, copy, hashlib, json, time, traceback, re
from pathlib import Path
from functools import lru_cache
import numpy as np
SEEDS=(11,23,37,53,71,89)
METHODS={'none':'Tekrarsız','classic':'Klasik Tekrar','adaptive':'Akıllı Tekrar','relation':'İlişkisel Tekrar','context':'Bağlamsal Tekrar','cross':'Çapraz Tekrar'}
# Each family has an explicitly scoped object domain and two directions, not universal synonym claims.
FAMILIES=(('Miktar',('sesi','parlaklığı','seviyeyi','şiddeti'),(('azalt','düşür','kıs'),('artır','yükselt','daha yüksek yap'))),('Işık',('ışığı','lambayı','avizeyi','abajuru'),(('kapat','söndür','devre dışı bırak'),('aç','yak','devreye al'))),('Liste',('kaydı','ögeyi','maddeyi','satırı'),(('çıkar','kaldır','sil'),('ekle','ilave et','dahil et'))),('Süreç',('işlemi','programı','yayını','uygulamayı'),(('durdur','sonlandır','bitir'),('başlat','çalıştır','devreye sok'))))
# Distinct template groups, explicit split; anchor commands only for initial learning.
TRAIN=('{} {}.','Lütfen {} {}.','{} {} hemen.','Şimdi {} {}.')
CONTEXT=('Bir zahmet {} {}.','{} {}, olur mu?','Hazırsan {} {}.','Önce {} {} lütfen.')
DEV=('Hadi {} {}.','{} {} artık.')
AUDIT=('Rica etsem {} {}.','{} {} bakalım.','Mümkünse {} {}.')
# Hand-checked conjugated verbs for the new tasks (negative imperative, time, grammatical person).
FORMS=(('azalt','azaltma','azalttı','azaltacak','azaltıyorum','azaltıyorsun'),('artır','artırma','artırdı','artıracak','artırıyorum','artırıyorsun'),('kapat','kapatma','kapattı','kapatacak','kapatıyorum','kapatıyorsun'),('aç','açma','açtı','açacak','açıyorum','açıyorsun'),('çıkar','çıkarma','çıkardı','çıkaracak','çıkarıyorum','çıkarıyorsun'),('ekle','ekleme','ekledi','ekleyecek','ekliyorum','ekliyorsun'),('durdur','durdurma','durdurdu','durduracak','durduruyorum','durduruyorsun'),('başlat','başlatma','başlattı','başlatacak','başlatıyorum','başlatıyorsun'))
NEW_NAMES=('Olumlu/olumsuz','Geçmiş/gelecek','Ben/sen')
NEW_PATTERNS={'train':('{} {}.','{} {} diye belirtti.','{} {} bugün.'),'dev':('Bence {} {}.','{} {} galiba.'),'audit':('Anlaşılan {} {}.','{} {} bu arada.','{} {} diye not düştü.')}
# New task labels are grammatical properties independent of old direction labels.
D=384; H=48; B=32; REPLAY=8; PRE=180; PHASES=3; STEPS=80; TOTAL=PRE+PHASES*STEPS

def rng(*a):return np.random.default_rng(np.random.SeedSequence(list(a)))
def emit(k,**v):print(k+' '+json.dumps(v,ensure_ascii=False,allow_nan=False),flush=True)
def save(p,o):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix('.tmp');t.write_text(json.dumps(o,ensure_ascii=False,allow_nan=False,indent=2));os.replace(t,p)
def oldbank(templates,nouns,word_ids,task='direction',families=range(4)):
    out=[]
    for f in families:
        name,objects,words=FAMILIES[f]
        for j in nouns:
            for y in (0,1):
                for w in word_ids:
                    for t in templates:
                        s=t.format(objects[j],words[y][w]);out.append((task,s,y,f))
    return out

def crossbank(templates=TRAIN,nouns=range(3)):
    out=[]
    for task,s,y,f in oldbank(templates,nouns,(0,)):
        for target in (0,1):
            # Answer whether the command matches the explicitly stated reference command.
            ref=FAMILIES[f][2][target][0]
            out.append(('match',s+' Aynı yönde mi: '+ref+'?',int(target==y),f))
    return out

def newbank(task,split):
    out=[];indices={'train':range(3),'dev':range(3),'audit':(3,)}[split]
    for f,(_,objects,_) in enumerate(FAMILIES):
        for direction in (0,1):
            forms=FORMS[f*2+direction]
            for j in indices:
                for y in (0,1):
                    for template in NEW_PATTERNS[split]:
                        # Person is encoded in the inflection; do not give a pronoun shortcut.
                        s=template.format(objects[j],forms[2*task+y]);out.append(('new'+str(task),s,y,f))
    return out

@lru_cache(None)
def vector(task,s):
    # Fixed feature extractor, learned neural classifier. No morphology/semantic rules.
    x=np.zeros(D);x[('direction','match','new0','new1','new2').index(task)]=2
    s=s.lower();words=re.findall(r'[^\W_]+',s,flags=re.UNICODE)
    features=[]
    for w in words:
        features.append('w:'+w);w='^'+w+'$';features.extend('c:'+w[i:i+3] for i in range(len(w)-2))
    for a,b in zip(words,words[1:]):features.append('b:'+a+' '+b)
    for feat in features:
        h=int.from_bytes(hashlib.blake2b(feat.encode(),digest_size=8).digest(),'little');x[5+h%(D-5)]+=1 if h>>63 else -1
    x[5:]/=max(1,np.linalg.norm(x[5:])/3);return x

def encode(rows):return np.stack([vector(t,s) for t,s,y,f in rows]),np.array([y for t,s,y,f in rows]),np.array([f for t,s,y,f in rows])
def initial(seed):
    r=rng(seed,1);p=[r.normal(0,.12,(D,H)),np.zeros(H),r.normal(0,.12,H),np.zeros(1)];return {'p':p,'v':[np.zeros_like(a) for a in p],'step':0}
def digest(s):
    h=hashlib.sha256(str(s['step']).encode());[h.update(a.tobytes()) for a in s['p']+s['v']];return h.hexdigest()
def forward(s,x):
    w,b,u,c=s['p'];h=np.tanh(x@w+b);return h,h@u+c[0]
def update(s,x,y):
    h,z=forward(s,x);d=(1/(1+np.exp(-np.clip(z,-40,40)))-y)/len(y);w,b,u,c=s['p'];dh=d[:,None]*u*(1-h*h);gs=[x.T@dh,dh.sum(0),h.T@d,np.array([d.sum()])]
    for i,g in enumerate(gs):s['v'][i]=.85*s['v'][i]+g;s['p'][i]-=.045*s['v'][i]
    s['step']+=1;return float(np.mean(np.logaddexp(0,z)-y*z))
def sample(bank,r,n,ids=None):
    x,y,f=bank;idx=r.choice(len(y) if ids is None else ids,size=n,replace=True);return x[idx],y[idx]
def assess(s,bank):
    x,y,f=bank;pred=(forward(s,x)[1]>0).astype(int);correct=pred==y;return {'correct':int(correct.sum()),'total':len(y),'accuracy':float(correct.mean()),'by_family':[float(correct[f==i].mean()) for i in range(4)],'predictions':pred.tolist()}

def banks():
    old=oldbank(TRAIN,range(3),(0,));dev=oldbank(DEV,range(3),(0,));audit=oldbank(AUDIT,(3,),(0,));syn=oldbank(AUDIT,(3,),(1,));novel=oldbank(AUDIT,(3,),(2,));relation=oldbank(TRAIN,range(3),(0,1));context=oldbank(CONTEXT,range(3),(0,));cross=crossbank()
    raw={'old':old,'dev':dev,'audit':audit,'syn':syn,'novel':novel,'relation':relation,'context':context,'cross':cross,'cross_audit':crossbank(AUDIT,(3,)),**{f'new{i}_{split}':newbank(i,split) for i in range(3) for split in ('train','dev','audit')}}
    train_keys=['old','relation','context','cross']+[f'new{i}_train' for i in range(3)];eval_keys=['dev','audit','syn','novel','cross_audit']+[f'new{i}_{s}' for i in range(3) for s in ('dev','audit')]
    tr={(t,s) for k in train_keys for t,s,y,f in raw[k]};ev={(t,s) for k in eval_keys for t,s,y,f in raw[k]};assert not tr&ev
    for k,rows in raw.items():
        labels={}
        for t,s,y,f in rows:
            assert (t,s) not in labels or labels[t,s]==y;labels[t,s]=y
        assert len(labels)==len(rows),(k,len(labels),len(rows))
    return raw,{k:encode(v) for k,v in raw.items()}

def summarize(runs):
    out={}
    for method in METHODS:
        rr=[r for r in runs if r['method']==method]
        if not rr:continue
        keys=('old_anchor','synonym_seen_in_relation','unseen_word','new_mean')
        out[method]={'runs':len(rr),**{k:float(np.mean([r['final'][k]['accuracy'] for r in rr])) for k in keys},'old_before':float(np.mean([r['baseline']['old_anchor']['accuracy'] for r in rr])),'new_examples':sum(r['budget']['new_examples'] for r in rr),'replay_examples':sum(r['budget']['replay_examples'] for r in rr)}
    return out

def run(output):
    start=time.monotonic();raw,b=banks();r={'state':'running','display_name':'Hatırlama Operasyonu · Grow Smoke','version':'grow-recall-1','config':{'seeds':SEEDS,'methods':METHODS,'planned_runs':len(SEEDS)*len(METHODS),'steps':TOTAL,'batch':B,'replay_per_step':REPLAY,'pretrain_steps':PRE,'phase_steps':STEPS,'new_tasks':NEW_NAMES,'families':[f[0] for f in FAMILIES],'bank_sizes':{k:len(v) for k,v in raw.items()},'limitations':'Elle yazılmış kontrollü Türkçe komutlar, sabit karakter/kelime özellikleri ve NumPy MLP. Doğal Collect değil; üretken dil modeli değil; görev kimliği (yön/karşılaştırma/olumsuzluk/zaman/kişi) hazır verilir, bağımsız niyet ayrıştırması ölçülmez. İlişkisel tekrar ek eş anlamlı sözcükleri görür; bağlamsal tekrar ek kalıpları görür, çapraz tekrar ayrı görev türünü görür. Bu çeşitlilik müdahalenin parçasıdır, salt tekrar formatı etkisi değildir. Eş anlamlar yalnızca tanımlı nesne bağlamlarında geçerlidir. Tekrarsız aynı toplam adımda daha çok yeni örnek görür. Audit kelime ve kalıp ayrımı yapılır; küçük testler ve altı seed, anlamlılık kanıtı değil. Aktif tekrar sadece geliştirme setindeki aile düşüşünü görür. Bütün kollar yeni eğitimde aynı örnek akışının ilk 24 örneğini paylaşır. Kalıcı Grow commit, insan verisi ve uydurma kökler kapsam dışı.'},'banks':raw,'runs':[]};save(output,r)
    try:
        for si,seed in enumerate(SEEDS):
            base=initial(seed);pr=rng(seed,2)
            for j in range(PRE):x,y=sample(b['old'],pr,B);loss=update(base,x,y)
            base_hash=digest(base);baseline={'old_anchor':assess(base,b['audit']),'synonym_seen_in_relation':assess(base,b['syn']),'unseen_word':assess(base,b['novel'])};base_dev=assess(base,b['dev'])['by_family']
            for mi,(m,name) in enumerate(METHODS.items()):
                idx=si*len(METHODS)+mi+1;emit('LAB_RUN',index=idx,total=len(SEEDS)*len(METHODS),arm=name,seed=seed);s=copy.deepcopy(base);emit('LAB_PROGRESS',step=PRE,steps=TOTAL,loss=loss);history=[];rep_n=0;new_n=0
                for phase in range(PHASES):
                    for j in range(STEPS):
                        nr=rng(seed,10,phase,j);rx,ry=sample(b[f'new{phase}_train'],nr,B);rr=rng(seed,11,phase,j)
                        if m!='none':
                            key={'classic':'old','adaptive':'old','relation':'relation','context':'context','cross':'cross'}[m];ids=None
                            if m=='adaptive':
                                now=assess(s,b['dev'])['by_family'];drop=np.array(base_dev)-now;weights=np.exp(5*(drop-drop.max()));weights/=weights.sum();f=rr.choice(4,p=weights);ids=np.flatnonzero(b[key][2]==f)
                            if m=='cross':
                                # Half original anchors, half alternate judgement task, same replay budget.
                                a,c=sample(b['old'],rr,REPLAY//2);d,e=sample(b[key],rr,REPLAY//2);ox=np.concatenate([a,d]);oy=np.concatenate([c,e])
                            else:ox,oy=sample(b[key],rr,REPLAY,ids)
                            rx=np.concatenate([rx[:B-REPLAY],ox]);ry=np.concatenate([ry[:B-REPLAY],oy]);rep_n+=REPLAY;new_n+=B-REPLAY
                        else:new_n+=B
                        loss=update(s,rx,ry)
                        if (j+1)%20==0:
                            step=PRE+phase*STEPS+j+1;emit('LAB_PROGRESS',step=step,steps=TOTAL,loss=loss);old=assess(s,b['dev']);new=assess(s,b[f'new{phase}_dev']);t,txt,y,f=raw['dev'][0];emit('LAB_LIVE',run=idx,step=step,phase='development',metrics={'retention':{'correct':old['correct'],'total':old['total']},'new':{'correct':new['correct'],'total':new['total']}},example={'context':txt,'question':FAMILIES[f][2][0][0]+' mı, '+FAMILIES[f][2][1][0]+' mı?','expected':FAMILIES[f][2][y][0],'actual':FAMILIES[f][2][old['predictions'][0]][0],'explanation':'Geliştirme sınavı; bağımsız son sınav değildir.'});emit('LAB_ELI5',text=f'{name}: eski dersler %{old["accuracy"]*100:.1f}, yeni ders %{new["accuracy"]*100:.1f}.')
                    history.append({'phase':phase,'old_dev':assess(s,b['dev']),'new_dev':[assess(s,b[f'new{k}_dev']) for k in range(phase+1)],'hash':digest(s)})
                new=[assess(s,b[f'new{i}_audit']) for i in range(PHASES)];nc=sum(x['correct'] for x in new);nt=sum(x['total'] for x in new);final={'old_anchor':assess(s,b['audit']),'synonym_seen_in_relation':assess(s,b['syn']),'unseen_word':assess(s,b['novel']),'cross_audit':assess(s,b['cross_audit']),'new_tasks':new,'new_mean':{'correct':nc,'total':nt,'accuracy':nc/nt}}
                assert digest(base)==base_hash and s['step']==TOTAL and rep_n+new_n==PHASES*STEPS*B
                r['runs'].append({'status':'complete','arm':name,'method':m,'seed':seed,'parameters':sum(a.size for a in s['p']),'initial_hash':base_hash,'final_hash':digest(s),'baseline':baseline,'history':history,'final':final,'budget':{'shared_pretrain_examples':PRE*B,'new_examples':new_n,'replay_examples':rep_n,'actual_examples':new_n+rep_n}});save(output,r);emit('LAB_SAVED')
        r.update(state='complete',completed_runs=len(r['runs']),failed_runs=0,seconds=time.monotonic()-start,actual_examples_completed=len(SEEDS)*PRE*B+len(r['runs'])*PHASES*STEPS*B,summary=summarize(r['runs']));save(output,r);emit('LAB_SAVED')
    except Exception as e:
        r.update(state='error',error=str(e),traceback=traceback.format_exc(),completed_runs=len(r['runs']),seconds=time.monotonic()-start);save(output,r);emit('LAB_SAVED');raise
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('model',nargs='?',default='fresh');p.add_argument('--steps',type=int,default=TOTAL);p.add_argument('--output',required=True);a=p.parse_args();assert a.steps==TOTAL;run(a.output)
