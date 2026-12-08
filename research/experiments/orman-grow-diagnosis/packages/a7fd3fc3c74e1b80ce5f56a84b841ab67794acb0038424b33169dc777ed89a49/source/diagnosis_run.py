"""Grow-Lab diagnosis: shared probes, independent truth, no persistent commits."""
import argparse, copy, hashlib, json, os, time, traceback
from pathlib import Path
import numpy as np
SEEDS=(11,23,37,53,71,89,101,113,127,149)
TASKS=('Doğrusal','Çarpım','Üçlü Etkileşim','Zayıf Sinyal','Rastgele Etiket','Gizli Bilgi','Ters Etiket','Karışık Etiket')
TRUTH=('learn','learn','learn','learn','defer','defer','source','source')
METHODS={'confidence':'Tek Skor','probe':'Kısa Deneme','ladder':'Zorluk Merdiveni','combined':'Birleşik Kanıt','verified':'Kaynaklı Teşhis'}
N=512; SOURCE_N=128; BATCH=64; SHORT=16; LONG=96; H=32; K=len(TASKS)
LEVELS={'easy':.05,'normal':.35,'hard':1.0}
NAMES={'learn':'Öğrenme kanıtı','defer':'Kanıt yetersiz','source':'Kaynak çelişkisi'}

def rng(*args):return np.random.default_rng(np.random.SeedSequence(list(args)))
def bank(seed,split,task,index,n,level='normal'):
    # The generator supplies independent reference labels; the classifier sees only measurements.
    r=rng(seed,split,task,index,list(LEVELS).index(level));latent=r.normal(size=(n,4));x=r.normal(size=(n,8));x[:,:4]=latent+LEVELS[level]*r.normal(size=(n,4))
    a,b,c,d=latent.T; hidden=r.normal(size=n)
    v=(a+.7*b,a*b,a*b*c,.45*a+.2*b+hidden,hidden,r.normal(size=n),a+.7*b,a+.7*b)[task]
    y=(v>0).astype(int);source=y.copy()
    if task==6:source=1-y
    if task==7:source=np.where(r.random(n)<.30,1-y,y)
    return x,y,source

def initial(seed):
    r=rng(seed,88);p=[r.normal(0,.23,(8,H)),np.zeros(H),r.normal(0,.23,H),np.zeros(1)]
    return {'p':p,'v':[np.zeros_like(a) for a in p],'step':0}
def digest(s):
    h=hashlib.sha256(str(s['step']).encode())
    for a in s['p']+s['v']:h.update(a.tobytes())
    return h.hexdigest()
def forward(s,x):
    w,b,u,c=s['p'];h=np.tanh(x@w+b);z=h@u+c[0];return h,z

def update(s,x,y):
    h,z=forward(s,x);p=1/(1+np.exp(-np.clip(z,-40,40)));d=(p-y)/len(y);w,b,u,c=s['p'];dh=d[:,None]*u*(1-h*h);gs=[x.T@dh,dh.sum(0),h.T@d,np.array([d.sum()])]
    for i,g in enumerate(gs):s['v'][i]=.9*s['v'][i]+g;s['p'][i]-=.035*s['v'][i]
    s['step']+=1
    return float(np.mean(np.logaddexp(0,z)-y*z))

def measure(s,bank_):
    x,y,_=bank_;z=forward(s,x)[1];p=1/(1+np.exp(-np.clip(z,-40,40)));return (z>0)==y,p

def lower(v):
    v=np.asarray(v,float);return float(v.mean()-1.96*v.std(ddof=1)/np.sqrt(len(v)))
def stats(before,after):
    a,p=after;b,_=before;delta=a.astype(float)-b.astype(float)
    return {'before':float(b.mean()),'after':float(a.mean()),'gain':float(delta.mean()),'gain_lower_approx':lower(delta),'accuracy_lower_approx':lower(a),'confidence':float(np.abs(p-.5).mean()*2),'correct':int(a.sum()),'total':len(a)}

def classify(m,normal,easy,source_conflicts,source_n):
    # Fixed before running; no task names, truth labels, or audit scores used.
    conf=normal['confidence']>.25
    probe=normal['gain_lower_approx']>.015
    ladder=easy['accuracy_lower_approx']>.55
    combined=(probe and normal['accuracy_lower_approx']>.53) or (ladder and normal['accuracy_lower_approx']>.53)
    if m=='verified' and source_conflicts/source_n>.08:return 'source'
    return 'learn' if {'confidence':conf,'probe':probe,'ladder':ladder,'combined':combined,'verified':combined}[m] else 'defer'

def emit(k,**v):print(k+' '+json.dumps(v,ensure_ascii=False,allow_nan=False),flush=True)
def save(p,obj):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False,indent=2));os.replace(tmp,p)
def summarize(runs):
    records=[q for r in runs for q in r['tasks']];out={}
    for m in METHODS:
        cm={t:{p:0 for p in NAMES} for t in NAMES}
        for q in records:cm[q['reference']][q['decisions'][m]]+=1
        out[m]={'confusion':cm,'correct':sum(cm[t][t] for t in NAMES),'total':len(records),'learnable_detected':cm['learn']['learn'],'learnable_total':sum(cm['learn'].values()),'unobservable_false_learn':cm['defer']['learn'],'unobservable_total':sum(cm['defer'].values()),'source_detected':cm['source']['source'],'source_total':sum(cm['source'].values())}
    return out

def live(seed,idx,step,records,task,child,dev):
    totals=summarize([{'tasks':records}]);a=totals['verified'];b=totals['probe'];x,y,_=dev;z=forward(child,x)[1];j=0
    emit('LAB_LIVE',run=idx,step=step,phase='development',metrics={'diagnosis':{'correct':a['correct'],'total':a['total']},'probe':{'correct':b['correct'],'total':b['total']},**({'source':{'correct':a['source_detected'],'total':a['source_total']}} if a['source_total'] else {})},example={'context':TASKS[task]+': '+', '.join(f'{v:.2f}' for v in x[j]),'question':'Sınıf 0 mı, 1 mi?','expected':str(y[j]),'actual':str(int(z[j]>0)),'explanation':'Geliştirme örneği; kaynak ve öğrenilebilirlik sınıfı yalnızca deney değerlendirmesinde kullanılır.'})

def run(output):
    start=time.monotonic();r={'state':'running','display_name':'Teşhis Operasyonu · Grow Smoke','version':'grow-diagnosis-1','config':{'seeds':SEEDS,'planned_runs':len(SEEDS),'steps':K*LONG,'tasks':TASKS,'methods':METHODS,'reference_classes':NAMES,'short_steps':SHORT,'long_steps':LONG,'batch':BATCH,'eval_per_level':N,'source_sample':SOURCE_N,'levels':LEVELS,'splits':{'train':10,'development':2,'source_check':3,'audit':4},'limitations':'Sentetik CPU NumPy; görev aileleri önceden tanımlı. Tüm teşhis yöntemleri aynı kısa probu paylaşır, maliyet üstünlüğü ölçülmez. Uzun prob teşhis kararlarından sonra yapılır, yalnız karşılaştırma amaçlıdır. Kararlar sabit eşikli; eşli alt sınırlar yaklaşık, çoklu sınama düzeltmesi yok. Güven skoru kalibre değil. Kaynak denetimi bağımsız doğru etiket sağlayıcısına erişim varsayar. Gizli bilgi ve rastgele etiket gözlenen girdiden ayırt edilemez; ikisi de kanıt yetersiz. Zayıf sinyal kısmen öğrenilebilir; kısa başarısızlık öğrenilemezlik kanıtı değildir. Gerçek Türkçe, ön koşul keşfi, kapasite teşhisi ve kalıcı commit kapsam dışı.'},'runs':[]};save(output,r)
    try:
        for idx,seed in enumerate(SEEDS,1):
            emit('LAB_RUN',index=idx,total=len(SEEDS),arm='Teşhis Karşılaştırması',seed=seed);base=initial(seed);bh=digest(base);records=[]
            for task in range(K):
                child=copy.deepcopy(base);dev={l:bank(seed,2,task,0,N,l) for l in LEVELS};before={l:measure(base,b) for l,b in dev.items()}
                for j in range(SHORT):
                    x,_,y=bank(seed,10,task,j,BATCH);loss=update(child,x,y)
                short=copy.deepcopy(child);ss={l:stats(before[l],measure(short,b)) for l,b in dev.items()};_,truth,labels=bank(seed,3,task,0,SOURCE_N);conflicts=int((truth!=labels).sum())
                decisions={m:classify(m,ss['normal'],ss['easy'],conflicts,SOURCE_N) for m in METHODS};short_hash=digest(short)
                emit('LAB_PROGRESS',step=task*LONG+SHORT,steps=K*LONG,loss=loss)
                for j in range(SHORT,LONG):
                    x,_,y=bank(seed,10,task,j,BATCH);loss=update(child,x,y)
                assert digest(base)==bh and digest(short)==short_hash
                # Audit only after decisions; not consumed by any method or later probe.
                audit={}
                for l in LEVELS:
                    b=bank(seed,4,task,0,N,l);a=measure(base,b);audit[l]={'short':stats(a,measure(short,b)),'long':stats(a,measure(child,b))}
                records.append({'task_id':task,'task':TASKS[task],'reference':TRUTH[task],'decisions':decisions,'development':ss,'source_conflicts':conflicts,'source_total':SOURCE_N,'audit':audit,'base_hash':bh,'short_hash':short_hash,'long_hash':digest(child),'base_unchanged':digest(base)==bh,'actual_examples':LONG*BATCH})
                emit('LAB_PROGRESS',step=(task+1)*LONG,steps=K*LONG,loss=loss);live(seed,idx,(task+1)*LONG,records,task,short,dev['normal']);emit('LAB_ELI5',text=f'{TASKS[task]}: {NAMES[decisions["verified"]]}; kısa deneme doğruluğu %{ss["normal"]["after"]*100:.1f}.')
            r['runs'].append({'status':'complete','arm':'Teşhis Karşılaştırması','seed':seed,'parameters':sum(a.size for a in base['p']),'initial_hash':bh,'final_hash':digest(base),'tasks':records,'budget':{'actual_examples':K*LONG*BATCH}});save(output,r);emit('LAB_SAVED')
        r.update(state='complete',completed_runs=len(SEEDS),failed_runs=0,seconds=time.monotonic()-start,actual_examples_completed=sum(x['budget']['actual_examples'] for x in r['runs']),summary=summarize(r['runs']));save(output,r);emit('LAB_SAVED')
    except Exception as e:
        r.update(state='error',error=str(e),traceback=traceback.format_exc(),completed_runs=len(r['runs']),seconds=time.monotonic()-start);save(output,r);emit('LAB_SAVED');raise
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('model',nargs='?',default='fresh');p.add_argument('--steps',type=int,default=K*LONG);p.add_argument('--output',required=True);a=p.parse_args();assert a.steps==K*LONG;run(a.output)
