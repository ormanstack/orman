"""Offline pilot: observed transitions -> learned candidate posterior -> questions -> local repair.
No real tool dispatch, private data, or natural-language claim. Finite supplied operator bank.
"""
import argparse, collections as C, hashlib, itertools, json, math, os, random, statistics, tempfile, time, traceback
from pathlib import Path
ID='orman-anlamin-davranisi-smoke'; LABEL='Orman — Anlamın Davranışı (Smoke)'; N=16
STATES=list(itertools.product((0,1),repeat=3)); OPS=[(-1,'keep')]+[(d,m) for d in range(2) for m in ('zero','one','flip')]
REGIMES=[('Dengeli gözlem',0.,0.,0.,False,False),('Yanlı başlangıç',.9,0.,0.,False,False),('Gürültü ve tekrar',.9,.15,0.,True,False),('Bilmiyorum ve gürültü',.9,.12,.3,True,False),('Anlam değişimi',.9,0.,.1,False,True),('Değişim ve gürültü',.9,.15,.3,True,True),('Bağlam özelliği yanıltıcı',.9,.12,.3,True,True),('Özellikten bağımsız anlam',.9,.12,.3,True,True)]
ARMS=('post_only','markov','global_bank','context_bank','random_dream','disagreement_dream','pooled_repair','recent_repair','local_repair')
ASK=None

def gold(op,s):
    # Simulator implementation independent from hypothesis prediction code below.
    i,m=op; x=list(s[:2]); blocked=s[2]
    if i<0:return tuple(x)+(0,0)
    desired={'zero':0,'one':1,'flip':1-x[i]}[m]
    if x[i]==desired:return tuple(x)+(0,0)
    if blocked:return tuple(x)+(1,0)
    x[i]=desired;return tuple(x)+(0,1)

def candidate(op,s):
    i,m=op
    if m=='keep':return (s[0],s[1],0,0)
    target=0 if m=='zero' else 1 if m=='one' else int(not s[i]);changed=target!=s[i]
    if not changed:return (s[0],s[1],0,0)
    if s[2]:return (s[0],s[1],1,0)
    return (target,s[1],0,1) if i==0 else (s[0],target,0,1)

def normalize(logs):
    a=max(logs);w=[math.exp(x-a) for x in logs];z=sum(w);return [x/z for x in w]

def entropy(vals):return -sum(v*math.log(v) for v in vals if v>0)

def dist(p,s):
    d=C.defaultdict(float)
    for op,x in zip(OPS,p):d[candidate(op,s)]+=x
    return d

def best(d,threshold=.8):
    if not d:return ASK
    k,v=max(d.items(),key=lambda x:x[1]);return k if v>=threshold else ASK

def sig(x):return tuple(x)
def group(rows,features):return [r for r in rows if sig(r['x'])==sig(features)]
def unique(rows):return list({r['id']:r for r in rows}.values())

def posterior(rows,word,x,local=True):
    chosen=[r for r in unique(rows) if r['v']==word and (not local or sig(r['x'])==sig(x))]
    logs=[0.]*len(OPS)
    for r in chosen:
        for i,o in enumerate(OPS):logs[i]+=math.log(.88 if candidate(o,r['s'])==tuple(r['y']) else .12/15)
    return normalize(logs)

def memory(rows,keys,local=True):return {k:posterior(rows,k[0],k[1],local) for k in keys}
def table(rows,v,x,s,mode):
    c=C.Counter(tuple(r['y']) for r in unique(rows) if r['v']==v and (mode=='post_only' or sig(r['x'])==sig(x) and tuple(r['s'])==tuple(s)))
    z=sum(c.values());return best({k:n/z for k,n in c.items()}) if z else ASK

def evaluate(tests,model):
    correct=answered=wrong=critical=0
    for t,y in tests:
        p=model(t);answered+=p is not None;correct+=p==y;wrong+=p is not None and p!=y
        critical+=p is not None and p!=y and (p[:2]!=y[:2] or p[3]!=y[3])
    return [correct,len(tests),answered,wrong,critical]

def world(seed,reg,trace=False):
    rng=random.Random(seed);label,bias,noise,unknown,repeat,drift=REGIMES[reg]
    # Observed schema signatures are supplied, latent category IDs never enter a learner.
    patterns=rng.sample(list(itertools.product((0,1),repeat=4)),3)
    words=[f'v{i:06d}' for i in rng.sample(range(1000000),4)]
    truth=[dict(zip(words,rng.sample(OPS,4))) for _ in range(3)]
    objects=[]
    for g in range(3):
        for j in range(5):
            x=patterns[g]
            if reg==6 and j in (2,4):x=patterns[(g+1)%3]
            if reg==7:x=patterns[rng.randrange(3)]
            objects.append((f'o{g}-{j}',g,x,j))
    train=[o for o in objects if o[3]<3]; held=[o for o in objects if o[3]>=3]
    keys=[(v,x) for v in words for x in patterns]; keys=list(dict.fromkeys(keys))
    target_g=rng.randrange(3);target_v=rng.choice(words);newtruth=[dict(t) for t in truth]
    if drift:newtruth[target_g][target_v]=rng.choice([o for o in OPS if o!=truth[target_g][target_v]])
    def observe(o,v,s,tid,phase,corrupt=True):
        ident,g,x,_=o;op=(truth if phase==0 else newtruth)[g][v];y=gold(op,s)
        rr=random.Random(f'{seed}:{tid}')
        if corrupt and rr.random()<noise:y=gold(rr.choice([q for q in OPS if q!=op]),s)
        return {'id':tid,'obj':ident,'x':x,'v':v,'s':s,'y':y}
    source=[];updates=[]
    for o in train:
        for v in words:
            for j in range(3):
                s=(1,1,0) if rng.random()<bias else rng.choice(STATES)
                r=observe(o,v,s,f's:{o[0]}:{v}:{j}',0);source.append(r)
                if repeat and j==0:source.extend([r]*3)
            # Each group/verb receives the same scheduled update budget; no drift oracle.
            for j in range(2):updates.append(observe(o,v,rng.choice(STATES),f'u:{o[0]}:{v}:{j}',1))
    def tests(phase):
        t=[];changed=[];stable=[]
        for o in held:
            for v in words:
                for s in STATES:
                    q=(v,o[2],s);y=gold((truth if phase==0 else newtruth)[o[1]][v],s)
                    t.append((q,y));(changed if drift and o[1]==target_g and v==target_v else stable).append((q,y))
        return t,changed,stable
    t0,_,_=tests(0);t1,ch,st=tests(1)
    mem0=memory(source,keys);glob=memory(source,keys,False)
    def pred(mem):return lambda q:best(dist(mem[q[:2]],q[2]))
    scores={'post_only':evaluate(t0,lambda q:table(source,*q,'post_only')),'markov':evaluate(t0,lambda q:table(source,*q,'markov')),'global_bank':evaluate(t0,pred(glob)),'context_bank':evaluate(t0,pred(mem0))}
    # Actual observation queries use training objects only; no held-out labels enter selection.
    pool=[(o,v,s) for o in train for v in words for s in STATES]
    already={(r['obj'],r['v'],tuple(r['s'])) for r in source}
    pool=[q for q in pool if (q[0][0],q[1],q[2]) not in already]
    def dream(mode):
        rows=list(source); mem=dict(mem0);choices=list(pool); asked=[];curve=[evaluate(t0,pred(mem))[0]/len(t0)];unknown_n=0
        rr=random.Random(seed+721)
        for _ in range(8):
            if mode=='random':i=rr.randrange(len(choices))
            else:
                i=max(range(len(choices)),key=lambda i:entropy(dist(mem[(choices[i][1],choices[i][0][2])],choices[i][2]).values()))
            o,v,s=choices.pop(i);tid=f'q:{o[0]}:{v}:{s}'
            unavailable=random.Random(f'{seed}:{tid}:unknown').random()<unknown
            if unavailable:unknown_n+=1
            else:
                rows.append(observe(o,v,s,tid,0));mem[(v,o[2])]=posterior(rows,v,o[2])
            asked.append({'id':tid,'unknown':unavailable});curve.append(evaluate(t0,pred(mem))[0]/len(t0))
        return rows,mem,asked,curve,unknown_n
    _,rm,ra,rc,ru=dream('random');dr,dm,da,dc,du=dream('disagreement')
    scores['random_dream']=evaluate(t0,pred(rm));scores['disagreement_dream']=evaluate(t0,pred(dm))
    # All repair arms start from identical learned Dream observations, receive identical update rows.
    pooled=memory(dr+updates,keys);recent=memory(updates,keys);local={}
    suspended=0
    for k in keys:
        v,x=k; new=[r for r in updates if r['v']==v and sig(r['x'])==sig(x)]
        oldp=dm[k];newp=recent[k]
        # A fixed, prespecified conflict heuristic; not a learned drift classifier.
        oldfit=sum(best(dist(oldp,tuple(r['s'])),.5)!=tuple(r['y']) for r in new)
        if len(new)>=4 and oldfit>=3 and max(newp)>=.9:
            local[k]=newp;suspended+=1
        else:local[k]=pooled[k]
    repair={a:{'all':evaluate(t1,pred(m)), 'stable':evaluate(st,pred(m)), 'changed':evaluate(ch,pred(m))} for a,m in [('frozen',dm),('pooled_repair',pooled),('recent_repair',recent),('local_repair',local)]}
    scores.update({a:repair[a]['all'] for a in ('pooled_repair','recent_repair','local_repair')})
    artifact=[{'word':v,'signature':list(x),'posterior':p} for (v,x),p in sorted(dm.items())]
    out={'seed':seed,'scores':scores,'repair':repair,'questions':{'random':ra,'disagreement':da,'random_curve':rc,'disagreement_curve':dc,'unknown':[ru,du]},'counts':{'source_unique':len(unique(source)),'source_total':len(source),'updates':len(updates),'train_objects':len(train),'heldout_objects':len(held),'local_revisions':suspended},'artifact_hash':hashlib.sha256(json.dumps(artifact,separators=(',',':')).encode()).hexdigest()}
    assert not {o[0] for o in train}&{o[0] for o in held}
    if trace:out['artifact']=artifact
    return out

def checks():
    assert gold((0,'one'),(0,1,0))==(1,1,0,1)
    assert gold((0,'one'),(1,1,0))==gold((-1,'keep'),(1,1,0))==(1,1,0,0)
    assert gold((0,'one'),(0,1,1))==(0,1,1,0)
    assert gold((1,'flip'),(1,1,0))==(1,0,0,1)
    assert all(gold(o,s)==candidate(o,s) for o in OPS for s in STATES)
    r={'id':'x','x':(0,0),'v':'v','s':(0,0,0),'y':(1,0,0,1)}
    assert posterior([r],'v',r['x'])==posterior([r]*6,'v',r['x'])
    assert best({(0,0,0,0):.5,(1,0,0,1):.5}) is None
    for i in range(len(REGIMES)):
        a=world(9821+i,i);b=world(9821+i,i);assert a==b
        assert len(a['questions']['random'])==len(a['questions']['disagreement'])==8
        for h in a['scores'].values():assert h[0]+h[3]==h[2] and h[2]<=h[1] and h[4]<=h[3]
    return {'status':'pass','checks':'manual transitions, all candidate states, dedup, abstention, deterministic paired worlds, equal question budget, count invariants'}

def emit(tag,d):print(tag+' '+json.dumps(d,ensure_ascii=False),flush=True)
def save(p,r):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);fd,tmp=tempfile.mkstemp(dir=p.parent,prefix='.gecis-')
    try:
        with os.fdopen(fd,'w') as f:json.dump(r,f,ensure_ascii=False,allow_nan=False);f.flush();os.fsync(f.fileno())
        os.replace(tmp,p)
    finally:
        if os.path.exists(tmp):os.unlink(tmp)
def run(path,n):
    start=time.monotonic();r={'version':ID,'display_name':LABEL,'state':'running','config':{'smoke':True,'worlds_per_regime':n,'deadline_seconds':None,'arms':ARMS,'source_hashes':{'run.py':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},'prior_report_sha256':'6b7db7eca20a5d8a54717cc8dcfe5d81c8f153842a6590800b5edd9680fe7cdf','limits':'Finite supplied transition operators, exact observed signature grouping (not learned latent clusters), simulated answers, fixed noise and repair heuristic. Only transition predictions, not inferred human intent. No real Turkish, tool execution or promotion. Smoke descriptive.'},'runs':[],'stages':[]}
    def checkpoint():r['elapsed_seconds']=time.monotonic()-start;save(path,r)
    try:
        r['preflight']=checks()
        for j,(label,*_) in enumerate(REGIMES):
            emit('LAB_RUN',{'index':j+1,'total':len(REGIMES),'arm':label});emit('LAB_ELI5',{'text':label+': komutun önceki ve sonraki durumundan öğreniyor, sonra soru ve onarım yöntemlerini karşılaştırıyor.'})
            stage={'stage':j,'label':label,'worlds':[],'status':'running'};r['stages'].append(stage)
            for i in range(n):
                w=world(732000000+j*100000+i,j,i==0);stage['worlds'].append(w)
                emit('LAB_PROGRESS',{'step':i+1,'steps':n,'overall_completed':j*n+i+1,'overall_planned':len(REGIMES)*n,'overall_unit':'worlds'})
            counts={a:[sum(w['scores'][a][k] for w in stage['worlds']) for k in range(5)] for a in ARMS};stage['summary']={'counts':counts,'accuracy':{a:c[0]/c[1] for a,c in counts.items()},'coverage':{a:c[2]/c[1] for a,c in counts.items()},'wrong':{a:c[3]/c[1] for a,c in counts.items()},'question_curves':{k:[statistics.mean(w['questions'][k][i] for w in stage['worlds']) for i in range(9)] for k in ('random_curve','disagreement_curve')}};stage['status']='complete';r['runs'].append({'arm':label,'status':'complete','exact':0,'total':0,'summary':stage['summary']});checkpoint()
        r['state']='complete'
    except KeyboardInterrupt:r['state']='interrupted';raise
    except BaseException:r['state']='error';r['error']=traceback.format_exc();raise
    finally:checkpoint()
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',nargs='?',default='fresh');p.add_argument('--steps',type=int,default=N);p.add_argument('--output',required=True);p.add_argument('--quick',action='store_true');a=p.parse_args();run(a.output,2 if a.quick else N)
