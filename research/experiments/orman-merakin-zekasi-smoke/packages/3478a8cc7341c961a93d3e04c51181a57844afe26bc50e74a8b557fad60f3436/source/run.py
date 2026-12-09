"""Offline smoke: object-held-out relevance and learned choice of acquisition policy.
All observations are synthetic. No real tool dispatch, network, or private data.
"""
import argparse,collections as C,hashlib,itertools,json,math,os,random,statistics,time,traceback,tempfile
from pathlib import Path
ID='orman-merakin-zekasi-smoke'; TITLE='Orman — Merakın Zekâsı / Smoke'; N=16
STATES=list(itertools.product((0,1),repeat=3)); OPS=[(-1,'keep')]+[(i,m) for i in range(2) for m in ('zero','one','flip')]
REGIMES=('Gerçek bağlam','Kırılan korelasyon','Küresel anlam','Nesneye özgü anlam','Karıştırılmış özellikler')
POLICIES=('random','entropy','disagreement'); A_ARMS=('global','signature','uniform','relevance'); B_ARMS=POLICIES+('learned','shuffled','fixed_best')

def gold(op,s):
    i,m=op; a=list(s[:2]); err=touch=0
    if i>=0:
        t={'zero':0,'one':1,'flip':1-a[i]}[m]
        if t!=a[i]:
            if s[2]:err=1
            else:a[i]=t;touch=1
    return tuple(a)+(err,touch)
def candidate(op,s):
    i,m=op
    if i<0:return s[:2]+(0,0)
    v=0 if m=='zero' else 1 if m=='one' else int(not s[i])
    if v==s[i]:return s[:2]+(0,0)
    if s[2]:return s[:2]+(1,0)
    return (v,s[1],0,1) if i==0 else (s[0],v,0,1)
OUT={s:tuple(candidate(o,s) for o in OPS) for s in STATES}
def softmax(a):
    z=[math.exp(v-max(a)) for v in a];return tuple(v/sum(z) for v in z)
def ent(d):return -sum(v*math.log(v) for v in d.values() if v>0)
def dist(p,s):
    d=C.defaultdict(float)
    for y,w in zip(OUT[s],p):d[y]+=w
    return d
def avg(ps):return tuple(sum(p[i] for p in ps)/len(ps) for i in range(len(OPS))) if ps else (1/len(OPS),)*len(OPS)
def posterior(rs):
    logs=[0.]*len(OPS)
    for r in rs:
        for i,y in enumerate(OUT[r[2]]):logs[i]+=math.log(.88 if y==r[3] else .12/15)
    return softmax(logs)
class Model:
    def __init__(self,rows,features):
        self.features=features; self.by=C.defaultdict(list)
        for r in rows:self.by[r[:2]].append(r)
        self.post={k:posterior(v) for k,v in self.by.items()}; self.words=sorted({r[1] for r in rows});self.loss={};self.weights={}
        # Candidate family: global and each single feature. Leave entire objects out.
        for w in self.words:
            ids=sorted(o for o,v in self.by if v==w); losses=[]
            for k in range(-1,5):
                ls=[]
                for o in ids:
                    q=self.pred_one(w,features[o],k,o);rs=self.by[o,w]
                    ls.append(sum(-math.log(max(1e-9,dist(q,r[2]).get(r[3],0))) for r in rs)/len(rs))
                losses.append(statistics.mean(ls) if ls else 20.)
            self.loss[w]=losses
            # Cross-validation evidence, shrink towards global to resist feature fishing.
            self.weights[w]=softmax([-len(ids)*v-(0 if k==0 else math.log(5)) for k,v in enumerate(losses)])
    def pred_one(self,w,x,k,excluded=None):
        return avg([p for (o,v),p in self.post.items() if v==w and o!=excluded and (k==-1 or (self.features[o]==x if k==5 else self.features[o][k]==x[k]))])
    def components(self,w,x):return [self.pred_one(w,x,k) for k in range(-1,5)]
    def pred(self,w,x,mode):
        if mode=='global':return self.pred_one(w,x,-1)
        if mode=='signature':return self.pred_one(w,x,5)
        ps=self.components(w,x)
        a=self.weights[w] if mode=='relevance' else (1/6,)*6
        return tuple(sum(p[i]*v for p,v in zip(ps,a)) for i in range(len(OPS)))
    def context(self):
        # Observable only, no regime labels. Two coarse dimensions, predefined.
        gain=statistics.mean(l[0]-min(l[1:]) for l in self.loss.values()); trust=statistics.mean(1-w[0] for w in self.weights.values())
        return str(int(gain>.12))+str(int(trust>.6))
def evaluate(model,tests,mode='relevance'):
    c=n=w=0; loss=0.; cache={}
    for o,v,s,y in tests:
        k=(o,v)
        if k not in cache:cache[k]=model.pred(v,model.features[o],mode)
        d=dist(cache[k],s); yy,p=max(d.items(),key=lambda item:item[1]);loss-=math.log(max(1e-9,d.get(y,0)))
        if p>=.8:n+=1;c+=yy==y;w+=yy!=y
    return [c,len(tests),n,w,loss/len(tests)]

def make_world(seed,reg):
    rng=random.Random(seed);words=tuple(f'v{v}' for v in rng.sample(range(100000),4)); axis,decoy=rng.sample(range(5),2)
    xs={o:tuple(rng.randrange(2) for _ in range(5)) for o in range(24)}
    truth={};rule={v:rng.sample(OPS,2) for v in words}; globals_={v:rng.choice(OPS) for v in words}
    for o in xs:
        x=list(xs[o]);
        if reg==1:x[decoy]=x[axis] if o<8 else 1-x[axis]
        xs[o]=tuple(x)
        for v in words:truth[o,v]=globals_[v] if reg==2 else rng.choice(OPS) if reg==3 else rule[v][x[axis]]
    if reg==4:
        # Negative control: scramble complete observed feature rows independently of meaning.
        shuffled=list(xs.values());rng.shuffle(shuffled);xs=dict(zip(xs,shuffled))
    def observation(o,v,s,tag):
        rr=random.Random(f'{seed}:{tag}:{o}:{v}:{s}');op=truth[o,v]
        if rr.random()<.12:op=rr.choice([p for p in OPS if p!=op])
        return (o,v,s,gold(op,s))
    rows=[]
    for o in range(12):
        for v in words:
            for j in range(2):rows.append(observation(o,v,(1,1,0) if rng.random()<.8 else rng.choice(STATES),f'initial:{j}'))
    used={r[:3] for r in rows}; pool=[(o,v,s) for o in range(12) for v in words for s in STATES if (o,v,s) not in used]
    # Distinct objects for policy-training feedback vs final audit. No test label in training or acquisition.
    def tests(ids):return [(o,v,s,gold(truth[o,v],s)) for o in ids for v in words for s in STATES]
    return xs,rows,pool,observation,tests(range(12,16)),tests(range(16,24)),axis,decoy

def trajectory(xs,rows,pool,observe,feedback,test,policy,seed,initial):
    rr=random.Random(seed+22); rows=list(rows); pool=list(pool); asked=[];m=initial
    for _ in range(6):
        if policy=='random':q=rr.choice(pool)
        else:
            cache={}
            def score(q):
                o,v,s=q;k=(v,xs[o],s)
                if k not in cache:
                    ps=m.components(v,xs[o]);ds=[dist(p,s) for p in ps];mix=dist(m.pred(v,xs[o],'relevance'),s)
                    cache[k]=ent(mix) if policy=='entropy' else max(0.,ent(mix)-sum(a*ent(d) for a,d in zip(m.weights[v],ds)))
                # Favor informative states about the actual queried object's operator as a tie break.
                return (cache[k],ent(dist(m.post[o,v],s)))
            q=max(pool,key=score)
        pool.remove(q);o,v,s=q;unknown=random.Random(f'{seed}:unknown:{q}').random()<.3
        answer=None
        if not unknown:
            answer=observe(o,v,s,'question');rows.append(answer);m=Model(rows,xs)
        asked.append({'object':o,'word':v,'state':s,'unknown':unknown,'observation':answer})
    # Unknown responses never enter rows. No self-generated labels.
    return m,asked,len(rows)

def task(seed,reg,training=False):
    xs,rows,pool,observe,feedback,test,axis,decoy=make_world(seed,reg);m=Model(rows,xs)
    a={k:evaluate(m,feedback if training else test,k) for k in A_ARMS}; ctx=m.context(); out={}; traces={}; weights={v:list(w) for v,w in m.weights.items()}
    base=a['relevance'][4]
    for pol in POLICIES:
        new,asked,n=trajectory(xs,rows,pool,observe,feedback,test,pol,seed,m)
        score=evaluate(new,feedback if training else test);out[pol]=score;traces[pol]={'questions':asked,'new_observations':n-len(rows),'final_weights':new.weights}
    return {'seed':seed,'regime':reg,'context':ctx,'initial':a,'weights':weights,'initial_observations':rows,'features':xs,'axis':axis,'decoy':decoy,'policies':out,'trace':traces,'reward':{p:base-out[p][4] for p in POLICIES} if training else None}
def fit(tasks,shuffle=False):
    # Train policy on independent developmental worlds, using only actual feedback-object log loss.
    rr=random.Random(617);table=C.defaultdict(list);overall=C.defaultdict(list)
    for t in tasks:
        rs=[t['reward'][p] for p in POLICIES]
        if shuffle:rr.shuffle(rs)
        for p,v in zip(POLICIES,rs):table[t['context'],p].append(v);overall[p].append(v)
    mean={p:statistics.mean(overall[p]) for p in POLICIES}
    return {'global':mean,'by_context':{c:{p:(sum(table[c,p])+4*mean[p])/(len(table[c,p])+4) for p in POLICIES} for c in ('00','01','10','11')}}
def choose(model,c):return max(POLICIES,key=lambda p:model['by_context'][c][p])
def summary(worlds,field,arms):
    out={}
    for p in arms:
        a=[w[field][p] for w in worlds];c,n,k,err=[sum(x[i] for x in a) for i in range(4)];out[p]={'correct':c/n,'wrong':err/n,'coverage':k/n,'selective_wrong':err/k if k else None,'log_loss':statistics.mean(x[4] for x in a),'counts':[c,n,k,err]}
    return out

def diagnostics(worlds):
    def pair(field,a,b):
        diffs=[w[field][a][0]/w[field][a][1]-w[field][b][0]/w[field][b][1] for w in worlds]
        return {'n':len(diffs),'mean_correct_difference':statistics.mean(diffs),'paired_world_differences':diffs}
    return {'global_weight':statistics.mean(v[0] for w in worlds for v in w['weights'].values()),'generator_axis_weight':statistics.mean(v[w['axis']+1] for w in worlds for v in w['weights'].values()),'decoy_axis_weight':statistics.mean(v[w['decoy']+1] for w in worlds for v in w['weights'].values()),'selected_counts':dict(C.Counter(w['selected']['learned'] for w in worlds)),'paired_descriptive':{'relevance_vs_global':pair('initial','relevance','global'),'relevance_vs_uniform':pair('initial','relevance','uniform'),'learned_vs_fixed_best':pair('policies','learned','fixed_best'),'learned_vs_shuffled':pair('policies','learned','shuffled')}}
def check():
    assert all(gold(o,s)==candidate(o,s) for o in OPS for s in STATES)
    x,r,p,ob,f,t,a,b=make_world(125,1);assert {o for o,*_ in r}.isdisjoint({o for o,*_ in f+t});assert {o for o,*_ in f}.isdisjoint({o for o,*_ in t});assert not {q[:3] for q in r}&set(p)
    m=Model(r,x);assert all(abs(sum(w)-1)<1e-9 for w in m.weights.values())
    assert m.context() in ('00','01','10','11')
    return {'status':'pass','checks':['independent transition implementations','object-disjoint train/feedback/test','unseen query pool','normalized weights','observable policy context']}
def emit(tag,d):print(tag+' '+json.dumps(d,ensure_ascii=False),flush=True)
def save(path,r):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);fd,tmp=tempfile.mkstemp(dir=path.parent)
    try:
        with os.fdopen(fd,'w') as f:json.dump(r,f,ensure_ascii=False,allow_nan=False);f.flush();os.fsync(f.fileno())
        os.replace(tmp,path)
    finally:
        if os.path.exists(tmp):os.unlink(tmp)
def run(path,n):
    start=time.monotonic();r={'version':ID,'display_name':TITLE,'state':'running','config':{'worlds_per_regime':n,'development_worlds':n*5,'test_worlds':n*5,'question_budget':6,'threshold':.8,'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'limits':'Exploratory smoke, no inferential claims. Supplied seven operators and five feature dimensions; single-feature CV is not causal identification. Policy selects one of three supplied acquisition strategies; no free-form question generation. Simulated unknown replies, not real people. Development evaluates all three arms and has additional feedback observations; equal test budgets, offline training cost separate. No actual tools or private data.'},'runs':[],'stages':[],'development':[]}
    def checkpoint():r['elapsed_seconds']=time.monotonic()-start;save(path,r)
    try:
        r['preflight']=check();total=10;step=0
        for reg in range(5):
            emit('LAB_RUN',{'index':reg+1,'total':total,'arm':'Öğrenme · '+REGIMES[reg]});emit('LAB_ELI5',{'text':'Soru seçme yöntemlerini ayrı doğrulama nesnelerindeki gerçek hata azalmasıyla karşılaştırıyoruz.'})
            for i in range(n):
                r['development'].append(task(705100000+reg*100000+i,reg,True));step+=1;emit('LAB_PROGRESS',{'step':i+1,'steps':n,'overall_completed':step,'overall_planned':10*n,'overall_unit':'worlds'})
            r['runs'].append({'arm':'Öğrenme · '+REGIMES[reg],'status':'complete','exact':0,'total':0});checkpoint()
        learned=fit(r['development']);shuffled=fit(r['development'],True);fixed=max(POLICIES,key=lambda p:learned['global'][p]);r['artifact']={'learned':learned,'shuffled':shuffled,'fixed_best':fixed};r['artifact_sha256']=hashlib.sha256(json.dumps(r['artifact'],sort_keys=True).encode()).hexdigest()
        for reg in range(5):
            emit('LAB_RUN',{'index':reg+6,'total':total,'arm':'Bağımsız sınav · '+REGIMES[reg]});emit('LAB_ELI5',{'text':'Yeni dünyalarda bağlam güvenini ve önceden öğrenilen soru stratejisini sınayacağız. Sınav cevapları öğrenmeye verilmez.'});stage={'regime':REGIMES[reg],'worlds':[],'status':'running'};r['stages'].append(stage)
            for i in range(n):
                t=task(805100000+reg*100000+i,reg);c=t['context'];p=choose(learned,c);s=choose(shuffled,c);t['selected']={'learned':p,'shuffled':s,'fixed_best':fixed};t['policies'].update({k:t['policies'][v] for k,v in t['selected'].items()});stage['worlds'].append(t);step+=1;emit('LAB_PROGRESS',{'step':i+1,'steps':n,'overall_completed':step,'overall_planned':10*n,'overall_unit':'worlds'})
            stage['summary']={'initial':summary(stage['worlds'],'initial',A_ARMS),'questions':summary(stage['worlds'],'policies',B_ARMS),'diagnostics':diagnostics(stage['worlds'])};stage['status']='complete';r['runs'].append({'arm':'Bağımsız sınav · '+REGIMES[reg],'status':'complete','exact':0,'total':0,'summary':stage['summary']});checkpoint()
        allw=[w for s in r['stages'] for w in s['worlds']];assert len({w['seed'] for w in allw+r['development']})==10*n;r['aggregate']={'initial':summary(allw,'initial',A_ARMS),'questions':summary(allw,'policies',B_ARMS),'diagnostics':diagnostics(allw)};r['state']='complete'
    except KeyboardInterrupt:r['state']='interrupted';raise
    except BaseException:r['state']='error';r['error']=traceback.format_exc();raise
    finally:checkpoint()
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('mode',nargs='?',default='fresh');a.add_argument('--steps',type=int,default=N);a.add_argument('--output',required=True);a.add_argument('--quick',action='store_true');v=a.parse_args();run(v.output,1 if v.quick else v.steps)
