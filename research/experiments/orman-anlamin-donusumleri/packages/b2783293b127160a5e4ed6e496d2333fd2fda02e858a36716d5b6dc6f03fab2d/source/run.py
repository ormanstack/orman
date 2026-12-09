"""Equal target evidence; exact model-mixture posterior; independent lineage tests."""
from primitives import *
import primitives as P
ID='orman-anlamin-donusumleri'; N=2048
REG=('related','shifted','noise','outside','random','ambiguous')
BUDGETS=(2,4,6,8,12)
ARMS=('cold_closed','library_closed','mixture_closed','cold_open','library_open','mixture_open','shuffled_open')
THRESH=(.70,.85,.95); PI=.65; OPEN=.05; EPS=.12
FIELDS=('correct','wrong','total','base_correct','base_wrong','base_total','derived_correct','derived_wrong','derived_total','map_correct','rescued','regression','old_correct')
# A reference implementation independent of learner's vectorized CACHE.
def gold(cell,base,t,u,reg):
    n,s,nm,vm=cell
    if reg=='outside' and nm and vm:
        # Nonlocal state-dependent action: flip all or one based on parity.
        return s ^ (7 if sum((s>>j)&1 for j in range(3))%2 else 1<<n)
    z=0
    for j in range(3):
        x=(s>>j)&1
        active=(j==n if not nm or u==0 else True if u==1 else j!=n)
        if active:
            y=(base>>x)&1
            if vm:
                if t==1:y=1-y
                elif t==2:y=x
                elif t==3:y=1-x
        else:y=x
        z|=y<<j
    return z

def logsum(a):
    m=float(np.max(a));return m+math.log(float(np.exp(a-m).sum()))
def full_prior(p,openmass=0.):
    closed=np.tile(np.asarray(p).reshape(-1),4)/4
    return np.r_[closed*(1-openmass),openmass] if openmass else closed

def fit(likelihood,prior):
    l=likelihood[:len(prior)]+np.log(prior)
    z=logsum(l); return np.exp(l-z),z

def mixture(likelihood,prior,openmass):
    a,za=fit(likelihood,full_prior(prior,openmass)); b,zb=fit(likelihood,full_prior(UNIFORM,openmass))
    l=np.array([math.log(PI)+za,math.log1p(-PI)+zb]);w=float(np.exp(l[0]-logsum(l)))
    post=w*a+(1-w)*b
    # Equivalent one-shot calculation. Prevent double-counting target records.
    direct,_=fit(likelihood,full_prior(PI*prior+(1-PI)*UNIFORM,openmass))
    assert np.allclose(post,direct,atol=1e-11)
    return post,w

def rec(cell,anchor,ns,vs,y):
    n,s,nm,vm=cell
    return {'text':NOUNS[n]+(ns if nm else '')+' '+anchor+(vs if vm else ''),'before':s,'after':int(y)}

def episode(r,reg,anchor,lib,prior,t,u):
    ns,vs=lib['noun_edit'],lib['verb_edit'];base=int(r.integers(4))
    tt=(t+1)%4 if reg=='shifted' else t; uu=(u+1)%3 if reg=='shifted' else u
    # Ambiguous: no positive root observation. Source separately teaches identity transformation.
    if reg=='ambiguous':assert tt==2
    pool=[x for x in CELLS if reg!='ambiguous' or x[3]==1]
    # Nested evidence budgets; exam never overlaps the largest observed prefix.
    if reg=='ambiguous':obs=[pool[j] for j in r.choice(len(pool),max(BUDGETS),replace=False)]
    else:
        plain=[x for x in CELLS if x[2:]==(0,0)];other=[x for x in CELLS if x[2:]!=(0,0)]
        obs=[plain[int(r.integers(len(plain)))]]+[other[j] for j in r.choice(len(other),max(BUDGETS)-1,replace=False)]
    exam=[x for x in CELLS if x not in obs];assert len(exam)==84 and not set(obs)&set(exam)
    noise=.28 if reg=='noise' else .02
    def outcome(x,train):
        y=gold(x,base,tt,uu,reg)
        return int(r.integers(8)) if reg=='random' or (train and r.random()<noise) else y
    rows=[rec(x,anchor,ns,vs,outcome(x,True)) for x in obs]; truth=np.array([outcome(x,False) for x in exam])
    preds=design(rows,anchor,ns,vs); ys=np.array([v['after'] for v in rows]);
    inc=np.log(np.where(preds==ys,1-EPS+EPS/8,EPS/8));cum=np.cumsum(inc,axis=1)
    exam_preds=np.stack([CACHE[x] for x in exam]); onehot=(exam_preds[:,:,None]==np.arange(8)[None,None,:]).astype(float)
    mask=np.array([x[3]==0 for x in exam]); totals=[int(mask.sum()),int((~mask).sum())]
    shuffled=r.permutation(prior.ravel()).reshape(4,3)
    def probs(p):
        return np.einsum('ehv,h->ev',onehot,p[:48])+(p[48]/8 if len(p)==49 else 0.)
    allrows={}; initial=None
    for n in BUDGETS:
        l=np.r_[cum[:,n-1],-n*math.log(8)]
        post={};weights={}
        for arm,pr,op in [('cold_closed',UNIFORM,0),('library_closed',prior,0),('cold_open',UNIFORM,OPEN),('library_open',prior,OPEN)]:post[arm],_=fit(l,full_prior(pr,op))
        for arm,pr,op in [('mixture_closed',prior,0),('mixture_open',prior,OPEN),('shuffled_open',shuffled,OPEN)]:post[arm],weights[arm]=mixture(l,pr,op)
        out={}; p0=probs(post['cold_open']); old=(p0.argmax(1)==truth)&(p0.max(1)>=.85)
        if initial is None:initial=old.copy()
        for arm in ARMS:
            p=probs(post[arm]); best=p.argmax(1); conf=p.max(1);ok=best==truth; metrics=[]
            for threshold in THRESH:
                a=conf>=threshold;c=a&ok;w=a&~ok
                metrics.append([int(c.sum()),int(w.sum()),len(truth),int((c&mask).sum()),int((w&mask).sum()),totals[0],int((c&~mask).sum()),int((w&~mask).sum()),totals[1],int(ok.sum()),int((~old&c).sum()),int((old&~c).sum()),int(old.sum())])
            out[arm]={'counts':metrics,'open_mass':float(post[arm][48]) if len(post[arm])==49 else 0.,'transfer_weight':weights.get(arm),'initial_regression':int((initial&~((conf>=.85)&ok)).sum()),'brier':float(np.mean(np.sum((p-np.eye(8)[truth])**2,axis=1)))}
        allrows[str(n)]=out
    # truth stored for independent re-audit; never read by fitting or source learning.
    return {'anchor':anchor,'records':rows,'exam_cells':exam,'exam_truth':truth.tolist(),'scores':allrows,'shuffled_prior':shuffled.tolist()}

def precheck():
    for cell in CELLS:
        for k,(b,t,u) in enumerate(C):assert gold(cell,int(b),int(t),int(u),'related')==CACHE[cell][k]
    l=np.linspace(-4,0,49); q,w=mixture(l,UNIFORM,OPEN); cold,_=fit(l,full_prior(UNIFORM,OPEN));assert np.allclose(q,cold) and abs(w-PI)<1e-12
    # With only identity-derived observations, the base distribution must remain uniform
    # conditional on this known transformation. This is an internal math sanity check, not an exam oracle.
    p=np.zeros((4,3));p[2,:]=1/3; p=.999*p+.001*UNIFORM
    a='dar'; rows=[rec(x,a,'zi','ru',gold(x,1,2,0,'ambiguous')) for x in CELLS if x[3]==1][:12]
    l=ll(rows,a,'zi','ru'); po,_=fit(l,full_prior(p)); assert np.max(po.reshape(4,4,3).sum(axis=(1,2)))-.25<.01

def summarize(d):
    n=len(d['worlds']);d['summary']={};d['paired']={}
    pairs=(('library_closed','cold_closed'),('mixture_closed','cold_closed'),('mixture_open','cold_open'),('mixture_open','library_open'),('mixture_open','shuffled_open'),('mixture_open','mixture_closed'),('cold_open','cold_closed'))
    # Joint approximate intervals for both correct and wrong rates at primary threshold .85.
    tests=len(REG)*len(BUDGETS)*len(pairs)*2;z=statistics.NormalDist().inv_cdf(1-.05/(2*tests))
    for reg in REG:
      for b in BUDGETS:
        key=f'{reg}_{b}';d['summary'][key]={};rows=[w['targets'][reg]['scores'][str(b)] for w in d['worlds']]
        for a in ARMS:
            raw=np.array([x[a]['counts'] for x in rows]);s=raw.sum(axis=0);metrics={}
            for i,threshold in enumerate(THRESH):
                m={k:int(v) for k,v in zip(FIELDS,s[i])};m.update(accuracy=m['correct']/m['total'],wrong_rate=m['wrong']/m['total'],coverage=(m['correct']+m['wrong'])/m['total'],selective_error=m['wrong']/(m['correct']+m['wrong']) if m['correct']+m['wrong'] else None);metrics[str(threshold)]=m
            d['summary'][key][a]={'thresholds':metrics,'mean_open_mass':float(np.mean([x[a]['open_mass'] for x in rows])),'mean_transfer_weight':float(np.mean([x[a]['transfer_weight'] for x in rows])) if rows[0][a]['transfer_weight'] is not None else None,'brier':float(np.mean([x[a]['brier'] for x in rows]))}
        for a,c in pairs:
          for metric,j in [('correct',0),('wrong',1)]:
            v=np.array([x[a]['counts'][1][j]/x[a]['counts'][1][2]-x[c]['counts'][1][j]/x[c]['counts'][1][2] for x in rows]);mu=float(v.mean());se=float(v.std(ddof=1)/math.sqrt(n)) if n>1 else None
            d['paired'][f'{key}_{a}_vs_{c}_{metric}']={'n':n,'mean_gain':mu,'lower':mu-z*se if se is not None else None,'upper':mu+z*se if se is not None else None}
    d['primary_tests']=tests;d['interval']='Bonferroni simultaneous approximate normal intervals over independent lineages; zero empirical variance is descriptive, not a zero-risk bound.'

def main(out,n,quick):
    precheck();start=time.monotonic();d={'version':ID,'display_name':'Orman — Anlamın Dönüşümleri / Ana Lab','state':'running','runs':[],'worlds':[],'config':{'lineages':n,'budgets':BUDGETS,'regimes':REG,'arms':ARMS,'thresholds':THRESH,'counts_fields':FIELDS,'candidate_count':48,'open_prior':OPEN,'mixture_prior':PI,'noise_model':EPS,'dev_only':quick,'source_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.iterdir() if p.suffix in ('.py','.json')}}}
    try:
      emit('LAB_RUN',{'index':1,'total':2,'arm':'Eşit kanıtla dönüşüm aktarımı'});emit('LAB_ELI5',{'text':'Orman eski dönüşümleri aynı yeni kanıtlarla karşılaştırıyor. Anlam belirsizse tahmin etmek yerine çekimser kalabiliyor.'})
      for i in range(n):
        seed=(3510000000 if quick else 3520000000)+i*10000;r=np.random.default_rng(seed);ns,vs=r.choice(SUFFIXES,2,replace=False).tolist();t=int(r.integers(4));u=int(r.integers(3));lib,prior=source(r,ns,vs,t,u)
        lib2,prior2=source(np.random.default_rng(seed+11),ns,vs,2,u)
        targets={reg:episode(np.random.default_rng(seed+100+j*37),reg,VERBS[8+(j%5)],lib2 if reg=='ambiguous' else lib,prior2 if reg=='ambiguous' else prior,2 if reg=='ambiguous' else t,u) for j,reg in enumerate(REG)}
        d['worlds'].append({'seed':seed,'library':lib,'library_sha256':hashobj(lib),'ambiguity_library':lib2,'ambiguity_library_sha256':hashobj(lib2),'targets':targets})
        emit('LAB_PROGRESS',{'step':i+1,'steps':n,'overall_completed':i+1,'overall_planned':n,'overall_unit':'bağımsız öğrenme zinciri'})
      d['runs'].append({'arm':'Aktarım','status':'complete','exact':0,'total':0});emit('LAB_RUN',{'index':2,'total':2,'arm':'Eşleştirilmiş sonuçların denetimi'});summarize(d);d['runs'].append({'arm':'Rapor','status':'complete','exact':0,'total':0});d['state']='complete'
    except KeyboardInterrupt:d['state']='interrupted';raise
    except BaseException:d['state']='error';d['error']=traceback.format_exc();raise
    finally:
      d['elapsed_seconds']=time.monotonic()-start;d['limitations']='Synthetic anchored strings, known object names, whitespace, suffix slots and 48 predeclared models. Cold arms receive same observed suffix spellings and target records, not learned semantic donor distribution. Query-projected inference already present in smoke. Mixture weights use model evidence once. Uniform open channel cannot identify deterministic out-of-grammar laws or distinguish noise universally. Source tasks cost extra and exact CPU equality not claimed. Ambiguous target uses independent identity-transform donor and only derived observations; root truth sampled uniformly. Fixed exam across nested budgets, separate seeds from smoke/development. No root segmentation, actual Turkish or live Brain promotion.';Path(out).write_text(json.dumps(d,ensure_ascii=False,separators=(',',':')))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('mode',nargs='?',default='fresh');p.add_argument('--steps',type=int,default=N);p.add_argument('--output',required=True);p.add_argument('--quick',action='store_true');a=p.parse_args();main(a.output,16 if a.quick else a.steps,a.quick)
