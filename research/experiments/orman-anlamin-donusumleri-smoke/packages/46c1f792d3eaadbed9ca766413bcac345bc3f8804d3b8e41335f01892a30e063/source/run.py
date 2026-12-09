"""Synthetic string-to-transition compositional transfer. No real language or external actions."""
import argparse, hashlib, itertools, json, math, statistics, time, traceback
from pathlib import Path
import numpy as np
ID='orman-anlamin-donusumleri-smoke'; N=128
REG=('related','shifted','noise','outside','ambiguous'); ARMS=('cold','library','gated_library','shuffled','cold_all')
# Base truth table: bit 0 = output at 0, bit 1 = output at 1.
C=np.array(list(itertools.product(range(4),range(4),range(3))),dtype=int)
UNIFORM=np.ones((4,3))/12
NOUNS=('pel','suv','kit'); VERBS=('dar','vek','lom','fus','pir','teg','zor','nuk','bam','cev','gip','rof','sil')
SUFFIXES=('zi','ru','fe','ka','vu','ne','po','mi','du','la','se','go')
def emit(tag,v):print(tag+' '+json.dumps(v,ensure_ascii=False),flush=True)
def hashobj(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def change(op,t):return np.where(t==0,op,np.where(t==1,3-op,np.where(t==2,2,1)))
def predict(n,s,nmod,vmod):
    op=np.where(vmod,change(C[:,0],C[:,1]),C[:,0]); scope=np.where(nmod,C[:,2],0)
    out=np.full(len(C),s,dtype=int)
    for j in range(3):
        active=(scope==1)|((scope==0)&(j==n))|((scope==2)&(j!=n))
        bit=(op>>((s>>j)&1))&1
        out=np.where(active,(out&~(1<<j))|(bit<<j),out)
    return out
CELLS=list(itertools.product(range(3),range(8),range(2),range(2)))
CACHE={x:predict(*x) for x in CELLS}
def parse(row,anchor):
    # Raw string decomposition with observable object names and a base utterance anchor.
    n,v=row['text'].split(); roots=[(i,x) for i,x in enumerate(NOUNS) if n.startswith(x)]
    if len(roots)!=1 or not v.startswith(anchor):raise ValueError('unresolved string')
    i,x=roots[0];return (i,row['before'],n[len(x):],v[len(anchor):])
def design(rows,anchor,ns,vs):
    out=[]
    for row in rows:
        i,s,a,b=parse(row,anchor)
        if a not in ('',ns) or b not in ('',vs):raise ValueError('unknown edit')
        out.append(CACHE[i,s,int(bool(a)),int(bool(b))])
    return np.array(out,dtype=int).T

def record(cell,anchor,ns,vs,base,t,u,r,noise=0,outside=False):
    n,s,nm,vm=cell; y=int(CACHE[cell][base*12+t*3+u])
    if outside and nm and vm:y=s^((7 if s.bit_count()%2 else 1<<n))
    clean=y
    if r.random()<noise:y=int(r.integers(8))
    return {'text':NOUNS[n]+(ns if nm else '')+' '+anchor+(vs if vm else ''),'before':s,'after':y},clean

def ll(rows,anchor,ns,vs,eps=.12):
    if not rows:return np.zeros(len(C))
    p=design(rows,anchor,ns,vs); y=np.array([x['after'] for x in rows]); return np.log(np.where(p==y,1-eps+eps/8,eps/8)).sum(axis=1)
def normalize(x):
    a=np.exp(x-np.max(x));return a/a.sum()
def posterior(rows,anchor,ns,vs,prior):return normalize(ll(rows,anchor,ns,vs)+np.log(np.tile(prior.reshape(-1),4)/4))
def logscore(post,rows,anchor,ns,vs):
    if not rows:return 0.
    p=design(rows,anchor,ns,vs); y=np.array([x['after'] for x in rows]);return float(np.log(.12/8+.88*((p==y)*post[:,None]).sum(axis=0)).sum())
def source(r,ns,vs,t,u):
    trace=[]
    # Raw paired strings with a known plain anchor, not gold semantic labels.
    for i in range(8):
        a=VERBS[i]; base=int(r.integers(4)); cells=[]
        for nm,vm in ((0,0),(1,0),(0,1),(1,1)):
            subset=[x for x in CELLS if x[2:]==(nm,vm)];cells.extend([subset[j] for j in r.choice(len(subset),4,replace=False)])
        rows=[record(x,a,ns,vs,base,t,u,r,.04)[0] for x in cells]
        trace.append({'anchor':a,'records':rows,'role':'fit' if i<6 else 'source_validation'})
    return fit_source(trace)
def fit_source(trace):
    logs=np.zeros((4,3)); validation=[]
    edits=[parse(x,d['anchor'])[2:] for d in trace if d['role']=='fit' for x in d['records']]
    ns,=sorted({a for a,b in edits if a});vs,=sorted({b for a,b in edits if b})
    for d in trace:
        a=d['anchor'];rows=d['records']
        if d['role']=='fit':
            l=ll(rows,a,ns,vs).reshape(4,4,3); mx=l.max(axis=0); logs+=mx+np.log(np.exp(l-mx).mean(axis=0))
        else:validation.append((a,rows[:8],rows[8:]))
    raw=normalize(logs).reshape(4,3); prior=.8*raw+.2*UNIFORM
    gain=sum(logscore(posterior(f,a,ns,vs,prior),v,a,ns,vs)-logscore(posterior(f,a,ns,vs,UNIFORM),v,a,ns,vs) for a,f,v in validation)
    accepted=gain>0
    if not accepted:prior=UNIFORM.copy()
    lib={'noun_edit':ns,'verb_edit':vs,'transform_scope_probability':prior.tolist(),'source_validation_gain':gain,'accepted':bool(accepted),'source_records':trace}
    return lib,prior

def evaluate(post,cells,truth):
    pred=np.stack([CACHE[x] for x in cells],axis=1); prob=np.stack([((pred==v)*post[:,None]).sum(axis=0) for v in range(8)],axis=1);best=prob.argmax(axis=1);conf=prob.max(axis=1); y=np.array(truth); ok=best==y; answer=conf>=.85; compound=np.array([x[2]==1 and x[3]==1 for x in cells]);
    return {'correct':int((answer&ok).sum()),'wrong':int((answer&~ok).sum()),'total':len(y),'map_correct':int(ok.sum()),'compound_correct':int((answer&ok&compound).sum()),'compound_total':int(compound.sum()),'compound_map_correct':int((ok&compound).sum())},best,answer

def target(r,ns,vs,t,u,prior,shufprior,reg,budget,anchor):
    b=int(r.integers(4));tt=(t+1)%4 if reg=='shifted' else t;uu=(u+1)%3 if reg=='shifted' else u; noise=.28 if reg=='noise' else .02
    # 4 or 6 discovery rows, plus four previously recorded, sealed acceptance rows.
    # Base anchor can be uninformative in ambiguity regime (e.g. forbidden action does not identify base).
    if reg=='ambiguous':b=0; basecells=[x for x in CELLS if x[2:]==(0,0) and x[1]==0]
    else:basecells=[x for x in CELLS if x[2:]==(0,0)]
    obs=[basecells[int(r.integers(len(basecells)))]]
    if reg=='ambiguous': pool=[x for x in CELLS if x[3]==1];tt=2
    else:pool=[x for x in CELLS if x[2:]!=(0,0)]
    obs.extend([pool[j] for j in r.choice(len(pool),budget-1,replace=False)])
    rest=[x for x in pool if x not in obs]; gate=[rest[j] for j in r.choice(len(rest),4,replace=False)]
    train=[record(x,anchor,ns,vs,b,tt,uu,r,noise,reg=='outside')[0] for x in obs]; oldgate=[record(x,anchor,ns,vs,b,tt,uu,r,noise,reg=='outside')[0] for x in gate]
    # Every replay arm has same frozen target records. The all-record cold arm is stronger information-use control.
    cold=posterior(train,anchor,ns,vs,UNIFORM); learned=posterior(train,anchor,ns,vs,prior); shuffled=posterior(train,anchor,ns,vs,shufprior)
    gain=logscore(learned,oldgate,anchor,ns,vs)-logscore(cold,oldgate,anchor,ns,vs)
    choose=gain>math.log(2) # one predeclared challenger, heuristic, NOT a formal error bound
    posts={'cold':cold,'library':learned,'gated_library':learned if choose else cold,'shuffled':shuffled,'cold_all':posterior(train+oldgate,anchor,ns,vs,UNIFORM)}
    exam=[x for x in CELLS if x not in obs and x not in gate]; assert len(set(exam)&set(obs+gate))==0
    truth=[record(x,anchor,ns,vs,b,tt,uu,r,0,reg=='outside')[1] for x in exam]
    result={}; arrays={}
    for arm,p in posts.items():result[arm],*arrays[arm]=evaluate(p,exam,truth)
    old,answered=arrays['cold']; y=np.array(truth); prior_correct=answered&(old==y)
    for arm,(pred,ans) in arrays.items():
        result[arm]['regression']=int((prior_correct&~(ans&(pred==y))).sum());result[arm]['old_correct']=int(prior_correct.sum());result[arm]['rescued']=int((~prior_correct&ans&(pred==y)).sum())
    return {'discovery':train,'sealed_old':oldgate,'gate_gain':gain,'gate_accepted':bool(choose),'scores':result}

def main(out,n,quick):
    start=time.monotonic();d={'version':ID,'display_name':'Orman — Anlamın Dönüşümleri / Köprü Smoke','state':'running','runs':[],'worlds':[],'config':{'lineages':n,'budgets':[4,6],'candidate_count':48,'dev_only':quick,'source_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.iterdir() if p.suffix in ('.py','.json')}}}
    try:
        emit('LAB_RUN',{'index':1,'total':2,'arm':'Ham dizgilerden dönüşüm öğrenme ve aktarım'});emit('LAB_ELI5',{'text':'Orman önce eski kayıtları inceliyor. Başka sözcüklerden öğrendiği dönüşümleri yeni kanıt almadan eski kayıtlara uyguluyor.'})
        for i in range(n):
            seed=(3400000000 if quick else 3410000000)+i*10000;r=np.random.default_rng(seed);ns,vs=r.choice(SUFFIXES,2,replace=False).tolist();t=int(r.integers(4));u=int(r.integers(3));lib,prior=source(r,ns,vs,t,u);shufprior=np.random.default_rng(seed+99).permutation(prior.ravel()).reshape(4,3)
            d['worlds'].append({'seed':seed,'library':lib,'library_sha256':hashobj(lib),'targets':{reg:{str(b):target(np.random.default_rng(seed+100+j*20+b),lib['noun_edit'],lib['verb_edit'],t,u,prior,shufprior,reg,b,VERBS[8+j]) for b in (4,6)} for j,reg in enumerate(REG)}})
            emit('LAB_PROGRESS',{'step':i+1,'steps':n,'overall_completed':i+1,'overall_planned':n,'overall_unit':'bağımsız öğrenme zinciri'})
        d['runs'].append({'arm':'Aktarım','status':'complete','exact':0,'total':0});emit('LAB_RUN',{'index':2,'total':2,'arm':'Eşleştirilmiş sonuçların denetimi'});d['summary']={};d['paired']={};d['accepted_libraries']=sum(w['library']['accepted'] for w in d['worlds']); pairs=[('library','cold'),('gated_library','cold'),('gated_library','library'),('library','shuffled'),('gated_library','cold_all')];z=statistics.NormalDist().inv_cdf(1-.05/(2*len(REG)*2*len(pairs)))
        for reg in REG:
            for b in (4,6):
                k=reg+'_'+str(b);rows=[w['targets'][reg][str(b)]['scores'] for w in d['worlds']];d['summary'][k]={}
                for a in ARMS:
                    sums={m:sum(row[a][m] for row in rows) for m in rows[0][a]};d['summary'][k][a]={**sums,'accuracy':sums['correct']/sums['total'],'map_accuracy':sums['map_correct']/sums['total'],'wrong_rate':sums['wrong']/sums['total'],'coverage':(sums['correct']+sums['wrong'])/sums['total'],'compound_accuracy':sums['compound_correct']/sums['compound_total']}
                for a,c in pairs:
                    v=np.array([row[a]['correct']/row[a]['total']-row[c]['correct']/row[c]['total'] for row in rows]);mu=float(v.mean());se=float(v.std(ddof=1)/math.sqrt(n)) if n>1 else None;d['paired'][k+'_'+a+'_vs_'+c]={'n':n,'mean_gain':mu,'lower':mu-z*se if se is not None else None,'upper':mu+z*se if se is not None else None}
        d['limitations']='Exploratory synthetic string world. Object names, base verb text anchor, whitespace order and finite primitive transformations provided. Source learns mapping from raw transition records; not unsupervised morphology or program synthesis. 48 candidate models per target fit, not equal total CPU: donor costs separate; gate uses four sealed old records, cold_all fits all old records. No new target data during replay. Noise model simplified, no proof of reliable unknown detection. Independent lineages; target regimes within lineage correlated. Gate margin heuristic, not statistical guarantee.';d['runs'].append({'arm':'Rapor','status':'complete','exact':0,'total':0});d['state']='complete'
    except KeyboardInterrupt:d['state']='interrupted';raise
    except BaseException:d['state']='error';d['error']=traceback.format_exc();raise
    finally:d['elapsed_seconds']=time.monotonic()-start;Path(out).write_text(json.dumps(d,ensure_ascii=False))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',nargs='?',default='fresh');p.add_argument('--steps',type=int,default=N);p.add_argument('--output',required=True);p.add_argument('--quick',action='store_true');a=p.parse_args();main(a.output,8 if a.quick else a.steps,a.quick)
