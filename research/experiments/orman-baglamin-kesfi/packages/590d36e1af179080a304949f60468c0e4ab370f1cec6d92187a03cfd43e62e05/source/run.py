"""Learn context partitions from anchors; transfer, intervene, and repair with budgeted queries."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import argparse,itertools,json,time,tempfile
import numpy as np
from world import make,C,K,A,V,SCENARIOS
from run_helpers import emit,save
SEEDS=list(range(120000,120192));TOTAL=len(SEEDS)*len(SCENARIOS);STEPS=3
ARMS=['global','local','raw-neighbor','anchor-top','learned','uniform-bank','permuted','oracle-partition','questions-random','questions-entropy','questions-goal','questions-extra-local']
PRIMARY=[('single','task','learned','raw-neighbor'),('conjunction','task','learned','permuted'),('parity','task','learned','raw-neighbor'),('revision','task','questions-goal','questions-random'),('sparse','task','questions-goal','questions-entropy'),('exceptions','relation','learned','global')]
LIMITS=['Synthetic discrete task labels/candidate sets and four anonymous binary context features supplied. No natural text, no independent discovery of features or task categories. Candidate grouping operators (subsets and XOR pairs) engineered; outside-family and exceptions deliberately violate assumptions.','Anchor and target expressions disjoint. Held target contexts are provided as unlabeled goals to query policy (transductive); all arms share observations, query budget and test set. Only queried teacher answers consumed; fixed teacher noise estimate may be wrong.','Partition selection uses anchor marginal likelihood with uniform task prior, model evidence tempered; generator distinct within-group tasks not explicitly modeled. Relation probabilities multiply marginal predictions; independence is approximate. Oracle true partition diagnostic, not deployable and may be wrong at exceptions.','Raw neighbor is a fixed simple Hamming weighted likelihood; no external baseline tuning. Query arms use direct discrete teacher answers, not natural language question generation. Goal policy maximizes expected entropy reduction at held contexts, not expected exact accuracy.','Intervention permutes learned context maps with weights retained; group sizes preserved, target observations reused. Paired seed bootstrap conditional on generator, unadjusted for multiple comparisons. +3pp and CI lower >0 is a prespecified practical threshold, not a universal law. No private data.']

def soft(log,axis=-1):
    z=log-np.max(log,axis=axis,keepdims=True);p=np.exp(z);return p/p.sum(axis=axis,keepdims=True)
def lse(log,axis=-1):
    m=log.max(axis=axis,keepdims=True);return (m+np.log(np.exp(log-m).sum(axis=axis,keepdims=True))).squeeze(axis)
def observations(rows,n):
    out=np.zeros((n,C,K));
    for v,c,cs in rows:
        out[v,c]+=np.log(.15);out[v,c,cs]+=np.log(.85/.15)
    return out
class Bank:
    def __init__(self,maps):
        self.maps=np.array(maps);self.onehot=(self.maps[:,None,:]==np.arange(C)[None,:,None]).astype(float)
        self.ids=np.arange(len(maps))[:,None]
    def states(self,obs):
        z=np.einsum('mgc,ck->mgk',self.onehot,obs,optimize=False)
        return soft(z), (lse(z)-np.log(K)).sum(1)
    def model(self,obs,prior):
        g,e=self.states(obs);w=soft(prior+e);return g[self.ids,self.maps],w
    def predict(self,obs,prior):
        p,w=self.model(obs,prior);return np.einsum('m,mck->ck',w,p)
    def anchor(self,obs):
        es=np.array([self.states(o)[1] for o in obs]).sum(0);return (es-es.max())/4

def rawneighbor(obs,x):
    h=np.sum(x[:,None]!=x[None,:],axis=-1);return soft((.55**h)@obs)
def query_policy(bank,obs,prior,test,query,answers,r,kind,budget=2):
    obs=obs.copy();chosen=[];response=np.full((K,K),.10/(K-1));np.fill_diagonal(response,.90)
    for _ in range(budget):
        p,w=bank.model(obs,prior);pred=np.einsum('m,mck->ck',w,p);remaining=[i for i in range(len(query)) if i not in chosen]
        if kind=='random':i=int(r.choice(remaining))
        elif kind=='entropy':
            i=max(remaining,key=lambda j: entropy(pred[query[j]]))
        else:
            # Exact pairwise posterior predictive joint under the model mixture, then pass through noisy answer channel.
            scores=[]
            for j in remaining:
                c=query[j];pt=p[:,test,:];pq=p[:,c,:];same=bank.maps[:,test]==bank.maps[:,c,None]
                outer=pt[:,:,:,None]*pq[:,None,None,:]
                diagonal=pt[:,:,:,None]*np.eye(K)[None,None,:,:]
                joint=np.einsum('m,mtka->tka',w,np.where(same[:,:,None,None],diagonal,outer))@response
                pa=joint.sum(1);cond=joint/np.maximum(pa[:,None,:],1e-30)
                expected=-np.sum(joint*np.log(np.maximum(cond,1e-30)),axis=(1,2))
                scores.append(float(np.sum(entropy(pred[test],axis=1)-expected)))
            i=remaining[int(np.argmax(scores))]
        chosen.append(i);a=int(answers[i]);obs[query[i]]+=np.log(response[:,a]);
    return bank.predict(obs,prior),chosen

def entropy(p,axis=-1):return -np.sum(p*np.log(np.maximum(p,1e-30)),axis=axis)
def metrics(p,truth,pairs):
    pred=p.argmax(-1);conf=p.max(-1);ok=pred==truth;rp=np.sum(p[pairs[:,0],pairs[:,2]]*p[pairs[:,1],pairs[:,2]],axis=1);rt=truth[pairs[:,0],pairs[:,2]]==truth[pairs[:,1],pairs[:,2]]
    hit=(rp>=.5)==rt
    return dict(task=dict(exact=int(ok.sum()),total=ok.size,brier_sum=float(np.sum((conf-ok)**2)),high_wrong=int(((conf>=.8)&~ok).sum()),high=int((conf>=.8).sum())),relation=dict(exact=int(hit.sum()),total=len(rt),brier_sum=float(np.sum((rp-rt)**2)),positive=int(rt.sum()),tp=int(((rp>=.5)&rt).sum()),negative=int((~rt).sum()),tn=int(((rp<.5)&~rt).sum())))
def one(seed,s,index=1,progress=False):
    if progress:emit('LAB_RUN',dict(index=index,total=TOTAL,arm=s,seed=seed))
    d=make(seed,s);bank=Bank(d['maps']);p0=bank.anchor(observations(d['anchors'],A));top=int(p0.argmax());obs=observations(d['obs'],V);test=d['test'];query=d['query'];truth=d['truth'];pairs=d['pairs'];results={};r=np.random.default_rng(seed+987)
    def record(name,p):
        p=np.array(p)[:,test];results[name]=dict(probabilities=p.tolist(),groups=metrics(p,truth,pairs))
    def fixed(i):return Bank(d['maps'][i:i+1]);
    def predict(b,pr):return [b.predict(o,pr) for o in obs]
    zero=np.zeros(1);record('global',predict(fixed(0),zero));record('local',predict(fixed(15),zero));record('raw-neighbor',[rawneighbor(o,d['x']) for o in obs]);record('anchor-top',predict(fixed(top),zero));record('learned',predict(bank,p0));record('uniform-bank',predict(bank,np.zeros(len(p0))))
    if progress:emit('LAB_PROGRESS',dict(step=1,steps=STEPS))
    record('permuted',predict(Bank(d['maps'][:,d['intervention']]),p0));record('oracle-partition',predict(Bank([d['truthmap']]),zero))
    if progress:emit('LAB_PROGRESS',dict(step=2,steps=STEPS))
    actions={}
    for name,kind,b,prior in [('questions-random','random',bank,p0),('questions-entropy','entropy',bank,p0),('questions-goal','goal',bank,p0),('questions-extra-local','random',fixed(15),zero)]:
        ps=[];qs=[]
        # Same random seed for random selection arms; same teacher potential answers across all arms.
        qr=np.random.default_rng(seed+321)
        for v,o in enumerate(obs):
            p,ix=query_policy(b,o,prior,test,query,d['qanswers'][v],qr,kind);ps.append(p);qs.append([(int(query[i]),int(d['qanswers'][v,i])) for i in ix])
        record(name,ps);actions[name]=qs
    if progress:emit('LAB_PROGRESS',dict(step=3,steps=STEPS))
    m=results['questions-goal']['groups']['task'];base=np.array(results['learned']['probabilities']).argmax(-1)==truth;revision={}
    for name in actions:
        after=np.array(results[name]['probabilities']).argmax(-1)==truth;revision[name]=dict(wrong_to_right=int((~base&after).sum()),right_to_wrong=int((base&~after).sum()),initial_wrong=int((~base).sum()),initial_right=int(base.sum()))
    return dict(seed=seed,scenario=s,arm=s,status='complete',truth=truth.tolist(),pairs=pairs.tolist(),test=test.tolist(),query=query.tolist(),top=top,true_i=d['true_i'],anchor_weights=soft(p0).tolist(),actions=actions,revision=revision,arms=results,tests=dict(final=dict(groups=dict(all=dict(exact=m['exact'],total=m['total'])))))
COMPARISONS=[('learned','global'),('learned','local'),('learned','raw-neighbor'),('learned','anchor-top'),('learned','uniform-bank'),('learned','permuted'),('oracle-partition','learned'),('questions-goal','questions-random'),('questions-goal','questions-entropy'),('questions-goal','learned'),('questions-goal','questions-extra-local'),('questions-random','learned')]
def score(m,g):
    return m['exact']/m['total'] if g=='task' else .5*(m['tp']/max(1,m['positive'])+m['tn']/max(1,m['negative']))
def summarize(runs):
    agg=[];comparisons=[];partitions=[];revision=[];r=np.random.default_rng(432)
    for s in SCENARIOS:
        rs=[x for x in runs if x['scenario']==s]
        if not rs:continue
        valid=[x for x in rs if x['true_i']>=0];partitions.append(dict(scenario=s,n=len(rs),in_bank=len(valid),top_correct=sum(x['top']==x['true_i'] for x in valid),mean_true_weight=float(np.mean([x['anchor_weights'][x['true_i']] for x in valid])) if valid else None))
        for a in rs[0]['revision']:
            v={k:sum(x['revision'][a][k] for x in rs) for k in rs[0]['revision'][a]};revision.append(dict(scenario=s,arm=a,**v))
        for g in ('task','relation'):
            for a in ARMS:
                ms=[x['arms'][a]['groups'][g] for x in rs];v={k:sum(m[k] for m in ms) for k in ms[0]};agg.append(dict(scenario=s,group=g,arm=a,**v,accuracy=v['exact']/v['total'],mean_brier=v['brier_sum']/v['total'],balanced_accuracy=score(v,g) if g=='relation' else None))
            for a,b in COMPARISONS:
                eligible=[x for x in rs if g=='task' or (x['arms'][a]['groups'][g]['positive'] and x['arms'][a]['groups'][g]['negative'])];ds=np.array([score(x['arms'][a]['groups'][g],g)-score(x['arms'][b]['groups'][g],g) for x in eligible]);
                if not len(ds):continue
                lo,hi=np.quantile(ds[r.integers(len(ds),size=(4000,len(ds)))].mean(1),[.025,.975]);comparisons.append(dict(scenario=s,group=g,a=a,b=b,n_seeds=len(ds),difference=float(ds.mean()),ci95=[float(lo),float(hi)],primary=(s,g,a,b) in PRIMARY,practical_positive=bool(ds.mean()>=.03 and lo>0)))
    return dict(aggregates=agg,paired_seed_bootstrap=comparisons,partition_discovery=partitions,revision=revision,conclusion='Birincil karşılaştırmalarda +3 puan ve CI alt sınırı >0 koşulu aranır. Görev doğruluğu ve ilişki dengeli doğruluğu ayrı; dış ailede oracle yalnız teşhis. Düzeltmelerde hem yanlış→doğru hem doğru→yanlış sayılır. Diğer karşılaştırmalar keşifsel.')
def run(path,plan=None,progress=True):
    start=time.monotonic();o=dict(version='baglamin-kesfi-1',display_name='Bağlamın Keşfi Vardiyası',experiment='Bağlamın Keşfi Vardiyası',state='running',config=dict(seeds=SEEDS,scenarios=SCENARIOS,arms=ARMS,steps=STEPS,primary=PRIMARY,limitations=LIMITS,queries_per_expression=2),runs=[])
    try:
        for i,(seed,s) in enumerate(plan if plan is not None else itertools.product(SEEDS,SCENARIOS),1):
            o['runs'].append(one(seed,s,i,progress))
            if i%128==0:save(path,o)
        o['summary']=summarize(o['runs']);o['state']='complete'
    except BaseException as e:o['state']='error';o['error']=repr(e);raise
    finally:o['elapsed_seconds']=time.monotonic()-start;save(path,o)
def selftest():
    with tempfile.TemporaryDirectory() as t:
        path=os.path.join(t,'r.json');run(path,list(itertools.product([17,18],SCENARIOS)),False);o=json.load(open(path));assert len(o['runs'])==16 and o['state']=='complete'
        for x in o['runs']:
            d=make(x['seed'],x['scenario']);assert not(set(d['test'])&set(d['query']) or set(d['test'])&set(d['train']) or set(d['query'])&set(d['train']));assert all(c in d['train'] for v,c,cs in d['obs']);assert set(x['arms'])==set(ARMS)
            for name,a in x['arms'].items():
                p=np.array(a['probabilities']);assert np.allclose(p.sum(-1),1) and np.all(p>=0);assert a['groups']==metrics(p,d['truth'],d['pairs'])
            for name,rows in x['actions'].items():
                for v,qs in enumerate(rows):
                    assert len(qs)==2 and len({c for c,a in qs})==2;assert all(c in d['query'] and a==d['qanswers'][v,list(d['query']).index(c)] for c,a in qs)
            assert np.allclose(x['arms']['local']['probabilities'],1/K);assert np.allclose(x['arms']['questions-extra-local']['probabilities'],1/K)
            assert np.allclose(x['anchor_weights'] and sum(x['anchor_weights']),1)
        # Direct analytic information check: for a single two-group model, a query in the test group changes the held prediction; one in the other does not.
        b=Bank([np.arange(C)%2]);p,chosen=query_policy(b,np.zeros((C,K)),np.zeros(1),np.array([0,2]),np.array([1,4]),np.array([1,3]),np.random.default_rng(1),'goal',1);assert chosen==[1] and p[0,3]>.8 and np.allclose(p[1],1/K)
        print('16 worlds, 192 arm evaluations; holdouts, query budgets, raw metrics, analytic goal selection verified.')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',nargs='?',default='fresh');p.add_argument('--steps',type=int,default=STEPS);p.add_argument('--output');p.add_argument('--self-test',action='store_true');a=p.parse_args()
    if a.self_test:selftest()
    elif a.output and a.steps==STEPS:run(a.output)
    else:raise SystemExit('Expected --steps 3 --output path')
