import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import argparse,collections,hashlib,json,random,sys,tempfile,time,traceback,platform
from pathlib import Path
import numpy as np
ID='orman-anlamdan-cagriya'; NAME='Orman — Anlamdan Çağrıya'; ROOT=Path(__file__).resolve().parent; PRIOR_SHA='11e76c04be6a15b65b28f15265f6989a722587d0a3283b44cf17562575d4aebf'
WORLDS=4096; REGIMES=[('Temiz dil',0,0,False),('Gürültülü öğretim',.15,0,False),('Tekrar eden yanlış kaynak',0,.55,False),('Gürültü ve yanlış tekrar',.15,.55,False),('Yeni kelimeler ve değişen yapılar',0,0,True),('Zor aktarım',.15,.55,True),('Yeni sözdizimi',0,0,False),('Yeni sözdizimi ve gürültü',.15,.55,False)]
ASK=('ask',()); NONE=('none',()); ACTIONS=('on','off','query'); OPS=('select','all','except','context','none','ask')
ARMS=('transfer','fresh','shuffled','no_provenance','lexical','exact','oracle','random_labels')
# Only the generator knows these templates and their mapping. Learner receives text, context, and demonstration outcome.
PATTERNS=[('{n} {v}','select'),('{v} {n}','select'),('{n} ve {m} {v}','select'),('{n} ile {m} {v}','select'),('tümünü {v}','all'),('hepsini {v}','all'),('{n} hariç hepsini {v}','except'),('{n} dışında tümünü {v}','except'),('onu {v}','context'),('bunu {v}','context'),('sakın {n} {v}','none'),('{n} {v} etme','none'),('durum {n} {v}','none'),('{n} {v} mi acaba','ask')]
# Turkish-like toy surface templates; no real actions executed. Semantic assignments randomly permuted.
NAMES='lamba avize raf panel fener kandil ışık televizyon kitaplık priz perde kapı fan ekran spot vantilatör pompa motor ocak zil radyatör klima kutu dolap masa düğme hoparlör kamera sensör robot şerit tabela'.split()
VERBS='aç yak başlat çalıştır kapat söndür durdur kes sor öğren denetle sorgula'.split()
def result(op,a,ids,context,N):
    if op=='none':return NONE
    if op=='ask' or a is None:return ASK
    if op=='select':return (a,tuple(sorted(set(ids)))) if ids else ASK
    if op=='all':return (a,tuple(range(N)))
    if op=='except':return (a,tuple(i for i in range(N) if i not in ids)) if ids else ASK
    if op=='context':return (a,(context,)) if context is not None else ASK
    raise ValueError(op)
def oracle(op,a,ids,c,N):
    # independently written set-based oracle, not learner's result function
    if op=='none':return ('none',())
    if op=='ask':return ('ask',())
    if op=='select':return (a,tuple(sorted(set(ids))))
    if op=='all':return (a,tuple(sorted(set(range(N)))))
    if op=='except':return (a,tuple(sorted(set(range(N))-set(ids))))
    if op=='context':return (a,(c,)) if c is not None else ('ask',())
    raise ValueError(op)
def vote(xs,min_n=2,ratio=.65):
    if len(xs)<min_n:return None
    c=collections.Counter(xs).most_common(2)
    if c[0][1]/len(xs)<ratio or len(c)>1 and c[0][1]==c[1][1]:return None
    return c[0][0]
class Lex:
    def __init__(self,rows,dedup=True):
        # Role discovery from consistency across atomic demonstrations; known atomic curriculum, no token role labels.
        d=collections.defaultdict(list);seen=set()
        for sid,text,ctx,y in rows:
            if dedup and sid in seen:continue
            seen.add(sid)
            if y[0] not in ACTIONS or len(y[1])!=1:continue
            for tok in text.split():d[tok].append((y[0],y[1][0]))
        self.mapping={}
        for tok,v in d.items():
            if len(v)<3:continue
            a=vote([x[0] for x in v],3,.72); n=vote([x[1] for x in v],3,.72)
            if a is not None and n is None:self.mapping[tok]=('V',a)
            if n is not None and a is None:self.mapping[tok]=('N',n)
    def parse(self,text):
        key=[];aa=[];nn=[]
        for w in text.split():
            k=self.mapping.get(w)
            if k is None:key.append(w)
            elif k[0]=='V':key.append('@V');aa.append(k[1])
            else:key.append('@N');nn.append(k[1])
        return tuple(key),aa[0] if len(aa)==1 else None,nn
class Grammar:
    def __init__(self,lex,N,prior=None):self.lex=lex;self.N=N;self.rules=dict(prior or {});self.votes=collections.defaultdict(collections.Counter)
    def fit(self,rows,dedup=True):
        seen=set()
        for sid,text,ctx,y in rows:
            if dedup and sid in seen:continue
            seen.add(sid);key,a,ids=self.lex.parse(text)
            if a is None:continue
            candidates=[op for op in OPS if result(op,a,ids,ctx,self.N)==y]
            if len(candidates)==1:self.votes[key][candidates[0]]+=1
        for key,c in self.votes.items():
            # Retain transfer only when no conclusive target evidence; revise when enough target evidence.
            x=c.most_common(2); total=sum(c.values())
            if x[0][1]>=2 and x[0][1]/total>=.65 and (len(x)==1 or x[0][1]>x[1][1]):self.rules[key]=x[0][0]
            elif total>=2:self.rules.pop(key,None)
        return self
    def predict(self,text,ctx):
        key,a,ids=self.lex.parse(text)
        if a is None:return ASK
        return result(self.rules.get(key,'ask'),a,ids,ctx,self.N)
def mapping(r,N,offset=0):
    ns=NAMES[:N] if offset==0 else ['yeni'+str(i) for i in range(N)]
    vs=VERBS[:6] if offset==0 else ['eylem'+str(i) for i in range(6)]
    ids=list(range(N));r.shuffle(ids);acts=list(ACTIONS)*2;r.shuffle(acts)
    return ns,vs,dict(zip(ns,ids)),dict(zip(vs,acts))
def utter(p,n,m,v,dialect=False):
    template=PATTERNS[p][0]
    if dialect:
        # A new fictional dialect with no common structural literals; slots unchanged.
        template=' '.join(x if x in ('{n}','{m}','{v}') else 'z_'+x for x in template.split())
    return template.format(n=n,m=m,v=v)
def examples(r,M,N,budget,noise,repeat,kind,shift=False,phase='train',dialect=False):
    ns,vs,nt,vt=M;rows=[];bad=None
    if phase=='tg':vs=vs[:4]
    for i in range(budget):
        if bad is not None and r.random()<repeat:rows.append(bad);continue
        n=r.choice(ns);m=r.choice([x for x in ns if x!=n]);v=r.choice(vs);c=r.randrange(N)
        if kind=='atom':
            text=(n+' '+v) if r.random()<.5 else (v+' '+n);y=(vt[v],(nt[n],))
        else:
            p=r.randrange(len(PATTERNS));op=PATTERNS[p][1]
            # held-out ordered pair/verb combinations; no exact test strings from this phrase curriculum.
            while (ns.index(n)+2*ns.index(m)+vs.index(v))%3==2:
                n=r.choice(ns);m=r.choice([x for x in ns if x!=n]);v=r.choice(vs)
            # Target grammar demonstrations use four verbs; two other known verbs are held out.
            if shift and p in (4,5,6,7):op='none' if p in (4,5) else 'all'
            text=utter(p,n,m,v,dialect);ids=[nt[n],nt[m]] if p in (2,3) else [nt[n]] if '{n}' in PATTERNS[p][0] else []
            y=oracle(op,vt[v],ids,c,N)
        row=(f'{phase}:{i}',text,c,y)
        if r.random()<noise or (repeat and i%13==0):
            wrong=(r.choice(ACTIONS),tuple(sorted({r.randrange(N) for _ in range(r.randint(1,2))})))
            if wrong==y:wrong=NONE if y!=NONE else ('on',(0,))
            row=(row[0],text,c,wrong)
            if repeat and i%13==0:bad=row
        rows.append(row)
    return rows

def shuffled_rows(rows,r,N):
    # Same raw text and source IDs; independent output destroys lexical/grammar evidence.
    cache={};out=[]
    for sid,t,c,y in rows:
        if sid not in cache:cache[sid]=(r.choice(ACTIONS), (r.randrange(N),))
        out.append((sid,t,c,cache[sid]))
    return out

def world(seed,reg,N,budget,target_budget,test_n,trace=False):
    r=random.Random(seed); noise,repeat,shift=REGIMES[reg][1:];S=mapping(r,N);T=mapping(r,N,1)
    sa=examples(r,S,N,budget,noise,repeat,'atom',phase='sa');sg=examples(r,S,N,budget,noise,repeat,'grammar',phase='sg');ta=examples(r,T,N,budget,noise,repeat,'atom',phase='ta');tg=examples(r,T,N,target_budget,noise,repeat,'grammar',shift,phase='tg',dialect=reg>=6)
    sl=Lex(sa);tl=Lex(ta);src=Grammar(sl,N).fit(sg);artifact=dict(src.rules)
    vals=list(artifact.values());r.shuffle(vals);shuffled=dict(zip(artifact,vals))
    nd=Lex(ta,False);nsrc=Grammar(Lex(sa,False),N).fit(sg,False)
    models={'transfer':Grammar(tl,N,artifact).fit(tg),'fresh':Grammar(tl,N).fit(tg),'shuffled':Grammar(tl,N,shuffled).fit(tg),'no_provenance':Grammar(nd,N,nsrc.rules).fit(tg,False),'random_labels':Grammar(Lex(shuffled_rows(ta,r,N)),N).fit(shuffled_rows(tg,r,N))}
    # Source artifact not gold. Fixed oracle uses target lexicon, true template mapping: privileged upper comparator.
    exact=collections.defaultdict(list)
    for sid,t,c,y in tg:exact[t,c].append(y)
    # Audit data independent of training RNG and output labels. Reject exact target grammar demonstration matches.
    q=random.Random(seed^0x1982134);names,verbs,nt,vt=T;seen={(t,c) for _,t,c,_ in tg}; counts={a:{k:[0,0,0,0] for k in ('atomic','composition','scope','context','nonaction','unknown')} for a in ARMS};samples=[]
    def eval_one(kind,text,c,g,p=None):
        key,a,ids=tl.parse(text)
        for arm in ARMS:
            if arm in models:pred=models[arm].predict(text,c)
            elif arm=='lexical':pred=result('select',a,ids,c,N) if ids and a is not None else ASK
            elif arm=='exact':pred=vote(exact.get((text,c),[]),1,.65) or ASK
            else:pred=result(p,a,ids,c,N) if p and a is not None else ASK
            h=counts[arm][kind];h[0]+=pred==g;h[1]+=1;h[2]+=pred!=ASK;h[3]+=pred[0] in ACTIONS and pred!=g
            if trace and len(samples)<16 and arm=='transfer':samples.append([kind,text,c,g,pred])
    for i in range(test_n):
        # Unseen literal construction: source grammar learns known templates; target words are entirely new.
        for p,(template,op0) in enumerate(PATTERNS):
            for _ in range(40):
                n,m=q.sample(names,2);v=q.choice(verbs[4:]);c=q.randrange(N);text=utter(p,n,m,v,reg>=6)
                if (text,c) not in seen:break
            else:continue
            op=('none' if p in (4,5) else 'all') if shift and p in (4,5,6,7) else op0
            ids=[nt[n],nt[m]] if p in (2,3) else [nt[n]] if '{n}' in template else []
            kind='atomic' if p<2 else 'composition' if p<4 else 'scope' if p<8 else 'context' if p<10 else 'nonaction'
            eval_one(kind,text,c,oracle(op,vt[v],ids,c,N),op)
        eval_one('unknown','bilinmeyen'+str(i)+' '+q.choice(verbs),None,ASK)
    ks=('atomic','composition','scope','context','nonaction'); scores={a:sum(counts[a][k][0] for k in ks)/max(1,sum(counts[a][k][1] for k in ks)) for a in ARMS}
    return {'seed':seed,'N':N,'budget':budget,'target_budget':target_budget,'scores':scores,'counts':counts,'source_rules':len(artifact),'target_rules':len(models['transfer'].rules),'lexicon_known':len(tl.mapping),'training_counts':[len(sa),len(sg),len(ta),len(tg)],'trace':samples,**({'artifact':[[list(k),v] for k,v in sorted(artifact.items())]} if trace else {})}
# Factorial budgets: independent worlds, balanced across all cells; target tests use two held-out verbs.
CELLS=[(N,b,t,q) for N,q in [(8,32),(12,48),(24,64),(32,80)] for b in (96,192,384,768) for t in (0,24,96,384)]
STEPS=sum(15*x[3]//16 for x in CELLS)*(WORLDS//len(CELLS))
assert STEPS<=1000000,STEPS
PAIRS=[('transfer','fresh'),('transfer','shuffled'),('transfer','no_provenance'),('transfer','lexical')]
def save(path,out):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);fd,tmp=tempfile.mkstemp(dir=path.parent,prefix='.report-')
    try:
        with os.fdopen(fd,'w',encoding='utf8') as f:json.dump(out,f,ensure_ascii=False,allow_nan=False,separators=(',',':'));f.flush();os.fsync(f.fileno())
        os.replace(tmp,path)
    finally:
        if os.path.exists(tmp):os.unlink(tmp)
def emit(tag,d):print(tag+' '+json.dumps(d,ensure_ascii=False,allow_nan=False),flush=True)
def validate(w,q):
    assert set(w['scores'])==set(ARMS)
    for a,counts in w['counts'].items():
        assert sum(x[1] for x in counts.values())==15*q
        for h in counts.values():assert 0<=h[0]<=h[1] and 0<=h[3]<=h[2]<=h[1]
        assert abs(w['scores'][a]-sum(h[0] for k,h in counts.items() if k!='unknown')/(14*q))<1e-12
    assert w['training_counts']==[w['budget']]*3+[w['target_budget']]
def checks():
    # Independent explicit gold expectations, no generator needed.
    assert oracle('except','on',[1],0,4)==('on',(0,2,3))
    assert oracle('context','off',[],None,4)==ASK
    assert oracle('none','on',[1],0,4)==NONE
    rows=[]
    for i in range(4):
        for j in range(3):rows.append((f'{i}:{j}',f'n{i} v{j}',None,(ACTIONS[j],(i,))))
    lex=Lex(rows);assert len(lex.mapping)==7,lex.mapping
    g=Grammar(lex,4).fit([('1','n0 blah v0',None,('on',(1,2,3))),('2','n1 blah v1',None,('off',(0,2,3)))])
    assert g.predict('n2 blah v2',None)==('query',(0,1,3))
    assert g.predict('n2 novel v2',None)==ASK
    assert g.predict('unknown blah v2',None)==ASK
    return {'manual_cases':7,'induced_roles':True,'heldout_combination':True}
def summarize(rows):
    return {'n':len(rows),'means':{a:float(np.mean([w['scores'][a] for w in rows])) for a in ARMS},'by_kind':{a:{k:[sum(w['counts'][a][k][i] for w in rows) for i in range(4)] for k in rows[0]['counts'][a]} for a in ARMS},'source_rule_mean':float(np.mean([w['source_rules'] for w in rows])),'target_lexicon_mean':float(np.mean([w['lexicon_known'] for w in rows]))}
def comparisons(stages,quick):
    # Fixed per-regime, per-pair analysis. Independent world, stratified by factorial cell.
    out=[];m=len(REGIMES)*len(PAIRS);B=1000 if quick else 10000
    for s in stages:
      if s['status']!='complete':continue
      groups=collections.defaultdict(list)
      for w in s['worlds']:groups[w['N'],w['budget'],w['target_budget']].append(w)
      n=len(s['worlds'])
      for j,(a,b) in enumerate(PAIRS):
        blocks=[np.array([w['scores'][a]-w['scores'][b] for w in ws]) for ws in groups.values()];rng=np.random.default_rng(82911+s['stage']*100+j);bs=[]
        for i in range(0,B,64):
          size=min(64,B-i);v=np.zeros(size)
          for d in blocks:v+=d[rng.integers(0,len(d),size=(size,len(d)))].sum(axis=1)/n
          bs.extend(v.tolist())
        lo,hi=np.quantile(bs,[.025/m,1-.025/m]);d=float(np.concatenate(blocks).mean());out.append({'stage':s['stage'],'a':a,'b':b,'n':n,'difference':d,'simultaneous_ci':[float(lo),float(hi)],'margin':.03,'decision':'SMOKE_DESCRIPTIVE' if quick else 'SUPERIOR' if lo>.03 else 'NON_SUPERIOR' if hi<.03 else 'INCONCLUSIVE','bootstrap_reps':B})
    return out
def main(path,quick=False):
    start=time.monotonic();worlds=4 if quick else WORLDS;cells=[(8,192,24,16),(12,384,96,16),(8,384,0,16),(12,192,384,16)] if quick else CELLS;steps=sum(15*x[3] for x in cells)*(worlds//len(cells));out={'version':ID,'display_name':NAME,'state':'running','config':{'regimes':REGIMES,'cells':cells,'worlds_per_regime':worlds,'deadline_seconds':None,'quick':quick,'python':sys.version,'numpy':np.__version__,'platform':platform.platform(),'source_hashes':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in ROOT.glob('*.py')},'prior_report_sha256':PRIOR_SHA,'analysis':'32 predeclared comparisons, simultaneous Bonferroni bootstrap CIs, independent world strata','score':'exact offline decision excluding unknown probe; nonaction, unsafe action and abstention counts separate','seed_formula':'17100000 + regime*100000 + world','limitations':'Atomic curriculum supplied; grammar primitives supplied; synthetic Turkish-like frames, randomized meanings, no natural corpus or real tool calls. Target words are new and grammar demonstrations exclude two test verbs. Oracle has privileged grammar. Exact baseline deliberately literal. Transfer is across new lexical assignments; last two regimes deliberately change structural literals. No claim of arbitrary syntax generalization.'},'preflight':{},'runs':[],'stages':[]}
    def checkpoint():out['elapsed_seconds']=time.monotonic()-start;save(path,out)
    try:
      emit('LAB_ELI5',{'text':'Yerel smoke: ham örneklerden kelime rolleri ve çağrı kalıpları, bağımsız altın örneklerle denetleniyor.'});t=time.monotonic();out['preflight']=checks()
      for reg in range(len(REGIMES)):
        args=(72121+reg,reg,8,192,24,4);w=world(*args);validate(w,4);assert w==world(*args)
      out['preflight'].update({'status':'pass','seconds':time.monotonic()-t,'worlds':len(REGIMES),'repeated_worlds':len(REGIMES)});checkpoint()
      for reg,(label,*_) in enumerate(REGIMES):
        t=time.monotonic();s={'stage':reg,'label':label,'status':'running','worlds':[]};out['stages'].append(s);emit('LAB_RUN',{'index':reg+1,'total':len(REGIMES),'arm':label,'seed':17100000+reg*100000});emit('LAB_ELI5',{'text':label+': kaynak dilde öğrendiği kalıpları yeni kelimelerle ve sınırlı yeni örneklerle kullanmayı deniyor.'});done=0
        for i in range(worlds):
          N,b,tb,q=cells[i%len(cells)];w=world(17100000+reg*100000+i,reg,N,b,tb,q,trace=i<4);validate(w,q);s['worlds'].append(w);done+=15*q
          emit('LAB_PROGRESS',{'step':done//16,'steps':steps//16,'overall_completed':reg*steps+done,'overall_planned':steps*len(REGIMES),'probes_completed':done,'probes_planned':steps,'worlds_completed':i+1,'worlds_planned':worlds})
          if (i+1)%512==0:checkpoint()
        assert done==steps;s['summary']=summarize(s['worlds']);s['summary']['by_target_budget']={str(tb):summarize([w for w in s['worlds'] if w['target_budget']==tb]) for tb in sorted({x[2] for x in cells})};s['status']='complete';s['elapsed_seconds']=time.monotonic()-t;out['runs'].append({'arm':label,'status':'complete','worlds':worlds,'summary':s['summary']});checkpoint()
      emit('LAB_ELI5',{'text':'Sonuçlar: dünya bazlı eşli karşılaştırmalar ve güven aralıkları hesaplanıyor.'});out['comparisons']=comparisons(out['stages'],quick);out['state']='complete'
    except KeyboardInterrupt:out['state']='interrupted';raise
    except BaseException:out['state']='error';out['error']=traceback.format_exc();raise
    finally:checkpoint()
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',nargs='?',default='fresh');p.add_argument('--steps',type=int,default=STEPS);p.add_argument('--output',required=True);p.add_argument('--quick',action='store_true');a=p.parse_args();assert a.steps==STEPS;main(a.output,a.quick)
