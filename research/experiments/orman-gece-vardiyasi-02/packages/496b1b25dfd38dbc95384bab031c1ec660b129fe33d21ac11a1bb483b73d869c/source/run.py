"""Night 02: bounded scientific search, no wall clock limit, readonly Brain."""
import os,sys,json,math,time,hashlib,traceback,platform,argparse,base64,re,gc
from pathlib import Path
from baseline import emit,turns
import numpy as np
from previous import frozen_parts,ranking,role_probes
from smoke_base import arrays,metric,digest,freeze,groups,users
from ezber_base import DropoutView
from local_brain import snapshot
from transformer_train import prov,CTX
from tokenizer import BPETokenizer,CharacterTokenizer,restore_tokenizer
from ahraz_transformer import initialize,forward,TransformerLM
import fresh_exam
ROOT=Path(__file__).resolve().parent
ID='orman-gece-vardiyasi-02';SEEDS=(42,83,121);CAP=1800;INTERVAL=100;BATCH=4
SIZES=((48,2),(64,2),(96,3),(128,3),(192,4),(256,4));VOCABS=(128,256,512,1024)
# Fixed ceiling for progress, not a time limit. 36 + 48 + 14 + 9 + 6 + 2*(3+3*7*3) = 245 max (actual fewer).
MAX_RUNS=250

def cfg(tok,size,seed):return dict(vocab=tok.vocab_size(),context=CTX,dim=size[0],heads=4,layers=size[1],seed=seed)
def fit(rs,v):return BPETokenizer.fit([m['text'] for r in rs for m in r['messages']],limit=max(0,v-CharacterTokenizer().vocab_size()),min_count=2)
def fixed_groups(rs,salt):return sorted(groups(rs),key=lambda g:hashlib.sha256((salt+min(r['source_id'] for r in g)).encode()).hexdigest())
def nested(rs,seed):
    gs=fixed_groups(rs,'scale'+str(seed));out=[]
    for frac in (.25,.5,.75,1.):
        chosen=[]
        for g in gs:
            chosen+=g
            if len(chosen)>=round(len(rs)*frac):break
        out.append(chosen)
    return out

def divide(rs,n,salt):
    gs=fixed_groups(rs,salt);b=[[] for _ in range(n)]
    for g in gs:b[min(range(n),key=lambda i:len(b[i]))]+=g
    assert all(b),'not enough groups for sessions'
    return b

def trim(batch):
    width=max(1,int(np.max(np.sum(batch[0]!=0,axis=1))))
    return tuple(x[:,:width] for x in batch)
def counts_params(p):return sum(v.size for v in p.values())
def pick(rows):return min(rows,key=lambda r:(r['score'],r['id']))
def agg(records):
    assert records
    return float(np.mean([r['score'] for r in records]))

def decoder(mx,p,c,tok,rows,settings,known,seed=123):
    out=[];rg=np.random.default_rng(seed)
    for t in turns(rows,tok):
        ids=t['prefix'][:];gen=[];stop='limit';role=False
        for _ in range(40):
            z=np.array(forward(p,mx.array([ids[-CTX:]],dtype=mx.int32),c,mx)[0,-1],dtype=float);role|=int(z.argmax()) in (1,2);z[:3]=-np.inf
            if settings['penalty']>1:
                for k in set(gen):z[k]=z[k]/settings['penalty'] if z[k]>=0 else z[k]*settings['penalty']
            if settings['temp']==0:k=int(z.argmax())
            else:
                z/=settings['temp'];ix=np.argsort(z)[::-1][:settings['k'] or len(z)];pr=np.exp(z[ix]-z[ix[0]]);pr/=pr.sum();keep=max(1,int(np.searchsorted(np.cumsum(pr),settings['p'])+1));ix=ix[:keep];pr=pr[:keep];pr/=pr.sum();k=int(rg.choice(ix,p=pr))
            if k==tok.end:stop='end';break
            ids.append(k);gen.append(k)
        text=tok.decode(gen);ws=re.findall(r'[^\W\d_]+',text.lower(),re.UNICODE);out.append({'source_id':t['source_id'],'turn':t['turn'],'user':t['user'],'reference':t['reference'],'generated':text,'ended':stop=='end','exact':stop=='end' and text==t['reference'],'role_argmax':role,'words':len(ws),'seen_words':sum(w in known for w in ws),'repeat_excess':len(ws)-len(set(ws))})
    return {'settings':settings,'turns':len(out),'ended':sum(r['ended'] for r in out),'exact':sum(r['exact'] for r in out),'role_argmax_turns':sum(r['role_argmax'] for r in out),'words':sum(r['words'] for r in out),'seen_words':sum(r['seen_words'] for r in out),'repeat_excess':sum(r['repeat_excess'] for r in out),'records':out}
GREEDY=dict(temp=0,k=0,p=1.,penalty=1.)

def main(output,technical=False):
    start=time.monotonic();out=Path(output);rep={'version':ID,'state':'running','runs':[],'models':[],'brain_writes':0,'tool_calls':0,'eligible_for_gate_decision':False}
    def save():
        rep['elapsed_seconds']=time.monotonic()-start;tmp=out.with_suffix('.tmp');tmp.write_text(json.dumps(rep,ensure_ascii=False,allow_nan=False),encoding='utf-8');os.replace(tmp,out)
    try:
        if technical:
            rr=fresh_exam.rows();assert len(rr)==24;assert len({r['source_hash'] for r in rr})==24
            for v in VOCABS:
                tok=fit(rr[:12],v);assert tok.vocab_size()<=v and restore_tokenizer(tok.config()).config()==tok.config();ar=arrays(rr,tok);assert len(ar[0])==24;assert all(tok.decode(tok.encode(m['text']))==m['text'] for r in rr for m in r['messages'])
            tok=fit(rr[:12],256)
            for size in SIZES:
                c=cfg(tok,size,42);p=initialize(c);z=forward(p,np.array([[1,4,3]],np.int32),c,np);assert z.shape==(1,3,tok.vocab_size()) and np.isfinite(z).all()
            assert [len(x) for x in nested(rr,42)]==[6,12,18,24];assert len(divide(rr,7,'t'))==7
            ar=arrays(rr[:2],tok);assert trim(ar)[0].shape[1]<CTX
            c=cfg(tok,(48,2),42);p=initialize(c);assert digest(TransformerLM.restore(c,TransformerLM(c,p).checkpoint()).p)==digest(p)
            assert decoder(np,p,c,tok,rr[:1],GREEDY,set())['turns']==1
            rep['checks']=['fresh exam unique','vocab roundtrip','six capacities forward','nested scale','grouped sessions','trim','checkpoint','decoder'];rep['state']='technical_only';return
        import mlx.core as mx
        import mlx.nn as nn
        import mlx.optimizers as optim
        if platform.system()!='Darwin' or platform.machine()!='arm64' or not mx.metal.is_available():raise RuntimeError('Apple Silicon MLX Metal gerekli.')
        mx.set_default_device(mx.gpu);rows=snapshot(os.environ['ORMAN_DATA']);parts,excluded,sha=frozen_parts(rows);a,b,av,bv,bt=[parts[k] for k in ('A_train','B_train','A_val','B_val','B_test')];tr=a+b;va=av+bv
        rep['snapshot']={'sha256':sha,'parts':{k:prov(v) for k,v in parts.items()},'excluded':excluded};rep['protocol']={'seeds':SEEDS,'sizes':SIZES,'requested_vocab':VOCABS,'cap':CAP,'interval':INTERVAL,'patience':4,'final':'fresh authored 24; exact prompt collisions removed, no previous B_test for selection','cl':'fixed first session A_train; 7 new groups from B_train, parallel B_val groups; first-session tokenizer frozen','no_wall_time_limit':True};save()
        def pool(rs,tok,drop,seed):
            rng=np.random.default_rng(seed);return [arrays(rs,DropoutView(tok,rng,drop)) for _ in range(8)] if drop else [arrays(rs,tok)]
        def train(stage,tag,rs,vs,tok,size,seed,weight=.5,drop=.15,wd=.01,initial=None,oldgroups=None,ratio=0.,cap=CAP,lr=.001,minimum=200):
            # vs is list of disjoint validation groups, macro mean; oldgroups are replay only.
            c=cfg(tok,size,seed);initial=initialize(c) if initial is None else initial;p={k:mx.array(v) for k,v in initial.items()};ih=digest(initial);idx=len(rep['runs'])+1
            emit('LAB_RUN',{'index':idx,'total':MAX_RUNS,'arm':f'{stage} · {tag} · {seed}'});emit('LAB_ELI5',{'text':f'{stage}: görülmemiş sohbetlerde ölçüp en iyi ağırlıkları saklıyor.'})
            rg=np.random.default_rng(seed+10000);pg=np.random.default_rng(seed+20000);rrg=np.random.default_rng(seed+30000);pl=pool(rs,tok,drop,seed+40000);op=[pool(g,tok,drop,seed+50000+i) for i,g in enumerate(oldgroups or [])];vd=[arrays(g,tok) for g in vs];opt=optim.AdamW(learning_rate=lr,weight_decay=wd,bias_correction=True)
            def loss(p,x,y,am,um):
                ce=nn.losses.cross_entropy(forward(p,x,c,mx),y,reduction='none');mask=am+weight*um;return (ce*mask).sum()/mask.sum()
            vg=mx.value_and_grad(loss)
            def val():
                vals=[metric(mx,p,c,d,tok)['answer_bpc'] for d in vd];return float(np.mean(vals)),vals
            score,vals=val();curve=[{'step':0,'score':score,'val':vals,'new_samples':0,'replay_samples':0}];best=float('inf');bestp=None;bestmeta=None;stale=0;newn=oldn=chars=0;t0=time.monotonic();lens=np.array([0 if i<4 else len(t) for i,t in enumerate(tok.tokens)])
            # warm-start may legitimately decline update; report this explicitly.
            if oldgroups is not None or lr<.001:best=score;bestp=freeze(p);bestmeta=curve[0].copy()
            for s in range(1,cap+1):
                ar=pl[int(pg.integers(len(pl)))];ix=rg.integers(len(rs),size=BATCH);batch=tuple(x[ix] for x in ar);newn+=BATCH
                # Equal new draws per update, additional replay samples; compute is not equal.
                nold=int(math.floor(BATCH*ratio/(1-ratio))) if ratio else 0
                if ratio and rrg.random()<BATCH*ratio/(1-ratio)-nold:nold+=1
                for _ in range(nold):
                    g=int(rrg.integers(len(op)));poolg=op[g];o=poolg[int(rrg.integers(len(poolg)))];j=int(rrg.integers(len(o[0])));batch=tuple(np.concatenate([x,y[j:j+1]]) for x,y in zip(batch,o));oldn+=1
                batch=trim(batch);chars+=int((lens[batch[1]]*(batch[2]+batch[3])).sum());l,g=vg(p,*(mx.array(x) for x in batch));p=opt.apply_gradients(g,p);mx.eval(p,opt.state,l);assert math.isfinite(float(l.item()))
                if s%INTERVAL==0 or s==cap:
                    score,vals=val();e={'step':s,'score':score,'val':vals,'loss':float(l.item()),'new_samples':newn,'replay_samples':oldn};curve.append(e)
                    if score<best-1e-6:best=score;bestp=freeze(p);bestmeta=e.copy();stale=0
                    else:stale+=1
                    emit('LAB_PROGRESS',{'step':s,'steps':cap,'overall_completed':idx-1+s/cap,'overall_planned':MAX_RUNS,'overall_unit':'koşu üst sınırı'})
                    if s>=minimum and stale>=4:break
            assert bestp is not None
            r={'id':f'{stage}:{tag}:{seed}','stage':stage,'tag':tag,'seed':seed,'score':best,'selected':bestmeta,'curve':curve,'steps':s,'initial_sha':ih,'selected_sha':digest(bestp),'model_config':c,'requested_size':size,'vocab':tok.vocab_size(),'tokenizer_sha':hashlib.sha256(json.dumps(tok.config(),ensure_ascii=False,sort_keys=True).encode()).hexdigest(),'parameters':counts_params(bestp),'embedding_output_params':sum(bestp[k].size for k in ('E','O','ob')),'weight':weight,'dropout':drop,'weight_decay':wd,'lr':lr,'new_samples':newn,'replay_samples':oldn,'sampled_content_chars':chars,'train_ids':[x['source_id'] for x in rs],'seconds':time.monotonic()-t0}
            rep['runs'].append(r);save();return r,bestp
        # MLX preflight: separate synthetic data; no Brain or final exam use.
        syn=[{'source_id':str(i),'messages':[{'role':'user','text':'Bir örnek '+str(i)},{'role':'ahraz','text':'Olur.'}]} for i in range(8)];st=fit(syn[:4],128);r,w=train('Smoke','synthetic',syn[:4],[syn[4:]],st,(48,2),42,cap=2,minimum=2);assert r['initial_sha']!=r['selected_sha'];assert digest(TransformerLM.restore(cfg(st,(48,2),42),TransformerLM(cfg(st,(48,2),42),w).checkpoint()).p)==digest(w);rep['smoke']='passed';save()
        # Nested data-scaling curves. Tokenizer fit only on each subset; repeated subsets paired by seed.
        scale=[]
        for seed in SEEDS:
            subsets=nested(tr,seed);tok=fit(subsets[0],256)
            for fraction,subset in zip((25,50,75,100),subsets):
                for wt in (0.,.5,1.):
                    r,_=train('Veri ölçeği',f'{fraction}/{wt}',subset,[av,bv],tok,(64,2),seed,weight=wt,cap=1200);scale.append(r)
        reg={str(w):agg([r for r in scale if r['tag']==f'100/{w}']) for w in (0.,.5,1.)};weight=float(min(reg,key=reg.get));rep['scale_selection']={'means':reg,'weight':weight};save()
        # Coarse 48-way search at fixed full dataset. Top six + baseline confirmed with independent initializations.
        grid=[];screen={};bestweights={};tokens={v:fit(tr,v) for v in VOCABS}
        for v in VOCABS:
            for size in SIZES:
                for drop in (0.,.15):
                    tag=f'{v}/{size[0]}x{size[1]}/{drop}';r,w=train('Kapasite tarama',tag,tr,[av,bv],tokens[v],size,42,weight,drop,cap=1000);screen[tag]=(v,size,drop,r);grid.append(r)
        shortlist=[r['tag'] for r in sorted(grid,key=lambda r:r['score'])[:6]];base='256/64x2/0.15'
        if base not in shortlist:shortlist.append(base)
        else:shortlist.append(next(r['tag'] for r in sorted(grid,key=lambda r:r['score']) if r['tag'] not in shortlist))
        confirm={};
        for tag in shortlist:
            v,size,drop,r=screen[tag];items=[];ws=[]
            # Same full cap for all finalists and all seeds, rather than mixing screening scores.
            for seed in SEEDS:
                z,w=train('Kapasite doğrulama',tag,tr,[av,bv],tokens[v],size,seed,weight,drop);items.append(z);ws.append(w)
            confirm[tag]=(items,ws)
        win=min(shortlist,key=lambda t:agg(confirm[t][0]));v,size,drop,_=screen[win];tok=tokens[v];rep['capacity_selection']={'shortlist':shortlist,'means':{t:agg(confirm[t][0]) for t in shortlist},'winner':win};save()
        # Weight decay isolated on selected configuration, paired with existing .01 runs.
        regs={.01:confirm[win]}
        for wd in (0.,.05,.1):
            items=[];ws=[]
            for seed in SEEDS:
                r,w=train('Düzenlileştirme',f'wd={wd}',tr,[av,bv],tok,size,seed,weight,drop,wd);items.append(r);ws.append(w)
            regs[wd]=(items,ws)
        wd=min(regs,key=lambda x:agg(regs[x][0]));rep['regularization_selection']={'means':{str(k):agg(x[0]) for k,x in regs.items()},'winner':wd};finalrows,finalweights=regs[wd];save()
        # Decode exploration: no automatic semantic winner; greedy remains precommitted final setting.
        known={w for r in tr for m in r['messages'] for w in re.findall(r'[^\W\d_]+',m['text'].lower(),re.UNICODE)};bestidx=min(range(3),key=lambda i:finalrows[i]['score']);c=finalrows[bestidx]['model_config'];p={k:mx.array(x) for k,x in finalweights[bestidx].items()};settings=[GREEDY]+[dict(temp=t,k=k,p=q,penalty=pen) for t,k,q,pen in ((.1,5,1.,1.),(.3,5,1.,1.),(.7,10,1.,1.),(1.,20,1.,1.),(.3,0,.8,1.),(.7,0,.9,1.),(.3,5,1.,1.2),(.7,10,.9,1.2),(0,0,1.,1.2))];rep['decoding']=[decoder(mx,p,c,tok,va[:12],s,known) for s in settings];rep['decoding_note']='Validation examples only, no automatic semantic selection; greedy used in final. Seen-word overlap is not Turkish correctness.';save()
        # Eight-session CL, predeclared config independent of full-data selection.
        # A_train first, then 7 disjoint groups of new records. Validation groups never trained.
        s_train=[a]+divide(b,7,'cl-train');s_val=[av]+divide(bv,7,'cl-val');ctok=BPETokenizer.fit([m['text'] for r in a for m in r['messages']]);rep['sessions']=[{'train':prov(x),'val':prov(y)} for x,y in zip(s_train,s_val)];rep['cl']={};cl_final=[]
        for cs in ((64,2),(128,3)):
            for seed in SEEDS:
                r,w=train('Oturum 1',str(cs),a,[av],ctok,cs,seed,.5,.15,cap=1200);paths={m:w for m in ('naive','replay25','replay50')};records={m:[r] for m in (*paths,'scratch')}
                for j in range(1,8):
                    vs=s_val[:j+1];old=s_train[:j];new=s_train[j];cum=[r for g in s_train[:j+1] for r in g]
                    for m,ratio in (('naive',0.),('replay25',.25),('replay50',.5),('scratch',0.)):
                        init=None if m=='scratch' else paths[m];r,w=train('Ardışık öğrenme',f'{cs}/{m}/{j+1}',cum if m=='scratch' else new,vs,ctok,cs,seed,.5,.15,initial=init,oldgroups=old if ratio else None,ratio=ratio,cap=800,lr=.001 if m=='scratch' else .0003)
                        if init is not None:assert r['initial_sha']==digest(init);paths[m]=w
                        records[m].append(r)
                        if j==7:cl_final.append((r,w,ctok,m,cs))
                rep['cl'][f'{cs}/{seed}']={m:[{'id':r['id'],'sha':r['selected_sha'],'selected':r['selected'],'steps':r['steps'],'new_samples':r['new_samples'],'replay_samples':r['replay_samples']} for r in rs] for m,rs in records.items()};save()
        # Lock main candidates + CL best configuration by macro session val, no test scores consulted.
        cl_summary=[]
        for cs in ((64,2),(128,3)):
            for m in ('naive','replay25','replay50','scratch'):
                q=[x for x in cl_final if x[3]==m and x[4]==cs];cl_summary.append((agg([x[0] for x in q]),cs,m,q))
        clwinner=min(cl_summary,key=lambda x:x[0]);rep['cl_summary']=[{'mean':x[0],'size':x[1],'method':x[2]} for x in cl_summary];rep['cl_selected']={'size':clwinner[1],'method':clwinner[2]}
        candidates=[(r,w,tok,'scale-selected') for r,w in zip(finalrows,finalweights)]+[(r,w,t,'cl-selected') for r,w,t,_,_ in clwinner[3]]
        rep['selection_lock']=[{'id':r['id'],'sha':digest(w),'family':family} for r,w,t,family in candidates];save()
        emit('LAB_ELI5',{'text':'Seçimler kilitlendi. Yeni yazılmış bağımsız sınav şimdi açılıyor.'});used=set().union(*(users(r) for r in rows));fresh=[r for r in fresh_exam.rows() if not users(r)&used];assert len(fresh)>=12;rep['fresh_test']={'count':len(fresh),'excluded_exact_prompt_collisions':24-len(fresh),'sha':hashlib.sha256(json.dumps(fresh,ensure_ascii=False,sort_keys=True).encode()).hexdigest(),'authored_not_linguist_reviewed':True}
        for r,w,t,family in candidates:
            c=r['model_config'];model=TransformerLM(c,w,backend='mlx');ck=model.checkpoint();assert digest(TransformerLM.restore(c,ck).p)==digest(w);h=hashlib.sha256(base64.b64decode(ck)).hexdigest();label=f'{family} · {r["seed"]}';rep['models'].append({'name':label,'architecture':'transformer-mlx-v1','seed':r['seed'],'model_config':c,'tokenizer':t.config(),'parameters':r['parameters'],'checkpoint':{'format':'numpy-npz-base64-v1','weights':ck,'sha256':h},'provenance':{'train':prov(tr),'validation':prov(va),'holdout':[x['source_id'] for x in fresh+bt]},'training_scope_note':'Eligible cumulative pool, not proof every row was sampled or updated; warm-start may select step zero.','training_dialogues':len(tr),'training_turns':sum(len(x['messages'])//2 for x in tr),'selected_step':r['selected']['step'],'selection_metric':r['score'],'training_variant':r['id'],'serialization_pass':True,'test':metric(mx,model.p,c,arrays(fresh,t),t),'test_ranking':ranking(mx,model.p,c,fresh,t),'test_generation':decoder(mx,model.p,c,t,fresh,GREEDY,known),'perspective_probe_reused_diagnostic':role_probes(mx,model.p,c,t,parts)});save()
        assert len(rep['runs'])==MAX_RUNS;rep['state']='complete';rep['limitations']='No new real external corpus; authored final exam only, not human validated, possible semantic overlap, previous validation reused for development. Data scaling uses one tokenizer fit on the smallest nested subset per seed; data budgets differ in epoch count and early stopping. Three nested draws are not independent corpora. BPE requested vs actual sizes differ; capacity and embedding parameters vary. Dropout approximate variant pool. Weight decay only, no activation dropout. Replay uses equal maximum new draws per step but extra compute and early stopping changes realized exposures; scratch joint is not equal compute. Session 1 contains 81, subsequent seven small sessions from existing B data (simulated chronology, grouped not true arrivals). CL config predeclared, not selected on future data; macro session validation, not equal old/new group weighting. Seen word overlap and ranking not semantic quality; decoding exploration no automated winner. No model promotion, wider configs require Try/backend update. No fixed wall-time target.'
    except BaseException:
        rep['state']='error';rep['error']=traceback.format_exc();raise
    finally:save()
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('mode',nargs='?',default='fresh');ap.add_argument('--steps',type=int,default=CAP);ap.add_argument('--output',required=True);ap.add_argument('--technical',action='store_true');args=ap.parse_args();assert args.steps==CAP;main(args.output,args.technical)
