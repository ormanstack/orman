"""Frozen Brain night experiment. Validation-selected, held-out test opened after lock."""
import os,sys,json,math,time,hashlib,traceback,platform,argparse,base64,re
from pathlib import Path
import numpy as np
from smoke_base import arrays,metric,digest,freeze,key,partition,nll,users
from baseline import emit,turns
from local_brain import snapshot
from ezber_base import eligible_short,DropoutView
from transformer_train import prov,CTX,evaluate
from tokenizer import BPETokenizer,restore_tokenizer
from ahraz_transformer import initialize,forward,TransformerLM
import exam_bank as bank
ROOT=Path(__file__).resolve().parent
ID='orman-gece-vardiyasi-01';SEEDS=(42,83,121);ARMS=('canonical_answer','answer_only','weighted_joint','full_joint','two_phase');BRANCHES=('naive','replay','ewc_10','ewc_100','ewc_1000','ewc_5000','scratch_union');TOTAL=len(SEEDS)*(len(ARMS)+len(BRANCHES));CAP=1200;BATCH=4;INTERVAL=50

# Stage A and scratch controls use the same phase boundary, LR reset, and best-checkpoint rewind.
def role_weight(arm,phase):return {'canonical_answer':0.,'answer_only':0.,'weighted_joint':.5,'full_joint':1.,'two_phase':1. if phase==1 else 0.}[arm]
def rank_summary(mat):
    m=np.asarray(mat,dtype=float);n=len(m)
    if n<2:return {'pool':n,'top1':None,'top3':None}
    assert m.shape==(n,n) and np.isfinite(m).all()
    # Pessimistic ties, no arbitrary ordering advantage.
    ranks=[1+int(np.sum(np.delete(m[i],i)>=m[i,i]-1e-10)) for i in range(n)]
    return {'pool':n,'top1':sum(r==1 for r in ranks),'top3':sum(r<=3 for r in ranks),'ranks':ranks,'uniform_chance_top1':1/n,'uniform_chance_top3':min(3,n)/n}
def ranking(mx,p,c,rs,tok):
    items=[];seen=set()
    for r in rs:
        ms=r['messages'];ref=ms[-1]['text'];q=[]
        if bank.norm(ref) in seen:continue
        for m in ms[:-1]:q += [tok.user if m['role']=='user' else tok.ahraz]+tok.encode(m['text'])+[tok.end]
        seen.add(bank.norm(ref));items.append((q+[tok.ahraz],ref,r['source_id']))
    # Drop overlong cross-combinations as a complete pool, not score-dependent filtering.
    while items and max(len(q) for q,_,_ in items)+max(len(tok.encode(ref)) for _,ref,_ in items)-1>CTX:
        longest=max(range(len(items)),key=lambda i:len(items[i][0])+len(tok.encode(items[i][1])));items.pop(longest)
    n=len(items);m=np.zeros((n,n));jobs=[]
    for i,(q,_,_) in enumerate(items):
        for j,(_,ref,_) in enumerate(items):
            ids=tok.encode(ref);s=q+ids;jobs.append((i,j,s,len(ids),len(ref)))
    for start in range(0,len(jobs),8):
        chunk=jobs[start:start+8];width=max(len(s)-1 for _,_,s,_,_ in chunk)
        x=np.array([s[:-1]+[0]*(width-len(s)+1) for _,_,s,_,_ in chunk],np.int32);y=np.array([s[1:]+[0]*(width-len(s)+1) for _,_,s,_,_ in chunk],np.int32)
        ce=nll(forward(p,mx.array(x),c,mx),y)
        for k,(i,j,s,nid,nchar) in enumerate(chunk):m[i,j]=-ce[k,len(s)-1-nid:len(s)-1].sum()/nchar/math.log(2)
    centered=m-m.mean(axis=0,keepdims=True) if n else m
    return {'raw':rank_summary(m),'centered':rank_summary(centered),'pool_ids':[i for _,_,i in items],'matrix_log2_per_char':m.tolist(),'limitation':'Last assistant turn, reference history, distinct normalized answers; centered across this fixed question pool, multiple acceptable replies possible.'}

def frozen_parts(rows):
    saved=json.loads((ROOT/'frozen_split.json').read_text());actual=hashlib.sha256(json.dumps(rows,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
    if actual!=saved['source_sha256']:raise ValueError('Brain smoke sonrası değişmiş. Bu vardiya sabit smoke snapshot gerektirir; veri yeniden bölünmeyecek.')
    eligible,excluded=eligible_short(rows);parts,sk=partition(eligible,json.loads((ROOT/'old_snapshot.json').read_text()))
    for k,v in parts.items():
        if prov(v)!=saved['parts'][k]:raise ValueError('Smoke veri ayrımı değişti: '+k)
    return parts,excluded+sk,actual

def role_probes(mx,p,c,tok,parts):
    specs=[('Başım ağrıyor.','Geçmiş olsun, dinlenmelisin.','Geçmiş olsun, dinlenmeliyim.'),('Bugün sınavım var.','Umarım sınavın iyi geçer.','Umarım sınavım iyi geçer.'),('Yeni bir ayakkabı aldım.','Güle güle kullan.','Güle güle kullanayım.'),('Çok üşüdüm.','Biraz ısınmalısın.','Biraz ısınmalıyım.'),('Anahtarımı kaybettim.','Anahtarını nerede gördün?','Anahtarımı nerede gördüm?'),('Kardeşim yarın geliyor.','Kardeşinle iyi vakit geçir.','Kardeşimle iyi vakit geçireyim.')]
    existing=set().union(*(users(r) for rs in parts.values() for r in rs));out=[]
    for q,a,b in specs:
        if bank.norm(q) in existing:continue
        prefix=[tok.user]+tok.encode(q)+[tok.end,tok.ahraz];scores=[]
        for ref in (a,b):
            ids=tok.encode(ref);s=prefix+ids;ce=nll(forward(p,mx.array([s[:-1]]),c,mx),np.array([s[1:]]))[0,-len(ids):];scores.append(float(-ce.sum()/len(ref)/math.log(2)))
        out.append({'user':q,'preferred':a,'foil':b,'scores':scores,'correct':scores[0]>scores[1]})
    return {'total':len(out),'correct':sum(x['correct'] for x in out),'records':out,'limitation':'Authored exploratory pairs, not linguist-validated; normalized likelihood can favor familiar words.'}

def generations(model,tok,rows,known):
    records=[]
    for t in turns(rows,tok):
        # Raw special-token diagnostic, then Try-compatible decoding. Reference history.
        prefix=t['prefix'];ids=list(prefix);out=[];stop='limit';raw_role=False
        for _ in range(60):
            logits=np.array(forward(model.p,model.xp.array([ids[-CTX:]],dtype=model.xp.int32),model.config,model.xp)[0,-1]);raw=int(logits.argmax())
            if raw in (tok.user,tok.ahraz):raw_role=True
            logits[:3]=-np.inf;k=int(logits.argmax());ids.append(k)
            if k==tok.end:stop='end';break
            out.append(k)
        g=tok.decode(out);ws=re.findall(r'[^\W\d_]+',g.lower(),re.UNICODE)
        records.append({'source_id':t['source_id'],'turn':t['turn'],'user':t['user'],'reference':t['reference'],'generated':g,'ended':stop=='end','exact':stop=='end' and g==t['reference'],'raw_role_argmax_seen':raw_role,'word_count':len(ws),'seen_word_count':sum(w in known for w in ws),'repeated_word_excess':len(ws)-len(set(ws))})
    return {'turns':len(records),'exact':sum(r['exact'] for r in records),'ended':sum(r['ended'] for r in records),'raw_role_argmax_turns':sum(r['raw_role_argmax_seen'] for r in records),'words':sum(r['word_count'] for r in records),'seen_training_words':sum(r['seen_word_count'] for r in records),'records':records,'limitation':'Seen-word overlap is NOT Turkish word validity; human review required. Special-role logits masked as in Try, raw argmax diagnostic reported. Reference histories.'}

def main(out,technical=False):
    start=time.monotonic();rep={'version':ID,'state':'running','models':[],'runs':[],'brain_writes':0,'tool_calls':0,'eligible_for_gate_decision':False};out=Path(out)
    def save():
        rep['elapsed_seconds']=time.monotonic()-start;tmp=out.with_suffix('.tmp');tmp.write_text(json.dumps(rep,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8');os.replace(tmp,out)
    try:
        if technical:
            from local_brain import digest as dh
            def row(i):
                m=[{'role':'user','text':f'Bir örnek {i}'},{'role':'ahraz','text':'Evet, güzel.'},{'role':'user','text':f'Sonra {i}?'},{'role':'ahraz','text':'Olur.'}];return {'source_id':str(i),'source_revision':1,'source_hash':dh(m),'messages':m}
            rs=[row(i) for i in range(12)];parts,_=partition(rs,{'train':prov(rs[:3]),'validation':prov(rs[3:5]),'excluded':[]});tok=BPETokenizer.fit([m['text'] for r in parts['A_train'] for m in r['messages']]);assert restore_tokenizer(tok.config()).config()==tok.config()
            for rr in parts.values():arrays(rr,tok);arrays(rr,DropoutView(tok,np.random.default_rng(1)))
            assert rank_summary([[2,1],[1,2]])['top1']==2 and rank_summary([[1,1],[1,1]])['top1']==0
            assert role_weight('two_phase',1)==1 and role_weight('two_phase',2)==0
            c=dict(vocab=tok.vocab_size(),context=CTX,dim=64,heads=4,layers=2,seed=42);p=initialize(c);m=TransformerLM(c,p);assert digest(TransformerLM.restore(c,m.checkpoint()).p)==digest(p)
            # Ranking/generation path checked on NumPy with small synthetic model.
            assert ranking(np,p,c,parts['A_val'],tok)['raw']['pool']==1 # identical final answers
            assert TOTAL==36 and CAP==1200
            rep['checks']=['partition','multi_turn_masks','dropout_roundtrip','pessimistic_ranks','phase_schedule','checkpoint_roundtrip','ranking_numpy','budget'];rep['state']='technical_only';return
        import mlx.core as mx
        import mlx.nn as nn
        import mlx.optimizers as optim
        if platform.system()!='Darwin' or platform.machine()!='arm64' or not mx.metal.is_available():raise RuntimeError('Apple Silicon MLX Metal gerekli.')
        mx.set_default_device(mx.gpu);rows=snapshot(os.environ['ORMAN_DATA']);parts,excluded,sha=frozen_parts(rows);a,b,av,bv,bt=[parts[k] for k in ('A_train','B_train','A_val','B_val','B_test')];tok=BPETokenizer.fit([m['text'] for r in a for m in r['messages']]);assert restore_tokenizer(tok.config()).config()==tok.config()
        rep.update(snapshot={'active':len(rows),'parts':{k:prov(v) for k,v in parts.items()},'counts':{k:len(v) for k,v in parts.items()},'excluded':excluded,'source_sha256':sha},tokenizer=tok.config(),protocol={'seeds':SEEDS,'arms':ARMS,'branches':BRANCHES,'batch':BATCH,'dropout':.15,'variants':12,'A_phase_caps':[300,300],'B_cap':600,'replay_cap':800,'scratch_phase_caps':[600,600],'eval_interval':INTERVAL,'patience':3,'ewc_strengths':[10,100,1000,5000],'test_policy':'Locked B_test before selection; final selected branch and scratch reference only.','selection':'mean validation content BPC across seeds; A centered rank tie-break, B balanced A/B validation; no final test selection','schedule':'A and scratch all arms best phase1 checkpoint, reset AdamW, phase2 LR .0003. CL reset at .0003.','fisher':'canonical BPE, all A_train, squared separate per-dialogue answer loss gradients, END included in training objective.'})
        ca,cb=arrays(av,tok),arrays(bv,tok);canonical={k:arrays(rs,tok) for k,rs in [('a',a),('b',b),('union',a+b)]};all_records={};weights={};known={w for r in a+b for m in r['messages'] for w in re.findall(r'[^\W\d_]+',m['text'].lower(),re.UNICODE)}
        def make_config(seed):return dict(vocab=tok.vocab_size(),context=CTX,dim=64,heads=4,layers=2,seed=seed)
        rep['parameters']=sum(v.size for v in initialize(make_config(SEEDS[0])).values());rep['config']={'seeds':list(SEEDS),'stages':[['Eğitim rejimi',list(ARMS)],['Sürekli öğrenme',list(BRANCHES)]]};lens=np.array([0 if i<4 else len(t) for i,t in enumerate(tok.tokens)])
        for seed in SEEDS:
            c=make_config(seed);rg=np.random.default_rng(seed+20000);pools={k:[arrays(rs,DropoutView(tok,rg)) for _ in range(12)] for k,rs in [('a',a),('b',b),('union',a+b)]};all_records[seed]=(c,pools)
        def train(seed,name,arm,initial,mode,ewc_strength=0.,fisher=None):
            c,pools=all_records[seed];initial=freeze(initial);anchor={k:mx.array(v) for k,v in initial.items()};p={k:mx.array(v) for k,v in initial.items()};index=len(rep['runs'])+1;emit('LAB_RUN',{'index':index,'total':TOTAL,'arm':f'{name} · {seed}'});emit('LAB_ELI5',{'text':'Eski ve yeni sohbetlerde ayrı ölçüm; en iyi doğrulama ağırlıkları saklanıyor.'});rg=np.random.default_rng(seed+10000);prg=np.random.default_rng(seed+30000);replay_rng=np.random.default_rng(seed+40000);curve=[];counts={'a':0,'b':0};chars={'a':0,'u':0};seen_tokens={'a':0,'u':0};steps=0;best_score=float('inf');bestp=None;best_meta=None;phase_log=[];t0=time.monotonic();is_a=mode=='a';is_scratch=mode=='union'
            caps=[300,300] if is_a else [600,600] if is_scratch else [800 if mode=='replay' else 600]
            def objective(p,x,y,am,um,w):
                ce=nn.losses.cross_entropy(forward(p,x,c,mx),y,reduction='none');mask=am+w*um;v=(ce*mask).sum()/mask.sum()
                if fisher is not None:v=v+(.5*ewc_strength)*sum((fisher[k]*(p[k]-anchor[k])**2).sum() for k in p)
                return v
            vg=mx.value_and_grad(objective)
            def val():
                va=metric(mx,p,c,ca,tok);vb=None if is_a else metric(mx,p,c,cb,tok);score=va['answer_bpc'] if is_a else .5*(va['answer_bpc']+vb['answer_bpc']);return va,vb,score
            va,vb,score=val();curve.append({'step':0,'phase':0,'A_val':va,'B_val':vb,'score':score,'counts':counts.copy()})
            # Warm branches may legitimately keep original weights; scratch/A must train before selection.
            if not (is_a or is_scratch):best_score=score;bestp=freeze(p);best_meta={'step':0,'phase':0,'A_val':va,'B_val':vb,'counts':counts.copy()}
            for pi,cap in enumerate(caps,1):
                if pi==2:p={k:mx.array(v) for k,v in phase_bestp.items()}
                phase_start=digest(p);lr=.001 if (is_a or is_scratch) and pi==1 else .0003;opt=optim.AdamW(learning_rate=lr,weight_decay=.01,bias_correction=True);phase_best=float('inf');phase_bestp=None;phase_best_step=None;stale=0;w=role_weight(arm,pi if is_a or is_scratch else 2)
                for s in range(1,cap+1):
                    steps+=1;variant=int(prg.integers(12));pool=lambda k:canonical[k] if arm=='canonical_answer' else pools[k][variant]
                    k='a' if is_a else 'union' if is_scratch else 'b';ar=pool(k);n=3 if mode=='replay' else 4;ix=rg.integers(len(ar[0]),size=n);batch=tuple(v[ix] for v in ar)
                    if mode=='replay':
                        ap=pool('a');ix2=replay_rng.integers(len(ap[0]),size=1);batch=tuple(np.concatenate([x,y[ix2]],axis=0) for x,y in zip(batch,ap));counts['a']+=1;counts['b']+=3
                    elif k=='union':counts['a']+=int((ix<len(a)).sum());counts['b']+=int((ix>=len(a)).sum())
                    else:counts[k]+=4
                    for j,mask in [('a',batch[2]),('u',batch[3])]:chars[j]+=int((lens[batch[1]]*mask).sum());seen_tokens[j]+=int(mask.sum())
                    l,g=vg(p,*(mx.array(v) for v in batch),mx.array(w));p=opt.apply_gradients(g,p);mx.eval(p,opt.state,l);assert np.isfinite(float(l.item()))
                    if s%INTERVAL==0 or s==cap:
                        va,vb,score=val();entry={'step':steps,'phase':pi,'phase_step':s,'A_val':va,'B_val':vb,'score':score,'loss':float(l.item()),'counts':counts.copy(),'chars':chars.copy()};
                        if fisher is not None:entry['ewc_penalty']=float((.5*ewc_strength*sum((fisher[k]*(p[k]-anchor[k])**2).sum() for k in p)).item())
                        curve.append(entry)
                        if score<phase_best-1e-6:phase_best=score;phase_bestp=freeze(p);phase_best_step=steps;stale=0
                        else:stale+=1
                        if score<best_score-1e-6:best_score=score;bestp=freeze(p);best_meta=entry.copy()
                        emit('LAB_PROGRESS',{'step':steps,'steps':sum(caps),'overall_completed':(index-1)*CAP+steps,'overall_planned':TOTAL*CAP,'overall_unit':'ağırlık güncellemesi üst sınırı'})
                        if stale>=3:break
                phase_log.append({'phase':pi,'start_sha':phase_start,'best_sha':digest(phase_bestp),'best_step':phase_best_step,'actual_steps':s,'lr':lr,'weight':w,'optimizer_reset':True})
            assert bestp is not None;model=TransformerLM(c,bestp);assert digest(TransformerLM.restore(c,model.checkpoint()).p)==digest(bestp);selected={k:mx.array(v) for k,v in bestp.items()};rank=ranking(mx,selected,c,av if is_a else bv,tok)
            entry={'name':name,'arm':arm,'stage':'Eğitim rejimi' if is_a else 'Sürekli öğrenme','status':'complete','mode':mode,'seed':seed,'initial_sha':digest(initial),'selected_sha':digest(bestp),'selected':best_meta,'score':best_score,'curve':curve,'phase_log':phase_log,'actual_steps':steps,'elapsed_seconds':time.monotonic()-t0,'sample_counts':counts,'sampled_content_chars':chars,'sampled_target_tokens':seen_tokens,'ranking':rank,'ewc_strength':ewc_strength,'checkpoint_roundtrip':True};rep['runs'].append(entry);weights[(seed,name)]=bestp;save();return entry
        for seed in SEEDS:
            for arm in ARMS:train(seed,arm,arm,initialize(make_config(seed)),'a')
        def summary(names):
            ans=[]
            for name in names:
                es=[r for r in rep['runs'] if r['name']==name];assert len(es)==len(SEEDS)
                ans.append({'name':name,'mean_score':float(np.mean([r['score'] for r in es])),'seed_scores':[r['score'] for r in es],'mean_centered_top1':float(np.mean([(r['ranking']['centered']['top1'] or 0)/max(1,r['ranking']['centered']['pool']) for r in es]))})
            return ans
        rep['A_summary']=summary(ARMS);regime=min(rep['A_summary'],key=lambda x:(x['mean_score'],-x['mean_centered_top1']))['name'];rep['selected_regime']=regime;rep['fisher']={};save()
        for seed in SEEDS:
            c,_=all_records[seed];w=weights[(seed,regime)];anchor={k:mx.array(v) for k,v in w.items()};fisher={k:mx.zeros_like(v) for k,v in anchor.items()};pool=canonical['a']
            def answer_loss(p,x,y,am,um):
                ce=nn.losses.cross_entropy(forward(p,x,c,mx),y,reduction='none');return (ce*am).sum()/am.sum()
            grad=mx.value_and_grad(answer_loss)
            for i in range(len(a)):
                _,g=grad(anchor,*(mx.array(v[i:i+1]) for v in pool));fisher={k:fisher[k]+g[k]**2/len(a) for k in fisher};mx.eval(fisher)
            mass=sum(float(mx.sum(v).item()) for v in fisher.values());assert np.isfinite(mass) and mass>0;rep['fisher'][str(seed)]={'samples':len(a),'mass':mass,'anchor_sha':digest(w),'mean_diagonal':mass/rep['parameters']}
            for name in BRANCHES:
                mode='union' if name=='scratch_union' else 'replay' if name=='replay' else 'b';strength=float(name.split('_')[1]) if name.startswith('ewc_') else 0.;e=train(seed,name,regime,initialize(c) if mode=='union' else w,mode,strength,fisher if strength else None);assert e['initial_sha']==digest(initialize(c) if mode=='union' else w)
        rep['B_summary']=summary(BRANCHES);winner=min(rep['B_summary'],key=lambda x:(x['mean_score'],-x['mean_centered_top1']))['name'];rep['selected_branch']=winner
        for r in rep['runs']:
            if r['name'] in BRANCHES:
                base=next(x for x in rep['runs'] if x['seed']==r['seed'] and x['name']==regime);r['old_val_delta']=r['selected']['A_val']['answer_bpc']-base['selected']['A_val']['answer_bpc'];r['new_val_bpc']=r['selected']['B_val']['answer_bpc']
        # Lock all candidates before reading any B_test metrics or generations.
        finalists=[(s,n) for n in dict.fromkeys((winner,'scratch_union')) for s in SEEDS];primary=min([r for r in rep['runs'] if r['name']==winner],key=lambda r:(r['score'],r['seed']));rep['selection_lock']={'finalists':[{'seed':s,'branch':n,'sha':digest(weights[(s,n)])} for s,n in finalists],'primary':{'seed':primary['seed'],'branch':winner,'sha':primary['selected_sha']},'test_used_for_selection':False};save();emit('LAB_ELI5',{'text':'Model seçimi kilitlendi. Şimdi ilk kez ayrılmış son sınavı çalıştırıyoruz.'});testdata=arrays(bt,tok)
        for seed,name in finalists:
            c,_=all_records[seed];w=weights[(seed,name)];rec=next(r for r in rep['runs'] if r['seed']==seed and r['name']==name);model=TransformerLM(c,w,backend='mlx');ck=model.checkpoint();h=hashlib.sha256(base64.b64decode(ck)).hexdigest();assert digest(TransformerLM.restore(c,ck).p)==digest(w);label=f'Gece Vardiyası · {name} · {seed}'
            train_scope=a if rec['selected']['step']==0 and name!='scratch_union' else a+b;gen=generations(model,tok,bt,known);entry={'name':label,'architecture':'transformer-mlx-v1','seed':seed,'model_config':c,'tokenizer':tok.config(),'parameters':rep['parameters'],'checkpoint':{'format':'numpy-npz-base64-v1','weights':ck,'sha256':h},'provenance':{'train':prov(train_scope),'scope_note':'Eligible training pool, not a claim that every row was sampled. Warm runs inherit A.','validation':prov(av+bv),'holdout':[r['source_id'] for r in bt]+[r['source_id'] for r in bank.HOLDOUT],'exam_bank_sha256':bank.digest('dialogue-v1'),'transfer_bank_sha256':bank.digest('transfer-v1')},'training_dialogues':len(train_scope),'training_turns':sum(len(r['messages'])//2 for r in train_scope),'training_curve':rec['curve'],'selected_step':rec['selected']['step'],'selection_metric':rec['score'],'training_variant':name,'serialization_pass':True,'test':metric(mx,model.p,c,testdata,tok),'test_ranking':ranking(mx,model.p,c,bt,tok),'test_generation':gen,'perspective_probe':role_probes(mx,model.p,c,tok,parts),'exam_results':{suite:evaluate(model,tok,h,label,train_scope,suite) for suite in bank.SUITES}}
            rep['models'].append(entry);save()
        rep['state']='complete';rep['limitations']='Frozen smoke snapshot; exact normalized user grouping only, semantic leakage possible. Old A_val reused for development. No external language corpus. BPC content canonical segmentation, not marginal string probability; previous 2.851 included END. Role loss includes END. Approximate precomputed BPE dropout. Equal step caps for A arms; replay cap equal maximum new exposures but early stopping may change actual exposures; report counts, not equal FLOP. Scratch is joint-data reference, not guaranteed ceiling. EWC empirical diagonal approximation. Selection by mean validation BPC, ranking tie-break only. Test rank not proof of understanding. No Turkish dictionary/human semantic score; seen-word overlap only. No automatic model promotion. Candidate models may be weak.'
    except BaseException:
        rep['state']='error';rep['error']=traceback.format_exc();raise
    finally:save()
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('mode',nargs='?',default='fresh');ap.add_argument('--steps',type=int,default=CAP);ap.add_argument('--output',required=True);ap.add_argument('--technical',action='store_true');args=ap.parse_args();assert args.steps==CAP;main(args.output,args.technical)
