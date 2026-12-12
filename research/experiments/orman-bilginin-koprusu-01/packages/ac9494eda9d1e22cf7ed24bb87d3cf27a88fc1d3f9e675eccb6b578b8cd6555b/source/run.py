"""Long autonomous Lab; only read-only approved dialogue snapshot; synthetic worlds stay local."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import argparse,base64,json,math,platform,time,traceback,hashlib,itertools
from pathlib import Path
import numpy as np
from engine import *
from local_brain import snapshot
from protocol import transfer
from tokenizer import restore_tokenizer
import world
ROOT=Path(__file__).resolve().parent
ID='orman-bilginin-koprusu-01';SEEDS=(42,83,121);STEPS=20000
PLAN=[('preflight',0,'check',1)]
for seed in SEEDS:
 for arm in ('bpe','short','char','char_deep'):PLAN.append(('morph',seed,arm,20000))
 for arm in ('scratch_direct','scratch_joint','scratch_ladder','role_direct','role_ladder','scratch48_ladder','real_ladder','morph_ladder'):PLAN.append(('bridge',seed,arm,8000))
 for arm in ('joint','sequential','replay'):PLAN.append(('compose',seed,arm,6000))
 for worldkind in ('rule','random_fact'):
  for arm in ('random','nll','margin','group_margin'):PLAN.append(('pioneer',seed,worldkind+'__'+arm,1600))
 for arm in ('none','random','uncertainty','missing_evidence'):PLAN.append(('dream',seed,arm,600))
 for arm in ('repeat','derived'):PLAN.append(('leverage',seed,arm,800))
PLAN.append(('final',0,'locked',1));TOTAL=len(PLAN)

def emit(k,x):print(k+' '+json.dumps(x,ensure_ascii=False,allow_nan=False),flush=True)
def load_models():
 raw=json.loads((ROOT/'starting_models.json').read_text());out={}
 for k,m in raw.items():
  b=base64.b64decode(m['checkpoint']['weights'],validate=True);assert hashlib.sha256(b).hexdigest()==m['checkpoint']['sha256']
  with np.load(io.BytesIO(b),allow_pickle=False) as zz:p={n:zz[n].copy() for n in zz.files}
  assert digest(p)==m['hash'] and all(np.isfinite(v).all() for v in p.values());out[k]=(p,m['model_config'],restore_tokenizer(m['tokenizer']),m['arm'])
 return out

def old_parts():
 rows=snapshot(os.environ['ORMAN_DATA']);saved=json.loads((ROOT/'frozen_split.json').read_text());lookup={r['source_id']:r for r in rows};out={}
 for k in ('A_train','B_train','A_val','B_val'):
  out[k]=[]
  for x in saved['parts'][k]:
   r=lookup.get(x['source_id']);assert r and all(r[f]==x[f] for f in ('source_id','source_revision','source_hash')),'Onaylı Brain kaydı değişmiş: '+x['source_id'];out[k].append((r['messages'][-2]['text'],r['messages'][-1]['text']))
 return out['A_train']+out['B_train'],out['A_val']+out['B_val']

def role_score(p,c,t,rows,xp,arm):
 a=np.array(bpc(p,c,t,[(r[0],r[1]) for r in rows],xp,arm,return_rows=True)['per_row']);b=np.array(bpc(p,c,t,[(r[0],r[2]) for r in rows],xp,arm,return_rows=True)['per_row']);ok=a<b-1e-9
 return {'n':len(rows),'correct':int(ok.sum()),'both_correct':int((ok[::2]&ok[1::2]).sum()) if len(rows)%2==0 else None,'margin':float((b-a).mean())}
def morph_score(p,c,t,rows,xp,arm,free=False):
 aa=[(q,v) for q,a,opts in rows for v in [a]+opts];s=np.array(bpc(p,c,t,aa,xp,arm,return_rows=True)['per_row']).reshape(len(rows),6);ok=s[:,0]<s[:,1:].min(1)-1e-9
 out={'n':len(rows),'rank_correct':int(ok.sum()),'bpc':bpc(p,c,t,rows,xp,arm)['bpc'],'answer_tokens_mean':float(np.mean([len(t.encode(r[1])) for r in rows]))}
 if free:out['generation']=exact(p,c,t,rows,xp,arm)
 return out

def fact_score(p,c,t,fs,field,xp,arm):
 labels=['mavi','sarı','yeşil','kırmızı'];rs=[(r[field],a) for r in fs for a in labels];scores=np.array(bpc(p,c,t,rs,xp,arm,return_rows=True)['per_row']).reshape(len(fs),4);truth=np.array([labels.index(r['a']) for r in fs]);a=scores[np.arange(len(fs)),truth];alt=scores.copy();alt[np.arange(len(fs)),truth]=np.inf;m=alt.min(1)-a
 return {'n':len(fs),'top1':int((m>1e-9).sum()),'margin':float(m.mean()),'bpc':float(a.mean()),'correct_ids':[r['id'] for r,z in zip(fs,m) if z>1e-9]}

def train(xp,initial,c,t,cap,seed,arm,choose_batch,ev,progress,savepoint):
 p={k:xp.array(v) for k,v in initial.items()};s=state(p,xp);rng=np.random.default_rng(seed);curve=[];start=digest(p);best=freeze(p);bestkey=None;beststep=0
 def check(step):
  nonlocal best,bestkey,beststep
  key,record=ev(p);curve.append({'step':step,**record});key=tuple(key)
  if bestkey is None or key>bestkey:bestkey=key;best=freeze(p);beststep=step
  savepoint(step,best,beststep,curve);progress(step)
 check(0)
 for step in range(1,cap+1):
  ar,wr,aa=choose_batch(step,rng);l,g=grad(xp,p,inputs(xp,ar),c,aa,inputs(xp,wr) if wr is not None else None);p,s=adam(p,g,s,.0003,.1,xp);realize(xp,p,s)
  if step%100==0:assert math.isfinite(float(l.item()));progress(step)
  if step in (100,300,1000,3000,6000,10000,15000,20000,cap):check(step)
 return best,{'initial_hash':start,'best_hash':digest(best),'best_step':beststep,'curve':curve,'updates':cap,'parameters':sum(v.size for v in best.values()),'final_hash':digest(p)}

def bundle(p,c,t,arm):return {'checkpoint':checkpoint(p),'model_config':c,'tokenizer':t.config(),'arm':arm,'hash':digest(p),'try_compatible':False,'eligible_for_gate_decision':False}

def main(output,technical_only=False):
 out=Path(output);start=time.monotonic();rep={'version':ID,'state':'running','runs':[],'models':[],'brain_writes':0,'eligible_for_gate_decision':False,'plan':[dict(kind=k,seed=s,arm=a,cap=n) for k,s,a,n in PLAN],'scope':'controlled synthetic tasks; old Brain validation exposed retention only; no human teacher contacted; no Offload','limitations':['BPE arms deterministic; variable BPE not tested','matched depth and width, not exact parameter count across vocabularies','bridge W3 is formatted simulated dialog, not full turn architecture','Pioneer labels for diagnosis never used for weight updates; selected identity paraphrases are retention, not identity holdout','Dream missing_evidence is oracle coverage control, not learned epistemic diagnosis','no automatic restart after interruption']};working={};models={};by={};report_cap=0
 def save():
  rep['elapsed_seconds']=time.monotonic()-start;tmp=out.with_suffix('.tmp');tmp.write_text(json.dumps(rep,ensure_ascii=False,allow_nan=False),encoding='utf8');os.replace(tmp,out)
 def done(i,r):
  rep['runs'].append(dict(rep['plan'][i],**r));rep.pop('active_checkpoint',None);save();emit('LAB_PROGRESS',{'step':PLAN[i][3],'steps':PLAN[i][3],'overall_completed':i+1,'overall_planned':TOTAL,'overall_unit':'Deney'})
 try:
  m=load_models();morph=world.morphology();bridge=world.bridge();facts=world.facts();rulefacts=world.facts(True);comp,ce=world.composition();lev=world.leverage();comp['role']=[tuple(r[:2]) for r in bridge['train'][0]]
  assert len(facts)==144 and all(len(r[2])==5 for v in morph.values() for r in v)
  for v in bridge.values():assert all(len(w)%2==0 for w in v)
  tt=world.short_fit(morph['train']);assert all(len(a+b)<=3 for a,b in tt.merges);assert len({r[0] for v in morph.values() for r in v})==sum(map(len,morph.values()))
  for k,(p,c,t,a) in m.items():
   if k.startswith('real'):assert c['dim']==48
   elif k.startswith('role'):assert c['dim']==96
  rep['technical']={'source_checkpoint_hashes':{k:digest(v[0]) for k,v in m.items()},'morph_counts':{k:len(v) for k,v in morph.items()},'bridge_counts':{k:[len(w) for w in v] for k,v in bridge.items()},'facts':len(facts),'jobs':TOTAL,'main_updates_max':sum(n for k,s,a,n in PLAN if k not in ('preflight','final'))}
  if technical_only:
   p,c,t,a=m['real_42'];arm=default_arm(prefix=True,weight=0.);assert math.isfinite(float(objective(p,pack(bridge['train'][0][:4],t),c,np,arm)));assert fact_score(p,c,t,facts[:4],'diag',np,a)['n']==4;
   for sd in SEEDS:
    sp,sc,st,sa=m[f'role_{sd}'];rp,rc,rt,ra=m[f'real_{sd}'];q,cc=transfer(sp,sc,st,rt,initialize);assert cc['dim']==sc['dim'] and q['E'].shape==(rt.vocab_size(),sc['dim']);assert np.array_equal(q['0_qkv'],sp['0_qkv']);
    assert math.isfinite(float(objective(q,pack(bridge['train'][2][:2],rt),cc,np,default_arm(prefix=True,weight=0.))));
    for rows in bridge['train']:
     pack(rows,rt);pack([(r[3],r[1]) for r in rows],rt)
    for rows in comp.values():pack(rows,rt)
    for fs in (facts,rulefacts):pack([(r['train'],r['a']) for r in fs[:108]],rt)
   rep['technical']['transfer_shapes']=True;rep['technical']['all_training_packs']=True;rep['state']='technical_only';save();return
  import mlx.core as mx
  if platform.system()!='Darwin' or platform.machine()!='arm64' or not mx.metal.is_available():raise RuntimeError('Apple Silicon MLX Metal gerekli.')
  mx.set_default_device(mx.gpu);old,oldval=old_parts();assert len(old)==147;rep['brain_snapshot_hash']=hashlib.sha256(json.dumps(old,ensure_ascii=False).encode()).hexdigest();save()
  for i,(kind,seed,name,cap) in enumerate(PLAN):
   ident=f'{kind}_{seed}_{name}';emit('LAB_RUN',{'index':i+1,'total':TOTAL,'arm':ident});emit('LAB_ELI5',{'text':{'morph':'Kök ve ekleri yeni biçimlerde üretmeyi öğreniyor.','bridge':'Daha doğal ifade biçimlerine aktarımı araştırıyor.','compose':'Ayrı öğrenilen yetenekleri bir araya getiriyor.','pioneer':'Yeni bilgiler arasından öğretici örnekleri seçiyor.','dream':'Eksik bilgiyi soru sorarak tamamlamayı sınar.','leverage':'Tek doğrulanmış olgudan farklı ifadelerde öğrenme.'}.get(kind,'Teknik doğrulama ve rapor')})
   def progress(n):emit('LAB_PROGRESS',{'step':n,'steps':cap,'overall_completed':i,'overall_planned':TOTAL,'overall_unit':'Deney'})
   progress(0)
   if kind=='preflight':
    p,c,t,a=m['real_42'];pp={k:mx.array(v) for k,v in p.items()};l,g=grad(mx,pp,inputs(mx,pack(bridge['train'][0][:4],t)),c,default_arm(prefix=True,weight=0.));qq,ss=adam(pp,g,state(pp,mx),.0003,.1,mx);realize(mx,qq,ss);assert digest(qq)!=digest(pp) and math.isfinite(float(l.item()));rep['retrospective_morph']={}
    # Exercise all distinct new architecture/data paths before lengthy training.
    for tok,config,pa,rows,wr in [(CharacterTokenizer(),cfg(CharacterTokenizer(),42),default_arm(weight=0.,loops=3),morph['train'][:4],None),(tt,cfg(tt,42),default_arm(weight=0.,loops=2),morph['train'][:4],None),(t,{**m['role_42'][1],'vocab':t.vocab_size()},default_arm(prefix=True,weight=0.,hinge=.2),bridge['train'][2][:4],[(r[3],r[1]) for r in bridge['train'][2][:4]])]:
     z={k:mx.array(v) for k,v in initialize(config).items()};zz,gg=grad(mx,z,inputs(mx,pack(rows,tok)),config,pa,inputs(mx,pack(wr,tok)) if wr is not None else None);z2,s2=adam(z,gg,state(z,mx),.0003,.1,mx);realize(mx,z2,s2);assert math.isfinite(float(zz.item())) and digest(z2)!=digest(z)
    for sd in SEEDS:
     mp,mc,mt,ma=m[f'morph_{sd}'];rep['retrospective_morph'][str(sd)]=morph_score({k:mx.array(v) for k,v in mp.items()},mc,mt,morph['val'],mx,ma,True)
    done(i,{'metal_gradient':True});continue
   if kind=='final':
    rep['selection_lock']={k:digest(v[0]) for k,v in models.items()};save();result={}
    for k,(p,c,t,a) in models.items():
     pp={x:mx.array(v) for x,v in p.items()};typ=k.split('_')[0]
     if typ=='morph':result[k]={s:morph_score(pp,c,t,morph[s],mx,a,True) for s in ('final_combo','final_root')}
     elif typ=='bridge':result[k]={'levels':[role_score(pp,c,t,r,mx,a) for r in bridge['final']],'generation':exact(pp,c,t,bridge['final'][3],mx,a,cap=24),'old_bpc':bpc(pp,c,t,oldval,mx,default_arm(loops=a['loops']))['bpc']}
     elif typ=='compose':result[k]={'combined':role_score(pp,c,t,ce['final'],mx,a),'old_bpc':bpc(pp,c,t,oldval,mx,default_arm(loops=a['loops']))['bpc']}
     elif typ=='pioneer':
      fs=by[k]['facts'];sel=set(by[k]['selected']);result[k]={'all':fact_score(pp,c,t,fs,'final',mx,a),'selected':fact_score(pp,c,t,[r for r in fs if r['id'] in sel],'final',mx,a),'unselected_pool':fact_score(pp,c,t,[r for r in fs[:108] if r['id'] not in sel],'final',mx,a),'never_taught':fact_score(pp,c,t,fs[126:],'final',mx,a),'old_bpc':bpc(pp,c,t,oldval,mx,default_arm(loops=a['loops']))['bpc']}
     elif typ=='dream':result[k]={'teacher_facts':fact_score(pp,c,t,by[k]['facts'],'final',mx,a),'asked':by[k]['asked']}
     else:result[k]={'paraphrase':fact_score(pp,c,t,[r for v in lev for r in v['tests']], 'final',mx,a),'old_bpc':bpc(pp,c,t,oldval,mx,default_arm(loops=a['loops']))['bpc']}
     rep['final_partial']=result;save()
    rep['final']=result;rep.pop('final_partial',None);rep['state']='complete';done(i,{'locked':True});continue
   rp,rc,rt,ra=m[f'real_{seed}'];sp,sc,st,sa=m[f'role_{seed}'];arm=default_arm(prefix=True,weight=0.,hinge=0.);t=rt;c=rc;p=rp
   def keep(step,best,beststep,curve):
    rep['active_checkpoint']={'id':ident,'step':step,'best_step':beststep,'candidate':bundle(best,c,t,arm),'curve':curve};save()
   if kind=='morph':
    t=CharacterTokenizer() if name.startswith('char') else world.short_fit(morph['train']) if name=='short' else fit(morph['train'],895);c=cfg(t,seed);p=initialize(c);arm=default_arm(weight=0.,loops=3 if name=='char_deep' else 2);ar=pack(morph['train'],t)
    def choose_batch(step,rng):return batch(ar,draw(rng,len(morph['train']))),None,arm
    def ev(pp):
     z=morph_score(pp,c,t,morph['val'],mx,arm,True);z['generation'].pop('records',None);return (z['generation']['correct'],z['rank_correct'],-z['bpc']),z
   elif kind=='bridge':
    arm=default_arm(prefix=True,weight=0.,hinge=.2,loops=1)
    if name.startswith('role'):p,c=transfer(sp,sc,st,rt,initialize)
    elif name in ('scratch_direct','scratch_joint','scratch_ladder'):c={**sc,'vocab':rt.vocab_size(),'seed':seed};p=initialize(c)
    elif name=='scratch48_ladder':c=rc;p=initialize(c);arm['loops']=ra['loops']
    else:p,c=rp,rc;arm['loops']=ra['loops']
    if name=='morph_ladder':
     options=[k for k in models if k.startswith(f'morph_{seed}_')];parent=max(options,key=lambda k:by[k]['key']);mp,mc,mt,ma=models[parent];p,c=transfer(mp,mc,mt,rt,initialize);arm['loops']=ma['loops']
    arr=[pack(v,t) for v in bridge['train']];neg=[pack([(r[3],r[1]) for r in v],t) for v in bridge['train']];oa=pack(old,t);realarm=default_arm(loops=arm['loops'])
    def choose_batch(step,rng):
     if step%4==0:return batch(oa,draw(rng,len(old))),None,realarm
     w=3 if name.endswith('direct') else int(rng.integers(4)) if name.endswith('joint') else (int(rng.integers(1+min(3,(step-1)//2000))))
     ix=draw(rng,len(bridge['train'][w]));return batch(arr[w],ix),batch(neg[w],ix),arm
    def ev(pp):
     z=[role_score(pp,c,t,v,mx,arm) for v in bridge['val']];o=bpc(pp,c,t,oldval,mx,realarm)['bpc'];return (sum(x['correct'] for x in z),-o),{'levels':z,'old_bpc':o}
   elif kind=='compose':
    # All three policies fork the same best bridge lineage, selected by validation only.
    candidates=[k for k in models if k.startswith(f'bridge_{seed}_')];key=max(candidates,key=lambda k:by[k]['key']);p,c,t,parentarm=models[key];arm=default_arm(prefix=True,weight=0.,loops=parentarm['loops']);tasks=list(comp);ar=[pack(comp[k],t) for k in tasks]
    def choose_batch(step,rng):
     stage=min(2,(step-1)//2000);j=int(rng.integers(3)) if name=='joint' else stage if name=='sequential' else int(rng.integers(stage+1)) if step%3==0 else stage
     return batch(ar[j],draw(rng,len(comp[tasks[j]]))),None,arm
    def ev(pp):
     z=role_score(pp,c,t,ce['val'],mx,arm);loss=[bpc(pp,c,t,comp[k][:32],mx,arm)['bpc'] for k in tasks];return (z['correct'],-sum(loss)),{'combined':z,'train_skill_bpc':loss,'parent':key}
   else:
    arm=default_arm(weight=0.,loops=ra['loops']);p,c,t=rp,rc,rt;pp={k:mx.array(v) for k,v in p.items()};ss=state(pp,mx);rng=np.random.default_rng(seed+99);history=[];shadow=0;oa=pack(old,t)
    def upd(q,s,ar,ix):
     l,g=grad(mx,q,inputs(mx,batch(ar,np.array(ix))),c,arm);qq,stt=adam(q,g,s,.0003,.1,mx);realize(mx,qq,stt);return qq,stt
    if kind=='pioneer':
     worldkind,policy=name.split('__');fs=rulefacts if worldkind=='rule' else facts;pool=list(range(108));diag=fs[108:126];# Separate identities for diagnosis and selection; diag measures transfer, not selected fact memorization.
     # Equal old-data warmup; diagnostic identities NEVER used for gradient updates. Random facts are not inferable from other identities.
     ar=pack([(r['train'],r['a']) for r in fs],t);unused=set(pool);selected=[]
     for step in range(1,81):pp,ss=upd(pp,ss,oa,draw(rng,len(old)))
     for turn in range(8):
      cand=sorted(unused);groups=[rng.choice(cand,8,replace=False).tolist() for _ in range(8)];anchor=digest(pp);s0=ss[2];gains=[];base=fact_score(pp,c,t,diag,'diag',mx,arm)
      if policy!='random':
       for group in groups:
        q,_=upd(pp,ss,ar,group);z=fact_score(q,c,t,diag,'diag',mx,arm);gains.append(base['bpc']-z['bpc'] if policy=='nll' else z['margin']-base['margin']);shadow+=1
      chosen=groups[int(np.argmax(gains))] if gains else groups[0];assert digest(pp)==anchor and ss[2]==s0
      if policy=='group_margin':# group score over 8 additional independently drawn groups, matched true updates, more shadow compute
       for _ in range(8):
        group=rng.choice(cand,8,replace=False).tolist();q,_=upd(pp,ss,ar,group);z=fact_score(q,c,t,diag,'diag',mx,arm);groups.append(group);gains.append(z['margin']-base['margin']);shadow+=1
       chosen=groups[int(np.argmax(gains))]
      for j in range(190):
       if j%4==0:pp,ss=upd(pp,ss,oa,draw(rng,len(old)))
       else:pp,ss=upd(pp,ss,ar,rng.choice(chosen,4))
      selected+=chosen;unused.difference_update(chosen);history.append({'turn':turn+1,'chosen':chosen,'diag':fact_score(pp,c,t,diag,'diag',mx,arm),'selected_paraphrase':fact_score(pp,c,t,[fs[k] for k in selected],'val',mx,arm),'old_bpc':bpc(pp,c,t,oldval,mx,arm)['bpc']});keep(80+(turn+1)*190,freeze(pp),80+(turn+1)*190,history);progress(80+(turn+1)*190)
     rr={'updates':1600,'shadow_updates':shadow,'history':history,'selected':selected,'initial_hash':digest(p),'final_hash':digest(pp)}
    elif kind=='dream':
     fs=[{**r,**{f:r[f].replace('Zer','Vem') for f in ('train','diag','val','final')}} for r in facts[:30]];known=fs[:15];unknown=fs[15:];ar=pack([(r['train'],r['a']) for r in known],t);asked=[]
     for j in range(300):pp,ss=upd(pp,ss,ar,draw(rng,len(known)))
     for turn in range(10):
      avail=[r for r in fs if r['id'] not in asked];qset=[r for r in avail if r['id']>=15] if name=='missing_evidence' else avail
      if name=='none':qset=[]
      if qset:
       if name=='uncertainty':
        # Score entropy of the four answer choices without reading teacher labels.
        labels=['mavi','sarı','yeşil','kırmızı'];z=-np.array(bpc(pp,c,t,[(r['diag'],a) for r in qset for a in labels],mx,arm,return_rows=True)['per_row']).reshape(len(qset),4);pr=np.exp(z-z.max(1,keepdims=True));pr/=pr.sum(1,keepdims=True);r=qset[int(np.argmax(-(pr*np.log(pr+1e-12)).sum(1)))]
       else:r=qset[int(rng.integers(len(qset)))]
       asked.append(r['id']);ta=pack([(r['train'],r['a'])],t)
      for j in range(30):pp,ss=upd(pp,ss,ta,[0]) if qset and j%2 else upd(pp,ss,ar,draw(rng,len(known)))
      keep(300+(turn+1)*30,freeze(pp),300+(turn+1)*30,[]);progress(300+(turn+1)*30)
     rr={'updates':600,'asked':asked,'missing_hits':sum(k>=15 for k in asked),'oracle_policy':name=='missing_evidence','initial_hash':digest(p),'final_hash':digest(pp)}
    else:
     fs=[];asked=[];original=pack([r['original'] for r in lev],t);derived=pack([q for r in lev for q in r['derived']],t)
     for j in range(800):
      if j%4==0:pp,ss=upd(pp,ss,oa,draw(rng,len(old)))
      elif name=='repeat' or j%3==0:pp,ss=upd(pp,ss,original,draw(rng,len(lev)))
      else:pp,ss=upd(pp,ss,derived,draw(rng,len(lev)*3))
      if (j+1)%200==0:keep(j+1,freeze(pp),j+1,[]);progress(j+1)
     rr={'updates':800,'source_facts':len(lev),'initial_hash':digest(p),'final_hash':digest(pp)}
    bp=freeze(pp);models[ident]=(bp,c,t,arm);by[ident]={'facts':fs,'asked':rr.get('asked',[]),'selected':rr.get('selected',[])};rep.setdefault('completed_hashes',{})[ident]=digest(bp);done(i,rr);continue
   bp,r=train(mx,p,c,t,cap,seed,arm,choose_batch,ev,progress,keep);models[ident]=(bp,c,t,arm);valkey,_=ev({k:mx.array(v) for k,v in bp.items()});by[ident]={'key':tuple(valkey)};rep.setdefault('completed_hashes',{})[ident]=digest(bp)
   group=f'{kind}_{seed}';prior=working.get(group);
   if prior is None or by[ident]['key']>by[prior]['key']:
    working[group]=ident;rep['models']=[v for v in rep['models'] if v.get('group')!=group];rep['models'].append({'name':ident,'group':group,**bundle(bp,c,t,arm)})
   done(i,r)
 except BaseException:
  rep['state']='error';rep['error']=traceback.format_exc();save();raise
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('mode',nargs='?',default='fresh');ap.add_argument('--steps',type=int,default=STEPS);ap.add_argument('--output',required=True);ap.add_argument('--technical',action='store_true');a=ap.parse_args();assert a.steps==STEPS;main(a.output,a.technical)
