"""Focused smoke. Read-only Brain; private starting weights; no automatic promotion."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import argparse,base64,json,math,platform,time,traceback,hashlib
from pathlib import Path
import numpy as np
from engine import *
from local_brain import snapshot,norm
from protocol import transfer
from tokenizer import restore_tokenizer
import world
ROOT=Path(__file__).resolve().parent
ID='orman-bilginin-koprusu-smoke-01';STEPS=60
JOBS=[('preflight',1),('transfer_scratch',60),('transfer_role',60),('transfer_real',60),('pioneer_random',36),('pioneer_lookahead',36),('final',1)]
TOTAL=len(JOBS)
def emit(k,x):print(k+' '+json.dumps(x,ensure_ascii=False,allow_nan=False),flush=True)
def load_start():
 data=json.loads((ROOT/'starting_models.json').read_text());out={}
 for k,m in data.items():
  b=base64.b64decode(m['checkpoint']['weights'],validate=True);assert hashlib.sha256(b).hexdigest()==m['checkpoint']['sha256']
  with np.load(io.BytesIO(b),allow_pickle=False) as zz:p={n:zz[n].copy() for n in zz.files}
  assert digest(p)==m['hash'] and all(np.isfinite(v).all() for v in p.values());out[k]=(p,m['model_config'],restore_tokenizer(m['tokenizer']),m['arm'])
 return out

def old_parts():
 rows=snapshot(os.environ['ORMAN_DATA']);saved=json.loads((ROOT/'frozen_split.json').read_text());lookup={r['source_id']:r for r in rows};out={}
 for k in ('A_train','B_train','A_val','B_val'):
  out[k]=[]
  for x in saved['parts'][k]:
   r=lookup.get(x['source_id']);assert r and all(r[f]==x[f] for f in ('source_id','source_revision','source_hash')),'Dondurulmuş onaylı Brain kaydı değişmiş: '+x['source_id']
   out[k].append((r['messages'][-2]['text'],r['messages'][-1]['text']))
 return out['A_train']+out['B_train'],out['A_val']+out['B_val']

def role_score(p,c,t,rows,xp,arm):
 # Same question, two mutually exclusive role answers, per-character answer likelihood.
 right=bpc(p,c,t,world.pairs(rows),xp,arm,return_rows=True)['per_row'];wrong=bpc(p,c,t,[(r['q'],r['negative']) for r in rows],xp,arm,return_rows=True)['per_row'];a=np.asarray(right);b=np.asarray(wrong);ok=a<b-1e-9
 return {'n':len(rows),'correct':int(ok.sum()),'pair_n':len(rows)//2,'both_correct':int((ok[::2]&ok[1::2]).sum()),'mean_margin_bpc':float(np.mean(b-a))}

def fact_score(p,c,t,fs,field,xp,arm):
 labels=['mavi','sarı','yeşil','kırmızı'];rs=[(r[field],a) for r in fs for a in labels];scores=np.array(bpc(p,c,t,rs,xp,arm,return_rows=True)['per_row']).reshape(len(fs),4);true=np.array([labels.index(r['a']) for r in fs]);good=scores[np.arange(len(fs)),true];ranks=1+(scores<=good[:,None]+1e-9).sum(1)-1;return {'n':len(fs),'top1':int((ranks==1).sum()),'top3':int((ranks<=3).sum()),'answer_bpc':bpc(p,c,t,[(r[field],r['a']) for r in fs],xp,arm)['bpc'],'correct_ids':[r['id'] for r,z in zip(fs,ranks) if z==1]}

def technical():
 m=load_start();rp,rc,rt,ra=m['real'];sp,sc,st,sa=m['role'];assert rc['dim']==sc['dim']==48;assert rc['layers']==sc['layers']==2;assert rc['heads']==sc['heads']==4
 q,cc=transfer(sp,sc,st,rt,initialize);assert cc['vocab']==rc['vocab'] and set(q)==set(rp);assert np.array_equal(q['E'][rt.ids['a']],sp['E'][st.ids['a']]);assert np.array_equal(q['0_qkv'],sp['0_qkv'])
 rw=world.roles();fs=world.facts();assert len(fs)==24 and len({r['name'] for r in fs})==24;assert len({r[f] for r in fs for f in ('train','diag','final')})==72
 gs=[{r['group'].split(':')[0] for r in v} for v in rw.values()];assert all(not a&b for i,a in enumerate(gs) for b in gs[i+1:]);assert all(all(v[i]['wrong_q']==v[i+1]['q'] and v[i]['a']==v[i+1]['negative'] for i in range(0,len(v),2)) for v in rw.values())
 arm=default_arm(prefix=True,weight=0.,hinge=.2);a=pack(world.pairs(rw['train'][:4]),rt);w=pack([(r['wrong_q'],r['a']) for r in rw['train'][:4]],rt);assert math.isfinite(float(objective(q,a,cc,np,arm,w)));assert role_score(q,cc,rt,rw['val'][:4],np,arm)['n']==4;assert fact_score(rp,rc,rt,fs[:4],'diag',np,default_arm())['n']==4
 assert all(pack(world.pairs(v),rt)[0].shape[1]<=192 for v in rw.values());return {'checks':['source hashes','embedding remap','pair group isolation','correct negative pairs','distinct fact paraphrases','forward and scoring','context lengths','plan counts'],'role_counts':{k:len(v) for k,v in rw.items()},'facts':len(fs),'jobs':TOTAL}

def train_transfer(xp,p,c,t,rw,old,oldval,progress):
 arm=default_arm(prefix=True,weight=0.,hinge=.2);realarm=default_arm();rng=np.random.default_rng(1983);s=state(p,xp);rr=pack(world.pairs(rw['train']),t);ww=pack([(r['wrong_q'],r['a']) for r in rw['train']],t);aa=pack(old,t);curve=[];ih=digest(p)
 def ev(step):return {'step':step,'role':role_score(p,c,t,rw['val'],xp,arm),'old_bpc_causal':bpc(p,c,t,oldval,xp,realarm)['bpc']}
 curve.append(ev(0))
 for step in range(1,61):
  if step%3==0:ix=draw(rng,len(old));a=inputs(xp,batch(aa,ix));l,g=grad(xp,p,a,c,realarm)
  else:ix=draw(rng,len(rw['train']));a=inputs(xp,batch(rr,ix));w=inputs(xp,batch(ww,ix));l,g=grad(xp,p,a,c,arm,w)
  p,s=adam(p,g,s,.0003,.1,xp);realize(xp,p,s);assert math.isfinite(float(l.item()))
  if step in (10,30,60):curve.append(ev(step));progress(step)
 assert digest(p)!=ih;return freeze(p),{'initial_hash':ih,'final_hash':digest(p),'curve':curve,'updates':60,'role_updates':40,'real_replay_updates':20}

def pioneer(xp,initial,c,t,fs,old,oldval,policy,progress):
 p={k:xp.array(v) for k,v in initial.items()};s=state(p,xp);arm=default_arm(weight=0.);rng=np.random.default_rng(8803);ar=pack([(r['train'],r['a']) for r in fs],t);oldar=pack(old,t);ih=digest(p);unused=set(range(len(fs)));chosenall=[];history=[];shadows=0
 def evaldiag(pp):return fact_score(pp,c,t,fs,'diag',xp,arm)['answer_bpc']
 def upd(pp,ss,ix,arr=ar):
  l,g=grad(xp,pp,inputs(xp,batch(arr,np.array(ix))),c,arm);q,st=adam(pp,g,ss,.0005,.1,xp);realize(xp,q,st);assert math.isfinite(float(l.item()));return q,st
 for turn in range(3):
  # Each round exposes a new teaching group; selection is disjoint from true weight updates.
  candidates=sorted(unused);groups=[rng.choice(candidates,4,replace=False).tolist() for _ in range(6)];base=evaldiag(p);anchor=digest(p);n=s[2]
  if policy=='lookahead':
   gains=[]
   for group in groups:
    q,st=upd(p,s,group);gains.append(base-evaldiag(q));shadows+=1
   chosen=groups[int(np.argmax(gains))]
  else:chosen=groups[0];gains=[]
  assert digest(p)==anchor and s[2]==n
  for k in range(12):
   if k%3==2:p,s=upd(p,s,draw(rng,len(old)),oldar)
   else:p,s=upd(p,s,chosen)
  chosenall+=chosen;unused.difference_update(chosen);assert len(set(chosenall))==len(chosenall);history.append({'round':turn+1,'chosen':chosen,'candidate_groups':groups,'shadow_gains':gains,'diag_before':base,'diag_after':evaldiag(p),'old_bpc':bpc(p,c,t,oldval,xp,arm)['bpc'],'checkpoint_hash':digest(p)});progress((turn+1)*12)
 return freeze(p),{'initial_hash':ih,'final_hash':digest(p),'history':history,'selected_ids':chosenall,'shadow_steps':shadows,'actual_updates':36,'new_updates':24,'old_updates':12}

def main(output,technical_only=False):
 out=Path(output);start=time.monotonic();rep={'version':ID,'state':'running','runs':[],'brain_writes':0,'tool_calls':0,'eligible_for_gate_decision':False,'models':[],'plan':[{'name':n,'cap':cap} for n,cap in JOBS],'scope':'one seed technical smoke; experimental synthetic facts; previous exposed Brain val is retention diagnostic only; fresh synthetic final not used for selection; private weights, no Offload'}
 def save():
  rep['elapsed_seconds']=time.monotonic()-start;tmp=out.with_suffix('.tmp');tmp.write_text(json.dumps(rep,ensure_ascii=False,allow_nan=False),encoding='utf8');os.replace(tmp,out)
 def done(i,result):
  rep['runs'].append({'job':JOBS[i][0],**result});assert len(rep['runs'])==i+1;save();emit('LAB_PROGRESS',{'step':JOBS[i][1],'steps':JOBS[i][1],'overall_completed':i+1,'overall_planned':TOTAL,'overall_unit':'Deney'})
 try:
  tech=technical();rep['technical']=tech
  if technical_only:rep['state']='technical_only';save();return
  import mlx.core as mx
  if platform.system()!='Darwin' or platform.machine()!='arm64' or not mx.metal.is_available():raise RuntimeError('Apple Silicon MLX Metal gerekli.')
  mx.set_default_device(mx.gpu);m=load_start();rp,rc,rt,ra=m['real'];sp,sc,st,sa=m['role'];q,cc=transfer(sp,sc,st,rt,initialize);rw=world.roles();fs=world.facts();old,oldval=old_parts();assert len(old)==147;pack(old,rt);pack(oldval,rt);rep['counts']={'old_train':len(old),'old_val':len(oldval),**tech['role_counts'],'fresh_facts':len(fs)};models={};results={}
  for i,(name,cap) in enumerate(JOBS):
   emit('LAB_RUN',{'index':i+1,'total':TOTAL,'arm':name});emit('LAB_ELI5',{'text':{'preflight':'Eski gerçek ağırlıkları ve veri sınırlarını doğrular.','final':'Seçimler kilitlendi; yeni sınav biçimlerini ölçer.'}.get(name,'Bilgiyi yeni ifadeye veya yeni deneyime aktarmayı sınar.')})
   def progress(n):emit('LAB_PROGRESS',{'step':n,'steps':cap,'overall_completed':i,'overall_planned':TOTAL,'overall_unit':'Deney'})
   progress(0)
   if name=='preflight':
    p={k:mx.array(v) for k,v in rp.items()};a=inputs(mx,pack(world.pairs(rw['train'][:4]),rt));w=inputs(mx,pack([(r['wrong_q'],r['a']) for r in rw['train'][:4]],rt));l,g=grad(mx,p,a,rc,default_arm(prefix=True,weight=0.,hinge=.2),w);qq,ss=adam(p,g,state(p,mx),.0003,.1,mx);realize(mx,qq,ss);assert digest(qq)!=digest(p) and math.isfinite(float(l.item()));done(i,{'metal_gradient':True,'counts':rep['counts']})
   elif name.startswith('transfer_'):
    initial={'transfer_scratch':initialize(rc),'transfer_role':q,'transfer_real':rp}[name];p={k:mx.array(v) for k,v in initial.items()};bp,r=train_transfer(mx,p,rc,rt,rw,old,oldval,progress);models[name]=bp;results[name]=r;done(i,r)
   elif name.startswith('pioneer_'):
    bp,r=pioneer(mx,rp,rc,rt,fs,old,oldval,name.split('_')[1],progress);models[name]=bp;results[name]=r;done(i,r)
   else:
    # No adaptive choice from final, no winner promotion. Freeze hashes before final.
    rep['selection_lock']={k:digest(p) for k,p in models.items()};save();ra=default_arm(prefix=True,weight=0.,hinge=.2);pa=default_arm(weight=0.);res={}
    for k,p in models.items():
     pp={a:mx.array(v) for a,v in p.items()}
     if k.startswith('transfer_'):res[k]={'role':role_score(pp,rc,rt,rw['final'],mx,ra),'free_sample':exact(pp,rc,rt,world.pairs(rw['final'][:8]),mx,ra)}
     else:
      chosen=set(results[k]['selected_ids']);res[k]={'all':fact_score(pp,rc,rt,fs,'final',mx,pa),'selected':fact_score(pp,rc,rt,[r for r in fs if r['id'] in chosen],'final',mx,pa),'unselected':fact_score(pp,rc,rt,[r for r in fs if r['id'] not in chosen],'final',mx,pa)}
    res['fact_initial']=fact_score({k:mx.array(v) for k,v in rp.items()},rc,rt,fs,'final',mx,pa);rep['final']=res;rep['state']='complete';done(i,{'locked':True,'candidate_count':len(models)})
 except BaseException:
  rep['state']='error';rep['error']=traceback.format_exc();save();raise
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('mode',nargs='?',default='fresh');ap.add_argument('--steps',type=int,default=STEPS);ap.add_argument('--output',required=True);ap.add_argument('--technical',action='store_true');a=ap.parse_args();assert a.steps==STEPS;main(a.output,a.technical)
