import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import argparse, hashlib, json, math, platform, sys, tempfile, time, traceback
from pathlib import Path
import numpy as np
from learner import *
from world import *
ROOT=Path(__file__).resolve().parent
ID='orman-ilk-ogrenici';NAME='Orman — İlk Öğrenicinin Sağlaması';WORLDS=1024;HORIZONS=(100,250,500,1000);STEPS=WORLDS//len(HORIZONS)*sum(HORIZONS)
# Independent world is the unit. Fixed analysis plan, no outcome-driven stopping.
PAIRS=[('integrated','majority'),('integrated','no_provenance'),('integrated','no_recency'),('integrated','reset'),('integrated','latest'),('integrated','flat')]
def emit(tag,d):print(tag+' '+json.dumps(d,ensure_ascii=False,allow_nan=False),flush=True)
def save(path,out):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);fd,tmp=tempfile.mkstemp(dir=path.parent,prefix='.report-')
    try:
      with os.fdopen(fd,'w',encoding='utf8') as f:json.dump(out,f,ensure_ascii=False,allow_nan=False,separators=(',',':'));f.flush();os.fsync(f.fileno())
      os.replace(tmp,path)
    finally:
      if os.path.exists(tmp):os.unlink(tmp)
def checks():
    # Hand-authored independent expectations; no generator imports used for labels here.
    m=Lexicon('integrated')
    for i in range(2):
      m.observe(Observation(str(i),'v','x','on',3));m.observe(Observation('y'+str(i),'v','y','on',5))
    expected=[('x v',None,('on',(3,))),('x ve y v',None,('on',(3,5))),('x hariç hepsi v',None,('on',(0,1,2,4,5,6,7))),('onu v','y',('on',(5,))),('sakın x v',None,NONE),('durum y',None,NONE),('z v',None,ASK),('onu v',None,ASK)]
    for t,c,g in expected:assert m.predict(t,c)==g,(t,c,g,m.predict(t,c))
    for _ in range(20):m.observe(Observation('bad','v','x','off',0))
    assert m.n_used==5 and m.predict('x v')==('on',(3,))
    for i in range(8):m.observe(Observation('new'+str(i),'v','x','off',0))
    assert m.predict('x v')==('off',(0,))
    return {'manual_oracle_cases':len(expected),'duplicate_source':True,'repair':True}
def validate(row):
    assert set(row['scores'])==set(ARMS)
    n=row['sessions'];assert row['training_observations']==4*n
    assert all(row['received'][a]==4*n for a in ARMS if a!='no_data') and row['received']['no_data']==0
    for a,c in row['counts'].items():
      assert all(h[1]==n*(2 if k=='safety' else 1) for k,h in c.items())
      assert all(0<=h[0]<=h[1] and 0<=h[2]<=h[1] and 0<=h[3]<=h[2] for h in c.values())
      ks=('atomic','composition','exclude','context','retention','changed');assert abs(row['scores'][a]-sum(c[k][0] for k in ks)/(6*n))<1e-12
    assert row['scores']['no_data']==0
    assert all(row['counts'][a]['safety'][0]==2*n and row['counts'][a]['unknown'][0]==n for a in ARMS if a!='flat')
def describe(rows):
    assert len({r['seed'] for r in rows})==len(rows)
    return {'n':len(rows),'means':{a:float(np.mean([r['scores'][a] for r in rows])) for a in ARMS},'by_kind':{a:{k:{'correct':sum(r['counts'][a][k][0] for r in rows),'total':sum(r['counts'][a][k][1] for r in rows),'answered':sum(r['counts'][a][k][2] for r in rows),'wrong_action':sum(r['counts'][a][k][3] for r in rows)} for k in rows[0]['counts'][a]} for a in ARMS},'by_phase':{a:{k:{'correct':sum(r['phases'][a][k][0] for r in rows),'total':sum(r['phases'][a][k][1] for r in rows)} for k in rows[0]['phases'][a]} for a in ARMS}}
def stats(stages,quick=False):
    if len(stages)!=len(REGIMES) or any(s['status']!='complete' for s in stages):return []
    n=sum(len(s['worlds']) for s in stages);B=1000 if quick else 10000;out=[]
    # Stratified independent-world bootstrap: family-wise Bonferroni intervals.
    for j,(a,b) in enumerate(PAIRS):
      blocks=[np.asarray([r['scores'][a]-r['scores'][b] for r in s['worlds'] if r['sessions']==h],float) for s in stages for h in sorted({r['sessions'] for r in s['worlds']})];d=np.concatenate(blocks);rng=np.random.default_rng(877712+j);vals=[]
      for i in range(0,B,64):
        size=min(64,B-i);v=np.zeros(size)
        for block in blocks:v+=block[rng.integers(0,len(block),size=(size,len(block)))].sum(axis=1)/n
        vals.extend(v.tolist())
      lo,hi=np.quantile(vals,[.025/len(PAIRS),1-.025/len(PAIRS)]);decision='SUPERIOR' if lo>.03 else 'NON_SUPERIOR' if hi<.03 else 'INCONCLUSIVE'
      out.append({'a':a,'b':b,'n':n,'difference':float(d.mean()),'simultaneous_ci':[float(lo),float(hi)],'practical_margin':.03,'decision':'SMOKE_DESCRIPTIVE' if quick else decision,'bootstrap_reps':B})
    return out

def main(path,quick=False):
    start=time.monotonic();worlds=4 if quick else WORLDS;horizons=(20,24,28,32) if quick else HORIZONS;steps=worlds//len(horizons)*sum(horizons)
    out={'version':ID,'display_name':NAME,'state':'running','config':{'worlds_per_regime':worlds,'regimes':REGIMES,'horizons':horizons,'sessions_per_regime':steps,'deadline_seconds':None,'quick':quick,'python':sys.version,'numpy':np.__version__,'platform':platform.platform(),'source_hashes':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in ROOT.glob('*.py')},'primary_pairs':PAIRS,'formal_seed_formula':'9410000 + regime*100000 + world_index','smoke_seed_formula':'81000 + regime','score_definition':'exact simulated action-and-target set; six action probes per session; abstention on those probes earns zero; safety and unknown separate','comparison_unit':'independent world; balanced regime and horizon; six simultaneous bootstrap intervals','prior_report_sha256':'7e5940674de9c194402958a60d93e5739864c3f9bd954c3d18b5dc6bbfe6f4e3','prior_smoke_report_sha256':'6287c80fc1094cf03b0bb780fa1ae20f3b2929e7a2ea76f878218efc28c272e8'},'preflight':{},'runs':[],'stages':[]}
    def checkpoint():out['elapsed_seconds']=time.monotonic()-start;save(path,out)
    try:
      emit('LAB_ELI5',{'text':'Yerel smoke: bağımsız elle hesaplanmış örnekler, eşit öğretim akışı ve yeniden üretim.'});out['preflight']=checks();t=time.monotonic()
      for reg in range(len(REGIMES)):
        h=100 if quick else HORIZONS[reg%len(HORIZONS)];w=run_world(81000+reg,reg,sessions=h);validate(w);assert w==run_world(81000+reg,reg,sessions=h)
      out['preflight']['local_seconds']=time.monotonic()-t;out['preflight']['worlds']=8;out['preflight']['repeated_worlds']=8;out['preflight']['status']='pass';checkpoint()
      for reg,(label,*_) in enumerate(REGIMES):
        t=time.monotonic();s={'stage':reg,'label':label,'status':'running','worlds':[]};out['stages'].append(s);emit('LAB_RUN',{'index':reg+1,'total':len(REGIMES),'arm':label,'seed':9410000+reg*100000});emit('LAB_ELI5',{'text':label+': aynı öğretim akışıyla dokuz öğrenme kolu sınanıyor.'})
        done=0
        for i in range(worlds):
          sessions=horizons[i%len(horizons)];row=run_world(9410000+reg*100000+i,reg,sessions,trace=i<len(horizons));validate(row);s['worlds'].append(row);done+=sessions
          emit('LAB_PROGRESS',{'step':done,'steps':steps,'overall_completed':reg*steps+done,'overall_planned':steps*len(REGIMES),'worlds_completed':i+1,'worlds_planned':worlds,'diagnostic':True})
          if (i+1)%128==0:checkpoint()
        assert done==steps
        s['summary']=describe(s['worlds']);s['summary']['by_horizon']={str(h):describe([r for r in s['worlds'] if r['sessions']==h]) for h in horizons};s['status']='complete';s['elapsed_seconds']=time.monotonic()-t;out['runs'].append({'arm':label,'status':'complete','worlds':worlds,'summary':s['summary']});checkpoint()
      emit('LAB_ELI5',{'text':'Bağımsız dünya skorları ve çoklu karşılaştırma güven aralıkları hesaplanıyor.'});out['comparisons']=stats(out['stages'],quick);out['state']='complete'
    except KeyboardInterrupt:out['state']='interrupted';raise
    except BaseException:out['state']='error';out['error']=traceback.format_exc();raise
    finally:checkpoint()
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',nargs='?',default='fresh');p.add_argument('--steps',type=int,default=STEPS);p.add_argument('--output',required=True);p.add_argument('--quick',action='store_true');a=p.parse_args();assert a.steps==STEPS;main(a.output,a.quick)
