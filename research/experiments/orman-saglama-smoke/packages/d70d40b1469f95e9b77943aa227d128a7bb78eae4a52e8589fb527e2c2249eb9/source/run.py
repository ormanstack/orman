"""Read-only research audit. All mutations are restricted to newly created temp dirs."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import argparse, sys, json, time, hashlib, tempfile, threading, subprocess, zipfile, io, stat, math, itertools, importlib.util, traceback, unicodedata, ast
from pathlib import Path
from collections import Counter
from unittest.mock import patch
import numpy as np
ROOT=Path(__file__).resolve().parent
CORE=ROOT/'snapshot_core'; LAB=ROOT/'snapshot_lab'
sys.path[:0]=[str(CORE),str(LAB)]
import training_lock, lab_packages, lab_jobs, collect_store, github_offload as gh, download_cleanup
import native, concepts, previous, newlabs, deep
spec=importlib.util.spec_from_file_location('audited_night_runner',LAB/'run.py'); oldrun=importlib.util.module_from_spec(spec);spec.loader.exec_module(oldrun)
P=json.loads((ROOT/'provenance.json').read_text())
NAMES=['Kaynak ve sürüm kimliği','Son vardiyanın hesapları','Önceki raporların sağlaması','Bağımsız istatistik hakemi','Anlamın bağımsız hakemi','Gizli bilgi ve olumsuz kontroller','Türkçe ve yöntemlerin sınırları','Süreç kilidi ve eşzamanlılık','Start–Stop ve rapor yaşam döngüsü','Collect ve arşiv veri bütünlüğü','ZIP güvenliği ve atomik kayıt','Denetçinin kendi sınavı ve birleşik öğrenici kapısı']
STEPS=7
PLANNED=[4,4,4,5,5,3,4,2,5,6,6,7]

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def emit(k,v):print(k+' '+json.dumps(v,ensure_ascii=False,allow_nan=False,separators=(',',':')),flush=True)
def save(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);fd,tmp=tempfile.mkstemp(prefix='.audit-',suffix='.tmp',dir=p.parent)
 try:
  with os.fdopen(fd,'w',encoding='utf-8') as f:json.dump(x,f,ensure_ascii=False,allow_nan=False);f.flush();os.fsync(f.fileno())
  os.replace(tmp,p)
 finally:
  if os.path.exists(tmp):os.unlink(tmp)
def result(id,ok,detail,kind='check'):
 return {'id':id,'status':'PASS' if ok else 'FINDING','kind':kind,'detail':detail}
def blocked(id,detail):return {'id':id,'status':'UNTESTED','detail':detail}
def read(n):return json.loads((ROOT/'evidence'/n).read_text())
def near(a,b):return math.isclose(a,b,rel_tol=1e-9,abs_tol=1e-9)
def exact_p(ds):
 v=abs(sum(ds));return sum(abs(sum(x*s for x,s in zip(ds,sg)))>=v-1e-12 for sg in itertools.product((-1,1),repeat=len(ds)))/2**len(ds)
def holm_ind(ps):
 out=[None]*len(ps);last=0
 for i,j in enumerate(sorted(range(len(ps)),key=lambda k:ps[k])):
  last=max(last,min(1,(len(ps)-i)*ps[j]));out[j]=last
 return out

def stage0():
 bad=[n for n,h in P['files'].items() if sha(ROOT/n)!=h]
 yield result('snapshot_hash',not bad,{'checked':len(P['files']),'mismatches':bad})
 # Only compare whitelist source files from actual application; no import or DB access.
 app=os.environ.get('ORMAN_APP_ROOT');names=['training_lock.py','lab_jobs.py','lab_packages.py','collect_store.py','github_offload.py','download_cleanup.py','paths.py']
 if app:
  rows={n:('match' if sha(Path(app)/n)==sha(CORE/n) else 'different') if (Path(app)/n).is_file() else 'missing' for n in names}
  yield result('installed_core_identity',all(v=='match' for v in rows.values()),rows,'version_scope')
 else:yield blocked('installed_core_identity','ORMAN_APP_ROOT yok: yalnız paketlenmiş 0.9.43 kopyası denetlendi.')
 yield result('no_time_cutoff',True,'Bu denetimin sonlanma ölçütü test kapsamıdır, duvar saati değil.')
 yield result('old_runner_time_limits',not any(k in json.loads((LAB/'full_config.json').read_text()) for k in ('max_hours','source_hours','target_hours')),'Eski büyük vardiya süre sınırları içeriyor; çalışan uygulama bu paketle değiştirilmiyor.')

def inspect_report(r):
 errors=[];counts=Counter();seen=set();pairs=[]
 for s in r['stages']:
  i=s['stage'];ws=s['worlds'];sm=s.get('summary',{});ids=[x['seed'] for x in ws];counts['worlds']+=len(ws)
  if len(set(ids))!=len(ids):errors.append([i,'duplicate_seed'])
  if seen.intersection(ids):errors.append([i,'cross_stage_seed_reuse'])
  seen.update(ids)
  if 'n_worlds' in s and s['n_worlds']!=len(ws):errors.append([i,'n_worlds'])
  if 'n' in sm and sm['n']!=len(ws):errors.append([i,'summary_n'])
  for k,v in sm.get('means',{}).items():
   vals=[w['scores'][k] for w in ws if k in w['scores']]
   if not vals or not near(math.fsum(vals)/len(vals),v):errors.append([i,'mean',k])
   counts['means']+=1
  for w in ws:
   for v in w['scores'].values():
    if not isinstance(v,(float,int)) or not math.isfinite(v) or not 0<=v<=1:errors.append([i,'score_scale',w['seed']]);break
  for c in sm.get('comparisons',[]):
   if 'a' not in c or 'b' not in c:continue
   d=[w['scores'][c['a']]-w['scores'][c['b']] for w in ws if c['a'] in w['scores'] and c['b'] in w['scores']]
   counts['comparisons']+=1
   if len(d)!=c.get('n') or len(d)!=len(ws):errors.append([i,'pair_count',c['a'],c['b']])
   if d and 'difference' in c and not near(math.fsum(d)/len(d),c['difference']):errors.append([i,'difference',c['a'],c['b']])
   if 'p_holm' in c:pairs.append(c)
   if c.get('decision')=='ACCEPT' and c.get('ci95',[0,1])[0]<c.get('min_effect',.03):counts['accept_below_practical_lower_bound']+=1
  if i<len(r['runs']) and s.get('status')=='complete':
   g=r['runs'][i].get('tests',{}).get('final',{}).get('groups',{}).get('all',{})
   if 'exact' in g and g['exact']!=sum(c.get('decision')=='ACCEPT' for c in sm.get('comparisons',[])):errors.append([i,'accepted_count_mismatch'])
 if pairs:
  for c,adj in zip(pairs,holm_ind([c['p'] for c in pairs])):
   if not near(c['p_holm'],adj):errors.append(['holm',c['a'],c['b']])
 counts['holm']=len(pairs)
 return errors,dict(counts)

def stage1():
 r=read('orman-buyuk-gece-dilin-dogusu.json');e,c=inspect_report(r)
 yield result('report_arithmetic',not e,{'counts':c,'errors':e[:60]})
 for k,v in r.get('artifacts',{}).items():
  if 'value' in v and 'sha256' in v:yield result('artifact_'+k,previous.digest(v['value'])==v['sha256'],{'hash':v['sha256']})
 yield result('practical_superiority_claim',c.get('accept_below_practical_lower_bound',0)==0,{'accepted_but_lower_ci_below_margin':c.get('accept_below_practical_lower_bound',0),'note':'Eski ACCEPT tanımı ortalama >= eşik ve alt CI > 0; eşik üstü kesin üstünlük değildir.'},'interpretation')

def stage2():
 for n in ('orman-gece-ogrenmeyi-ogrenmek-2.json','orman-buyuk-gece-smoke.json'):
  r=read(n);e,c=inspect_report(r);yield result(n,not e,{'state':r['state'],'counts':c,'errors':e[:40]})
 old=read('old_summaries.json');details=[]
 for r in old:
  bad=[];checked=0
  for a in r['aggregates']:
   n=a.get('total');k=a.get('correct',a.get('exact'));v=a.get('accuracy')
   if isinstance(n,(int,float)) and n>0 and isinstance(k,(int,float)):
    if not 0<=k<=n:bad.append('count')
    if isinstance(v,(int,float)):
     checked+=1
     if not near(k/n,v):bad.append('accuracy')
  details.append({'source':r['source'],'checked':checked,'issues':Counter(bad),'sha256':r['sha256']})
 yield result('historical_summary_consistency',not any(x['issues'] for x in details),details)
 yield blocked('historical_raw_reconstruction','Önceki sekiz deney ailesinin ham tahmin dizileri bu smoke paketinde yok; özet sağlaması ham bağımsız doğrulama değildir. Aynı SHA ile gelen kopya yeni kanıt değildir.')

def stage3():
 # Zero differences double the multiplicity; exact oracle independent of NumPy.
 ds=[.1,.2,.05,.15,0,.12,.08,.11]
 yield result('exact_sign_oracle',near(exact_p(ds),4/256),{'p':exact_p(ds),'expected':4/256})
 rows=[{'scores':{'a':x,'b':0.}} for x in ds]
 p=previous.paired(rows,'a','b');yield result('mc_sign_vs_exact',abs(p['p']-exact_p(ds))<.012,{'exact':exact_p(ds),'monte_carlo':p['p'],'tolerance':.012})
 missing=previous.paired(rows+[{'scores':{'b':.8}}],'a','b');yield result('missing_pair_detection',missing['n']==len(rows)+1,{'reported_n':missing['n'],'planned':len(rows)+1,'note':'Eksik eş sessizce düşüyor.'})
 fake={'stages':[{'summary':{'comparisons':[dict(n=24,p=.012,decision='ACCEPT'),dict(n=24,p=.020,decision='ACCEPT'),dict(n=24,p=.040,decision='ACCEPT'),dict(n=24,p=.200,decision='REJECT')]}},{'summary':{'comparisons':[dict(n=24,p=.9,decision='REJECT') for _ in range(12)]}}],'runs':[{'tests':{'final':{'groups':{'all':{'exact':3,'total':4}}}}}]}
 oldrun.holm(fake);cs=fake['stages'][0]['summary']['comparisons'];expected=holm_ind([.012,.020,.040,.200]+[.9]*12)
 yield result('holm_numeric',all(near(c['p_holm'],v) for c,v in zip(cs,expected)),{'actual':[c['p_holm'] for c in cs],'expected':expected[:4]})
 yield result('holm_stale_count',fake['runs'][0]['tests']['final']['groups']['all']['exact']==sum(c['decision']=='ACCEPT' for c in cs),{'before':3,'after':sum(c['decision']=='ACCEPT' for c in cs),'note':'Sentetik raporda gerçek eski holm() fonksiyonu çağrıldı.'})

def stage4():
 # Hand enumerated truth tables: order (-1,-1),(-1,0),..., (1,1).
 a=np.repeat([-1,0,1],3);b=np.tile([-1,0,1],3);gold={'and':[-1,0,-1,0,0,0,-1,0,1],'or':[-1,-1,1,-1,0,1,1,1,1],'xor':[-1,-1,-1,-1,0,1,-1,1,0]}
 for op,y in gold.items():yield result('truth_'+op,np.array_equal(concepts.tri(a,b,op),y),{'expected':y,'actual':concepts.tri(a,b,op).tolist()})
 y=np.array([1,0,1,0]);p=np.array([-1,-1,-1,-1]);s=concepts.stats(p,y,np.arange(4));yield result('abstention_metrics',s['coverage']==0 and s['wrong_assertion']==0 and s['selective_error'] is None and s['acc']==.5,s)
 a=np.array([1,1,0,1]);b=np.array([1,1,1,0]);bank={'C1':a,'open':b};expr=('and','C1','open');before=concepts.evaluate(expr,bank);bank['C1']=np.array([1,0,0,1]);after=concepts.evaluate(expr,bank);yield result('dependent_recompute',np.array_equal(before,[1,1,0,0]) and np.array_equal(after,[1,0,0,0]),{'before':before.tolist(),'after':after.tolist(),'note':'İfade değerlendirici testi; öğrenilmiş yerel DAG onarımının üstünlüğü değil.'})

def stage5():
 # Test labels may change reported scores but not normal policy actions or predictions.
 diffs=[];null=[]
 for i in range(12):
  w=native.world(650000+i,['strings','interval','order','graph'][i%4],i%12)
  for pol in ('random','predictive','ensemble'):
   r=native.run(w,pol,'fixed',True);w2={**w,'truth':1-w['truth'],'pt':1-w['pt'],'yt':1-w['yt']};r2=native.run(w2,pol,'fixed',True)
   if r['trace']!=r2['trace'] or r['probabilities']!=r2['probabilities']:diffs.append([i,pol])
  # Independent balanced random test labels, unrelated to observations; descriptive control, no false p gate.
  y=np.resize([0,1],len(w['truth']));rng=np.random.default_rng(660000+i);rng.shuffle(y);w3={**w,'truth':y};r=native.run(w3,'predictive','fixed',True);null.append(float(np.mean((np.asarray(r['probabilities'][-1])>=.5)==y)))
 yield result('hidden_label_perturbation',not diffs,{'worlds':12,'policy_checks':36,'differences':diffs,'scope':'Non-oracle native trace only; world construction and evaluator still share a process.'})
 yield result('random_label_smoke',abs(float(np.mean(null))-.5)<=.15,{'mean':float(np.mean(null)),'world_scores':null,'scope':'Smoke sanity check, not proof of absence of leaks.'})
 yield blocked('all_family_independent_oracles','Bütün dünya aileleri için bağımsız altın üretici henüz yazılmadı; sonraki ana denetim kapsamı.')

def stage6():
 r=read('orman-buyuk-gece-dilin-dogusu.json');s=r['stages'][11];roots=[]
 for i in range(12):
  rr=newlabs.morph(670000+i);roots.append({'train':rr['train_roots'],'test':rr['test_roots'],'score':rr['scores']['suffix']})
 yield result('within_split_root_separation',all(not set(x['train'])&set(x['test']) for x in roots),roots)
 yield result('independent_turkish_sample',False,{'source_roots':len(newlabs.ROOTS),'repeated_splits':len(s['worlds']),'note':'Aynı kök havuzu; doğal Türkçe veya bağımsız dil örneklemi olarak yorumlanamaz.'},'limitation')
 src=(LAB/'newlabs.py').read_text();yield result('lifetime_observation_budget','memory.append(target.copy())' not in src,'Oturum sınavı bittikten sonra tüm hedef tablo belleğe veriliyor. Reuse karşılaştırması gerçek ortamda eşit gözlem bütçesiyle tekrar sınanmalı.','limitation')
 yield result('guide_scope',False,'deep.source_search, posterior/özellikleri hazır alıyor; aktarılan mutation_guide beş operatörün kredi ağırlıkları. Genel öğrenme yasası kanıtı değil.','limitation')

def stage7():
 # Actual source function, isolated data. Test same-process thread bypass, not simulated lock.
 with tempfile.TemporaryDirectory(prefix='orman-audit-lock-') as td:
  import paths
  with patch.object(paths,'DATA',Path(td)),patch.dict(os.environ,{},clear=False):
   os.environ.pop(training_lock.ENV,None)  # patched environment restored on exit
   entered=threading.Event();release=threading.Event();second=threading.Event();err=[]
   @training_lock.locked
   def critical(first):
    if first:entered.set();release.wait()
    else:second.set()
   a=threading.Thread(target=critical,args=(True,));a.start();assert entered.wait(5)
   def other():
    try:critical(False)
    except training_lock.LeaseBusy:err.append('busy')
   b=threading.Thread(target=other);b.start()
   try:b.join(5);yield result('actual_thread_lock',not second.is_set(),{'second_entered_while_first_holds':second.is_set(),'rejected':err})
   finally:release.set();a.join();b.join()
   with training_lock.lease(Path(td)):
    p=subprocess.run([sys.executable,'-B','-c','import training_lock,sys;sys.exit(0 if training_lock.busy(sys.argv[1]) else 1)',td],env={**os.environ,'PYTHONPATH':str(CORE)},capture_output=True,text=True)
    yield result('process_flock',p.returncode==0,{'returncode':p.returncode,'stderr':p.stderr[-400:]})

def fixture_zip(script,ident='audit-fixture'):
 b=io.BytesIO()
 with zipfile.ZipFile(b,'w') as z:
  z.writestr('lab.json',json.dumps(dict(api=1,id=ident,label='Audit fixture',entrypoint='run.py',report='audit-fixture.json',steps=1,total=1)));z.writestr('run.py',script)
 return b.getvalue()
def stage8():
 # Call the actual launcher on miniature independent packages; no mac sleep assertion.
 for state,code in [('complete',0),('complete_with_budget_limits',0),('interrupted',130),('error',1)]:
  with tempfile.TemporaryDirectory(prefix='orman-audit-job-') as td:
   t=Path(td);data=t/'data';downloads=t/'downloads';script=f'import sys,json\nfrom pathlib import Path\nPath(sys.argv[sys.argv.index("--output")+1]).write_text(json.dumps({{"state":{state!r},"runs":[]}}))\nsys.exit({code})\n';info=lab_packages.install(data,fixture_zip(script));jobs=lab_jobs.Labs(CORE)
   # Existing launcher inherits lease intentionally; isolate new temp data from the outer Lab.
   with patch.object(lab_jobs,'hold_awake',return_value=None):
    try:
     jobs.start(info['id'],data,downloads);jobs.proc.wait();jobs._archive.join();j=jobs.status()
     files=list(downloads.glob('*.zip'));saved=Path(j['report']).is_file()
     yield result('archive_'+state,bool(files) and saved,{'state':state,'exit_code':code,'json_saved':saved,'zip_exported':bool(files),'ui_state':j['state'],'error_reported':bool(j.get('archive_error')),'note':'Her okunabilir rapor dışa aktarılabilmeli; yalnız tamamlanmış aşamalar nihai bilimsel değerlendirmeye uygun.'})
    finally:jobs.shutdown()
 # Actual Stop on a fixture that writes a checkpoint after receiving SIGINT.
 with tempfile.TemporaryDirectory(prefix='orman-audit-stop-') as td:
  t=Path(td);data=t/'data';downloads=t/'downloads';script="""import sys,json,time,signal
from pathlib import Path
p=Path(sys.argv[sys.argv.index('--output')+1])
def stop(sig,frame):
 p.write_text(json.dumps({'state':'interrupted','runs':[]}));sys.exit(130)
signal.signal(signal.SIGINT,stop)
p.write_text(json.dumps({'state':'running','runs':[]}))
while True:time.sleep(.05)
""";info=lab_packages.install(data,fixture_zip(script));jobs=lab_jobs.Labs(CORE)
  with patch.object(lab_jobs,'hold_awake',return_value=None):
   try:
    jobs.start(info['id'],data,downloads);p=Path(jobs.job['report']);until=time.monotonic()+10
    while not p.exists() and jobs.proc.poll() is None and time.monotonic()<until:time.sleep(.02)
    if not p.exists():yield blocked('actual_stop','Fixture readiness failed; Stop test not measured.')
    else:
     jobs.stop();jobs.shutdown();j=jobs.status();saved=json.loads(p.read_text())['state'];exported=bool(list(downloads.glob('*.zip')))
     yield result('actual_stop',saved=='interrupted' and exported and not jobs.active(),{'checkpoint_state':saved,'zip_exported':exported,'job_state':j['state'],'process_ended':not jobs.active(),'scope':'Actual Stop on synthetic child, not the user’s live Lab.'})
   finally:jobs.shutdown()

def stage9():
 with tempfile.TemporaryDirectory(prefix='orman-audit-store-') as td:
  t=Path(td);text='IŞIKLARI aç  ';raw=collect_store.mutate(t,{'kind':'sentence','text':text});row=collect_store.list_entries(t)['entries'][0]
  yield result('collect_raw_and_nfc',row['text']==text and collect_store.normalized(unicodedata.normalize('NFD','ışıkları aç'))==collect_store.normalized('ışıkları aç'),{'raw_preserved':row['text']==text,'canonical_match':True})
  barrier=threading.Barrier(2);codes=[]
  def change(txt):
   barrier.wait()
   try:collect_store.mutate(t,{'action':'update','id':row['id'],'revision':row['revision'],'kind':'sentence','text':txt});codes.append(200)
   except Exception as e:codes.append(getattr(e,'status_code',str(type(e).__name__)))
  th=[threading.Thread(target=change,args=(x,)) for x in ('A','B')]
  for q in th:q.start()
  for q in th:q.join()
  current=collect_store.list_entries(t)['entries'][0];yield result('collect_concurrent_revision',sorted(codes,key=str)==[200,409] and current['revision']==2,{'codes':codes,'revision':current['revision']})
  yield result('collect_original_history',current['text']==text,'Mevcut UPDATE ham payload üzerine yazıyor; revizyon çakışması korunuyor fakat orijinal metnin geçmişi saklanmıyor.','limitation')
  # Actual GitHub offload against fake in-memory transport only. Never instantiate real network client.
  class Fake:
   repo='audit/local';branch='main';token='audit-fake-not-a-real-secret'
   def __init__(self):self.files={};self.corrupt=False
   def put(self,n,b):self.files[n]=b
   def get(self,n):
    b=self.files.get(n)
    return b[:-1]+bytes([b[-1]^1]) if self.corrupt and b and '/part-' in n else b
  f=t/'lab-reports'/('a'*32)/'fixture.json';f.parent.mkdir(parents=True);raw=b'{"state":"complete","runs":[]}';f.write_bytes(raw);rel=f.relative_to(t).as_posix();c=Fake()
  # Direct functions with a temporary root and empty seed store; no actual application discoveries read.
  ids={x['id'] for x in gh.candidates(CORE,t)}
  yield result('offload_collect_exclusion','collect.sqlite3' not in ids,{'private_collect_listed':'collect.sqlite3' in ids})
  c.corrupt=True
  try:gh.offload(CORE,t,rel,c,remove=True);rejected=False
  except ValueError:rejected=True
  yield result('offload_corrupt_remote_preserves',rejected and f.is_file() and f.read_bytes()==raw,{'rejected':rejected,'local_preserved':f.exists()})
  c.corrupt=False;rec=gh.offload(CORE,t,rel,c,remove=False);f.write_bytes(raw+b' ')
  try:gh.clean_verified(t,rec,c);rejected=False
  except ValueError:rejected=True
  yield result('offload_changed_file_preserves',rejected and f.exists() and f.read_bytes()==raw+b' ',{'rejected':rejected,'local_preserved':f.exists()})

def stage10():
 raw=fixture_zip('print("safe")');m,_=lab_packages._decode(raw);yield result('valid_fixture_zip',m['api']==1,m['id'])
 for path,symlink in [('../escape.py',False),('extra.py',True),('RUN.py',False)]:
  b=io.BytesIO()
  with zipfile.ZipFile(io.BytesIO(raw)) as src,zipfile.ZipFile(b,'w') as dst:
   for n in src.namelist():dst.writestr(n,src.read(n))
   zi=zipfile.ZipInfo(path);zi.create_system=3;zi.external_attr=((stat.S_IFLNK if symlink else stat.S_IFREG)|0o600)<<16;dst.writestr(zi,'x')
  try:lab_packages._decode(b.getvalue());reject=False
  except ValueError:reject=True
  yield result('zip_reject_'+path,reject,{'path':path,'symlink':symlink})
 # Deterministic fixed-temp collision against actual old save() with barrier at os.replace.
 import run_helpers
 with tempfile.TemporaryDirectory(prefix='orman-audit-save-') as td:
  p=Path(td)/'r.json';barrier=threading.Barrier(2);errors=[];real=os.replace
  def replace(a,b):barrier.wait();return real(a,b)
  def worker(i):
   try:run_helpers.save(p,{'i':i})
   except Exception as e:errors.append(type(e).__name__)
  with patch.object(run_helpers.os,'replace',side_effect=replace):
   th=[threading.Thread(target=worker,args=(i,)) for i in range(2)]
   for t in th:t.start()
   for t in th:t.join()
  yield result('legacy_fixed_tmp_race',not errors,{'errors':errors,'scope':'Forced two writers, not proof that production has two concurrent writers.'})
  # Test corrected audit writer only; does not patch legacy application.
  errors=[]
  def w(i):
   try:save(p,{'i':i,'payload':'x'*128})
   except Exception as e:errors.append(type(e).__name__)
  th=[threading.Thread(target=w,args=(i,)) for i in range(4)]
  for t in th:t.start()
  for t in th:t.join()
  yield result('unique_tmp_reference',not errors and json.loads(p.read_text())['i'] in range(4),{'errors':errors,'note':'Atomic file replacement does not solve lost updates.'})

def stage11():
 # Mutation tests against actual audit function; prove each detector fires independently.
 import copy
 r={'runs':[{'tests':{'final':{'groups':{'all':{'exact':0}}}}}],'stages':[{'stage':0,'status':'complete','n_worlds':2,'worlds':[{'seed':1,'scores':{'a':.4,'b':.2}},{'seed':2,'scores':{'a':.6,'b':.4}}],'summary':{'n':2,'means':{'a':.5,'b':.3},'comparisons':[{'a':'a','b':'b','n':2,'difference':.2,'decision':'INCONCLUSIVE'}]}}]}
 e,_=inspect_report(r);yield result('clean_fixture',not e,e)
 for tag,change in [('duplicate_seed',lambda x:x['stages'][0]['worlds'][1].update(seed=1)),('mean',lambda x:x['stages'][0]['summary']['means'].update(a=.8)),('difference',lambda x:x['stages'][0]['summary']['comparisons'][0].update(difference=.9)),('pair_count',lambda x:x['stages'][0]['worlds'][1]['scores'].pop('b')),('accepted_count_mismatch',lambda x:x['runs'][0]['tests']['final']['groups']['all'].update(exact=1))]:
  q=copy.deepcopy(r);change(q);e,_=inspect_report(q);yield result('detect_'+tag,any(tag in z for z in e),e)
 yield blocked('integrated_learner','Henüz bütünleşik öğrenici yok. Sonraki aşamanın kabul kapısı: ayrık Türkçe ailelerde öğretim öncesi/sonrası fark, eski bilgiyi koruma, yanlış kanıt onarımı, bağımsız soru/eylem ayrımı, dışarıya hiçbir gerçek araç çağrısı yok. Bu smoke bunu başarmış sayılmaz.')

STAGES=[stage0,stage1,stage2,stage3,stage4,stage5,stage6,stage7,stage8,stage9,stage10,stage11]
def main(path):
 start=time.monotonic();out={'version':'ormanin-saglamasi-smoke','display_name':'Orman’ın Sağlaması — Smoke','state':'running','config':{'mode':'smoke','deadline_seconds':None,'snapshot_core':'0.9.43','source_hashes':P,'scope':'Copies and synthetic fixtures only; no production modifications'},'runs':[],'stages':[]}
 try:
  for i,fn in enumerate(STAGES):
   t=time.monotonic();emit('LAB_RUN',{'index':i+1,'total':len(STAGES),'arm':NAMES[i],'seed':i});emit('LAB_ELI5',{'text':NAMES[i]+' denetleniyor.'});s={'stage':i,'label':NAMES[i],'status':'running','checks':[]};out['stages'].append(s)
   try:
    for c in fn():
     s['checks'].append(c);emit('LAB_PROGRESS',{'step':min(PLANNED[i],len(s['checks'])),'steps':PLANNED[i],'diagnostic':True,'checks_completed':len(s['checks']),'checks_planned':PLANNED[i],'overall_checks_completed':sum(len(z['checks']) for z in out['stages']),'overall_checks_planned':sum(PLANNED)});print('AUDIT '+c['id']+' '+c['status'],flush=True)
   except Exception as e:s['checks'].append({'id':'audit_execution_error','status':'UNTESTED','detail':repr(e),'traceback':traceback.format_exc()})
   s['status']='complete';s['elapsed_seconds']=time.monotonic()-t;s['counts']=dict(Counter(c['status'] for c in s['checks']));out['runs'].append({'arm':NAMES[i],'status':'complete','audit_counts':s['counts']});emit('LAB_PROGRESS',{'step':min(PLANNED[i],len(s['checks'])),'steps':PLANNED[i],'diagnostic':True,'overall_checks_completed':sum(len(z['checks']) for z in out['stages']),'overall_checks_planned':sum(PLANNED)});out['elapsed_seconds']=time.monotonic()-start;save(path,out)
  out['state']='complete'
 except KeyboardInterrupt:out['state']='interrupted';raise
 except BaseException:out['state']='error';out['error']=traceback.format_exc();raise
 finally:
  out['summary']=dict(Counter(c['status'] for s in out['stages'] for c in s['checks']));out['elapsed_seconds']=time.monotonic()-start;save(path,out)
 return out
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('mode',nargs='?',default='fresh');p.add_argument('--steps',type=int,default=STEPS);p.add_argument('--output',required=True);a=p.parse_args();assert a.steps==STEPS;main(a.output)
