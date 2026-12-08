from common import *
from common import features as raw_features
ARMS={'raw':'Düz Temsil','exact':'Sözcük Bağı','prefix':'Uç Parçalar','ordered':'Yönlü Bağ'}
BUDGETS=(5,20,50);SEEDS=(11,23,37,53);STEPS=300;BATCH=6
LABELS=('Çıkarılamaz','Çıkarılabilir')
LIMIT='Aynı MLP, aynı başlangıç ağırlıkları, aynı mini-batch sırası ve aynı örnekler. Yalnız girdi özellikleri değişir; hepsi 768 boyutlu hash uzayına yazılır, çakışmalar olabilir. Sözcük Bağı tam dizi eşleşmeleri; Uç Parçalar genel ön/son karakter dizileri ve ortak ön ek uzunluğu (dilbilgisel kök/ek ayrıştırıcısı değildir); Yönlü Bağ bunlara sözcüklerin karşılıklı sıralanma özelliklerini ekler. Hazır ilişki, rol, doğru cevap, kök veya ek etiketi girdi değildir. Yönlü Bağ daha fazla özellik içerir; hesap maliyeti tam eşit değildir. Eski sınav artık regresyon, yeni uydurma kök ve anlatımlar ayrı taze panel; bu bir bağımsız insan değerlendirmesi değildir. İki seçenekli çıkarım, tersi desteklenmiyor demektir; gerçek dünya yanlışlığı değil. Collect/Brain yok.'
def tokens(s):return re.findall(r'\w+',s.replace('İ','i').replace('I','ı').lower())
def prefix(a,b):
 n=0
 for x,y in zip(a,b):
  if x!=y:break
  n+=1
 return n
@lru_cache(maxsize=100000)
def feat(arm,c,q):
 x=raw_features(c,q).copy()
 if arm=='raw':return x
 ct,qt=tokens(c),tokens(q);matches=[]
 def put(k,v):
  j,sign=slot('bind:'+k);x[j]+=sign*v
 for i,a in enumerate(qt):
  for j,b in enumerate(ct):
   n=prefix(a,b);ex=a==b;shared=n>=2 and n/min(len(a),len(b))>=.67
   if ex or (arm in ('prefix','ordered') and shared):
    weight=1. if ex else .65
    put(f'm:{i}:{j}',weight);put(f'qr:{i}:{j-len(ct)}',weight);put(f'cr:{i-len(qt)}:{j}',weight)
    matches.append((i,j,weight))
    if arm in ('prefix','ordered'):
     # Difference fragments are unlabelled character strings, not morphological analyses.
     put(f'end:{i}:{b[n:]}:{a[n:]}',weight)
     put(f'len:{i}:{min(len(b)-n,5)}:{min(len(a)-n,5)}',weight)
 if arm=='ordered':
  for i,j,v in matches:
   for k,l,u in matches:
    if i<k and j!=l:
     put(f'dir:{i}:{k}:{int(j<l)}',v*u)
     put(f'dist:{i-len(qt)}:{k-len(qt)}:{int(j<l)}:{min(abs(j-l),5)}',v*u)
 return x/max(float(np.linalg.norm(x)),1.)*4

def pack_arm(arm,rows):return (np.stack([feat(arm,r['context'],r['question']) for r in rows]),np.array([r['label'] for r in rows],np.float32),rows)
def run(output,seeds=SEEDS,budgets=BUDGETS,steps=STEPS):
 start=time.monotonic();total=len(seeds)*len(budgets)*len(ARMS);idx=examples=0
 report={'state':'running','display_name':'Yaşayan Türkçe · Anlamın Temsili','version':'living-representation-1','config':{'seeds':seeds,'budgets':budgets,'arms':ARMS,'planned_runs':total,'steps':steps,'batch':BATCH,'families':w.FAMILIES,'parameters':D*H+2*H+1,'limitations':LIMIT},'runs':[]};save(output,report);pending=[]
 try:
  for seed in seeds:
   full=w.train_pairs(seed);base=initial(seed);bh=digest(base)
   for budget in budgets:
    pairs=[f[:budget] for f in full];rows=[x for f in pairs for pair in f for x in pair];devrows=w.development(pairs);lookup={r['id']:i for i,r in enumerate(rows)}
    # precomputed identical training schedule for every representation
    cyc=Cycle(list(range(len(rows))),rng(seed,budget,101));schedule=np.array([cyc.take(BATCH) for _ in range(steps)]);sh=hashlib.sha256(schedule.tobytes()).hexdigest()
    for arm,name in ARMS.items():
     idx+=1;emit('LAB_RUN',index=idx,total=total,arm=name,seed=seed,budget=budget);p=[a.copy() for a in base];train=pack_arm(arm,rows);dev=pack_arm(arm,devrows);checkpoints=[];live(p,dev,idx,0,budget)
     for step,ind in enumerate(schedule,1):
      loss=update(p,train[0][ind],train[1][ind]);examples+=BATCH
      if step%10==0 or step==steps:emit('LAB_PROGRESS',step=step,steps=steps,loss=loss)
      if step%50==0 or step==steps:live(p,dev,idx,step,budget);checkpoints.append({'step':step,'development':evaluate(p,dev)[0]})
     assert digest(base)==bh
     rec={'status':'complete','arm':name,'method_id':arm,'seed':seed,'budget_per_family':budget,'parameters':sum(x.size for x in p),'initial_hash':bh,'final_hash':digest(p),'schedule_hash':sh,'budget':{'actual_examples':steps*BATCH,'unique_available':len(rows),'unique_seen':len(set(schedule.ravel().tolist()))},'development':checkpoints,'train':evaluate(p,train)[0]};report['runs'].append(rec);pending.append((rec,p));report['actual_examples_completed']=examples;save(output,report);emit('LAB_SAVED')
  panels={'regression_near':w.regression_audit(),'regression_novel':w.regression_audit(True),'fresh':w.fresh_audit(),'fresh_reverse':w.fresh_audit(True)}
  packs={(a,k):pack_arm(a,v) for a in ARMS for k,v in panels.items()}
  for rec,p in pending:
   arm=rec['method_id'];rec['audit']={};preds={}
   for k,rows in panels.items():
    a,g,pr=evaluate(p,packs[arm,k]);rec['audit'][k]=a;preds[k]=g;rec['audit'][k+'_rows']=[dict(id=x['id'],expected=int(x['label']),actual=int(y)) for x,y in zip(rows,pr)]
   g=preds['fresh'].reshape(-1,2);h=preds['fresh_reverse'].reshape(-1,2);rec['audit']['counterfactual_all_four']={'exact':int((g.all(1)&h.all(1)).sum()),'total':len(g)}
   rec['final']={'groups':{**rec['audit']['fresh'],'Eski yeni kök sınavı':rec['audit']['regression_novel']['Tümü'],'Dört yön birlikte':rec['audit']['counterfactual_all_four']}}
  summary={}
  for b in budgets:
   summary[str(b)]={}
   for arm in ARMS:
    rr=[x for x in report['runs'] if x['budget_per_family']==b and x['method_id']==arm]
    def frac(k,g=None):
     a=[x['audit'][k][g] if g else x['audit'][k] for x in rr];return sum(x['exact'] for x in a)/sum(x['total'] for x in a)
    summary[str(b)][arm]={k:frac(k,'Tümü') for k in panels};summary[str(b)][arm]['fresh_pair']=frac('fresh','Çift birlikte doğru');summary[str(b)][arm]['counterfactual_all_four']=frac('counterfactual_all_four')
  report.update(state='complete',completed_runs=total,failed_runs=0,seconds=time.monotonic()-start,actual_examples_completed=examples,summary=summary,audit_questions=panels);save(output,report);emit('LAB_SAVED');return report
 except Exception as ex:
  report.update(state='error',error=str(ex),traceback=traceback.format_exc(),completed_runs=len(report['runs']),seconds=time.monotonic()-start,actual_examples_completed=examples);save(output,report);emit('LAB_SAVED');raise
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('model',nargs='?',default='fresh');p.add_argument('--steps',type=int,default=STEPS);p.add_argument('--output',required=True);a=p.parse_args();assert a.steps==STEPS;run(a.output)
