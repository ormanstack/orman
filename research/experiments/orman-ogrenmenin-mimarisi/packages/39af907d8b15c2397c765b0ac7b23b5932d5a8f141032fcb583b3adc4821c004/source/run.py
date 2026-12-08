import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import argparse,itertools,time,json,hashlib,base64,zlib,sys
import numpy as np
from run_helpers import emit,save
import command_world as cmd
import source_world as src
import fast_world as fast
STEPS=6
COMMAND_SCENARIOS=['clean','noisy','persistent','outside']; SOURCE_SCENARIOS=['independent','copy','misleading','drift']; FAST_SCENARIOS=list(itertools.product([32,64,128],[0.,.5,.85],[0.,.2],['same','changed']))
PLAN=[('Anlam ve aktarım',cmd,range(71000,71128),COMMAND_SCENARIOS),('Kaynağın güveni',src,range(72000,72096),SOURCE_SCENARIOS),('Hızlı öğrenme',fast,range(73000,73024),FAST_SCENARIOS)]
TOTAL=sum(len(seeds)*len(scenarios) for _,_,seeds,scenarios in PLAN)
LIMITS=[
 'Üç ayrı deney ailesi; Anlam ve aktarım içindeki A→B gerçek zincir, diğer aileler bağımsızdır. Yapay semboller, açıkça verilen komut biçimi, üç cihaz ve üç eylem, ternary state, aday fonksiyonlar. Rol etiketi ve eşleştirmeler verilmez; geçersiz komut yanıtı ayrı etiket olarak verilmiştir. Doğal Türkçe kanıtı değil.',
 'Anlam: 4 yöntem 48 ücretli destek gözlemi. Bank 4 hazır dönüşüm, flex 27 ternary fonksiyon; model fonksiyonları bağımsız varsayar. 4 rastgele ayrık komut çifti hiç destek almaz; kalan çiftlerde ayrık durumlar. 44 ayrı gürültülü audit gözlemi yalnız tanı ve güven kapısı için; her yönteme aynı audit bütçesi, eğitim ve soru seçimi kullanmaz. Eşikler .9, audit düşük-olasılık oranı .35 ve .1 önceden sabit; kalibrasyon garantisi değil. Birleşimler 384 posterior örneği ile yaklaşık hesaplanır. Bağımsız çift kontrolü MAP adımlar kullanır.',
 'Aktarım: flex-breadth son posteriorundan 4 yönteme kopya; 32 eşit yeni gözlem, aynı sırada; yarı tohumda aynı rol eşlemesi, yarısında rastgele farklı eşleme (kısmi ortaklık mümkün). Yeni bağlam etiketi verilir; eski bağlam modeli salt okunur, dolayısıyla bu koşul sinir ağı unutması değil. Gated eşit öncelikli üç modelin gözlem olasılıklarıyla ağırlıklandırılması, birleşimde MAP model seçilir. Son sınavlar aday seçimi veya öğrenme için kullanılmaz.',
 'Kaynak: 16 ayrı gerçek etiketi bilinen kalibrasyon girdisi × 3 kaynak = 48 gözlem, tüm yöntemlere aynı erişim; ardından 48 ücretli kaynak sorgusu. Kopya kaynak çifti 0/1 aday olarak önceden belirlenmiş, bağımlılık eşik .12. Kaynak hata oranı Beta(1,1) düzeltmesiyle tahmin. Drift kalibrasyon sonrası hata değişimi; oracle gerçek sonraki hata oranı ve kopya durumunu bilir, yalnız üst referans. Soru seçiminde final yok; kalibrasyon bilgisi kullanmayan kontrol aynı bütçeyi harcamış kabul edilir.',
 'Hızlı öğrenme: sabit sentetik anahtarlar, meta-eğitim yok. 12 atomun görülmeyen ikili birleşimleri, 8 boyutlu sürekli hedef. Delta adımı .8, ridge .1, Hebb ham toplam, en yakın örnek. 32+32 destek, aynı sıra; ayrı hafıza bağlam anahtarını bilir ve daha çok bellek kullanır. Ridge destek saklar ve sonrasında parametrelerini tutar; nearest destek silinince sıfır çıktı, işaret doğruluğu bu durumda tek başına anlamlı değildir. Bellek baytı yalnız kullanılan sayısal dizi, Python ek yükü dahil değil.',
 'Aynı dünya/tohum içinde eşleştirilmiş yöntemler; aileler arası doğruluklar aynı ölçüt değildir. İşlem ve bellek bütçeleri eşit değil; hiçbir hipotez otomatik kabul edilmez. Eşik ve yöntemler önceden sabit, deney sonuçlarıyla koşu içi ayarlama yok. Ara checkpoint doğrulukları yalnız raporlanır. Mac üzerinde gerçek çalışma zamanı ölçülür; süre sınırı yok.',
 'Tam ham ölçüm her koşuda bellekte yeniden doğrulanır. Rapor ara checkpoint sayısal özetlerini, final tahminleri ve güven dizilerini, gerçek etiketleri, sorgu geçmişini ve tam ham kanıt SHA-256 özetini saklar. Hızlı öğrenme final tahminleri kayıpsız little-endian float64 zlib/base64 olarak tutulur. Ara ham tahminler tohum ve paket ile tekrar üretilebilir.'
]

def compact(obj,keep=False):
 # Rows carry final item evidence; intermediate arrays omitted but counts retained.
 if isinstance(obj,list):
  if obj and all(isinstance(v,dict) and 'budget' in v for v in obj):
   last={v.get('task'):i for i,v in enumerate(obj)}
   return [compact(v,keep or i==last[v.get('task')]) for i,v in enumerate(obj)]
  return [compact(v,keep) for v in obj]
 if isinstance(obj,dict):
  out={}
  for k,v in obj.items():
   if k in ('predictions','confidence','probabilities'):
    if not keep:continue
    if k=='predictions' and v and isinstance(v[0],list):
     a=np.asarray(v,dtype='<f8');out[k+'_f64_zlib']=dict(shape=list(a.shape),data=base64.b64encode(zlib.compress(a.tobytes(),6)).decode('ascii'));continue
   out[k]=compact(v,keep or k in ('after_removal','old_after'))
  return out
 return obj

def summary(mod,r):
 if mod is cmd:
  a=r['arms']['flex-active']['rows'][-1];b=r['transfer']['gated'][-1];old=r['old_after']['atomic'];x=a['atomic'];q=a['composition'];y=b['atomic'];return {'new':(x['correct'],x['total']),'composition':(q['correct'],q['total']),'retention':(old['correct'],old['total']),'falseaccept':(y['selected_total']-y['selected_correct'],y['selected_total'])},a['atomic']
 if mod is src:
  a=r['arms']['correlation']['rows'][-1];return {'new':(a['correct'],a['total']),'falseaccept':(a['selected_total']-a['selected_correct'],a['selected_total'])},a
 a=r['arms']['delta-shared']['rows'][-1];return {'new':(a['new']['correct'],a['new']['total']),'retention':(a['old']['correct'],a['old']['total'])},a['new']

def evaluate_one(name,mod,seed,scenario,index=1,live=False):
 t=time.monotonic();progress=lambda n:emit('LAB_PROGRESS',dict(step=n,steps=STEPS)) if live else None
 if live:emit('LAB_RUN',dict(index=index,total=TOTAL,arm=name,seed=seed))
 raw=mod.world(seed,scenario,progress);mod.validate(raw);counts,a=summary(mod,raw);digest=hashlib.sha256(json.dumps(raw,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest();r=compact(raw);r.update(stage=name,arm=name,seed=seed,scenario=scenario,status='complete',raw_measurement_sha256=digest,run_seconds=time.monotonic()-t,tests={'near':{'groups':{'all':{'exact':a['correct'],'total':a['total']}}}})
 if live:emit('LAB_LIVE',dict(run=index,step=STEPS,phase='final',metrics={k:dict(correct=int(c),total=int(n)) for k,(c,n) in counts.items() if n>0}))
 return r

def run(path):
 t=time.monotonic();r=dict(version='ogrenmenin-mimarisi-1',experiment='Geniş Vardiya · Öğrenmenin Mimarisi',display_name='Geniş Vardiya · Öğrenmenin Mimarisi',state='running',config=dict(plan=[dict(name=name,seeds=list(seeds),scenarios=scenarios,worlds=len(seeds)*len(scenarios)) for name,_,seeds,scenarios in PLAN],total=TOTAL,limitations=LIMITS,deadline_seconds=None),runs=[])
 i=0
 try:
  for name,mod,seeds,scenarios in PLAN:
   for seed,scenario in itertools.product(seeds,scenarios):
    i+=1;r['runs'].append(evaluate_one(name,mod,seed,scenario,i,True))
    # Avoid serializing a large report after every world; completed entries retained in RAM.
    if i==1 or i%64==0:save(path,r)
  r['state']='complete'
 except KeyboardInterrupt:r['state']='stopped';raise
 except Exception as e:r['state']='error';r['error']=repr(e);raise
 finally:r['elapsed_seconds']=time.monotonic()-t;save(path,r)

def self_test():
 n=0
 for name,mod,_,scenarios in PLAN:
  cases=scenarios if mod is not fast else [scenarios[0],scenarios[-1],(64,.5,.2,'same')]
  for i,s in enumerate(cases):
   r=evaluate_one(name,mod,123+i,s);json.dumps(r,allow_nan=False);n+=1
   # Check final arrays are retained and exact fast array encoding decodes.
   if mod is fast:
    arr=r['arms']['delta-shared']['rows'][-1]['new']['predictions_f64_zlib'];a=np.frombuffer(zlib.decompress(base64.b64decode(arr['data'])),dtype='<f8').reshape(arr['shape']);y=np.asarray(r['data']['truth'][1]);assert int(((a>=0)==(y>=0)).sum())==r['arms']['delta-shared']['rows'][-1]['new']['correct']
   if mod is cmd:assert 'predictions' in r['arms']['flex-active']['rows'][-1]['atomic'] and 'predictions' not in r['arms']['flex-active']['rows'][0]['atomic']
 print(f'{n} worlds, all arms, all checkpoint metrics and final evidence verified; total plan {TOTAL}')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('mode',nargs='?',default='fresh');p.add_argument('--steps',type=int,default=STEPS);p.add_argument('--output');p.add_argument('--self-test',action='store_true');a=p.parse_args()
 if a.self_test:self_test()
 elif a.output and a.steps==STEPS:run(a.output)
 else:raise SystemExit('Expected --output and --steps 6')
