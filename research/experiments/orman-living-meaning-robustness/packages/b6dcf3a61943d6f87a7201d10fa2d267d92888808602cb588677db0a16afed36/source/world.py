"""Controlled relation classification: new scenes, held-out formulations and robustness panels."""
import random
import legacy_world as old
FAMILIES=LABELS=old.FAMILIES
# Past event | nominalization | conditional | temporal clause | past response | nonpast response
# All entries are manually specified, not inferred from Collect.
def parse(s):
 return [tuple(x.strip() for x in line.split('|')) for line in s.strip().splitlines() if line.strip()]
SCENES={
 'train':old.SCENES['train']+parse('''
Kapı açıldı|kapının açılması|kapı açılırsa|kapı açıldıktan sonra|içeri girdim|içeri girerim
Biletler tükendi|biletlerin tükenmesi|biletler tükenirse|biletler tükendikten sonra|başka seans aradım|başka seans ararım
Bilgisayar dondu|bilgisayarın donması|bilgisayar donarsa|bilgisayar donduktan sonra|yeniden başlattım|yeniden başlatırım
Çanta yırtıldı|çantanın yırtılması|çanta yırtılırsa|çanta yırtıldıktan sonra|çantayı değiştirdim|çantayı değiştiririm
Doktor geldi|doktorun gelmesi|doktor gelirse|doktor geldikten sonra|sorumu sordum|sorumu sorarım
Işık söndü|ışığın sönmesi|ışık sönerse|ışık söndükten sonra|feneri açtım|feneri açarım
Kahve soğudu|kahvenin soğuması|kahve soğursa|kahve soğuduktan sonra|yeniden ısıttım|yeniden ısıtırım
Kedi kaçtı|kedinin kaçması|kedi kaçarsa|kedi kaçtıktan sonra|sokağa çıktım|sokağa çıkarım
Tren durdu|trenin durması|tren durursa|tren durduktan sonra|ayağa kalktım|ayağa kalkarım
Dükkân kapandı|dükkânın kapanması|dükkân kapanırsa|dükkân kapandıktan sonra|eve yürüdüm|eve yürürüm
Yağ ısındı|yağın ısınması|yağ ısınırsa|yağ ısındıktan sonra|patatesleri koydum|patatesleri koyarım
Dosya silindi|dosyanın silinmesi|dosya silinirse|dosya silindikten sonra|yedeği açtım|yedeği açarım
Masa kırıldı|masanın kırılması|masa kırılırsa|masa kırıldıktan sonra|tamirci çağırdım|tamirci çağırırım
Bahçe kurudu|bahçenin kuruması|bahçe kurursa|bahçe kuruduktan sonra|suyu açtım|suyu açarım
Balon patladı|balonun patlaması|balon patlarsa|balon patladıktan sonra|çocuğa sarıldım|çocuğa sarılırım
Sınav bitti|sınavın bitmesi|sınav biterse|sınav bittikten sonra|okuldan çıktım|okuldan çıkarım
Uçak indi|uçağın inmesi|uçak inerse|uçak indikten sonra|mesaj attım|mesaj atarım
Ekran karardı|ekranın kararması|ekran kararırsa|ekran karardıktan sonra|kabloyu kontrol ettim|kabloyu kontrol ederim
Asansör bozuldu|asansörün bozulması|asansör bozulursa|asansör bozulduktan sonra|merdivenleri kullandım|merdivenleri kullanırım
Süt taştı|sütün taşması|süt taşarsa|süt taştıktan sonra|ocağı sildim|ocağı silerim
Maç başladı|maçın başlaması|maç başlarsa|maç başladıktan sonra|televizyonu açtım|televizyonu açarım
Ağaç devrildi|ağacın devrilmesi|ağaç devrilirse|ağaç devrildikten sonra|belediyeyi aradım|belediyeyi ararım
Kalem kırıldı|kalemin kırılması|kalem kırılırsa|kalem kırıldıktan sonra|yenisini aldım|yenisini alırım
Ayakkabı ıslandı|ayakkabının ıslanması|ayakkabı ıslanırsa|ayakkabı ıslandıktan sonra|çorabımı değiştirdim|çorabımı değiştiririm
Alarm öttü|alarmın ötmesi|alarm öterse|alarm öttükten sonra|mutfağa koştum|mutfağa koşarım
Kira arttı|kiranın artması|kira artarsa|kira arttıktan sonra|bütçemi gözden geçirdim|bütçemi gözden geçiririm
Köprü kapandı|köprünün kapanması|köprü kapanırsa|köprü kapandıktan sonra|başka yola saptım|başka yola saparım
Saat durdu|saatin durması|saat durursa|saat durduktan sonra|saatçiye gittim|saatçiye giderim
Raf çöktü|rafın çökmesi|raf çökerse|raf çöktükten sonra|kitapları topladım|kitapları toplarım
Yemek yandı|yemeğin yanması|yemek yanarsa|yemek yandıktan sonra|pencereyi açtım|pencereyi açarım
Çiçek soldu|çiçeğin solması|çiçek solarsa|çiçek solduktan sonra|saksıyı değiştirdim|saksıyı değiştiririm
Yağmur dindi|yağmurun dinmesi|yağmur dinerse|yağmur dindikten sonra|parkta yürüdüm|parkta yürürüm
Makine sustu|makinenin susması|makine susarsa|makine sustuktan sonra|servisi aradım|servisi ararım
Gemi yanaştı|geminin yanaşması|gemi yanaşırsa|gemi yanaştıktan sonra|iskeleye indim|iskeleye inerim
Cam çatladı|camın çatlaması|cam çatlarsa|cam çatladıktan sonra|camcıyı aradım|camcıyı ararım
Buz eridi|buzun erimesi|buz erirse|buz eridikten sonra|kabı boşalttım|kabı boşaltırım
'''),
 'dev':old.SCENES['dev']+parse('''
Motor ısındı|motorun ısınması|motor ısınırsa|motor ısındıktan sonra|yola çıktım|yola çıkarım
Kurs iptal oldu|kursun iptal olması|kurs iptal olursa|kurs iptal olduktan sonra|arkadaşımı aradım|arkadaşımı ararım
Su kaynadı|suyun kaynaması|su kaynarsa|su kaynadıktan sonra|makarnayı attım|makarnayı atarım
Paket açıldı|paketin açılması|paket açılırsa|paket açıldıktan sonra|içine baktım|içine bakarım
'''),
 'audit':parse('''
Vapur kalktı|vapurun kalkması|vapur kalkarsa|vapur kalktıktan sonra|kıyıda yürüdüm|kıyıda yürürüm
Kuyu kurudu|kuyunun kuruması|kuyu kurursa|kuyu kuruduktan sonra|su deposunu doldurdum|su deposunu doldururum
Lastik patladı|lastiğin patlaması|lastik patlarsa|lastik patladıktan sonra|aracı kenara çektim|aracı kenara çekerim
Çamaşır kurudu|çamaşırın kuruması|çamaşır kurursa|çamaşır kuruduktan sonra|giysileri katladım|giysileri katlarım
Konser ertelendi|konserin ertelenmesi|konser ertelenirse|konser ertelendikten sonra|planımı değiştirdim|planımı değiştiririm
Bardak düştü|bardağın düşmesi|bardak düşerse|bardak düştükten sonra|yerleri sildim|yerleri silerim
Fiyat düştü|fiyatın düşmesi|fiyat düşerse|fiyat düştükten sonra|sipariş verdim|sipariş veririm
Yol açıldı|yolun açılması|yol açılırsa|yol açıldıktan sonra|köye gittim|köye giderim
Düdük çaldı|düdüğün çalması|düdük çalarsa|düdük çaldıktan sonra|koşmayı bıraktım|koşmayı bırakırım
Musluk aktı|musluğun akması|musluk akarsa|musluk aktıktan sonra|vanayı kapattım|vanayı kapatırım
Duman yükseldi|dumanın yükselmesi|duman yükselirse|duman yükseldikten sonra|dışarı çıktım|dışarı çıkarım
Çorap yırtıldı|çorabın yırtılması|çorap yırtılırsa|çorap yırtıldıktan sonra|çekmeceyi açtım|çekmeceyi açarım
Gürültü kesildi|gürültünün kesilmesi|gürültü kesilirse|gürültü kesildikten sonra|kitabımı okudum|kitabımı okurum
Koltuk boşaldı|koltuğun boşalması|koltuk boşalırsa|koltuk boşaldıktan sonra|yerime oturdum|yerime otururum
Tatil başladı|tatilin başlaması|tatil başlarsa|tatil başladıktan sonra|valiz hazırladım|valiz hazırlarım
Yazıcı bozuldu|yazıcının bozulması|yazıcı bozulursa|yazıcı bozulduktan sonra|kırtasiyeye gittim|kırtasiyeye giderim
''')}
TRAIN=old.TRAIN
NEAR=old.NEAR
FAR=(('{p}; bundan ötürü {y}.','{p}; daha sonra {y}.','Diyelim ki {pl}; o zaman {f}.'),('{y}; bunun sebebi {n}.','{y}; öncesinde {pl}.','{f}, ama yalnızca {c}.'))
# Unseen causal and temporal connectives; conditional morphology overlaps training by design.
REVERSE=(('{y}, zira {pl}.','{y}; bundan önce {pl}.','{f}, yeter ki {c2}.'),('{y}; buna yol açan şey {n}.','{y}; evvelinde {pl}.','{f}, şayet {c}.'))
# Pairwise near-minimal cause/time; condition necessarily alters modality.
MINIMAL=(('{p}. Bu sebeple {y}.','{p}. Bunun ardından {y}.','{c}, o zaman {f}.'),('{p}. Bunun sonucunda {y}.','{p}. Bunu takiben {y}.','{c}, o durumda {f}.'))
ROBUST=(('{p}. Bu sebeple {y}.','{p}. Bunun ardından {y}.','Eğer {c}, {f}.'),('{p}. Bu yüzden {y}.','{p}. Sonra {y}.','{c}, o zaman {f}.'))
def rows(split,bank,budget=None,seed=0):
 scenes=SCENES[split];styles={'train':TRAIN,'near':NEAR,'far':FAR,'reverse':REVERSE,'minimal':MINIMAL,'robust':ROBUST}[bank]
 pairs=[(i,j) for i in range(len(scenes)) for j in range(0,len(styles),2)];random.Random(seed+19).shuffle(pairs);pairs=pairs[:None if budget is None else budget//2]
 out=[]
 for i,j in pairs:
  p,n,c,t,y,f=scenes[i]; # convert simple conditional suffix into wish/imperative not reliably possible, use same conditional with şayet instead
  v=dict(p=p,pl=p[0].lower()+p[1:],n=n,c=c,t=t,y=y,f=f,c2=c)
  group=f'{split}-{bank}-{i}-{j}'
  for k in range(3):
   for s in (j,j+1):
    a=styles[s][k].format(**v);a=a[0].upper()+a[1:];out.append(dict(id=f'{group}-{k}-{s}',group=group,scene=f'{split}-{i}',style=s,family=k,label=k,context=a,target=''))
 return out
# Use a grammatical reverse conditional rather than "yeter ki ...-sa".
REVERSE=( (REVERSE[0][0],REVERSE[0][1],'{f}, eğer {c}.'), REVERSE[1])
def corrupt(base,kind):
 out=[]
 for r in base:
  s=r['context']
  if kind=='distractor':s='Bu arada saat dokuz. '+s
  elif kind=='typo':
   # One transposition in the first nontrivial event word, independent of label.
   words=s.split();j=next(i for i,x in enumerate(words) if len(x)>=4);x=words[j];words[j]=x[0]+x[2]+x[1]+x[3:];s=' '.join(words)
  out.append(dict(r,id=r['id']+'-'+kind,context=s))
 return out

def panels():
 robust=rows('audit','robust')
 return {'legacy_far':old.rows('audit','far'),'train_pool_new_form':rows('train','near'),'new_scene':rows('audit','train'),'new_scene_new_form':rows('audit','near'),'far':rows('audit','far'),'reverse':rows('audit','reverse'),'minimal':rows('audit','minimal'),'robust_clean':robust,'robust_typo':corrupt(robust,'typo'),'robust_distractor':corrupt(robust,'distractor')}
