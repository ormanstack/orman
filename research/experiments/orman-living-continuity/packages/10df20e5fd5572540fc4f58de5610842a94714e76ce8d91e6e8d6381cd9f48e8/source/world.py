"""Controlled development pilot. Two explicit relations, no condition or inferred cause."""
import hashlib,json,re
# A: event past | habitual | nominal. B: outcome past | habitual.
RAW='''
Alarm çaldı|Alarm çalar|alarmın çalması|gözümü açtım|gözümü açarım
Buz eridi|Buz erir|buzun erimesi|kabı boşalttım|kabı boşaltırım
Kedi miyavladı|Kedi miyavlar|kedinin miyavlaması|mama verdim|mama veririm
Kettle kaynadı|Kettle kaynar|kettle'ın kaynaması|fişini çektim|fişini çekerim
Çamaşır kurudu|Çamaşır kurur|çamaşırın kuruması|ipten topladım|ipten toplarım
Kapı vuruldu|Kapı vurulur|kapının vurulması|koridora çıktım|koridora çıkarım
Mum söndü|Mum söner|mumun sönmesi|kibrit aradım|kibrit ararım
Çekmece sıkıştı|Çekmece sıkışır|çekmecenin sıkışması|tornavida aldım|tornavida alırım
Kahve taştı|Kahve taşar|kahvenin taşması|tezgâhı sildim|tezgâhı silerim
Fren öttü|Fren öter|frenin ötmesi|servisi aradım|servisi ararım
Köprü açıldı|Köprü açılır|köprünün açılması|yoluma devam ettim|yoluma devam ederim
Saksı devrildi|Saksı devrilir|saksının devrilmesi|toprağı topladım|toprağı toplarım
Çatı aktı|Çatı akar|çatının akması|leğen koydum|leğen koyarım
Çanta yırtıldı|Çanta yırtılır|çantanın yırtılması|eşyaları poşete koydum|eşyaları poşete koyarım
Saat durdu|Saat durur|saatin durması|mekanizmayı kontrol ettim|mekanizmayı kontrol ederim
Kavanoz çatladı|Kavanoz çatlar|kavanozun çatlaması|içindekileri aktardım|içindekileri aktarırım
Boya kurudu|Boya kurur|boyanın kuruması|bandı söktüm|bandı sökerim
Klavye bozuldu|Klavye bozulur|klavyenin bozulması|yedek klavyeyi taktım|yedek klavyeyi takarım
Kilit dondu|Kilit donar|kilidin donması|ısıtıcı getirdim|ısıtıcı getiririm
Peynir küflendi|Peynir küflenir|peynirin küflenmesi|peyniri attım|peyniri atarım
Köpek tasmasını kopardı|Köpek tasmasını koparır|köpeğin tasmasını koparması|yeni tasma aldım|yeni tasma alırım
Ekran karardı|Ekran kararır|ekranın kararması|kabloyu inceledim|kabloyu incelerim
Çorap ıslandı|Çorap ıslanır|çorabın ıslanması|çorabı değiştirdim|çorabı değiştiririm
Depo doldu|Depo dolar|deponun dolması|vanayı kapattım|vanayı kapatırım
Kuş kafesten kaçtı|Kuş kafesten kaçar|kuşun kafesten kaçması|pencereyi kapattım|pencereyi kapatırım
Duman yükseldi|Duman yükselir|dumanın yükselmesi|balkona çıktım|balkona çıkarım
Çiçek soldu|Çiçek solar|çiçeğin solması|saksıyı suladım|saksıyı sularım
Ayakkabı koptu|Ayakkabı kopar|ayakkabının kopması|tamirciye uğradım|tamirciye uğrarım
Bilet tükendi|Bilet tükenir|biletin tükenmesi|başka seans seçtim|başka seans seçerim
Makara düştü|Makara düşer|makaranın düşmesi|masanın altına baktım|masanın altına bakarım
Kepenk sıkıştı|Kepenk sıkışır|kepengin sıkışması|ustayı çağırdım|ustayı çağırırım
Krema kesildi|Krema kesilir|kremanın kesilmesi|karışımı yeniledim|karışımı yenilerim
Cam buğulandı|Cam buğulanır|camın buğulanması|havalandırmayı açtım|havalandırmayı açarım
Kepçe kırıldı|Kepçe kırılır|kepçenin kırılması|tahta kaşık kullandım|tahta kaşık kullanırım
Mürekkep sızdı|Mürekkep sızar|mürekkebin sızması|masaya gazete serdim|masaya gazete sererim
Ampul patladı|Ampul patlar|ampulün patlaması|el fenerini çıkardım|el fenerini çıkarırım
Tekerlek patladı|Tekerlek patlar|tekerleğin patlaması|kenara çektim|kenara çekerim
Etiket soyuldu|Etiket soyulur|etiketin soyulması|yeni etiket yapıştırdım|yeni etiket yapıştırırım
Bardak çatladı|Bardak çatlar|bardağın çatlaması|başka bardak seçtim|başka bardak seçerim
Halat koptu|Halat kopar|halatın kopması|bağlantıyı yeniledim|bağlantıyı yenilerim
Kaplumbağa saklandı|Kaplumbağa saklanır|kaplumbağanın saklanması|taşın altına baktım|taşın altına bakarım
Raf eğildi|Raf eğilir|rafın eğilmesi|kitapları indirdim|kitapları indiririm
Kek kabardı|Kek kabarır|kekin kabarması|fırını kontrol ettim|fırını kontrol ederim
Musluk damlattı|Musluk damlatır|musluğun damlatması|contayı değiştirdim|contayı değiştiririm
Maydanoz sarardı|Maydanoz sararır|maydanozun sararması|tazesini aldım|tazesini alırım
Çan sustu|Çan susar|çanın susması|avluya döndüm|avluya dönerim
Zımba tıkandı|Zımba tıkanır|zımbanın tıkanması|kapağını kaldırdım|kapağını kaldırırım
Kumaş buruştu|Kumaş buruşur|kumaşın buruşması|ütüyü hazırladım|ütüyü hazırlarım
Pano sallandı|Pano sallanır|panonun sallanması|vidaları sıktım|vidaları sıkarım
Motor ısındı|Motor ısınır|motorun ısınması|çalışmayı durdurdum|çalışmayı durdururum
Fermuar takıldı|Fermuar takılır|fermuarın takılması|fermuarı açmaya uğraştım|fermuarı açmaya uğraşırım
Su ısındı|Su ısınır|suyun ısınması|demliği doldurdum|demliği doldururum
Un bitti|Un biter|unun bitmesi|fırına uğradım|fırına uğrarım
Merdiven kaydı|Merdiven kayar|merdivenin kayması|dayanağı düzelttim|dayanağı düzeltirim
Hoparlör cızırdadı|Hoparlör cızırdar|hoparlörün cızırdaması|sesi azalttım|sesi azaltırım
Yapraklar döküldü|Yapraklar dökülür|yaprakların dökülmesi|bahçeyi süpürdüm|bahçeyi süpürürüm
'''
SCENES=[x.split('|') for x in RAW.strip().splitlines()]
# Each family: cause A first, cause A second, time A first, time A second. A denotes semantic antecedent, not textual position.
# The marker is metadata for a deliberately simple trained lookup baseline only.
FAMILIES=[
 [(' {a}. Bu yüzden {b}.','bu yüzden'),('{b}. Çünkü {a}.','çünkü'),('{a}. Sonra {b}.','sonra'),('{b}. Bundan önce {a}.','bundan önce')],
 [('{n} nedeniyle {b}.','nedeniyle'),('{b}, {n} nedeniyle.','nedeniyle'),('{n} sonrasında {b}.','sonrasında'),('{b}, {n} sonrasında.','sonrasında')],
 [('{a}; bu sebeple {b}.','bu sebeple'),('{b}; sebebi şu: {a}.','sebebi şu'),('{a}; ardından {b}.','ardından'),('{b}; öncesinde {a}.','öncesinde')],
 [('{n} yüzünden {b}.','yüzünden'),('{b}, {n} yüzünden.','yüzünden'),('{a}. Daha sonra {b}.','daha sonra'),('{b}. Ondan önce {a}.','ondan önce')],
 [('{a}; onun için {b}.','onun için'),('{b}; gerekçe şu: {a}.','gerekçe şu'),('{a}; peşinden {b}.','peşinden'),('{b}; daha evvel {a}.','daha evvel')],
 [('{a}. O nedenle {b}.','o nedenle'),('{b}; nedeni şu: {a}.','nedeni şu'),('{a}. Bir süre sonra {b}.','bir süre sonra'),('{b}; önceden {a}.','önceden')],
 [('{a}. Bundan ötürü {b}.','bundan ötürü'),('{b}, zira {a}.','zira'),('{a}; akabinde {b}.','akabinde'),('{b}; evvelinde {a}.','evvelinde')],
 [('{a}. Dolayısıyla {b}.','dolayısıyla'),('{b}; bunun açıklaması şu: {a}.','bunun açıklaması şu'),('{a}; bunu takiben {b}.','bunu takiben'),('{b}; bundan evvel {a}.','bundan evvel')],
]
SPLITS={'train':range(0,24),'dev':range(24,32),'audit':range(32,56)}

def lower(s):return s.replace('İ','i').replace('I','ı').lower()
def clean(s):
 s=s.strip();return ('İ' if s[0]=='i' else 'I' if s[0]=='ı' else s[0].upper())+s[1:]
def rows(split,families):
 out=[]
 for i in SPLITS[split]:
  p,h,n,bp,bh=SCENES[i]
  for f in families:
   for tense,(a,b) in enumerate(((p,bp),(h,bh))):
    for label,(fmt,marker) in enumerate(FAMILIES[f]):
     text=clean(fmt.strip().format(a=lower(a),b=b,n=n))
     # uppercase after full stop for natural orthography
     text=re.sub(r'([.!?] )([a-zçğıöşü])',lambda m:m[1]+('İ' if m[2]=='i' else 'I' if m[2]=='ı' else m[2].upper()),text)
     out.append(dict(id=f'{split}/{i}/{f}/{tense}/{label}',scene=i,family=f,tense=tense,label=label,relation=label//2,antecedent_pos=1+label%2,marker=marker,text=text))
 return out

def panels():return {'dev_seen':rows('dev',range(5)),'dev_new':rows('dev',[5]),'audit_seen':rows('audit',range(5)),'audit_new':rows('audit',[6,7])}
def fingerprint(rows):return hashlib.sha256(json.dumps(rows,ensure_ascii=False,sort_keys=True).encode()).hexdigest()
