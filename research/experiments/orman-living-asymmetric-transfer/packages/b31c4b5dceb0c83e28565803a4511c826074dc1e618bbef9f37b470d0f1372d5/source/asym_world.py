import world as w
# New development audit scenes. Nominal antecedent and past/habitual consequent.
RAW='''
sigortanın atması|kombiyi kontrol ettim|kombiyi kontrol ederim
dikişin açılması|ceketi çıkardım|ceketi çıkarırım
telefonun çalması|odadan çıktım|odadan çıkarım
rüzgârın şiddetlenmesi|tenteyi topladım|tenteyi toplarım
asansörün durması|merdivene yöneldim|merdivene yönelirim
lambanın titremesi|elektrikçiyi aradım|elektrikçiyi ararım
çorbanın soğuması|tencereyi ocağa koydum|tencereyi ocağa koyarım
çocuğun uyanması|perdeyi açtım|perdeyi açarım
suyun kesilmesi|bidonu çıkardım|bidonu çıkarırım
kartın okunmaması|görevliye seslendim|görevliye seslenirim
zilin çalması|kapıya koştum|kapıya koşarım
lastiklerin aşınması|aracı garaja bıraktım|aracı garaja bırakırım
buzdolabının ses yapması|prizi kontrol ettim|prizi kontrol ederim
sayfanın yırtılması|defteri değiştirdim|defteri değiştiririm
yağmurun başlaması|şemsiyemi açtım|şemsiyemi açarım
perdenin düşmesi|merdiveni getirdim|merdiveni getiririm
sütün taşması|ocağı kapattım|ocağı kapatırım
kameranın kapanması|bataryayı değiştirdim|bataryayı değiştiririm
paketin açılması|içindekileri saydım|içindekileri sayarım
koltuğun gıcırdaması|vidaları kontrol ettim|vidaları kontrol ederim
sis basması|farları yaktım|farları yakarım
hamurun kabarması|tepsiyi hazırladım|tepsiyi hazırlarım
otobüsün gecikmesi|alternatif bir yol seçtim|alternatif bir yol seçerim
ayakkabının ıslanması|terlik giydim|terlik giyerim
internetin kesilmesi|modemi yeniden başlattım|modemi yeniden başlatırım
çekmecenin açılmaması|anahtarı aradım|anahtarı ararım
bahçenin su altında kalması|pompayı çalıştırdım|pompayı çalıştırırım
kalemin kırılması|yedek kalemi aldım|yedek kalemi alırım
köpeğin havlaması|pencereden baktım|pencereden bakarım
balkonun tozlanması|hortumu çıkardım|hortumu çıkarırım
fırının soğuması|tepsiyi aldım|tepsiyi alırım
kumandanın bozulması|pilleri kontrol ettim|pilleri kontrol ederim
valizin açılması|eşyaları tekrar yerleştirdim|eşyaları tekrar yerleştiririm
baharatın tükenmesi|alışveriş listesi yaptım|alışveriş listesi yaparım
sirenin çalması|binadan çıktım|binadan çıkarım
kuşun ötmesi|pencereyi araladım|pencereyi aralarım
yazıcının durması|kağıt haznesine baktım|kağıt haznesine bakarım
kablonun kopması|yedek kabloyu bağladım|yedek kabloyu bağlarım
çöp kutusunun dolması|poşeti değiştirdim|poşeti değiştiririm
saatin geri kalması|pili değiştirdim|pili değiştiririm
sandalyenin sallanması|ayaklarını inceledim|ayaklarını incelerim
pencerenin sıkışması|kolunu kontrol ettim|kolunu kontrol ederim
kahvenin bitmesi|yeni kahve hazırladım|yeni kahve hazırlarım
mikrofonun susması|bağlantıya baktım|bağlantıya bakarım
ışıkların sönmesi|el fenerini açtım|el fenerini açarım
anahtarın kaybolması|yedek anahtarı çıkardım|yedek anahtarı çıkarırım
çitin kırılması|tamir malzemesi aldım|tamir malzemesi alırım
saksının kuruması|sulama kabını doldurdum|sulama kabını doldururum
'''
BASE={0:('nedeniyle','sonrasında'),1:('dolayısıyla','akabinde')}
NOVEL={2:('sebebiyle','hemen sonrasında'),3:('yüzünden','hemen akabinde')}
# Same marker in both directions; outcome tense crossed. Punctuation is identical per condition across labels.
def rows(scenes,families,split,positions=(1,2)):
 out=[]
 for i,(nom,past,habit) in scenes:
  for f,markers in families.items():
   for rel,marker in enumerate(markers):
    for tense,b in enumerate((past,habit)):
     for pos in positions:
      a=f'{nom} {marker}'
      # No label-specific punctuation. Both orders can occur in everyday Turkish (second is devrik).
      text=w.clean(f'{a}, {b}.' if pos==1 else f'{b}, {a}.')
      out.append(dict(id=f'{split}/{i}/{f}/{rel}/{tense}/{pos}',scene=i,family=f,tense=tense,label=rel*2+pos-1,relation=rel,antecedent_pos=pos,marker=marker,text=text))
 return out
TRAIN=[(i,(v[2],v[3],v[4])) for i,v in enumerate(w.SCENES[:24])]
FRESH=[(100+i,tuple(x.split('|'))) for i,x in enumerate(RAW.strip().splitlines())]
assert len(FRESH)==48

def bridge(f,seed):
 import numpy as np
 ids=np.random.default_rng([seed,889]).choice(len(TRAIN),4,replace=False)
 return rows([TRAIN[i] for i in ids],{f:NOVEL[f]},'bridge',(1,))
