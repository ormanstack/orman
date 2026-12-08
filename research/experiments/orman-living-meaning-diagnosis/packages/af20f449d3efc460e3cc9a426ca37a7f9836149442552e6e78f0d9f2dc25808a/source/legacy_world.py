"""Controlled Turkish relations. Explicit relation, not world knowledge or implied intention."""
import random
FAMILIES=LABELS=('Neden','Zaman sırası','Koşul')
# event past, nominal, conditional, temporal clause, result past, result nonpast
SCENES={
 'train':[
 ('Yağmur başladı','yağmurun başlaması','yağmur başlarsa','yağmur başladıktan sonra','eve döndüm','eve dönerim'),
 ('Hava soğudu','havanın soğuması','hava soğursa','hava soğuduktan sonra','montumu giydim','montumu giyerim'),
 ('Telefon çaldı','telefonun çalması','telefon çalarsa','telefon çaldıktan sonra','odadan çıktım','odadan çıkarım'),
 ('Pil bitti','pilin bitmesi','pil biterse','pil bittikten sonra','pili değiştirdim','pili değiştiririm'),
 ('Misafir geldi','misafirin gelmesi','misafir gelirse','misafir geldikten sonra','çay koydum','çay koyarım'),
 ('Toplantı bitti','toplantının bitmesi','toplantı biterse','toplantı bittikten sonra','bilgisayarı kapattım','bilgisayarı kapatırım'),
 ('Otobüs gecikti','otobüsün gecikmesi','otobüs gecikirse','otobüs geciktikten sonra','taksi çağırdım','taksi çağırırım'),
 ('Su kesildi','suyun kesilmesi','su kesilirse','su kesildikten sonra','bulaşığı bıraktım','bulaşığı bırakırım'),
 ('Fırın ısındı','fırının ısınması','fırın ısınırsa','fırın ısındıktan sonra','tepsiyi koydum','tepsiyi koyarım'),
 ('Kargo geldi','kargonun gelmesi','kargo gelirse','kargo geldikten sonra','kutuyu açtım','kutuyu açarım'),
 ('Film bitti','filmin bitmesi','film biterse','film bittikten sonra','ışığı açtım','ışığı açarım'),
 ('Köpek havladı','köpeğin havlaması','köpek havlarsa','köpek havladıktan sonra','bahçeye çıktım','bahçeye çıkarım')],
 'dev':[
 ('Zil çaldı','zilin çalması','zil çalarsa','zil çaldıktan sonra','kapıya gittim','kapıya giderim'),
 ('Çorba soğudu','çorbanın soğuması','çorba soğursa','çorba soğuduktan sonra','ocağı açtım','ocağı açarım'),
 ('İnternet kesildi','internetin kesilmesi','internet kesilirse','internet kesildikten sonra','modemi kapattım','modemi kapatırım'),
 ('Güneş battı','güneşin batması','güneş batarsa','güneş battıktan sonra','perdeyi çektim','perdeyi çekerim')],
 'audit':[
 ('Kar yağdı','karın yağması','kar yağarsa','kar yağdıktan sonra','botlarımı giydim','botlarımı giyerim'),
 ('Rüzgâr çıktı','rüzgârın çıkması','rüzgâr çıkarsa','rüzgâr çıktıktan sonra','pencereyi kapattım','pencereyi kapatırım'),
 ('Elektrik geldi','elektriğin gelmesi','elektrik gelirse','elektrik geldikten sonra','makineyi çalıştırdım','makineyi çalıştırırım'),
 ('Bebek uyandı','bebeğin uyanması','bebek uyanırsa','bebek uyandıktan sonra','odasına gittim','odasına giderim'),
 ('Saat çaldı','saatin çalması','saat çalarsa','saat çaldıktan sonra','yataktan kalktım','yataktan kalkarım'),
 ('Ekmek bitti','ekmeğin bitmesi','ekmek biterse','ekmek bittikten sonra','markete gittim','markete giderim'),
 ('Müzik sustu','müziğin susması','müzik susarsa','müzik sustuktan sonra','hoparlöre baktım','hoparlöre bakarım'),
 ('Ders başladı','dersin başlaması','ders başlarsa','ders başladıktan sonra','defterimi açtım','defterimi açarım')]}
# Each style has all three labels; same events shared by all labels.
OLD_TRAIN=(
 ('{p}. Bu yüzden {y}.','{p}. Sonra {y}.','{c}, {f}.'),
 ('{n} nedeniyle {y}.','{t} {y}.','Eğer {c}, {f}.'),
 ('{p}, onun için {y}.','{p}, ardından {y}.','{n} durumunda {f}.'),
 ('{n} yüzünden {y}.','{p}; bir süre sonra {y}.','{n} halinde {f}.'))
TRAIN=(OLD_TRAIN[0], ('{n} nedeniyle {y}.','{n} sonrasında {y}.','Eğer {c}, {f}.'), OLD_TRAIN[2], OLD_TRAIN[3])
NEAR=(('{p}. O yüzden {y}.','{p}. Hemen sonra {y}.','Eğer {c}, o zaman {f}.'),('{p}; bu nedenle {y}.','{t} hemen {y}.','{c} ben de {f}.'))
FAR=(('{n} sebebiyle {y}.','{p}. Peşinden {y}.','{c} o zaman {f}.'),('{y}, sebebi {n}.','{y}; öncesinde {pl}.','{f}; tabii {c}.'))
MINIMAL=(('{p}. Bunun sonucunda {y}.','{p}. Hemen peşinden {y}.','{c}, mutlaka {f}.'),('{p}. Bu sebeple {y}.','{p}. Bunun ardından {y}.','{c}, o zaman mutlaka {f}.'))
# Withheld forms, including reordered clauses. Condition markers may overlap train.
def rows(split,bank,budget=None,seed=0):
 scenes=SCENES[split]; styles={'train':TRAIN if split=='train' else OLD_TRAIN,'near':NEAR,'far':FAR,'minimal':MINIMAL}[bank]
 pairs=[(i,j) for i in range(len(scenes)) for j in range(0,len(styles),2)]
 random.Random(seed+19).shuffle(pairs);pairs=pairs[:None if budget is None else budget//2]
 out=[]
 for i,j in pairs:
  p,n,c,t,y,f=scenes[i]; v=dict(p=p,pl=p[0].lower()+p[1:],n=n,c=c,t=t,y=y,f=f)
  group=f'{split}-{bank}-{i}-{j}'
  for k in range(3):
   for s in (j,j+1):
    a=styles[s][k].format(**v);a=a[0].upper()+a[1:];out.append(dict(id=f'{group}-{k}-{s}',group=group,scene=f'{split}-{i}',style=s,family=k,label=k,context=a,target=''))
 return out
