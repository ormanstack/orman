"""Controlled result-tense counterprobe; not an external blind test."""
SCENES=[
 ('perdenin kapanması','perde kapanırsa','lambayı yakarım','lambayı yakardım'),
 ('çanın çalması','çan çalarsa','avluya çıkarım','avluya çıkardım'),
 ('buzdolabının bozulması','buzdolabı bozulursa','tamirci çağırırım','tamirci çağırırdım'),
 ('havuzun boşalması','havuz boşalırsa','zemini temizlerim','zemini temizlerdim'),
 ('sis oluşması','sis oluşursa','farları yakarım','farları yakardım'),
 ('gösterinin bitmesi','gösteri biterse','salondan ayrılırım','salondan ayrılırdım'),
 ('kuyruğun uzaması','kuyruk uzarsa','başka gişeye geçerim','başka gişeye geçerdim'),
 ('posta gelmesi','posta gelirse','zarfı açarım','zarfı açardım'),
 ('projektörün kapanması','projektör kapanırsa','teknisyeni ararım','teknisyeni arardım'),
 ('çimenlerin uzaması','çimenler uzarsa','çimleri biçerim','çimleri biçerdim'),
 ('pazarın kurulması','pazar kurulursa','alışverişe çıkarım','alışverişe çıkardım'),
 ('zil sesinin duyulması','zil sesi duyulursa','kapıya bakarım','kapıya bakardım'),
]
TEMPLATES=(('{n} nedeniyle {r}.','{n} sonrasında {r}.','Eğer {c}, {r}.'),('{n} yüzünden {r}.','{n} ardından {r}.','{c}, {r}.'))
# The second temporal formulation needs possessive genitive, not nominal + ardından.
TEMPLATES=(TEMPLATES[0],(TEMPLATES[1][0],'{n} sonrasında {r}.',TEMPLATES[1][2]))
def rows():
 out=[]
 for i,(n,c,present,past) in enumerate(SCENES):
  # Exactly the same response phrase for each relation within a group.
  for tense,r in [('habitual',present),('past_habitual',past)]:
   for label,t in enumerate(TEMPLATES[0]):
    s=t.format(n=n,c=c,r=r);out.append(dict(id=f'probe-{i}-{tense}-{label}',scene=f'probe-{i}',group=f'probe-{i}-{tense}',style=0,label=label,context=s[0].upper()+s[1:],result_tense=tense,response=r))
 return out
