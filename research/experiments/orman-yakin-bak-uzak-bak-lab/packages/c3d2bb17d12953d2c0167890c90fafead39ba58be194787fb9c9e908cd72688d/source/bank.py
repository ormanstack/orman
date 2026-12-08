import hashlib,json,collections
# Each family has fixed target forms; the target is explicitly supplied to every arm.
# Templates written as pairs/triples; labels define the target's use, not world knowledge.
ROOTS={
 'neg':[['açma','kapama','silme','yazma','okuma','çizme','kesme','boyama','yakma','kırma','yıkama','taşıma'],['bölme','dökme','seçme','çekme'],['delme','bükme','sarma','bağlama']],
 'own':[['kitabını','kalemini','defterini','telefonunu','bardağını','montunu','ceketini','saatini','çizimini','resmini','bilgisayarını','mektubunu'],['bisikletini','anahtarını','gözlüğünü','oyuncağını'],['koltuğunu','kazağını','çorabını','yastığını']]}
# Possessive ambiguity: all selected target forms admit both second and third person.
T={
'neg':[
 ('sakın şimdi {w}.','{w} işi bugün çok uzun sürdü.'),
 ('lütfen daha fazla {w}.','bu {w} işlemi biraz zaman alacak.'),
 ('ben gelene kadar {w}.','{w} sırasında dikkatli ol.'),
 ('şimdilik {w}, biraz bekle.','{w} işini yarına bıraktık.'),
 ('artık {w}, yeter.','{w} süreci henüz bitmedi.'),
 ('bir daha {w}, olur mu?','{w} konusunda deneyim kazandı.'),
 ('aman {w}, sonra konuşuruz.','{w} eylemi burada yasak.'),
 ('dur, daha {w}.','{w} aşamasına geçtik.'),
 ('acele etme, henüz {w}.','{w} işi için daha vaktimiz var.'),
 ('ne olur {w}, bekle biraz.','{w} işlemi beklediğimizden kolaydı.'),
 ],
'own':[
 ('senin {w} gördüm.','onun {w} gördüm.','dün {w} gördüm.'),
 ('senin {w} buldum.','onun {w} buldum.','az önce {w} buldum.'),
 ('buraya senin {w} bıraktım.','buraya onun {w} bıraktım.','buraya {w} bıraktım.'),
 ('senin {w} getirmişler.','onun {w} getirmişler.','bugün {w} getirmişler.'),
 ('galiba senin {w} aldım.','galiba onun {w} aldım.','galiba {w} aldım.'),
 ('ben senin {w} arıyorum.','ben onun {w} arıyorum.','ben {w} arıyorum.'),
 ('senin {w} masada unutmuşlar.','onun {w} masada unutmuşlar.','{w} masada unutmuşlar.'),
 ('senin {w} onun yanında gördük.','onun {w} senin yanında gördük.','onun yanında {w} gördük.'),
 ('senin {w} onun yanında bulduk.','onun {w} senin yanında bulduk.','senin yanında {w} bulduk.'),
 ('sanırım senin {w} kaybetmişler.','sanırım onun {w} kaybetmişler.','sanırım {w} kaybetmişler.'),
 ]}
AXES=('root','wording','joint'); LABELS=('olumsuz emir','eylem adı','dinleyicinin','üçüncü kişinin','belirsiz')
def build():
 b={k:[] for k in ('train','dev','test')}
 for fam,roots in ROOTS.items():
  for split,ri,ti,axis in [('train',0,range(6),'train'),('dev',1,range(6),'root'),('dev',0,range(6,8),'wording'),('dev',1,range(6,8),'joint'),('test',2,range(6),'root'),('test',0,range(8,10),'wording'),('test',2,range(8,10),'joint')]:
   for w in roots[ri]:
    for i in ti:
     pid=f'{fam}:{w}:{i}'
     for j,t in enumerate(T[fam][i]):
      a,z=t.split('{w}');b[split].append(dict(text=a+w+z,target=w,start=len(a),end=len(a)+len(w),label=j+(0 if fam=='neg' else 2),group=pid,axis=axis,family=fam))
 return b
def validate(b):
 seen=set();meta={}
 for split,rows in b.items():
  texts={r['text'] for r in rows}; assert len(texts)==len(rows) and not seen&texts;seen|=texts;g=collections.defaultdict(list)
  for r in rows:
   assert r['text'][r['start']:r['end']]==r['target']; g[r['group']].append(r)
  for rs in g.values():
   assert len({r['target'] for r in rs})==1 and {r['label'] for r in rs}==({0,1} if rs[0]['family']=='neg' else {2,3,4})
  meta[split]={'rows':len(rows),'groups':len(g),'hash':hashlib.sha256(json.dumps(rows,ensure_ascii=False,sort_keys=True).encode()).hexdigest()}
 assert not set(ROOTS['own'][0])&set(ROOTS['own'][2]);return meta
