from local_brain import digest
from exam_bank import norm
# Authored after the prior run. Not human validated or real held-out corpus.
PAIRS=[('Yağmur dinince dışarı çıkarım.','İyi fikir, biraz bekleyebilirsin.'),('Bugün ilk kez ekmek yaptım.','Ne güzel! Nasıl oldu?'),('Çantamın fermuarı bozuldu.','Tamir ettirmeyi deneyebilirsin.'),('Bu sabah alarmı duymadım.','Umarım geç kalmamışsındır.'),('Pencereyi açınca içeri arı girdi.','Dikkatli ol, çıkması için bekle.'),('Dün gece çok tuhaf bir rüya gördüm.','Nasıl bir rüyaydı?'),('Arkadaşımla aramız düzeldi.','Buna çok sevindim.'),('Yemeğin tuzu fazla olmuş.','Bir dahaki sefere daha az koyarsın.'),('Bugün hiç dışarı çıkasım yok.','Evde dinlenmek de güzel olabilir.'),('Sana bir şey anlatmak istiyorum.','Tabii, seni dinliyorum.'),('Yeni aldığım kalemi bulamıyorum.','En son nerede kullandın?'),('Biraz yalnız kalmak istiyorum.','Tabii, kendine zaman ayır.'),('Otobüsü kaçırdım, canım sıkıldı.','Üzüldüm, umarım diğeri çabuk gelir.'),('Kedim bütün gün uyudu.','Demek bugün dinlenmek istemiş.'),('Çiçeğimin yeni yaprakları çıktı.','Ne güzel, iyi bakmışsın.'),('Bu sabah kahvaltı etmeyi unuttum.','Fırsat bulunca bir şeyler ye.'),('Kardeşime küçük bir sürpriz hazırladım.','Eminim çok mutlu olur.'),('İki renk arasında kararsız kaldım.','Hangi renkler arasında kaldın?'),('Bir süre konuşmak istemiyorum.','Peki, ne zaman istersen konuşuruz.'),('Kendime yeni bir defter aldım.','Güle güle kullan.'),('Yarın erkenden yola çıkacağım.','Şimdiden iyi yolculuklar.'),('Bugün çok güzel bir koku aldım.','Neyin kokusuydu?'),('Sonunda odamı toparladım.','Eline sağlık, iyi hissettirmiştir.'),('Küçük bir hata yaptım diye üzülüyorum.','Herkes hata yapabilir, kendine yüklenme.')]

def rows():
    out=[]
    for i,(q,a) in enumerate(PAIRS):
        m=[{'role':'user','text':q},{'role':'ahraz','text':a}];out.append({'source_id':f'fresh-authored-{i:02}','source_revision':1,'source_hash':digest(m),'messages':m})
    return out
