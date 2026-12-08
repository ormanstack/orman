"""Fixed Turkish probes. Synthetic, not human-validated. Never used for selection."""
import re
import numpy as np
import text_data as T

# Explicit surface forms; support and query have disjoint roots and vowel harmony groups.
FRONT=[('şekerli','şekersiz'),('sütlü','sütsüz'),('biletli','biletsiz'),('peynirli','peynirsiz'),('etli','etsiz'),('sebzeli','sebzesiz'),('çilekli','çileksiz'),('zeytinli','zeytinsiz'),('çekirdekli','çekirdeksiz'),('kömürlü','kömürsüz'),('tüylü','tüysüz'),('güllü','gülsüz'),('biberli','bibersiz'),('kirli','kirsiz'),('renkli','renksiz'),('ücretli','ücretsiz')]
BACK=[('tuzlu','tuzsuz'),('yağlı','yağsız'),('ballı','balsız'),('salçalı','salçasız'),('baharatlı','baharatsız'),('soslu','sossuz'),('soğanlı','soğansız'),('kıymalı','kıymasız'),('mayalı','mayasız'),('yumurtalı','yumurtasız'),('yoğurtlu','yoğurtsuz'),('unlu','unsuz'),('aromalı','aromasız'),('katkılı','katkısız'),('boyalı','boyasız'),('paralı','parasız'),('tozlu','tozsuz'),('karlı','karsız'),('kumlu','kumsuz'),('dumanlı','dumansız')]
# Explicit cities with direction suffixes. Ankara is the fixed anchor in both sets.
SUP=[("İzmir'den","İzmir'e"),("Bursa'dan","Bursa'ya"),("Konya'dan","Konya'ya"),("Antalya'dan","Antalya'ya"),("Adana'dan","Adana'ya"),("Van'dan","Van'a"),("Samsun'dan","Samsun'a"),("Trabzon'dan","Trabzon'a")]
QUERY=[("İstanbul'dan","İstanbul'a"),("Eskişehir'den","Eskişehir'e"),("Edirne'den","Edirne'ye"),("Kars'tan","Kars'a"),("Mardin'den","Mardin'e"),("Sivas'tan","Sivas'a"),("Bolu'dan","Bolu'ya"),("Rize'den","Rize'ye"),("Sinop'tan","Sinop'a"),("Ordu'dan","Ordu'ya"),("Uşak'tan","Uşak'a"),("Aydın'dan","Aydın'a"),("Denizli'den","Denizli'ye"),("Mersin'den","Mersin'e"),("Tokat'tan","Tokat'a"),("Çorum'dan","Çorum'a"),("Isparta'dan","Isparta'ya"),("Burdur'dan","Burdur'a"),("Erzurum'dan","Erzurum'a"),("Amasya'dan","Amasya'ya")]
def morphology(pairs):
 return [T.norm(f'{w} olsun') for pair in pairs for w in pair], np.tile([0,1],len(pairs))
def direction(pairs):
 texts=[];labels=[]
 for source,dest in pairs:
  for a,b,label in [("Ankara'dan",dest,0),(source,"Ankara'ya",1)]:
   texts.extend([T.norm(f'{a} {b} bilet'),T.norm(f'{b} {a} bilet')]);labels.extend([label,label])
 return texts,np.array(labels)
def probes():
 return {'allomorph_presence':(*morphology(FRONT),*morphology(BACK)), 'case_direction_order':(*direction(SUP),*direction(QUERY))}
def evaluate(features):
 out={}
 for name,(support,sy,query,qy) in probes().items():
  assert not(set(support)&set(query));a=T.unit(features(support));b=T.unit(features(query));p=T.unit(np.stack([a[sy==i].mean(0) for i in (0,1)]));pred=(b@p.T).argmax(1);ok=pred==qy;group=2 if name=='allomorph_presence' else 4
  row=dict(correct=int(ok.sum()),total=len(ok),accuracy=float(ok.mean()),all_group_correct=float(ok.reshape(-1,group).all(1).mean()),groups=len(ok)//group,support_count=len(sy),predictions=pred.tolist(),truth=qy.tolist())
  if group==4:row['order_consistency']=float((pred[::2]==pred[1::2]).mean())
  out[name]=row
 # Contrastive role test: same event with reordered words vs swapped actor/patient.
 # Matched names and verbs; proper-name accusative explicitly written.
 names=[('Ali',"Ali'yi"),('Ayşe',"Ayşe'yi"),('Mert',"Mert'i"),('Ece',"Ece'yi"),('Deniz',"Deniz'i"),('Can',"Can'ı"),('Elif',"Elif'i"),('Selin',"Selin'i")]
 triples=[]
 for i in range(len(names)):
  for verb in ('aradı','gördü','uyardı'):
   a,aa=names[i];b,bb=names[(i+3)%len(names)]
   triples.append([T.norm(f'{a} {bb} {verb}'),T.norm(f'{bb} {a} {verb}'),T.norm(f'{b} {aa} {verb}')])
   triples.append([T.norm(f'{bb} {a} {verb}'),T.norm(f'{a} {bb} {verb}'),T.norm(f'{aa} {b} {verb}')])
 v=T.unit(features([t for triple in triples for t in triple])).reshape(len(triples),3,-1)
 same=(v[:,0]*v[:,1]).sum(1);reverse=(v[:,0]*v[:,2]).sum(1);margin=same-reverse;ok=margin>1e-6
 out['role_order_triplets']=dict(correct=int(ok.sum()),total=len(ok),accuracy=float(ok.mean()),ties=int((np.abs(margin)<=1e-6).sum()),mean_margin=float(margin.mean()),margins=margin.tolist(),limitation='Similarity preference, not parsing or human-validated semantic inference.')
 return out
def truncate(text,side):
 return ' '.join(w[:4] if side=='prefix4' else w[-4:] for w in re.findall(r'\w+',text))
def raw_char(texts):return np.stack([T.features(t)[1] for t in texts])
def hybrid(texts):return T.unit(np.stack([np.concatenate(T.features(t)) for t in texts]))
