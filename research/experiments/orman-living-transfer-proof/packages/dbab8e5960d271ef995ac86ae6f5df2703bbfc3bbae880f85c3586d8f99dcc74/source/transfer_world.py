"""Controlled adaptation pilot. Families 6/7 reused, 8/9 newly authored. No Collect."""
import world as w
FRESH='''
Projektör kapandı|Projektör kapanır|projektörün kapanması|perdeyi topladım|perdeyi toplarım
Çorba soğudu|Çorba soğur|çorbanın soğuması|tencereyi ısıttım|tencereyi ısıtırım
Asansör durdu|Asansör durur|asansörün durması|merdiveni kullandım|merdiveni kullanırım
Telefon çaldı|Telefon çalar|telefonun çalması|odadan çıktım|odadan çıkarım
Fidan kurudu|Fidan kurur|fidanın kuruması|bahçıvanı aradım|bahçıvanı ararım
Perde yırtıldı|Perde yırtılır|perdenin yırtılması|yenisini diktim|yenisini dikerim
Pil boşaldı|Pil boşalır|pilin boşalması|şarja taktım|şarja takarım
Yazıcı durdu|Yazıcı durur|yazıcının durması|kâğıt haznesine baktım|kâğıt haznesine bakarım
Yoğurt ekşidi|Yoğurt ekşir|yoğurdun ekşimesi|kâseyi boşalttım|kâseyi boşaltırım
Çivi eğildi|Çivi eğilir|çivinin eğilmesi|penseyi aldım|penseyi alırım
Kutu açıldı|Kutu açılır|kutunun açılması|içindekileri saydım|içindekileri sayarım
Deniz kabardı|Deniz kabarır|denizin kabarması|iskeleye yaklaşmadım|iskeleye yaklaşmam
Tül kirlendi|Tül kirlenir|tülün kirlenmesi|yıkamaya götürdüm|yıkamaya götürürüm
Makas köreldi|Makas körelir|makasın körelmesi|bilemeye verdim|bilemeye veririm
Şişe boşaldı|Şişe boşalır|şişenin boşalması|sürahiyi doldurdum|sürahiyi doldururum
Fırça dağıldı|Fırça dağılır|fırçanın dağılması|yedek fırçayı çıkardım|yedek fırçayı çıkarırım
'''
w.SCENES.extend([x.split('|') for x in FRESH.strip().splitlines()]);w.SPLITS['fresh']=range(56,72)
w.FAMILIES.extend([
 [('{a}. Buna bağlı olarak {b}.','buna bağlı olarak'),('{b}; bunun nedeni {n}.','bunun nedeni'),('{a}. Bunun hemen ardından {b}.','bunun hemen ardından'),('{b}. Daha öncesinde {a}.','daha öncesinde')],
 [('{a}; bunun neticesinde {b}.','bunun neticesinde'),('{b}. Sebebi {n}.','sebebi'),('{a}. Bir sonraki adımda {b}.','bir sonraki adımda'),('{b}; bundan daha önce {a}.','bundan daha önce')],
])
FAMILIES=(6,7,8,9); KS=(0,1,3,4,10)
def bridge(f,seed,k):
 import numpy as np
 ix=list(np.random.default_rng([seed,f,889]).permutation(list(w.SPLITS['train']))[:k]);return [r for r in w.rows('train',[f]) if r['scene'] in ix]
def fresh(f):return w.rows('fresh',[f])
def overlap(base,rows):
 markers={r['marker'] for r in base};chars=lambda x:{x[i:i+n] for n in (2,3) for i in range(len(x)-n+1)};known=set().union(*(chars(x) for x in markers));return {m:len(chars(m)&known)/max(1,len(chars(m))) for m in sorted({r['marker'] for r in rows})}
