import numpy as np
ROOTS='kitap ağaç sokak çiçek köy su göl ev kapı okul araba pencere masa kedi köpek defter kalem taş kuş balık yaprak bahçe çocuk bulut yağmur güneş yıldız deniz dağ orman çimen toprak çanta ayakkabı bardak tabak kaşık çatal bıçak tencere dolap yatak yorgan yastık sandalye koltuk perde halı duvar tavan zemin oda mutfak banyo çatı yol köprü tren gemi uçak otobüs bisiklet motor tekerlek lastik ip tel çivi tahta demir altın gümüş bakır elma armut muz üzüm kiraz erik şeftali kavun karpuz portakal limon soğan patates domates biber salatalık havuç fasulye ekmek peynir zeytin yumurta süt yoğurt pilav çorba tuz şeker un fırın soba saatçi oyuncak bebek top kutu çöp sepet süpürge kova sünger havlu sabun tarak ayna göz kulak burun el ayak diz kol saç diş baş parmak omuz bilek yüz boyun ağız dudak dil yanak kirpik tırnak çene'.split()
V='aeıioöuü'; BACK='aıou'; HARD='fstkçşhp'; OPS=['PL','LOC','ABL']; COMBOS=['PL+LOC','PL+ABL']; TASKS=OPS+COMBOS
def lastv(w):return next((x for x in w[::-1] if x in V),'?')
def standard(w,o):
 a='a' if lastv(w) in BACK else 'e';d='t' if w[-1] in HARD else 'd'
 return 'l'+a+'r' if o=='PL' else d+a+('n' if o=='ABL' else '')
def truth(w,o,exceptions):
 cur=w
 for q in o.split('+'):cur+=exceptions.get((cur,q),standard(cur,q))
 return cur[len(w):]
def nonce(r,n,used):
 out=[]
 while len(out)<n:
  w=''.join([str(r.choice(list('bcdgklmnprstvyzçş'))),str(r.choice(list(V))),str(r.choice(list('bdfgklmnprstvyzçş'))),str(r.choice(list(V))),str(r.choice(list('bdfgklmnprstvyzçş')+['']))])
  if w not in used:used.add(w);out.append(w)
 return out

