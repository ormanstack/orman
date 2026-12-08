"""Pre-registered independent blocks. No results from one block choose the next."""
NAT=10800; PRE=480; BATCH=8; SEEDS=(42,43,44); STEPS=3*PRE+NAT+NAT//2
# arm: (mode, weak loss, human batches per six, training variation, replay timing)
BASE=('F',True,2,'base','interleaved')
BLOCKS=(
 ('01-focus','Hedef bulma',{'P':('P',False,2,'base','interleaved'),'F':('F',False,2,'base','interleaved')}),
 ('02-weak','İnsan cevabından hedef öğrenme',{'F':('F',False,2,'base','interleaved'),'H':BASE}),
 ('03-context','Yerel veya bağlamsal hedef',{'H':BASE,'J':('G',True,2,'base','interleaved')}),
 ('04-human','İnsan derslerinin oranı',{'H':BASE,'H67':('F',True,4,'base','interleaved')}),
 ('05-syntax','Anlatım çeşitliliği',{'H':BASE,'VAR':('F',True,2,'syntax','interleaved')}),
 ('06-repeat','Aynı değer farklı kaynak',{'H':BASE,'REP':('F',True,2,'repeat','interleaved')}),
 ('07-turns','Mesajlara dağıtılmış bilgi',{'H':BASE,'TURN':('F',True,2,'turns','interleaved')}),
 ('08-replay','Tekrarın zamanlaması',{'H':BASE,'BURST':('F',True,2,'base','burst')}),
 ('09-properties','Bir nesnenin çoklu özellikleri',{'CTRL':('G',True,2,'base','interleaved'),'PROP':('G',True,2,'extra','interleaved')}),
 ('10-groups','İsimsiz toplu istekler',{'CTRL':('B',True,2,'base','interleaved'),'GROUP':('B',True,2,'extra','interleaved')}),
 ('11-new-human','Yeni insan dersleri ve çoklu hedefler',{'CTRL':('G',True,2,'base','interleaved'),'HUMAN':('G',True,2,'base','interleaved')}),
)
TOTAL=sum(len(a)*len(SEEDS) for _,_,a in BLOCKS)

def schedule(seed,ns,nh,human_slots,nat=NAT):
    import numpy as np
    # Separate streams: same human/synthetic sequence prefix even at changed ratio.
    sr=np.random.default_rng(seed+4000);hr=np.random.default_rng(seed+5000)
    # slots 2,5 for one third; 1,2,4,5 for two thirds.
    hs={2,5} if human_slots==2 else {1,2,4,5}
    return [(i%6 in hs,(hr.integers(nh,size=BATCH) if i%6 in hs else sr.integers(ns,size=BATCH))) for i in range(nat)]

def replay_count(step,timing):
    return int(step%2==0) if timing=='interleaved' else (3 if step%6==0 else 0)
