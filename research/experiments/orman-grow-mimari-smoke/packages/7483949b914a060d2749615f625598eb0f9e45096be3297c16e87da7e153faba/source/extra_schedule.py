"""Sequential experiment stages and annotation-only training targets."""
import ast
import numpy as np
from speech_bank import CALC,ENDCALC,OCR,TRANSCRIBE
from night_schedule import CONDITIONS
SEEDS=(42,43,44,45,46)
EXTRA=[('Anlam Haritası', [('Araç tokenı ağırlıklı kayıp',160,'family','weighted'),('Yardımcı araç ve işlem hedefi',160,'family','auxiliary')]),
       ('Döngüsel Beyin',[('Dört bağımsız katman',160,'family','deep_distinct'),('İki katman, iki döngü',160,'family','deep_shared')]),
       ('Doğru Sayıyı Bul',[('Ayrı üretim / kopya kapısı',160,'family','pointer_gate'),('Aday sayı seçimi / kopya kapısı',160,'family','pointer_numeric')])]
STAGES=[('Gece Vardiyası I',[(a,w,p,'baseline') for a,w,p in CONDITIONS])]+EXTRA
JOBS=[(stage,seed,c) for stage,conds in STAGES for seed in SEEDS for c in conds]
ROUTES={'none':0,'calc':1,'ocr':2,'transcribe':3}
OPS={ast.Add:0,ast.Sub:1,ast.Mult:2,ast.Div:3}
def annotations(rows,y,mask):
    route=np.zeros(len(rows),np.int32);op=np.zeros(len(rows),np.int32);active=np.zeros(len(rows),np.float32);weight=mask.astype(np.float32).copy()
    for i,r in enumerate(rows):
        calls=[s for s in r['segments'] if s['kind']=='call'];route[i]=ROUTES[calls[0]['tool'] if calls else 'none']
        if calls and calls[0]['tool']=='calc':
            tree=ast.parse(calls[0]['argument'],mode='eval');types={type(n.op) for n in ast.walk(tree) if isinstance(n,ast.BinOp)}
            op[i]=OPS.get(next(iter(types)),4) if len(types)==1 else (4 if types else 5);active[i]=1
        in_calc=False
        for j,t in enumerate(y[i]):
            if t==CALC:in_calc=True
            if in_calc or t in (OCR,TRANSCRIBE):weight[i,j]*=2
            if t==ENDCALC:in_calc=False
    return route,op,active,weight
