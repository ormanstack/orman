import itertools,random,hashlib
NAMES=['Barış','Derya','Aslı','Cem','İrem','Burak','Seda','Onur']
ACC=["Barış'ı","Derya'yı","Aslı'yı","Cem'i","İrem'i","Burak'ı","Seda'yı","Onur'u"]
def roles():
    groups=list(itertools.combinations(range(8),2));random.Random(1009).shuffle(groups)
    result={k:[] for k in ('train','val','final')}
    for k,g in enumerate(groups):
        split='train' if k<16 else 'val' if k<22 else 'final'
        verb={'train':'çağırdı','val':'selamladı','final':'ziyaret etti'}[split]
        for i,j in (g,g[::-1]):
            for statement in (f'{NAMES[i]} {ACC[j]} {verb}.',f'{ACC[j]} {NAMES[i]} {verb}.'):
                questions={'train':('Bunu yapan kim?','Eylem kime yapıldı?'),'val':('Eylemi kim yaptı?','Eylemin yöneldiği kişi kim?'),'final':('Bu işi yapan kişinin adı ne?','Bu işin yöneldiği kişinin adı ne?')}[split]
                group=f'{k}:{i}:{j}:{statement}'
                for z,(q,answer,other) in enumerate(zip(questions,(NAMES[i],NAMES[j]),(NAMES[j],NAMES[i]))):
                    result[split].append({'q':statement+' '+q,'a':answer,'negative':other,'wrong_q':statement+' '+questions[1-z],'group':group})
    return result

def facts():
    names=['Neruva','Pelumi','Toravi','Zemira','Roveki','Dunela','Fesori','Lomati','Seruva','Virelo','Kunepi','Mavero','Tavuni','Reloki','Puvema','Zoleri','Vunati','Koremi','Sireva','Lenupo','Bavuri','Moneti','Darovu','Yelami']
    labels=['mavi','sarı','yeşil','kırmızı']*6;random.Random(2031).shuffle(labels)
    return [{'id':i,'name':n,'a':v,'train':f'Deney kasabasındaki {n} istasyonunun rengi nedir?','diag':f'{n} istasyonu hangi renktedir?','final':f'Hayali {n} durağı için hangi renk kaydedildi?'} for i,(n,v) in enumerate(zip(names,labels))]

def pairs(rows):return [(r['q'],r['a']) for r in rows]
