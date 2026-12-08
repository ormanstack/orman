"""Controlled morphology generator. Gold morphology stays outside model features."""
import itertools
FAMILIES=('Yer ve yön','Varlık ve yokluk','Eylem biçimi')
LABELS=('hedef','konum','kaynak','var','yok','olumlu','olumsuz','ettirgen')
ROOTS={
 'train':(('ev','okul','park','orman','bahçe','salon','köy','mahalle'),('tuz','şeker','limon','bal','nar','biber','zeytin','nane'),('aç','yaz','çiz','boz','kır','sil','kaz','çöz')),
 'dev':(('oda','meydan','otel','çarşı'),('süt','un','yoğurt','tarçın'),('diz','süz','ez','döv')),
 'novel':(('sahil','depo','garaj','kiler','koridor','avlu','teras','han'),('kahve','kakao','salça','sirke','ceviz','fındık','susam','kimyon'),('bas','kes','ser','as','seç','sız','büz','sür')),
 'wug':(('zömel','püven','nıvar','gözelm','tavun','mepir','fözün','zabun'),('mölün','pazem','zıven','füral','gövün','nevalm','vözir','nuzem'),('mavaz','pöleç','zefim','nıvas','vömez','töşek','bemiz','fuzal'))}
# Some real verbs have lexically irregular causatives; use only listed productive -DIr/-tIr forms.
# Replace roots with natural attested causatives; synthetic forms use an explicitly defined mini-world.
ROOTS['novel']=(ROOTS['novel'][0],ROOTS['novel'][1],('bas','kes','as','seç','büz','sür','em','ör'))
# sürdür and ördür are acceptable causative forms in the controlled sense; emdir likewise.
TRAIN=(('Deniz {x} yürüdü.','Mert {x} koştu.','Ece {x} ilerledi.','Ali {x} yürüyordu.','Ayşe {x} koşuyordu.','Can {x} ilerledi.','Dün Deniz {x} yürüdü.','Bugün Mert {x} koştu.','Sonra Ece {x} ilerledi.','Bir ara Ali {x} yürüdü.','Az önce Ayşe {x} koştu.','Can da {x} ilerledi.'),('Bu karışım {x}.','Bu örnek {x}.','Şu karışım {x}.','Hazırlanan karışım {x}.','Denizinki {x}.','Mertinki {x}.','İlki {x}.','İkincisi {x}.','Bizimki {x}.','Onlarınki {x}.','Yeni karışım {x}.','Baktığım örnek {x}.'),('Deniz bunu {x}.','Mert onu {x}.','Ece bunu {x}.','Ali onu {x}.','Ayşe bunu {x}.','Can onu {x}.','Dün Deniz bunu {x}.','Bugün Mert onu {x}.','Az önce Ece bunu {x}.','Sonra Ali onu {x}.','Ayşe de bunu {x}.','Can da onu {x}.'))
DEV=(('Demin biri {x} yürüdü.','Bir çocuk {x} koştu.'),('Baktığım şey {x}.','Gönderdiğin örnek {x}.'),('Demin biri bunu {x}.','O kişi onu {x}.'))
AUDIT=(('Sabah Zeynep {x} yürüdü.','{x} koştu Selin.','Berk {x} ilerlemişti.'),('Şuradaki karışım {x}.','Sanırım bu {x}.','Bize gelen örnek {x}.'),('Zeynep bu işi {x}.','Selin de onu {x}.','Berk galiba bunu {x}.'))
V='aeıioöuü'
def vowel(s):return next(c for c in s[::-1] if c in V)
def a(s):return 'e' if vowel(s) in 'eiöü' else 'a'
def i(s):return dict(a='ı',ı='ı',e='i',i='i',o='u',u='u',ö='ü',ü='ü')[vowel(s)]
def d(s):return 't' if s[-1] in 'fstkçşhp' else 'd'
def past(s):return s+d(s)+i(s)
def forms(f,r):
 if f==0:return (r+('y' if r[-1] in V else '')+a(r),r+d(r)+a(r),r+d(r)+a(r)+'n')
 if f==1:return (r+'l'+i(r),r+'s'+i(r)+'z')
 return (past(r),past(r+'m'+a(r)),past(r+d(r)+i(r)+'r'))
def rows(pool,templates,groups=None,seed=0):
 import random
 out=[]
 for f,roots in enumerate(ROOTS[pool]):
  combinations=[(r,j) for j in range(len(templates[f])) for r in roots]
  if groups is not None:
   # Nested budgets, first round covers every root. Shuffle independently inside each template round.
   rng=random.Random(seed*100+f); combinations=[]
   for j in range(len(templates[f])):
    a=list(roots);rng.shuffle(a);combinations.extend((r,j) for r in a)
   combinations=combinations[:groups]
  for r,j in combinations:
   for k,x in enumerate(forms(f,r)):
    out.append({'id':f'{pool}-{f}-{r}-{j}-{k}','group':f'{pool}-{f}-{r}-{j}','family':f,'root':r,'target':x,'context':templates[f][j].format(x=x),'label':(0,3,5)[f]+k})
 return out
