"""Grow's first stage: source-preserving curriculum, contract checks and lesson previews.
No training, model updates, synthetic generation or real tool execution in this stage.
"""
import ast, hashlib, json, re
from collections import Counter
from fractions import Fraction

# These are manually selected source experiences, not generated sentences or an
# automated diagnosis. Independent exam evidence will be needed for diagnosis.
LESSONS={
 'false_trigger':{'title':'Yanlış araç tetikleme','ids':['chat-08','chat-10','chat-11','chat-12','calc-10','ocr-19']},
 'context':{'title':'Dosya türüne göre araç seçme','ids':['ocr-19','transcribe-09','chat-11','ocr-17','transcribe-13']},
 'missing_attachment':{'title':'Eksik dosyayı fark etme','ids':['ocr-05','transcribe-04','ocr-08','transcribe-08','chat-19']},
 'followup':{'title':'Önceki işlemi ve düzeltmeyi anlama','ids':['calc-02','calc-04','calc-05','calc-10','calc-16','calc-19']},
 'syntax':{'title':'Matematik çağrı sözdizimi','ids':['calc-01','calc-04','calc-07','calc-12','calc-15','calc-20']},
}

def calculate(expression):
    """Exact rational arithmetic, decimal literals allowed; never eval()."""
    if not isinstance(expression,str) or len(expression)>80 or not re.fullmatch(r'[0-9.()+*/\- ]+',expression):raise ValueError('Geçersiz ifade')
    expression=expression.strip();tree=ast.parse(expression,mode='eval')
    if sum(1 for _ in ast.walk(tree))>32:raise ValueError('İfade çok karmaşık')
    def bounded(v):
        if abs(v)>10**12 or v.denominator>10**12:raise ValueError('Sınır dışı')
        return v
    def visit(n):
        if isinstance(n,ast.Constant) and type(n.value) in (int,float):
            text=ast.get_source_segment(expression,n)
            if not re.fullmatch(r'(?:\d+(?:\.\d*)?|\.\d+)',text):raise ValueError('Geçersiz sayı')
            return bounded(Fraction(text))
        if isinstance(n,ast.UnaryOp) and isinstance(n.op,(ast.UAdd,ast.USub)):
            v=visit(n.operand);return bounded(-v if isinstance(n.op,ast.USub) else v)
        if isinstance(n,ast.BinOp):
            a,b=visit(n.left),visit(n.right)
            if isinstance(n.op,ast.Add):v=a+b
            elif isinstance(n.op,ast.Sub):v=a-b
            elif isinstance(n.op,ast.Mult):v=a*b
            elif isinstance(n.op,ast.Div):v=a/b
            else:raise ValueError('Desteklenmeyen işlem')
            return bounded(v)
        raise ValueError('Desteklenmeyen ifade')
    return visit(tree.body)

def load(root):
    web=root/'web';bank=json.loads((web/'grow-seed.json').read_text());registry=json.loads((web/'tool-registry.json').read_text())
    if bank['registry_version']!=registry['registry_version']:raise ValueError('Araç sözleşmesi sürümü değişmiş; Grow bankası yeniden doğrulanmalı.')
    if hashlib.sha256((web/'grow-source.txt').read_bytes()).hexdigest()!=bank['source_sha256']:raise ValueError('Grow kaynak metni değişmiş.')
    contracts={t['id']:t['call'] for t in registry['tools']}
    if contracts['calc']['open']!='[calc]' or contracts['calc']['close']!='[/calc]' or any(contracts[t]['kind']!='single_special_token' or contracts[t]['open']!='['+t+']' or contracts[t]['close'] is not None for t in ('ocr','transcribe')):raise ValueError('Grow sözleşmeleri uyumsuz.')
    counts=Counter();checks=Counter();seen=set()
    for e in bank['examples']:
        if e['id'] in seen or e['source']!=bank['source_id'] or e['review'] not in ('candidate','hold'):raise ValueError('Geçersiz deneyim')
        seen.add(e['id']);counts[e['skill']]+=1;checks[e['review']]+=1
        turns=e['turns']
        if not turns or len(turns)%2:raise ValueError('Eksik konuşma')
        active_attachment=None
        for u,a in zip(turns[::2],turns[1::2]):
            if u['role']!='user' or a['role']!='assistant' or u['attachment'] not in (None,'image','audio'):raise ValueError('Geçersiz rol veya ek')
            active_attachment=u['attachment'] or active_attachment
            seg=a['segments'];checks['assistant_turns']+=1
            if len([x for x in seg if x['kind']=='call'])>1:raise ValueError('Bu çekirdek tek çağrı bekler')
            for i,x in enumerate(seg):
                k=x['kind']
                if k=='text':continue
                if k=='call':
                    t=x['tool'];checks['calls']+=1
                    if t=='calc':
                        y=seg[i+1] if i+1<len(seg) else {}
                        if y.get('kind')!='result' or y.get('loss') is not False or calculate(x['argument'])!=Fraction(y['text']):raise ValueError('Hesap sonucu uyuşmuyor: '+e['id'])
                        checks['calc_results']+=1
                    elif t in ('ocr','transcribe'):
                        if 'argument' in x or active_attachment!=('image' if t=='ocr' else 'audio'):raise ValueError('Dosya sözleşmesi uyuşmuyor: '+e['id'])
                        checks[t]+=1
                    else:raise ValueError('Tanımsız araç')
                elif k=='result':
                    if i==0 or seg[i-1].get('tool')!='calc' or x.get('loss') is not False:raise ValueError('Bağımsız sonuç tokenı')
                else:raise ValueError('Geçersiz segment')
    if counts!={'chat':20,'calc':20,'ocr':20,'transcribe':20}:raise ValueError('Çekirdek deneyim dağılımı hatalı')
    bank['summary']={'counts':dict(counts),'checks':dict(checks),'training_ready':False,'status':'Bağımsız sınav ve öğretim smoke testi bekleniyor.'}
    bank['lessons']=[{'id':k,'title':v['title'],'count':len(v['ids'])} for k,v in LESSONS.items()]
    return bank

def lesson(root,key):
    if key not in LESSONS:raise ValueError('Bilinmeyen hata türü')
    bank=load(root);byid={e['id']:e for e in bank['examples']};l=LESSONS[key];records=[byid[i] for i in l['ids']]
    if any(e['review']!='candidate' for e in records):raise ValueError('İnceleme bekleyen deneyim ders olamaz')
    return {'id':key,'title':l['title'],'examples':records,'status':'Kaynak örneklerden elle seçilmiş ders taslağı; model teşhisi veya eğitim yapılmadı.'}
