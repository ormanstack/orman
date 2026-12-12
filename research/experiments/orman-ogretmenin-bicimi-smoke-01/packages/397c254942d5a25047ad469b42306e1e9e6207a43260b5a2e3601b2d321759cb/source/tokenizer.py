"""Versioned tokenizer contract. No normalization, no vocabulary fitting on test."""
import string
class CharacterTokenizer:
    kind='unicode-char-v1'
    def __init__(self):
        self.tokens=['<PAD>','<USER>','<AHRAZ>','<END>']+list(dict.fromkeys(string.ascii_letters+string.digits+string.punctuation+' \n\tçğıöşüÇĞİÖŞÜâîûÂÎÛ’‘“”–—…'))
        self.ids={t:i for i,t in enumerate(self.tokens)}
        self.pad,self.user,self.ahraz,self.end=range(4)
    def encode(self,text):
        if any(c not in self.ids for c in text): raise ValueError('Bu tokenizer tarafından desteklenmeyen karakter var.')
        return [self.ids[c] for c in text]
    def decode(self,ids):
        return ''.join(self.tokens[i] for i in ids if i>=4)
    def config(self): return {'kind':self.kind,'tokens':self.tokens}
    def vocab_size(self): return len(self.tokens)

def build_tokenizer(kind='unicode-char-v1'):
    if kind!='unicode-char-v1': raise ValueError('Henüz uygulanmamış tokenizer: '+kind)
    return CharacterTokenizer()

class BPETokenizer(CharacterTokenizer):
    """Deterministic, within whitespace-delimited spans; base alphabet unchanged."""
    kind='unicode-bpe-v1'
    def __init__(self,merges=()):
        super().__init__(); self.merges=[]
        for a,b in merges:
            if a not in self.ids or b not in self.ids or self.ids[a]<4 or self.ids[b]<4 or any(c.isspace() for c in a+b) or a+b in self.ids: raise ValueError('Invalid BPE merge')
            self.merges.append([a,b]); self.ids[a+b]=len(self.tokens);self.tokens.append(a+b)
    @staticmethod
    def apply(seq,a,b):
        out=[];i=0
        while i<len(seq):
            if i+1<len(seq) and seq[i]==a and seq[i+1]==b:out.append(a+b);i+=2
            else:out.append(seq[i]);i+=1
        return out
    @classmethod
    def fit(cls,texts,limit=48,min_count=3):
        from collections import Counter
        import re
        base=CharacterTokenizer();words=Counter()
        for s in texts:
            base.encode(s)
            words.update(re.findall(r'\S+',s))
        seqs=[(list(w),n) for w,n in sorted(words.items())];merges=[];existing=set(base.tokens)
        for _ in range(limit):
            counts=Counter()
            for seq,n in seqs:
                for a,b in zip(seq,seq[1:]):
                    if a+b not in existing: counts[a,b]+=n
            if not counts:break
            a,b=min(counts,key=lambda p:(-counts[p],p))
            if counts[a,b]<min_count:break
            merges.append((a,b));existing.add(a+b);seqs=[(cls.apply(s,a,b),n) for s,n in seqs]
        return cls(merges)
    def encode(self,text):
        base=CharacterTokenizer();base.encode(text);s=list(text)
        for a,b in self.merges:s=self.apply(s,a,b)
        return [self.ids[x] for x in s]
    def config(self):return {'kind':self.kind,'tokens':self.tokens,'merges':self.merges}

def restore_tokenizer(config):
    if config.get('kind')=='unicode-char-v1':t=CharacterTokenizer()
    elif config.get('kind')=='unicode-bpe-v1' and isinstance(config.get('merges'),list) and len(config['merges'])<=1024:t=BPETokenizer(config['merges'])
    else:raise ValueError('Unsupported tokenizer')
    if t.config()!=config:raise ValueError('Tokenizer configuration mismatch')
    return t
