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
