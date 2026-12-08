import re,string
W=48; C=32
VOC={c:i+2 for i,c in enumerate(dict.fromkeys(string.ascii_letters+string.digits+'çğıöşüâîûÇĞİÖŞÜÂÎÛ.,?!+-*/:’\'−_%[]();"–—…|'))}
TOKEN=re.compile(r'\d+(?:[.,]\d+)?|[^\W\d_]+|[^\s]',re.UNICODE)
