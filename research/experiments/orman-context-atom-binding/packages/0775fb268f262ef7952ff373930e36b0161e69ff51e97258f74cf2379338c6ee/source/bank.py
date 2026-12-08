import re,string
W=24; C=16
VOC={c:i+2 for i,c in enumerate(dict.fromkeys(string.ascii_letters+string.digits+'çğıöşüâîûÇĞİÖŞÜÂÎÛ.,?!+-*/:’\'−_%[]();"–—…|'))}
TOKEN=re.compile(r'\d+(?:[.,]\d+)?|[^\W\d_]+|[^\s]',re.UNICODE)
