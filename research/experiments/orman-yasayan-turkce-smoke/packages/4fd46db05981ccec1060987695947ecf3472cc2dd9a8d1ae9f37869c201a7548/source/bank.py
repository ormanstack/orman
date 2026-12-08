import re
W=40; C=24
VOC={c:i+2 for i,c in enumerate('abcdefghijklmnopqrstuvwxyzçğıöşüâîûABCDEFGHIJKLMNOPQRSTUVWXYZÇĞİÖŞÜÂÎÛ0123456789.,?!+-*/:’\'−_%[]')}
TOKEN=re.compile(r'[a-zA-ZçğıöşüÇĞİÖŞÜ]+_[0-9]+\.(?:png|jpg|pdf)|\d+|[^\W\d_]+|[^\s]',re.UNICODE)
