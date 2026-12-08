from speech_bank import *
class Session:
 def __init__(self,r):
  self.r=r;self.prefix=[BOS];self.raw='';self.visible='';self.memory='';self.calls=[];self.mode=False;self.buf='';self.done=False;self.error=None
 def fail(self,msg):self.error=msg;self.done=True
 def step(self,t):
  if self.done:return
  t=int(t)
  if t==EOS:
   if self.mode:self.fail('unfinished calc')
   else:self.done=True
   return
  if t in (PAD,BOS,RESULT,ENDRESULT):return self.fail('unexpected special token')
  if t>=V+len(self.r['words']) or t<0:return self.fail('invalid copy')
  s=tokenize(t,self.r['words']);self.raw+=s;self.prefix.append(t)
  if t==CALC:
   if self.mode or self.calls:return self.fail('extra call')
   self.mode=True;self.buf=''
  elif t==ENDCALC:
   if not self.mode:return self.fail('unexpected closing')
   try:v=number(calculate(self.buf));extra=result_ids(v)
   except (ValueError,SyntaxError,ZeroDivisionError,OverflowError):return self.fail('invalid arithmetic')
   self.calls.append(dict(kind='calc',argument=self.buf,result=v));self.prefix.extend(extra);self.visible+=v;self.memory+=v;self.mode=False
  elif t in (OCR,TRANSCRIBE):
   if self.mode or self.calls:return self.fail('extra call')
   kind='ocr' if t==OCR else 'transcribe';self.calls.append(dict(kind=kind,argument=None,result=None))
   if self.r['attachment']!=('image' if kind=='ocr' else 'audio'):return self.fail('attachment mismatch')
   self.memory+=s
  elif self.mode:self.buf+=s
  else:self.visible+=s;self.memory+=s
  if len(self.prefix)>=MAX_OUT:self.fail('generation budget')
 def finish(self):
  if not self.done:self.fail('generation budget')
  return dict(raw=self.raw,visible=self.visible,memory=self.memory,calls=self.calls,error=self.error,ended=self.done and self.error is None)
