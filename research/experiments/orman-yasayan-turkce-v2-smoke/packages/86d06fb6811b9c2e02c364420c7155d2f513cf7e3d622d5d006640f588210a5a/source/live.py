from speech_bank import *
from harness import calculate
class Session:
 def __init__(self,r):
  self.r=r;self.prefix=[BOS];self.raw='';self.visible='';self.calls=[];self.mode=None;self.buf='';self.done=False;self.error=None
 def fail(self,msg):self.error=msg;self.done=True
 def step(self,t):
  if self.done:return
  t=int(t)
  if t==EOS:
   if self.mode:return self.fail('unfinished call')
   self.done=True;return
  if t in (PAD,BOS,RESULT,ENDRESULT):return self.fail('unexpected special token')
  try:s=token_text(t,self.r['words'])
  except ValueError as e:return self.fail(str(e))
  self.prefix.append(t);self.raw+=s
  if t in (CALC,OCR,TRANSCRIBE):
   if self.mode or self.calls:return self.fail('extra call')
   self.mode=t;self.buf=''
  elif t in (EQ,ENDOCR,ENDTRANSCRIBE):
   if self.mode!={EQ:CALC,ENDOCR:OCR,ENDTRANSCRIBE:TRANSCRIBE}[t]:return self.fail('wrong closing tag')
   try:
    if t==EQ:v=calculate(self.buf);extra=result_ids(v);self.visible+=v;kind='calc'
    else:
     kind='ocr' if t==ENDOCR else 'transcribe'
     if self.buf or self.r['inventory']!=['görsel' if kind=='ocr' else 'ses']:raise ValueError('attachment type or argument mismatch')
     v=None;extra=[];self.buf='attachments'
   except (ValueError,SyntaxError,KeyError,ZeroDivisionError,OverflowError) as e:return self.fail(type(e).__name__)
   self.calls.append({'kind':kind,'argument':self.buf,'result':v});self.prefix.extend(extra);self.mode=None
  elif self.mode:self.buf+=s
  else:self.visible+=s
  if len(self.prefix)>=MAX_OUT:self.fail('context budget')
 def finish(self):
  if not self.done:self.fail('generation budget')
  return dict(raw=self.raw,visible=self.visible,calls=self.calls,error=self.error,ended=self.done and self.error is None)
