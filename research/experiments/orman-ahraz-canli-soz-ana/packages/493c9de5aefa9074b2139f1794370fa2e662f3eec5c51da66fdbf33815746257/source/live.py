"""Live decoder intervention, independent of gold expressions and suffix labels."""
from speech_bank import BOS,EOS,PAD,MAX_OUT,CALC,EQ,RESULT,ENDRESULT,result_ids,token_text,hide_result
from harness import calculate
class Session:
    def __init__(self,words,hidden=False):
        self.hidden=hidden;self.words=words;self.prefix=[BOS];self.generated=[];self.visible='';self.raw='';self.expr=None;self.calls=[];self.done=False;self.error=None;self.tail=''
    def fail(self,msg):self.error=msg;self.done=True
    def step(self,t):
        if self.done:return
        t=int(t);self.generated.append(t)
        if t in (BOS,PAD,RESULT,ENDRESULT):return self.fail('unexpected special token')
        if t==EOS:
            if self.expr is not None:return self.fail('unterminated call')
            self.done=True;return
        try:s=token_text(t,self.words)
        except ValueError as e:return self.fail(str(e))
        self.prefix.append(t);self.raw+=s
        if t==CALC:
            if self.expr is not None or len(self.calls)>=1:return self.fail('nested or extra call')
            self.expr=''
        elif t==EQ:
            if self.expr is None:return self.fail('stray closing tag')
            try:value=calculate(self.expr);extra=result_ids(value)
            except (ValueError,SyntaxError,ZeroDivisionError,OverflowError,KeyError) as e:return self.fail(type(e).__name__)
            if self.hidden:extra=hide_result(extra)
            self.calls.append({'expression':self.expr,'result':value,'injected_ids':extra});self.prefix.extend(extra);self.visible+=value;self.expr=None
        elif self.expr is not None:self.expr+=s
        else:
            self.visible+=s
            if self.calls:self.tail+=s
        if len(self.prefix)>=MAX_OUT:self.fail('context budget exhausted')
    def finish(self):
        if not self.done:self.fail('generation budget exhausted')
        return {'raw':self.raw,'visible':self.visible,'calls':self.calls,'tail':self.tail,'error':self.error,'ended':self.error is None and self.done}
