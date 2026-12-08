"""Bounded arithmetic. Only the tool result is returned; no language rules."""
import ast,re
from fractions import Fraction

def calculate(expression):
    if not isinstance(expression,str) or len(expression)>80 or not re.fullmatch(r'[0-9+*/()\- ]+',expression):
        raise ValueError('invalid arithmetic')
    tree=ast.parse(expression.strip(),mode='eval')
    if sum(1 for _ in ast.walk(tree))>32:raise ValueError('too complex')
    def visit(n):
        if isinstance(n,ast.Constant) and type(n.value) is int and abs(n.value)<=10**9:return Fraction(n.value)
        if isinstance(n,ast.UnaryOp) and isinstance(n.op,(ast.UAdd,ast.USub)):
            v=visit(n.operand);return -v if isinstance(n.op,ast.USub) else v
        if isinstance(n,ast.BinOp):
            a,b=visit(n.left),visit(n.right)
            if isinstance(n.op,ast.Add):v=a+b
            elif isinstance(n.op,ast.Sub):v=a-b
            elif isinstance(n.op,ast.Mult):v=a*b
            elif isinstance(n.op,ast.Div):v=a/b
            else:raise ValueError('unsupported operator')
            if abs(v)>10**9 or v.denominator>10**9:raise ValueError('result out of range')
            return v
        raise ValueError('unsupported expression')
    return str(visit(tree.body))
