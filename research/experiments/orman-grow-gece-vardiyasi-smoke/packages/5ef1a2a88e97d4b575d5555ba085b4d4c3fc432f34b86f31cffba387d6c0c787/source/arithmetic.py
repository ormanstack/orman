import ast, re
from fractions import Fraction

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
