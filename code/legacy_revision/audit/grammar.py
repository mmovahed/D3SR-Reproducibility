"""Original D3SR five-action grammar, depth limit four. Parse safely using AST."""
import ast
import hashlib
import re
import collections

def decode(actions, max_depth=4):
    a=collections.deque(actions)
    n=[0]
    def const():
        i=n[0]; n[0]+=1
        return 'w_%d'%i
    def var():
        return ('x','t')[a.popleft()%2] if a else '<var>'
    def op():
        return ('+','*','-')[a.popleft()%3] if a else '<op>'
    def pre():
        return ('sin','exp','log')[a.popleft()%3] if a else '<pre_op>'
    def ex(depth):
        if not a: return '<expr>'
        c=a.popleft()
        if depth>=max_depth: return var() if c%3 else const()
        if c in (0,1):
            # Preserve original production ordering and Python precedence.
            s='%s %s %s'%(ex(depth+1),op(),ex(depth+1))
            return '('+s+')' if c==1 else s
        if c==2: return '%s(%s)'%(pre(),ex(depth+1))
        if c==3: return var()
        return const()
    return ex(0)

def terminal(expr): return '<' not in expr
def canonical(expr):
    """Key includes typed AST (not algebraic canonicalization)."""
    return ast.dump(ast.parse(expr,mode='eval').body, annotate_fields=True, include_attributes=False)
def names(expr): return sorted(set(re.findall(r'\bw_\d+\b',expr)),key=lambda x:int(x[2:]))
def validity(expr):
    if not terminal(expr): return 'incomplete'
    try: tree=ast.parse(expr,mode='eval')
    except SyntaxError: return 'invalid'
    ns={x.id for x in ast.walk(tree) if isinstance(x,ast.Name)}
    if not {'x','t'}.issubset(ns) or not names(expr): return 'invalid'
    return 'valid'

def key(expr):
    return hashlib.sha256(canonical(expr).encode('utf-8')).hexdigest()

def fitted(expr, coeff):
    return re.sub(r'\bw_\d+\b',lambda m:'(%.17g)'%float(coeff[m.group()]),expr)

# Dual values (u, u_x, u_xx, u_t). Backend can be NumPy or Torch.
# Products and unary derivatives remain differentiable w.r.t. coefficients.
def evaluate(expr,x,t,coeff,backend):
    tree=ast.parse(expr,mode='eval').body if isinstance(expr,str) else expr
    zero=x*0+t*0
    one=zero+1
    def visit(n):
        if isinstance(n,ast.Name):
            if n.id=='x': return (x+zero,one,zero,zero)
            if n.id=='t': return (t+zero,zero,zero,one)
            if n.id in coeff: return (coeff[n.id]+zero,zero,zero,zero)
            raise ValueError('unknown symbol: '+n.id)
        # ast.Num works in Python 3.7 and later.
        if isinstance(n,ast.Num): return (zero+n.n,zero,zero,zero)
        if isinstance(n,ast.UnaryOp) and isinstance(n.op,ast.USub):
            return tuple(-q for q in visit(n.operand))
        if isinstance(n,ast.BinOp):
            a,b=visit(n.left),visit(n.right)
            if isinstance(n.op,ast.Add): return tuple(k+l for k,l in zip(a,b))
            if isinstance(n.op,ast.Sub): return tuple(k-l for k,l in zip(a,b))
            if isinstance(n.op,ast.Mult):
                u,x1,x2,ut=a; v,y1,y2,vt=b
                return u*v,x1*v+u*y1,x2*v+2*x1*y1+u*y2,ut*v+u*vt
            raise ValueError('operator')
        if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and len(n.args)==1 and not n.keywords:
            u,ux,uxx,ut=visit(n.args[0]); f=n.func.id
            if f=='sin': v=backend.sin(u); p=backend.cos(u); q=-v
            elif f=='exp': v=backend.exp(u); p=v; q=v
            elif f=='log': v=backend.log(u); p=1/u; q=-1/(u*u)
            else: raise ValueError('unknown function')
            return v,p*ux,q*ux*ux+p*uxx,p*ut
        raise ValueError('unsupported expression')
    return visit(tree)
