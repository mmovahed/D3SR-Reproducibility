"""Six manuscript cases; fractional cases deliberately revised. NumPy/Torch dual backend."""
import math
import numpy as np
from .grammar import evaluate
ALPHA=0.9
CASE_MAP={1:1,2:3,3:4,4:5,5:6,6:7}

def mittag_leffler(t,alpha=ALPHA):
    t=np.asarray(t,dtype=np.float64)
    z=t**alpha
    out=np.ones_like(t)
    for k in range(1,100):
        term=z**k*math.exp(-math.lgamma(1+alpha*k))
        out+=term
        if np.max(np.abs(term))<1e-16: break
    return out

def exact(case,x,t,alpha=ALPHA):
    x=np.asarray(x); t=np.asarray(t)
    if case==1:return x+t
    if case==2:return x/(1+t)
    if case==3:return x*np.exp(t)
    if case==4:return x*x*np.exp(t)
    if case==5:return x+t+x*x*t
    if case==6:return (1+x)*mittag_leffler(t,alpha)
    raise ValueError(case)

def l1_matrix(n,alpha=ALPHA):
    if n<1 or not 0<alpha<1: raise ValueError('bad L1 grid')
    # matrix transforms n adjacent differences to derivative at t_1..t_n.
    k=np.arange(n,dtype=float); b=(k+1)**(1-alpha)-k**(1-alpha)
    H=np.zeros((n,n),dtype=float)
    for j in range(n): H[j,:j+1]=b[j::-1]
    return H.T*(n**alpha/math.gamma(2-alpha))

def grid(case,nx,nt,kind='train',alpha=ALPHA):
    if nx<2 or nt<2: raise ValueError('grid requires >=2 points/subintervals')
    end=2.0 if case>=5 else 1.0
    left=0.001 if case==4 else 0.0
    if kind=='test':
        # Shifted spatial interior. Fractional time grid always starts at zero.
        x=left+(np.arange(nx)+0.3819660112501051)*(end-left)/nx
        t=(np.arange(nt)+0.6180339887498949)/nt if case<5 else np.linspace(0,1,nt+1)
    else:
        x=np.linspace(left,end,nx)
        t=np.linspace(0,1,nt+1 if case>=5 else nt)
    xx,tt=np.meshgrid(x,t,indexing='ij')
    if kind=='test':
        xb=((np.arange(nx)+0.271828)*end/nx)[:,None]
        tb=((np.arange(nt)+0.414214)/nt)[None,:]
    else:
        xb=np.linspace(0,end,nx)[:,None]
        tb=np.linspace(0,1,nt+1 if case>=5 else nt)[None,:]
    return dict(x=xx,t=tt,ic_x=xb,ic_t=np.zeros_like(xb),bc_t=tb,
                bc_l=np.zeros_like(tb),bc_r=np.full_like(tb,end),
                ic=exact(case,xb,np.zeros_like(xb),alpha),
                bl=exact(case,np.zeros_like(tb),tb,alpha),
                br=exact(case,np.full_like(tb,end),tb,alpha),
                ref=exact(case,xx,tt,alpha),
                L=l1_matrix(nt,alpha) if case>=5 else np.zeros((1,1)))

def residual(case,vals,g,alpha=ALPHA):
    u,ux,uxx,ut=vals; x,t=g['x'],g['t']
    if case==1:return ut-ux-uxx
    if case==2:
        # (3.5 u²)_x - (x u²)_xx
        return ut+7*u*ux-4*u*ux-2*x*(ux*ux+u*uxx)
    if case==3:return ut-x*ux-x*x*uxx/2
    if case==4:
        # ((4u/x-x/3)u)_x - (u²)_xx
        return ut+8*u*ux/x-4*u*u/(x*x)-(u+x*ux)/3-2*(ux*ux+u*uxx)
    d=(u[:,1:]-u[:,:-1]) @ g['L']
    x=x[:,1:]; t=t[:,1:]; ux=ux[:,1:]; uxx=uxx[:,1:]
    if case==5:
        # Manufactured forward diffusion: exact x+t+x²t; same IC x.
        f=(1+x*x)*t**(1-alpha)/math.gamma(2-alpha)-(1+2*x*t)-2*t
        return d-ux-uxx-f
    if case==6:
        # Exact (1+x)E_alpha(t^alpha) with consistent fractional Dirichlet traces.
        # exp(t) coefficient stored in grid to work with NumPy and torch.
        return d-(1+x)*ux-g['exp_t'][:,1:]*x*x*uxx
    raise ValueError(case)

def numpy_grid(case,nx,nt,kind='train',alpha=ALPHA):
    g=grid(case,nx,nt,kind,alpha);g['exp_t']=np.exp(g['t']);return g

def components(case,tree,c,g,backend,alpha=ALPHA):
    vals=evaluate(tree,g['x'],g['t'],c,backend)
    r=residual(case,vals,g,alpha)
    ic=evaluate(tree,g['ic_x'],g['ic_t'],c,backend)[0]-g['ic']
    l=evaluate(tree,g['bc_l'],g['bc_t'],c,backend)[0]-g['bl']
    rr=evaluate(tree,g['bc_r'],g['bc_t'],c,backend)[0]-g['br']
    return (backend.mean(r*r), backend.mean(ic*ic),
            backend.mean(l*l)+backend.mean(rr*rr)),vals[0]
