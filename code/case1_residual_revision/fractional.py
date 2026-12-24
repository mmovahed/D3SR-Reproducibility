"""Revised manuscript Cases 5/6 (source Case6/7).
Only the physical objective is replaced. Search, grammar, cache and MPI are shared.
"""
import math
import os
import numpy as np
import torch

def l1_matrix(n, alpha, T=1.0):
    if n < 1 or not 0 < alpha < 1 or T <= 0:
        raise ValueError("Invalid L1 parameters")
    k = np.arange(n, dtype=np.float64)
    b = (k + 1)**(1-alpha) - k**(1-alpha)
    H = np.zeros((n,n))
    for j in range(n):
        H[j,:j+1] = b[j::-1]
    return H.T * ((n/T)**alpha / math.gamma(2-alpha))

def mittag_leffler(t, alpha):
    z = np.asarray(t, dtype=np.float64)**alpha
    v = np.ones_like(z)
    for k in range(1,100):
        term = z**k * math.exp(-math.lgamma(1+alpha*k))
        v += term
        if np.max(np.abs(term)) < 1e-16:
            break
    return v

def gradient(u, x):
    if not u.requires_grad:
        return torch.zeros_like(x)
    g = torch.autograd.grad(u,x,torch.ones_like(u),create_graph=True,
                            retain_graph=True,allow_unused=True)[0]
    return torch.zeros_like(x) if g is None else g

def solve(model, case):
    alpha = float(os.environ.get("FP_ALPHA","0.9"))
    nx, nt = int(os.environ.get("FP_NUM_X","50")), int(os.environ.get("FP_NUM_T","50"))
    vx, vt = int(os.environ.get("FP_TEST_X","40")), int(os.environ.get("FP_TEST_T","40"))
    epochs = int(os.environ.get("FP_EPOCHS","1000"))
    lr = float(os.environ.get("FP_LR","1"))
    wp, wi, wb = [float(os.environ.get("FP_W_"+k,"1.0")) for k in ("PDE","IC","BC")]
    if min(wp,wi,wb)<=0 or min(nx,nt,vx,vt)<2 or epochs<1 or not 0<alpha<1:
        raise ValueError("Fractional runs require positive weights, grids >=2 and 0<alpha<1")
    if float(os.environ.get("FP_X","2")) != 2 or float(os.environ.get("FP_T","1")) != 1:
        raise ValueError("Revised fractional benchmark domain is fixed: [0,2] x [0,1]")
    device=torch.device("cuda" if int(os.environ.get("USE_CUDA","0")) and torch.cuda.is_available() else "cpu")
    model=model.to(device)
    # Retain original precheck and its random-number consumption.
    a=torch.rand(2,1,device=device,requires_grad=True)
    b=torch.rand(2,1,device=device,requires_grad=True)
    try:
        u=model(a,b)
        gt=torch.autograd.grad(u,b,torch.ones_like(u),create_graph=True,allow_unused=True)[0]
        gx=torch.autograd.grad(u,a,torch.ones_like(u),create_graph=True,allow_unused=True)[0]
        if gt is None or gx is None:
            return 10.0
    except (RuntimeError, ValueError):
        return 10.0
    model.optimization_started=True
    optimizer=torch.optim.Adam(model.parameters(),lr=lr)
    def grid(n,m):
        x=torch.linspace(0,2,n,device=device)
        t=torch.linspace(0,1,m+1,device=device)
        xx,tt=torch.meshgrid(x,t)
        xx=xx.reshape(-1,1).detach().requires_grad_(True)
        tt=tt.reshape(-1,1).detach().requires_grad_(True)
        xi=x.reshape(-1,1)
        tb=t.reshape(-1,1)
        H=torch.tensor(l1_matrix(m,alpha),device=device,dtype=x.dtype)
        if case==6:
            ic=xi; left=tb; right=2+5*tb
        else:
            ic=1+xi
            left=torch.tensor(mittag_leffler(np.linspace(0,1,m+1),alpha),
                              dtype=x.dtype,device=device).reshape(-1,1)
            right=3*left
        return (xx,tt,xi,tb,H,ic,left,right,n,m)
    train=grid(nx,nt)
    validation=grid(vx,vt)
    def objective(g):
        x,t,xi,tb,H,ic,left,right,n,m=g
        u=model(x,t)
        ux=gradient(u,x)
        uxx=gradient(ux,x)
        U=u.reshape(n,m+1)
        # No detach: fractional history contributes to coefficient gradients.
        d=(U[:,1:]-U[:,:-1]).matmul(H)
        X=x.reshape(n,m+1)[:,1:]
        T=t.reshape(n,m+1)[:,1:]
        ux=ux.reshape(n,m+1)[:,1:]
        uxx=uxx.reshape(n,m+1)[:,1:]
        if case==6:
            f=(1+X*X)*T**(1-alpha)/math.gamma(2-alpha)-(1+2*X*T)-2*T
            r=d-ux-uxx-f
        else:
            r=d-(1+X)*ux-torch.exp(T)*X*X*uxx
        pi=(model(xi,torch.zeros_like(xi))-ic).pow(2).mean()
        pb=(model(torch.zeros_like(tb),tb)-left).pow(2).mean()
        pb=pb+(model(torch.full_like(tb,2),tb)-right).pow(2).mean()
        return wp*r.pow(2).mean()+wi*pi+wb*pb
    for _ in range(epochs):
        optimizer.zero_grad()
        # Clear leaf gradients, too; never detach the history itself.
        train[0].grad=None
        train[1].grad=None
        loss=objective(train)
        if not torch.isfinite(loss).item():
            model.optimization_failed=True
            return 10.0
        loss.backward()
        optimizer.step()
    value=objective(validation).detach().item()
    if not math.isfinite(value):
        model.optimization_failed=True
        return 10.0
    return value
