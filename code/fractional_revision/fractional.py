"""Numerically equivalent fast implementation of the corrected fractional solver.
The original corrected implementation is retained in fractional_reference.py.
No grammar, search, MPI, penalties, physical problem or optimizer budget changes.
"""
import math
import os
import re
from functools import lru_cache

import numpy as np
import torch

from fractional_reference import l1_matrix, mittag_leffler, gradient


@lru_cache(maxsize=32)
def fixed_grid(case, n, m, alpha, device, dtype):
    """Fixed grid, L1 history and coefficients; no learnable graph in cache."""
    x = torch.linspace(0, 2, n, device=device, dtype=dtype)
    t = torch.linspace(0, 1, m + 1, device=device, dtype=dtype)
    xx, tt = torch.meshgrid(x, t)  # ij, also compatible with old PyTorch
    xx = xx.reshape(-1, 1).detach()
    tt = tt.reshape(-1, 1).detach()
    H = torch.tensor(l1_matrix(m, alpha), device=device, dtype=dtype)
    X = xx.reshape(n, m + 1)[:, 1:]
    T = tt.reshape(n, m + 1)[:, 1:]
    if case == 6:  # manuscript Case 5: positive diffusion
        ic = x
        left = t
        right = 2 + 5 * t
        f = (1 + X * X) * T ** (1 - alpha) / math.gamma(2 - alpha) - (1 + 2 * X * T) - 2 * T
        a = b = None
    elif case == 7:  # manuscript Case 6: original PDE, corrected boundary data
        ic = 1 + x
        left = torch.tensor(mittag_leffler(np.linspace(0, 1, m + 1), alpha),
                            dtype=dtype, device=device)
        right = 3 * left
        f = None
        a = 1 + X
        b = torch.exp(T) * X * X
    else:
        raise ValueError("Only source Case6/7 supported")
    return xx, tt, H, ic, left, right, f, a, b


def compile_forward(model):
    """Exactly the existing CFGBasedModel.forward substitution, once per fit."""
    if not all(hasattr(model, x) for x in ("original_expression", "functions", "weights")):
        return model
    expression = model.original_expression
    for fn in sorted(model.functions.keys(), key=len, reverse=True):
        expression = re.sub(r"\b" + re.escape(fn) + r"\b", 'self.functions["' + fn + '"]', expression)
    expression = re.sub(r"\bw_(\d+)\b", lambda m: 'self.weights["w_' + m.group(1) + '"]', expression)
    code = compile(expression, "<fractional candidate>", "eval")
    scope = {"__builtins__": {}}
    def forward(x, t):
        return eval(code, scope, {"self": model, "x": x, "t": t})
    return forward


def make_objective(forward, case, n, m, alpha, device, dtype, weights):
    xx, tt, H, ic, left, right, f, a, b = fixed_grid(case, n, m, alpha, device, dtype)
    # Fresh leaf per fit; shared cached grid data stay immutable.
    x = xx.detach().requires_grad_(True)
    # t requires no derivative after the unchanged candidate precheck.
    t = tt.detach()
    wp, wi, wb = weights
    def objective():
        u = forward(x, t)
        ux = gradient(u, x)
        uxx = gradient(ux, x)
        U = u.reshape(n, m + 1)
        d = (U[:, 1:] - U[:, :-1]).matmul(H)
        ux = ux.reshape(n, m + 1)[:, 1:]
        uxx = uxx.reshape(n, m + 1)[:, 1:]
        if case == 6:
            r = d - ux - uxx - f
        else:
            r = d - a * ux - b * uxx
        # These points already exist in U. No repeat forwards.
        pi = (U[:, 0] - ic).pow(2).mean()
        pb = (U[0, :] - left).pow(2).mean() + (U[-1, :] - right).pow(2).mean()
        return wp * r.pow(2).mean() + wi * pi + wb * pb
    return objective


def solve(model, case):
    backend = os.environ.get("FP_FRACTIONAL_BACKEND", "fast")
    if backend == "reference":
        from fractional_reference import solve as reference_solve
        return reference_solve(model, case)
    if backend != "fast":
        raise ValueError("Unknown fractional backend: " + backend)

    alpha = float(os.environ.get("FP_ALPHA", "0.9"))
    nx, nt = int(os.environ.get("FP_NUM_X", "50")), int(os.environ.get("FP_NUM_T", "50"))
    vx, vt = int(os.environ.get("FP_TEST_X", "40")), int(os.environ.get("FP_TEST_T", "40"))
    epochs = int(os.environ.get("FP_EPOCHS", "1000"))
    lr = float(os.environ.get("FP_LR", "1"))
    weights = tuple(float(os.environ.get("FP_W_" + k, "1.0")) for k in ("PDE", "IC", "BC"))
    if min(weights) <= 0 or min(nx, nt, vx, vt) < 2 or epochs < 1 or not 0 < alpha < 1:
        raise ValueError("Fractional runs require positive weights, grids >=2 and 0<alpha<1")
    if float(os.environ.get("FP_X", "2")) != 2 or float(os.environ.get("FP_T", "1")) != 1:
        raise ValueError("Revised fractional benchmark domain is fixed: [0,2] x [0,1]")
    device = torch.device("cuda" if int(os.environ.get("USE_CUDA", "0")) and torch.cuda.is_available() else "cpu")
    model = model.to(device)
    # Same precheck, same number and order of RNG draws as corrected reference.
    a = torch.rand(2, 1, device=device, requires_grad=True)
    b = torch.rand(2, 1, device=device, requires_grad=True)
    try:
        u = model(a, b)
        gt = torch.autograd.grad(u, b, torch.ones_like(u), create_graph=True, allow_unused=True)[0]
        gx = torch.autograd.grad(u, a, torch.ones_like(u), create_graph=True, allow_unused=True)[0]
        if gt is None or gx is None:
            return 10.0
    except (RuntimeError, ValueError):
        return 10.0
    # The precheck graph is no longer needed.
    del a, b, u, gt, gx
    model.optimization_started = True
    params = tuple(model.parameters())
    optimizer = torch.optim.Adam(params, lr=lr)
    forward = compile_forward(model)
    dtype = torch.get_default_dtype()
    train = make_objective(forward, case, nx, nt, alpha, device, dtype, weights)
    validation = make_objective(forward, case, vx, vt, alpha, device, dtype, weights)
    for _ in range(epochs):
        optimizer.zero_grad()
        loss = train()
        if not torch.isfinite(loss).item():
            model.optimization_failed = True
            return 10.0
        # Adam only consumes coefficient gradients. This avoids computing
        # gradients of the loss w.r.t. spatial input coordinates.
        grads = torch.autograd.grad(loss, params, allow_unused=True)
        for parameter, grad in zip(params, grads):
            parameter.grad = grad
        optimizer.step()
    value = validation().detach().item()
    if not math.isfinite(value):
        model.optimization_failed = True
        return 10.0
    return value
