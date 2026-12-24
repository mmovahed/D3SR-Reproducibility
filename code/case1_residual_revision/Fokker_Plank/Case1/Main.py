import os
import sys
from math import gamma as gamma_func

import numpy as np
import torch

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from fp_core import run_case


CASE_NAME = "Case1"
DEFAULT_RUN_LABEL = 'Fifth'
DEFAULT_EPISODES = 2000
DEFAULT_MAX_STEPS = 30
DEFAULT_FP_EPOCHS = 1000
Invalid_Expr_Penalty = '1e2'
Not_Solve_Penalty = '10'

CASE1_RANKING_VERSION = "residual_pde_ic_bc_v1"


def ranking_residual(model, nx, nt, T, device, w_pde=1.0, w_ic=1.0, w_bc=1.0):
    """Residual ranking on the validation grid; does not update coefficients."""
    with torch.enable_grad():
        x = torch.linspace(0, 1, nx, device=device)
        t = torch.linspace(0, T, nt, device=device)
        gx, gt = torch.meshgrid(x, t, indexing="ij")
        xx = gx.reshape(-1, 1).detach().requires_grad_(True)
        tt = gt.reshape(-1, 1).detach().requires_grad_(True)
        u = model(xx, tt)
        ut = torch.autograd.grad(u, tt, grad_outputs=torch.ones_like(u),
                                 retain_graph=True, allow_unused=True)[0]
        ux = torch.autograd.grad(u, xx, grad_outputs=torch.ones_like(u),
                                 create_graph=True, retain_graph=True,
                                 allow_unused=True)[0]
        if ut is None:
            ut = torch.zeros_like(tt)
        if ux is None:
            ux = torch.zeros_like(xx)
        uxx = None
        if ux.requires_grad:
            uxx = torch.autograd.grad(ux, xx, grad_outputs=torch.ones_like(ux),
                                      allow_unused=True)[0]
        if uxx is None:
            uxx = torch.zeros_like(xx)
        loss_pde = torch.mean((ut - ux - uxx) ** 2).detach()

    with torch.no_grad():
        x_ic = x.reshape(-1, 1)
        t_bc = t.reshape(-1, 1)
        loss_ic = torch.mean((model(x_ic, torch.zeros_like(x_ic)) - x_ic) ** 2)
        loss_bc = (
            torch.mean((model(torch.zeros_like(t_bc), t_bc) - t_bc) ** 2)
            + torch.mean((model(torch.ones_like(t_bc), t_bc) - (1 + t_bc)) ** 2)
        )
        return (w_pde * loss_pde + w_ic * loss_ic + w_bc * loss_bc).item()


#Example 1 - A machine learning framework for efficiently solving Fokker–Planck equations
def Solve(model):
    import os
    import torch
    import numpy as np

    alpha = float(os.environ.get("FP_ALPHA", "1.0"))
    T = float(os.environ.get("FP_T", "1.0"))
    num_x = int(os.environ.get("FP_NUM_X", "50"))
    num_t = int(os.environ.get("FP_NUM_T", "50"))
    num_epochs = int(os.environ.get("FP_EPOCHS", "1000"))
    lr = float(os.environ.get("FP_LR", "1"))
    w_pde = float(os.environ.get("FP_W_PDE", "1.0"))
    w_ic = float(os.environ.get("FP_W_IC", "1.0"))
    w_bc = float(os.environ.get("FP_W_BC", "1.0"))
    num_test_x = int(os.environ.get("FP_TEST_X", "40"))
    num_test_t = int(os.environ.get("FP_TEST_T", "40"))

    use_cuda = int(os.environ.get("USE_CUDA", "0"))
    device = torch.device("cuda" if (use_cuda and torch.cuda.is_available()) else "cpu")

    model = model.to(device)
    # Quick test: check if model depends on both x and t
    x_test = torch.rand(2, 1, device=device, requires_grad=True)
    t_test = torch.rand(2, 1, device=device, requires_grad=True)
    try:
        u = model(x_test, t_test)
        u_t = torch.autograd.grad(u, t_test, grad_outputs=torch.ones_like(u), create_graph=True, allow_unused=True)[0]
        u_x = torch.autograd.grad(u, x_test, grad_outputs=torch.ones_like(u), create_graph=True, allow_unused=True)[0]
        if u_t is None or u_x is None:
            return float(Not_Solve_Penalty)
    except Exception:
        return float(Not_Solve_Penalty)
    
    model.optimization_started = True
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    # collocation
    x_colloc = torch.linspace(0, 1, num_x, device=device)
    t_colloc = torch.linspace(0, T, num_t, device=device)
    grid_x, grid_t = torch.meshgrid(x_colloc, t_colloc)
    x_flat = grid_x.reshape(-1, 1).requires_grad_(True)
    t_flat = grid_t.reshape(-1, 1).requires_grad_(True)

    # IC
    x_ic = torch.linspace(0, 1, num_x, device=device).reshape(-1, 1).requires_grad_(True)
    t_ic = torch.zeros_like(x_ic).requires_grad_(True)

    # BC
    t_bc = torch.linspace(0, T, num_t, device=device).reshape(-1, 1).requires_grad_(True)
    x_left = torch.zeros_like(t_bc).requires_grad_(True)
    x_right = torch.ones_like(t_bc).requires_grad_(True)

    for epoch in range(num_epochs):
        optimizer.zero_grad()

        u = model(x_flat, t_flat)

        u_t = torch.autograd.grad(u, t_flat, grad_outputs=torch.ones_like(u),
                                  create_graph=True, retain_graph=True)[0]

        u_x = torch.autograd.grad(u, x_flat,
                          grad_outputs=torch.ones_like(u),
                          create_graph=True,
                          retain_graph=True,
                          allow_unused=True)[0]

        if u_x is None:
            u_x = torch.zeros_like(x_flat)

        if not u_x.requires_grad:
            u_xx = torch.zeros_like(x_flat)
        else:
            u_xx = torch.autograd.grad(u_x, x_flat,
                                       grad_outputs=torch.ones_like(u_x),
                                       create_graph=True,
                                       retain_graph=True,
                                       allow_unused=True)[0]

            if u_xx is None:
                u_xx = torch.zeros_like(x_flat)

        # ======== PDE ========
        residual = u_t - u_x - u_xx
        loss_pde = torch.mean(residual ** 2)

        # ======== IC: u(x,0) = x ========
        u0_pred = model(x_ic, t_ic)
        u0_target = x_ic
        loss_ic = torch.mean((u0_pred - u0_target) ** 2)

        # ======== BC ========
        u_left = model(x_left, t_bc)
        u_right = model(x_right, t_bc)

        # u(0,t)=t , u(1,t)=1+t
        u_left_target = t_bc
        u_right_target = 1 + t_bc

        loss_bc = torch.mean((u_left - u_left_target) ** 2) + \
                  torch.mean((u_right - u_right_target) ** 2)

        loss_total = w_pde * loss_pde + w_ic * loss_ic + w_bc * loss_bc
        loss_total.backward()
        optimizer.step()

        #if (epoch + 1) % 100 == 0:
        #    print(f"[Solve] Epoch {epoch+1:4d} | Loss: {loss_total.item():.4e}")

    # Rank candidates using only the governing PDE and prescribed IC/BC.
    # The analytical solution is deliberately absent from the search score.
    try:
        score = ranking_residual(model, num_test_x, num_test_t, T, device,
                                 w_pde, w_ic, w_bc)
    except (RuntimeError, ValueError, OverflowError):
        model.optimization_failed = True
        return float(Not_Solve_Penalty)
    if not np.isfinite(score):
        model.optimization_failed = True
        return float(Not_Solve_Penalty)
    return score


if __name__ == "__main__":
    run_case(
        CASE_NAME,
        DEFAULT_RUN_LABEL,
        DEFAULT_EPISODES,
        DEFAULT_MAX_STEPS,
        DEFAULT_FP_EPOCHS,
        Solve,
    )
