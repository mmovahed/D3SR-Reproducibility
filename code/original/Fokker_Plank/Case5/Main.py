import os
import sys
from math import gamma as gamma_func

import numpy as np
import torch

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from fp_core import run_case


CASE_NAME = "Case5"
DEFAULT_RUN_LABEL = 'Fifth'
DEFAULT_EPISODES = 2000
DEFAULT_MAX_STEPS = 30
DEFAULT_FP_EPOCHS = 500
Invalid_Expr_Penalty = '1e2'
Not_Solve_Penalty = '10'

#Example 4 - Generalized Lagrange Jacobi Gauss-Lobatto (GLJGL) Collocation Method for Solving Linear and Nonlinear Fokker-Planck Equations
def Solve(model):

    T = float(os.environ.get("FP_T", "1.0"))
    X = float(os.environ.get("FP_X", "1.0"))
    num_x = int(os.environ.get("FP_NUM_X", "50"))
    num_t = int(os.environ.get("FP_NUM_T", "50"))
    num_epochs = int(os.environ.get("FP_EPOCHS", "500"))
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
    
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    eps = 1e-3
    # collocation
    x_colloc = torch.linspace(0+eps, X, num_x, device=device)
    t_colloc = torch.linspace(0+eps, T, num_t, device=device)
    grid_x, grid_t = torch.meshgrid(x_colloc, t_colloc, indexing='ij')
    x_flat = grid_x.reshape(-1, 1).requires_grad_(True)
    t_flat = grid_t.reshape(-1, 1).requires_grad_(True)

    # IC
    x_ic = torch.linspace(0+eps, X, num_x, device=device).reshape(-1, 1).requires_grad_(True)
    t_ic = torch.zeros_like(x_ic).requires_grad_(True)

    # BC
    t_bc = torch.linspace(0+eps, T, num_t, device=device).reshape(-1, 1).requires_grad_(True)
    x_left = torch.zeros_like(t_bc).requires_grad_(True)
    x_right = torch.ones_like(t_bc).requires_grad_(True)

    def A(x,t,u):
        return (4*u/x) - x/3
    
    def B(x,t,u):
        return u
    
    # Initial condition : u(x,0)    
    def u_ic(x):
        return x**2
    
    # u(0,t)=t
    def u_bc_left(t):
        return torch.zeros_like(t)
    
    # u(1,t)=t
    def u_bc_right(t):
        return torch.exp(t)
    
    def exact(x,t):
        return (x**2) * torch.exp(t)
    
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
        # A_val = -1 - x_flat
        A_val = A(x_flat, t_flat, u)   # A = 3.5 * u
        F = A_val * u
        F_x = torch.autograd.grad(F, x_flat, grad_outputs=torch.ones_like(F),
                                create_graph=True, retain_graph=True)[0]

        B_val = B(x_flat, t_flat, u)   # B = x * u
        G = B_val * u
        G_x = torch.autograd.grad(G, x_flat, grad_outputs=torch.ones_like(G),
                                create_graph=True, retain_graph=True)[0]
        G_xx = torch.autograd.grad(G_x, x_flat, grad_outputs=torch.ones_like(G_x),
                                create_graph=True, retain_graph=True)[0]
        residual = u_t + F_x - G_xx
        loss_pde = torch.mean(residual**2)

        # ======== IC: u(x,0) = x ========
        u0_pred = model(x_ic, t_ic)
        # u0_target = x_ic + 1
        u0_target = u_ic(x_ic)
        loss_ic = torch.mean((u0_pred - u0_target) ** 2)

        # ======== BC ========
        u_left = model(x_left, t_bc)
        u_right = model(x_right, t_bc)

        # u(0,t)=t , u(1,t)=1+t
        # u_left_target = torch.exp(t_bc)
        # u_right_target = 2 * torch.exp(t_bc)
        u_left_target = u_bc_left(t_bc)
        u_right_target = u_bc_right(t_bc)

        loss_bc = torch.mean((u_left - u_left_target) ** 2) + \
                  torch.mean((u_right - u_right_target) ** 2)

        loss_total = w_pde * loss_pde + w_ic * loss_ic + w_bc * loss_bc
        loss_total.backward()
        optimizer.step()

        # if (epoch + 1) % 1 == 0:
        #    print(f"[Solve] Epoch {epoch+1:4d} | Loss: {loss_total.item():.4e}")

    # # test
    # with torch.no_grad():
    #     x_test = torch.linspace(0, X, num_test_x, device=device)
    #     t_test = torch.linspace(0, T, num_test_t, device=device)
    #     gx, gt = torch.meshgrid(x_test, t_test, indexing='ij')
    #     x_test_f = gx.reshape(-1, 1)
    #     t_test_f = gt.reshape(-1, 1)

    #     u_pred = model(x_test_f, t_test_f)

    #     # exact: u = (x+1) * exp(t)
    #     u_exact = exact(x_test_f,t_test_f)

    #     mse = torch.mean((u_pred - u_exact) ** 2).item()
    #     mae = torch.mean(torch.abs(u_pred - u_exact)).item()
    # if np.isnan(mse) or np.isinf(mse):
    #     return float(Not_Solve_Penalty)
    # return mae

    
    # ======================== ارزیابی بر اساس Residualها ========================
    with torch.enable_grad():
        x_test = torch.linspace(0+eps, X, num_test_x, device=device, requires_grad=True)
        t_test = torch.linspace(0+eps, T, num_test_t, device=device, requires_grad=True)
        gx, gt = torch.meshgrid(x_test, t_test, indexing='ij')
        x_test_f = gx.reshape(-1, 1)
        t_test_f = gt.reshape(-1, 1)

        u_test = model(x_test_f, t_test_f)

        # ----- مشتق زمانی (نگهداری گراف) -----
        u_t_test = torch.autograd.grad(u_test, t_test_f,
                                       grad_outputs=torch.ones_like(u_test),
                                       create_graph=False, retain_graph=True, allow_unused=True)[0]
        if u_t_test is None:
            u_t_test = torch.zeros_like(t_test_f)

        # ----- شار اول: F = A*u -----
        A_test = A(x_test_f, t_test_f, u_test)
        F_test = A_test * u_test
        F_x_test = torch.autograd.grad(F_test, x_test_f,
                                       grad_outputs=torch.ones_like(F_test),
                                       create_graph=False, retain_graph=True, allow_unused=True)[0]
        if F_x_test is None:
            F_x_test = torch.zeros_like(x_test_f)

        # ----- شار دوم: G = B*u -----
        B_test = B(x_test_f, t_test_f, u_test)
        G_test = B_test * u_test
        G_x_test = torch.autograd.grad(G_test, x_test_f,
                                       grad_outputs=torch.ones_like(G_test),
                                       create_graph=True, retain_graph=True, allow_unused=True)[0]
        if G_x_test is None:
            G_x_test = torch.zeros_like(x_test_f)
            G_xx_test = torch.zeros_like(x_test_f)
        else:
            G_xx_test = torch.autograd.grad(G_x_test, x_test_f,
                                            grad_outputs=torch.ones_like(G_x_test),
                                            create_graph=False, retain_graph=False, allow_unused=True)[0]
            if G_xx_test is None:
                G_xx_test = torch.zeros_like(x_test_f)

        residual_pde_test = u_t_test + F_x_test - G_xx_test
        mse_pde_test = torch.mean(residual_pde_test**2).item()

        # ----- IC و BC (بدون نیاز به گراف) -----
        x_ic_test = torch.linspace(0+eps, X, num_test_x, device=device).reshape(-1, 1)
        t_ic_test = torch.zeros_like(x_ic_test)
        u_ic_pred = model(x_ic_test, t_ic_test)
        u_ic_target = u_ic(x_ic_test)
        mse_ic_test = torch.mean((u_ic_pred - u_ic_target)**2).item()

        t_bc_test = torch.linspace(0+eps, T, num_test_t, device=device).reshape(-1, 1)
        x_left_test = torch.zeros_like(t_bc_test)
        x_right_test = torch.ones_like(t_bc_test)
        u_left_pred = model(x_left_test, t_bc_test)
        u_right_pred = model(x_right_test, t_bc_test)
        mse_bc_test = (torch.mean((u_left_pred - u_bc_left(t_bc_test))**2) +
                       torch.mean((u_right_pred - u_bc_right(t_bc_test))**2)).item()

    total_residual_score = w_pde * mse_pde_test + w_ic * mse_ic_test + w_bc * mse_bc_test

    if np.isnan(total_residual_score) or np.isinf(total_residual_score):
        return float(Not_Solve_Penalty)
    # print(f"sol: {model.getResult()} - err : {total_residual_score}")
    return total_residual_score


if __name__ == "__main__":
    run_case(
        CASE_NAME,
        DEFAULT_RUN_LABEL,
        DEFAULT_EPISODES,
        DEFAULT_MAX_STEPS,
        DEFAULT_FP_EPOCHS,
        Solve,
    )
