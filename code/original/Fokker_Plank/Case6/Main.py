import os
import sys
from math import gamma as gamma_func

import numpy as np
import torch

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from fp_core import run_case


CASE_NAME = "Case7"
DEFAULT_RUN_LABEL = ''
DEFAULT_EPISODES = 20000
DEFAULT_MAX_STEPS = 15
DEFAULT_FP_EPOCHS = 1000
Invalid_Expr_Penalty = '1e2'
Not_Solve_Penalty = '10'

# Example 2 : Numerical solution for the time-fractional Fokker–Planck equation via shifted Chebyshev polynomials of the fourth kind

def Solve(model):
    T = float(os.environ.get("FP_T", "1.0"))
    X = float(os.environ.get("FP_X", "2.0"))
    num_x = int(os.environ.get("FP_NUM_X", "50"))
    num_t = int(os.environ.get("FP_NUM_T", "50"))
    num_epochs = int(os.environ.get("FP_EPOCHS", "1000"))
    lr = float(os.environ.get("FP_LR", "1"))
    w_pde = float(os.environ.get("FP_W_PDE", "1.0"))
    w_ic = float(os.environ.get("FP_W_IC", "1.0"))
    w_bc = float(os.environ.get("FP_W_BC", "0.0")) 
    num_test_x = int(os.environ.get("FP_TEST_X", "40"))
    num_test_t = int(os.environ.get("FP_TEST_T", "40"))
    alpha = float(os.environ.get("FP_ALPHA", "0.9"))   # مرتبه کسری، در مثال معمولاً 0.9

    use_cuda = int(os.environ.get("USE_CUDA", "0"))
    device = torch.device("cuda" if (use_cuda and torch.cuda.is_available()) else "cpu")

    model = model.to(device)
    # تست اولیه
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

    # L1-discretization
    num_t_steps = num_t
    dt = T / num_t_steps
    t_grid = torch.linspace(0, T, num_t_steps+1, device=device)
    omega = torch.zeros(num_t_steps, device=device)
    for j in range(num_t_steps):
        omega[j] = (j+1)**(1-alpha) - j**(1-alpha)
    coeff = (dt**(-alpha)) / gamma_func(2-alpha)

    x_colloc = torch.linspace(0, X, num_x, device=device)

    # نقاط collocation (تمام جفت‌ها)
    x_flat = x_colloc.unsqueeze(1).repeat(1, num_t_steps+1).reshape(-1, 1)
    t_flat = t_grid.unsqueeze(0).repeat(num_x, 1).reshape(-1, 1)
    x_flat.requires_grad_(True)
    t_flat.requires_grad_(True)

    # شرایط اولیه: u(x,0) = 1 + x
    x_ic = torch.linspace(0, X, num_x, device=device).reshape(-1, 1)
    t_ic = torch.zeros_like(x_ic)
    u_ic_target = 1 + x_ic

    # شرایط مرزی: از جواب دقیق u(0,t)=e^t , u(2,t)=3e^t
    t_bc = torch.linspace(0, T, num_t+1, device=device).reshape(-1, 1)
    x_left = torch.zeros_like(t_bc)
    x_right = torch.full_like(t_bc, X)
    u_bc_left_target = torch.exp(t_bc)
    u_bc_right_target = 3 * torch.exp(t_bc)

    for epoch in range(num_epochs):
        optimizer.zero_grad()

        # مقادیر u در همه نقاط (x_flat, t_flat) - detach برای جلوگیری از گرادیان اضافی
        u_all = model(x_flat, t_flat).reshape(num_x, num_t_steps+1).detach()

        loss_pde = 0.0
        for n in range(1, num_t_steps+1):
            t_n = t_grid[n]
            # نقاط x در زمان n
            x_n = x_colloc.clone().detach().requires_grad_(True)
            t_n_tensor = t_n.expand(num_x, 1)

            u_n = model(x_n.unsqueeze(1), t_n_tensor).squeeze()

            # مشتقات مکانی
            u_x = torch.autograd.grad(u_n, x_n, grad_outputs=torch.ones_like(u_n),
                                      create_graph=True, retain_graph=True, allow_unused=True)[0]
            if u_x is None:
                u_x = torch.zeros_like(x_n)
                u_xx = torch.zeros_like(x_n)
            else:
                if not u_x.requires_grad:
                    u_x = u_x.detach().requires_grad_(True)
                u_xx = torch.autograd.grad(u_x, x_n, grad_outputs=torch.ones_like(u_x),
                                           create_graph=True, retain_graph=True, allow_unused=True)[0]
                if u_xx is None:
                    u_xx = torch.zeros_like(x_n)

            # محاسبه مشتق کسری L1 به صورت برداری
            diff = u_all[:, 1:n+1] - u_all[:, :n]                     # (num_x, n)
            weights = omega[:n].flip(0)                               # (n,)
            fractional = coeff * torch.sum(diff * weights.unsqueeze(0), dim=1)  # (num_x,)

            # ضرایب معادله جدید
            A_coef = -(1 + x_n)        # ضریب u_x
            B_coef = -(torch.exp(t_n) * x_n**2)   # ضریب u_xx (منفی چون در معادله منفی است)
            # معادله: fractional + A_coef * u_x + B_coef * u_xx = 0
            residual = fractional + A_coef * u_x + B_coef * u_xx
            loss_pde = loss_pde + torch.mean(residual**2) / (num_x * num_t_steps)

        # شرط اولیه
        u_ic_pred = model(x_ic, t_ic)
        loss_ic = torch.mean((u_ic_pred - u_ic_target)**2)

        # شرایط مرزی
        u_left_pred = model(x_left, t_bc)
        u_right_pred = model(x_right, t_bc)
        loss_bc = torch.mean((u_left_pred - u_bc_left_target)**2) + \
                  torch.mean((u_right_pred - u_bc_right_target)**2)

        loss_total = w_pde * loss_pde + w_ic * loss_ic + w_bc * loss_bc
        loss_total.backward()
        optimizer.step()

        # if (epoch+1) % 100 == 0:
        #     print(f"Epoch {epoch+1:4d} | Loss: {loss_total.item():.4e} | PDE: {loss_pde.item():.4e} | IC: {loss_ic.item():.4e} | BC: {loss_bc.item():.4e}")

    # ارزیابی نهایی: محاسبه MSE باقیمانده روی نقاط تست (مشابه کد قبلی)
    with torch.enable_grad():
        x_test = torch.linspace(0, X, num_test_x, device=device, requires_grad=True)
        t_test = torch.linspace(0, T, num_test_t, device=device)
        dt_test = T / num_test_t
        omega_test = torch.zeros(num_test_t, device=device)
        for j in range(num_test_t):
            omega_test[j] = (j+1)**(1-alpha) - j**(1-alpha)
        coeff_test = (dt_test**(-alpha)) / gamma_func(2-alpha)
        t_grid_test = torch.linspace(0, T, num_test_t+1, device=device)

        x_test_grid = x_test.unsqueeze(1).repeat(1, num_test_t+1).reshape(-1,1)
        t_test_grid = t_grid_test.unsqueeze(0).repeat(num_test_x,1).reshape(-1,1)
        u_test_all = model(x_test_grid, t_test_grid).reshape(num_test_x, num_test_t+1).detach()

        loss_pde_test = 0.0
        for n in range(1, num_test_t+1):
            t_n = t_grid_test[n]
            x_n = x_test.clone().detach().requires_grad_(True)
            t_n_tensor = t_n.expand(num_test_x, 1)
            u_n = model(x_n.unsqueeze(1), t_n_tensor).squeeze()

            u_x = torch.autograd.grad(u_n, x_n, grad_outputs=torch.ones_like(u_n),
                                      create_graph=True, retain_graph=True, allow_unused=True)[0]
            if u_x is None:
                u_x = torch.zeros_like(x_n)
                u_xx = torch.zeros_like(x_n)
            else:
                if not u_x.requires_grad:
                    u_x = u_x.detach().requires_grad_(True)
                u_xx = torch.autograd.grad(u_x, x_n, grad_outputs=torch.ones_like(u_x),
                                           create_graph=True, retain_graph=True, allow_unused=True)[0]
                if u_xx is None:
                    u_xx = torch.zeros_like(x_n)

            diff = u_test_all[:, 1:n+1] - u_test_all[:, :n]
            weights = omega_test[:n].flip(0)
            fractional = coeff_test * torch.sum(diff * weights.unsqueeze(0), dim=1)

            A_coef = -(1 + x_n)
            B_coef = -(torch.exp(t_n) * x_n**2)
            residual = fractional + A_coef * u_x + B_coef * u_xx
            loss_pde_test = loss_pde_test + torch.mean(residual**2) / (num_test_x * num_test_t)

        # خطای IC و BC روی تست
        x_ic_test = torch.linspace(0, X, num_test_x, device=device).reshape(-1,1)
        t_ic_test = torch.zeros_like(x_ic_test)
        u_ic_pred_test = model(x_ic_test, t_ic_test)
        u_ic_target_test = 1 + x_ic_test
        loss_ic_test = torch.mean((u_ic_pred_test - u_ic_target_test)**2).item()

        t_bc_test = torch.linspace(0, T, num_test_t, device=device).reshape(-1,1)
        x_left_test = torch.zeros_like(t_bc_test)
        x_right_test = torch.full_like(t_bc_test, X)
        u_left_pred_test = model(x_left_test, t_bc_test)
        u_right_pred_test = model(x_right_test, t_bc_test)
        u_left_target_test = torch.exp(t_bc_test)
        u_right_target_test = 3 * torch.exp(t_bc_test)
        loss_bc_test = (torch.mean((u_left_pred_test - u_left_target_test)**2) +
                        torch.mean((u_right_pred_test - u_right_target_test)**2)).item()

    total_residual_score = w_pde * loss_pde_test + w_ic * loss_ic_test + w_bc * loss_bc_test
    if np.isnan(total_residual_score.detach()) or np.isinf(total_residual_score.detach()):
        return float(Not_Solve_Penalty)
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
