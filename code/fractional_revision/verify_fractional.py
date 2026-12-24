"""Actual Torch parity gate; no MPI search. Reference = corrected physics."""
import json
import math
import os
import time
from pathlib import Path

os.environ.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                  USE_CUDA="0", FP_NUM_X="50", FP_NUM_T="50", FP_TEST_X="40", FP_TEST_T="40",
                  FP_T="1", FP_X="2", FP_ALPHA="0.9", FP_W_PDE="1", FP_W_IC="1", FP_W_BC="1")
import numpy as np
import torch
from fp_core import CFGBasedModel, apply_rank_seed
from fractional import solve


def fit(case, expr, backend, epochs, lr):
    os.environ.update(FP_FRACTIONAL_BACKEND=backend, FP_EPOCHS=str(epochs), FP_LR=str(lr))
    apply_rank_seed(2026)
    model = CFGBasedModel(expr)
    start = time.perf_counter()
    loss = float(solve(model, case))
    elapsed = time.perf_counter() - start
    if not getattr(model, "optimization_started", False) or getattr(model, "optimization_failed", False):
        raise RuntimeError("Unexpected precheck/optimizer failure: %s %s" % (backend, expr))
    gradients = [float(p.grad.detach().item()) if p.grad is not None else None for p in model.parameters()]
    coefficients = [float(p.detach().item()) for p in model.parameters()]
    if not all(math.isfinite(x) for x in [loss] + coefficients + [g for g in gradients if g is not None]):
        raise RuntimeError("Nonfinite parity result")
    return dict(loss=loss, coefficients=coefficients, gradients=gradients, seconds=elapsed)


def equivalent(a, b, rtol, atol):
    if (a is None) != (b is None):
        return False
    if a is None:
        return True
    return bool(np.allclose(a, b, rtol=rtol, atol=atol))


def main():
    torch.set_num_threads(1)
    pairs = [(6, "x + w_0 * t + w_1 * x * x * t"),
             (6, "x + w_0 * sin(t) * sin(x)"),
             (7, "(1+x) * (1+w_0*t+w_1*t*t)"),
             (7, "w_0*x*t + w_1*exp(-t)*x")]
    records = []
    for case, expr in pairs:
        # LR=0 and one epoch: same initial coefficient gradient and same
        # independent validation objective as the actual reference code.
        for epochs, lr in [(1, 0), (50, 1)]:
            # The first 1-epoch fit also serves as a warm-up for each backend.
            ref = fit(case, expr, "reference", epochs, lr)
            fast = fit(case, expr, "fast", epochs, lr)
            initial = epochs == 1
            rtol, atol = (5e-4, 2e-5) if initial else (3e-3, 5e-4)
            loss_ok = equivalent(ref["loss"], fast["loss"], rtol, atol)
            grad_ok = all(equivalent(a, b, rtol, atol) for a, b in zip(ref["gradients"], fast["gradients"]))
            coeff_ok = equivalent(ref["coefficients"], fast["coefficients"], rtol, atol)
            passed = loss_ok and grad_ok and coeff_ok
            row = dict(manuscript_case=case-1, source_case=case, expression=expr,
                       epochs=epochs, lr=lr, reference=ref, fast=fast, passed=passed,
                       loss_ok=loss_ok, gradients_ok=grad_ok, coefficients_ok=coeff_ok,
                       speedup=ref["seconds"]/max(fast["seconds"], 1e-12))
            records.append(row)
            print("Case %s | epochs=%s | %s | %.3fs -> %.3fs | %.2fx" %
                  (case-1, epochs, "PASS" if passed else "FAIL", ref["seconds"], fast["seconds"], row["speedup"]), flush=True)
    passed = all(row["passed"] for row in records)
    report = dict(passed=passed, torch_version=str(torch.__version__), records=records,
                  note="Matched corrected-reference vs optimized implementations; microbenchmark only.")
    Path("fractional_verification.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    if not passed:
        raise SystemExit("Parity failed. No fast pilot will be launched. Send fractional_verification.json.")
    print("PARITY PASS", flush=True)

if __name__ == "__main__":
    main()
