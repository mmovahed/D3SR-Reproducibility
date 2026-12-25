import os
import sys
from math import gamma as gamma_func

import numpy as np
import torch

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from fp_core import run_case


CASE_NAME = "Case6"
DEFAULT_RUN_LABEL = 'Third'
DEFAULT_EPISODES = 2000
DEFAULT_MAX_STEPS = 30
DEFAULT_FP_EPOCHS = 1000
Invalid_Expr_Penalty = '1e2'
Not_Solve_Penalty = '10'

# Example 1 : Numerical solution for the time-fractional Fokker–Planck equation via shifted Chebyshev polynomials of the fourth kind

from fractional import solve

def Solve(model):
    return solve(model, 6)


if __name__ == "__main__":
    run_case(
        CASE_NAME,
        DEFAULT_RUN_LABEL,
        DEFAULT_EPISODES,
        DEFAULT_MAX_STEPS,
        DEFAULT_FP_EPOCHS,
        Solve,
    )
