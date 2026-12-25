"""Tiny actual Torch/MPI-runtime dependency check and physical solves, no search."""
import os,importlib.util,math
from pathlib import Path
from case_paths import source_case_folder
os.environ.update(FP_EPOCHS='2',FP_NUM_X='8',FP_NUM_T='8',FP_TEST_X='9',FP_TEST_T='9',
                  OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
                  FP_W_PDE='1',FP_W_IC='1',FP_W_BC='1',FP_ALPHA='0.9',USE_CUDA='0')
import torch
from fp_core import CFGBasedModel
from fractional import l1_matrix
import numpy as np
torch.set_num_threads(1)
for case in (1,3,4,5,6,7):
    os.environ['FP_X']='2' if case>=6 else '1'
    p=Path(__file__).resolve().parent/'Fokker_Plank'/source_case_folder(case)/'Main.py'
    spec=importlib.util.spec_from_file_location('case%d'%case,str(p))
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    model=CFGBasedModel('x + t + w_0 * x * t')
    result=float(m.Solve(model))
    assert getattr(model,'optimization_started',False),case
    assert not getattr(model,'optimization_failed',False) and math.isfinite(result),(case,result)
    print('Source case',case,'physical solve OK',result,flush=True)
# Independently verify the history derivative reaches coefficients.
a=torch.tensor(2.0,requires_grad=True)
t=torch.linspace(0,1,11)
u=a*t
H=torch.tensor(l1_matrix(10,.9),dtype=t.dtype)
d=(u[1:]-u[:-1]).matmul(H)
d.sum().backward()
assert a.grad is not None and float(a.grad)>0
print('FRACTIONAL_GRADIENT_OK',flush=True)
