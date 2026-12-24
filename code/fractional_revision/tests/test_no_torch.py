"""Actual grammar/routing/cache-loop parity using deterministic stub fitness and MPI transport.
Does not execute any neural-network or physical optimization.
"""
import importlib.util,sys,types,random,os,tempfile,unittest
from collections import deque
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from audit_results import metrics,study
from audit.physics import l1_matrix,exact
from fp_logging import new_stats
# Stub only imports necessary to exercise pure grammar and original cache loop.
class Status:
    def Get_tag(self):return self.tag
    def Get_source(self):return self.src
mpi=types.SimpleNamespace(Status=Status,ANY_SOURCE=-1,ANY_TAG=-1)
t=types.ModuleType('torch')
nn=types.ModuleType('torch.nn');nn.Module=object
optim=types.ModuleType('torch.optim')
t.nn=nn;t.optim=optim
sys.modules.update({'torch':t,'torch.nn':nn,'torch.optim':optim,
                    'mpi4py':types.SimpleNamespace(MPI=mpi)})
def load(path,name):
    spec=importlib.util.spec_from_file_location(name,str(path))
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
legacy=load(ROOT/'historical_source'/'fp_core.py','old_core')
revised=load(ROOT/'fp_core.py','new_core')
class Transport:
    def __init__(self,m,rows):
        self.rows=deque([(m.TAG_EVAL_REQ,3,dict(seq=s)) for s in rows]+[(m.TAG_STOP_SOLVER,0,None)])
        self.responses=[]
    def recv(self,source,tag,status):
        status.tag,status.src,msg=self.rows.popleft();return msg
    def send(self,msg,dest,tag):
        if isinstance(msg,dict) and 'cached' in msg:
            self.responses.append((msg['expr'],msg['loss'],msg['sol'],msg['cached']))
def exercise(m,seqs,disabled,maxsize):
    obj=m.ExperimentRuntime.__new__(m.ExperimentRuntime)
    obj.comm=Transport(m,seqs);obj.rank=1;obj.disable_cache=disabled
    obj.log_stats=new_stats();obj.current_dir='';obj.solver_log_file=''
    def fitness(e):
        obj.last_status='optimized' if m.is_valid_expression(e) else 'incomplete'
        return (3.0,'test') if m.is_valid_expression(e) else (100.0,'')
    obj.fitness=fitness
    old=m.append_csv;m.append_csv=lambda *args:None
    os.environ['SOLVER_CACHE_MAX']=str(maxsize)
    try:obj.solver_loop()
    finally:m.append_csv=old
    return obj.comm.responses,obj.log_stats['cache_hits'],obj.log_stats['cache_misses'],obj.log_stats['cache_eviction_count']

class Test(unittest.TestCase):
    def test_exact_parity(self):
        r=random.Random(921)
        pool=[[r.randrange(5) for j in range(r.randrange(1,31))] for i in range(500)]
        seqs=[pool[r.randrange(len(pool))] for _ in range(5000)]
        for seq in seqs:
            e=legacy.generate_expression(seq)
            self.assertEqual(e,revised.generate_expression(seq))
            self.assertEqual(legacy.expr_hash_of(e),revised.expr_hash_of(e))
            self.assertEqual(legacy.is_valid_expression(e),revised.is_valid_expression(e))
        for disabled in (True,False):
            for maxsize in (20,50000):
                self.assertEqual(exercise(legacy,seqs,disabled,maxsize),exercise(revised,seqs,disabled,maxsize))
        for rr in (True,False):
            a=legacy.ExperimentRuntime.__new__(legacy.ExperimentRuntime)
            b=revised.ExperimentRuntime.__new__(revised.ExperimentRuntime)
            for x in (a,b):
                x.solver_ranks=[1,2];x.disable_hash_routing=rr;x.solver_assign_counter=0
            for seq in seqs:
                h=legacy.expr_hash_of(legacy.generate_expression(seq))
                self.assertEqual(a.pick_solver(h),b.pick_solver(h))
    def test_local_guard_contract(self):
        class MockWorkerComm:
            def __init__(self):
                self.sent=[]
            def send(self,msg,dest,tag):
                assert tag==revised.TAG_EVAL_REQ
                self.sent.append((msg["seq"],dest))
            def recv(self,source,tag):
                assert tag==revised.TAG_EVAL_RES
                seq,dest=self.sent[-1]
                assert dest==source
                expr=revised.generate_expression(seq)
                valid=revised.is_valid_expression(expr)
                status="optimized" if valid else ("invalid" if revised.has_only_terminal(expr) else "incomplete")
                return dict(loss=3.0 if valid else 100.0, sol="candidate" if valid else "",
                            expr=expr,cached=False,solver_solve_time_seconds=1.0,
                            eval_status=status,request_to_receive_seconds=0.0)
        rng=random.Random(301)
        seqs=[[rng.randrange(5) for j in range(rng.randrange(1,31))] for i in range(5000)]
        for rr in (False,True):
            base=revised.ExperimentRuntime.__new__(revised.ExperimentRuntime)
            filt=revised.ExperimentRuntime.__new__(revised.ExperimentRuntime)
            for x,flag in ((base,False),(filt,True)):
                x.solver_ranks=[1,2];x.disable_hash_routing=rr;x.solver_assign_counter=0
                x.local_reject=flag;x.comm=MockWorkerComm()
            valid_count=0
            for seq in seqs:
                expr=revised.generate_expression(seq);h=revised.expr_hash_of(expr)
                valid=revised.is_valid_expression(expr);valid_count+=valid
                a,ap,al,ar=base.route_evaluation(seq,expr,h,valid)
                b,bp,bl,br=filt.route_evaluation(seq,expr,h,valid)
                self.assertEqual(ap,bp)
                self.assertEqual(al,False)
                self.assertEqual(bl,not valid)
                self.assertEqual(b,a if valid else -1)
                for key in ("loss","sol","expr","eval_status"):
                    self.assertEqual(ar[key],br[key])
                if not valid:
                    self.assertEqual(br["cached"],"")
                    self.assertEqual(br["solver_solve_time_seconds"],0)
            self.assertEqual(len(base.comm.sent),len(seqs))
            self.assertEqual(len(filt.comm.sent),valid_count)
            self.assertEqual(base.solver_assign_counter,filt.solver_assign_counter)
            self.assertEqual([msg for msg in base.comm.sent if revised.is_valid_expression(revised.generate_expression(msg[0]))],filt.comm.sent)
            self.assertGreater(valid_count,0)
    def test_l1_and_exact(self):
        self.assertAlmostEqual(study()[-1]['observed_order'],1.1,places=2)
        for c,expr in ((1,'x+t'),(3,'x*exp(t)'),(4,'x*x*exp(t)'),(5,'x+t+x*x*t')):
            self.assertLess(metrics(c,expr)['score'],1e-20)
        t=np.linspace(0,1,401);ref=exact(6,np.zeros_like(t),t,.9)
        residual=np.diff(ref)@l1_matrix(400,.9)-ref[1:]
        self.assertLess(float(np.sqrt(np.mean(residual**2))),0.02)
if __name__=='__main__':unittest.main(verbosity=2)
