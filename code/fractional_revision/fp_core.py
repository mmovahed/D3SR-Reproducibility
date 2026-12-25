import datetime
import hashlib
import os
import platform
import random
import re
import socket
import sys
import time
from collections import OrderedDict, deque

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from mpi4py import MPI

from case_paths import case_output_directory
from fp_logging import (
    append_csv,
    append_manifest,
    coefficient_count,
    env_flag,
    init_csv_files,
    make_run_dir,
    merge_shards,
    merge_stats,
    new_stats,
    note_expression,
    serializable_stats,
    utc_now,
    write_summary,
)


TAG_INIT_WEIGHTS = 11
TAG_RESULT_WEIGHTS = 22
TAG_EVAL_REQ = 110
TAG_EVAL_RES = 210
TAG_NOV_QUERY = 310
TAG_NOV_RES = 311
TAG_MIGRATE_SEND = 410
TAG_MIGRATE_PULL = 411
TAG_MIGRATE_RES = 412
TAG_STOP_SOLVER = 998
TAG_SOLVER_STATS = 999
SEED_MODULUS = 2 ** 32
RANK_SEED_STRIDE = 1_000_003


def generate_expression(actions, max_depth=4):
    local_i = 0

    def expr(a, depth):
        if not a:
            return "<expr>"

        choice = a.pop(0)
        if depth >= max_depth:
            return var(a) if (choice % 3) else const()

        if choice == 0:
            return f"{expr(a, depth + 1)} {op(a)} {expr(a, depth + 1)}"
        if choice == 1:
            return f"({expr(a, depth + 1)} {op(a)} {expr(a, depth + 1)})"
        if choice == 2:
            return f"{pre_op(a)}({expr(a, depth + 1)})"
        if choice == 3:
            return var(a)
        return const()

    def op(a):
        if not a:
            return "<op>"
        choice = a.pop(0) % 3
        return ["+", "*", "-"][choice]

    def pre_op(a):
        if not a:
            return "<pre_op>"
        choice = a.pop(0) % 3
        return ["sin", "exp", "log"][choice]

    def var(a):
        if not a:
            return "<var>"
        choice = a.pop(0) % 2
        return ["x", "t"][choice]

    def const():
        nonlocal local_i
        name = f"w_{local_i}"
        local_i += 1
        return name

    return expr(actions.copy(), 0)


def has_only_terminal(expr):
    return (
        "<pre_op2>" not in expr
        and "<pre_op>" not in expr
        and "<op>" not in expr
        and "<expr>" not in expr
        and "<var>" not in expr
    )


def has_variable(expr):
    return "x" in expr or "t" in expr


def has_coeff(expr):
    return "w" in expr


def is_valid_expression(expr):
    return has_only_terminal(expr) and has_variable(expr) and has_coeff(expr)


def expr_hash_of(expr):
    return hashlib.md5(expr.encode("utf-8")).hexdigest()


def pad_state(state, max_size=30):
    return state + [0] * (max_size - len(state)) if len(state) < max_size else state[-max_size:]


def seed_from_value(value):
    text = str(value).strip()
    if not text:
        return 0
    try:
        return int(text) % SEED_MODULUS
    except ValueError:
        digest = hashlib.md5(text.encode("utf-8")).hexdigest()
        return int(digest[:8], 16) % SEED_MODULUS


def rank_seed(base_seed, rank):
    return (int(base_seed) + RANK_SEED_STRIDE * int(rank)) % SEED_MODULUS


def apply_rank_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class CFGBasedModel(nn.Module):
    def __init__(self, expression):
        super().__init__()
        self.original_expression = expression
        self.weights = nn.ParameterDict({
            wi: nn.Parameter(torch.ones(1) + 1e-16 * torch.randn(1))
            for wi in re.findall(r"w_\d+", expression)
        })
        self.functions = {
            "sin": torch.sin,
            "cos": torch.cos,
            "exp": torch.exp,
            "log": torch.log,
            "R1": lambda x: (x - 1) / (x + 1),
            "R2": lambda x: 2 * ((x - 1) / (x + 1)) ** 2 - 1,
            "R3": lambda x: 4 * ((x - 1) / (x + 1)) ** 3 - 3 * ((x - 1) / (x + 1)),
        }

    def forward(self, x, t):
        expr = self.original_expression
        for fn in sorted(self.functions.keys(), key=len, reverse=True):
            expr = re.sub(rf"\b{re.escape(fn)}\b", f'self.functions["{fn}"]', expr)
        expr = re.sub(r"\bw_(\d+)\b", lambda m: f'self.weights["w_{m.group(1)}"]', expr)
        return eval(expr, {"__builtins__": {}}, {"self": self, "x": x, "t": t})

    def getResult(self):
        expr = self.original_expression
        return re.sub(r"\bw_\d+\b", lambda m: "(" + str(self.weights[m.group()].detach().item()) + ")", expr)


class DQN(nn.Module):
    def __init__(self, state_size, action_size):
        super().__init__()
        self.fc1 = nn.Linear(state_size, 10)
        self.fc2 = nn.Linear(10, 10)
        self.fc3 = nn.Linear(10, action_size)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        return self.fc3(x)


class ExperimentRuntime:
    def __init__(self, case_name, run_label, default_fp_epochs, solve_func):
        self.case_name = case_name
        self.run_label = run_label
        self.default_fp_epochs = str(default_fp_epochs)
        self.solve_func = solve_func

        self.run_seed = os.environ.get("FP_SEED", os.environ.get("SEED", "0"))
        self.start_time = utc_now()
        self.wall_start = time.perf_counter()

        self.comm = MPI.COMM_WORLD
        self.rank = self.comm.Get_rank()
        self.size = self.comm.Get_size()
        if self.size == 2:
            raise ValueError("MPI needs 1 or at least 3 ranks (root, solver, worker)")
        self.policy_mode = os.environ.get("FP_POLICY", "legacy")
        if self.policy_mode not in ("legacy", "random", "learned"):
            raise ValueError("FP_POLICY must be legacy, random or learned")
        self.reward_cap = float(os.environ.get("FP_REWARD_CAP", "inf"))
        if self.reward_cap <= 0:
            raise ValueError("FP_REWARD_CAP must be positive")
        self.base_seed = seed_from_value(self.run_seed)
        self.rank_seed = rank_seed(self.base_seed, self.rank)
        self.seed_formula = f"rank_seed=(base_seed+{RANK_SEED_STRIDE}*rank) mod {SEED_MODULUS}"
        apply_rank_seed(self.rank_seed)

        self.num_solvers = int(os.environ.get("NUM_SOLVERS", "1"))
        if self.size <= 4:
            self.num_solvers = 1
        elif self.size <= 8:
            self.num_solvers = 2
        else:
            self.num_solvers = 3

        self.solver_ranks = list(range(1, 1 + self.num_solvers))
        self.solver_set = set(self.solver_ranks)
        self.worker_ranks = [
            r for r in range(self.size) if (r != 0 and r not in self.solver_set)
        ]

        self.num_islands = int(os.environ.get("NUM_ISLANDS", "2"))
        self.num_islands = max(1, min(self.num_islands, max(1, len(self.worker_ranks))))
        self.my_island = self.island_id_of(self.rank) if self.rank in self.worker_ranks else -1

        active_solvers = [r for r in self.solver_ranks if r < self.size]
        base_output_dir = os.path.join(case_output_directory(self.case_name), self.run_label)
        if self.rank == 0:
            run_info = make_run_dir(
                self.case_name,
                base_output_dir,
                self.run_label,
                self.run_seed,
                self.size,
                len(active_solvers),
                self.num_islands,
            )
        else:
            run_info = None
        self.current_dir, self.run_timestamp = self.comm.bcast(run_info, root=0)
        init_csv_files(self.current_dir, rank=self.rank, is_root=(self.rank == 0))
        self.seed_log_file = f"seed_log_rank{self.rank}.csv"
        self.episode_log_file = f"episode_log_rank{self.rank}.csv"
        self.expression_log_file = f"expression_log_rank{self.rank}.csv"
        self.solver_log_file = f"solver_log_rank{self.rank}.csv"
        self.root_log_file = "root_log_rank0.csv"

        self.disable_novelty = env_flag("DISABLE_NOVELTY")
        self.disable_cache = env_flag("DISABLE_CACHE")
        self.disable_migration = env_flag("DISABLE_MIGRATION")
        self.disable_hash_routing = env_flag("DISABLE_HASH_ROUTING")
        # Experimental, opt-in. Baseline does not bypass any requests.
        self.local_reject = env_flag("FP_LOCAL_REJECT")
        self.log_stats = new_stats()
        self.solver_assign_counter = 0
        self.log_seed()

    def island_id_of(self, rank):
        if self.num_islands == 1:
            return 0
        idx = self.worker_ranks.index(rank)
        return idx % self.num_islands

    def role_of(self, rank):
        if self.size == 1:
            return "single_process_worker"
        if rank == 0:
            return "root"
        if rank in self.solver_set:
            return "solver"
        return "worker"

    def log_seed(self):
        append_csv(self.current_dir, self.seed_log_file, {
            "rank": self.rank,
            "role": self.role_of(self.rank),
            "base_seed": self.base_seed,
            "rank_seed": self.rank_seed,
            "seed_formula": self.seed_formula,
        })

    def fitness(self, expr):
        self.last_status = "incomplete" if not has_only_terminal(expr) else "invalid"
        if not is_valid_expression(expr):
            return 1e2, ""
        model = CFGBasedModel(expr)
        model.optimization_started = False
        model.optimization_failed = False
        loss = self.solve_func(model)
        self.last_status = "optimized" if model.optimization_started else "precheck_rejected"
        check = loss if isinstance(loss, torch.Tensor) else torch.tensor(loss)
        if torch.isnan(check) or torch.isinf(check) or model.optimization_failed:
            self.last_status = "optimization_failed" if model.optimization_started else "precheck_rejected"
            return 10.0, ""
        return loss, f"u(x) = {model.getResult()}"

    def pick_solver(self, expr_hash):
        if not self.solver_ranks:
            return -1
        if self.disable_hash_routing:
            solver = self.solver_ranks[self.solver_assign_counter % len(self.solver_ranks)]
            self.solver_assign_counter += 1
            return solver
        idx = int(expr_hash[:8], 16) % len(self.solver_ranks)
        return self.solver_ranks[idx]

    def route_evaluation(self, seq, expr, expr_hash, valid_expr):
        """Route one evaluation, preserving the original routing counter.
        Novelty is queried in the worker before calling this method, even
        for rejected expressions. Only the original fitness guard is moved.
        """
        target = self.pick_solver(expr_hash)
        if self.local_reject and not valid_expr:
            # fitness returns (100, "") here, before model creation, with
            # no coefficient optimization and no stateful random draws.
            loss, sol = self.fitness(expr)
            return -1, target, True, {
                "loss": loss, "sol": sol, "expr": expr,
                "cached": "", "solver_solve_time_seconds": 0.0,
                "eval_status": self.last_status,
                "request_to_receive_seconds": "",
            }
        self.comm.send({"seq": seq.copy(), "sent_at": time.time(),
                        "hostname": socket.gethostname()}, dest=target, tag=TAG_EVAL_REQ)
        return target, target, False, self.comm.recv(source=target, tag=TAG_EVAL_RES)

    def solver_loop(self):
        cache_max = int(os.environ.get("SOLVER_CACHE_MAX", "50000"))
        cache = OrderedDict()
        cache_hit_count = 0
        cache_miss_count = 0
        cache_eviction_count = 0

        while True:
            status = MPI.Status()
            msg = self.comm.recv(source=MPI.ANY_SOURCE, tag=MPI.ANY_TAG, status=status)
            tag = status.Get_tag()
            src = status.Get_source()

            if tag == TAG_STOP_SOLVER:
                self.comm.send(serializable_stats(self.log_stats), dest=0, tag=TAG_SOLVER_STATS)
                break

            if tag != TAG_EVAL_REQ:
                continue

            received_at = time.time()
            request_delay = (max(0.0, received_at - msg["sent_at"])
                             if msg.get("hostname") == socket.gethostname() and "sent_at" in msg else "")
            seq = msg["seq"]
            expr = generate_expression(seq.copy())
            h = expr_hash_of(expr)
            eval_start = time.perf_counter()

            if (not self.disable_cache) and h in cache:
                loss, sol, expr_cached, eval_status = cache.pop(h)
                cache[h] = (loss, sol, expr_cached, eval_status)
                cache_hit_count += 1
                solve_time = time.perf_counter() - eval_start
                self.log_stats["cache_hits"] += 1
                self.log_stats["solver_cache_hit_counts"][str(self.rank)] += 1
                self.log_stats["final_cache_size"] = len(cache)
                append_csv(self.current_dir, self.solver_log_file, {
                    "solver_rank": self.rank,
                    "expression_hash": h,
                    "from_cache": True,
                    "eval_status": eval_status,
                    "request_to_receive_seconds": request_delay,
                    "loss": loss,
                    "solver_solve_time_seconds": solve_time,
                    "cache_size": len(cache),
                    "cache_hit_count": cache_hit_count,
                    "cache_miss_count": cache_miss_count,
                    "cache_eviction_count": cache_eviction_count,
                })
                self.comm.send(
                    {
                        "loss": loss,
                        "sol": sol,
                        "expr": expr_cached,
                        "cached": True,
                        "eval_status": eval_status,
                        "request_to_receive_seconds": request_delay,
                        "solver_solve_time_seconds": solve_time,
                    },
                    dest=src,
                    tag=TAG_EVAL_RES,
                )
                continue

            loss, sol = self.fitness(expr)
            loss = float(loss)
            solve_time = time.perf_counter() - eval_start
            cache_miss_count += 1
            self.log_stats["cache_misses"] += 1
            self.log_stats["actual_solves"] += 1
            self.log_stats["solver_actual_solve_counts"][str(self.rank)] += 1

            if not self.disable_cache:
                cache[h] = (loss, sol, expr, self.last_status)
            if (not self.disable_cache) and len(cache) > cache_max:
                cache.popitem(last=False)
                cache_eviction_count += 1
                self.log_stats["cache_eviction_count"] += 1
            self.log_stats["final_cache_size"] = len(cache)

            append_csv(self.current_dir, self.solver_log_file, {
                "solver_rank": self.rank,
                "expression_hash": h,
                "from_cache": False,
                "eval_status": self.last_status,
                "request_to_receive_seconds": request_delay,
                "loss": loss,
                "solver_solve_time_seconds": solve_time,
                "cache_size": len(cache),
                "cache_hit_count": cache_hit_count,
                "cache_miss_count": cache_miss_count,
                "cache_eviction_count": cache_eviction_count,
            })
            self.comm.send(
                {
                    "loss": loss,
                    "sol": sol,
                    "expr": expr,
                    "cached": False,
                    "eval_status": self.last_status,
                    "request_to_receive_seconds": request_delay,
                    "solver_solve_time_seconds": solve_time,
                },
                dest=src,
                tag=TAG_EVAL_RES,
            )

    def root_loop(self, expected_workers):
        seen = set()
        island_best = {i: (-1e18, None) for i in range(self.num_islands)}
        finished = 0
        all_rewards = []
        worker_stats = []
        solver_stats = []

        with open(self.current_dir + "RL_DDQN_Distributed.txt", "a") as f:
            f.write(f"-------Start------- {datetime.datetime.now()}\n")
            f.write(
                f"size={self.size}, solvers={self.solver_ranks}, "
                f"workers={self.worker_ranks}, islands={self.num_islands}\n"
            )

        while finished < expected_workers:
            status = MPI.Status()
            msg = self.comm.recv(source=MPI.ANY_SOURCE, tag=MPI.ANY_TAG, status=status)
            src = status.Get_source()
            tag = status.Get_tag()

            if tag == TAG_NOV_QUERY:
                h = msg["hash"]
                is_new = 0 if h in seen else 1
                if is_new:
                    seen.add(h)
                append_csv(self.current_dir, self.root_log_file, {
                    "event_type": "novelty_query",
                    "source_rank": src,
                    "island": msg.get("island", ""),
                    "expression_hash": h,
                    "novelty": is_new,
                    "seen_size": len(seen),
                })
                self.comm.send({"novel": is_new, "seen_size": len(seen)}, dest=src, tag=TAG_NOV_RES)

            elif tag == TAG_MIGRATE_SEND:
                if self.disable_migration:
                    continue
                isl = int(msg["island"])
                score = float(msg["score"])
                weights = msg["weights"]
                best_score, _ = island_best.get(isl, (-1e18, None))
                if score > best_score:
                    island_best[isl] = (score, weights)
                self.log_stats["migrations_sent"] += 1
                append_csv(self.current_dir, self.root_log_file, {
                    "event_type": "migration_send",
                    "source_rank": src,
                    "island": isl,
                    "migration_score": score,
                    "migration_source_island": isl,
                })

            elif tag == TAG_MIGRATE_PULL:
                self.log_stats["migration_pull_attempts"] += 1
                if self.disable_migration:
                    self.log_stats["empty_migration_pulls"] += 1
                    self.comm.send({"weights": None}, dest=src, tag=TAG_MIGRATE_RES)
                    continue
                isl = int(msg["island"])
                candidates = [
                    j for j in range(self.num_islands)
                    if j != isl and island_best[j][1] is not None
                ]
                if not candidates:
                    self.log_stats["empty_migration_pulls"] += 1
                    append_csv(self.current_dir, self.root_log_file, {
                        "event_type": "migration_pull_empty",
                        "source_rank": src,
                        "island": isl,
                        "migration_target_island": isl,
                    })
                    self.comm.send({"weights": None}, dest=src, tag=TAG_MIGRATE_RES)
                else:
                    j = random.choice(candidates)
                    self.log_stats["migrations_received"] += 1
                    self.log_stats["successful_migration_pulls"] += 1
                    append_csv(self.current_dir, self.root_log_file, {
                        "event_type": "migration_pull",
                        "source_rank": src,
                        "island": isl,
                        "migration_source_island": j,
                        "migration_target_island": isl,
                    })
                    self.comm.send({"weights": island_best[j][1]}, dest=src, tag=TAG_MIGRATE_RES)

            elif tag == TAG_RESULT_WEIGHTS:
                rewards = msg.get("rewards", []) if isinstance(msg, dict) else []
                if isinstance(msg, dict):
                    worker_stats.append(msg.get("log_stats", {}))
                all_rewards.append(rewards)
                finished += 1

        for solver in self.solver_ranks:
            self.comm.send(None, dest=solver, tag=TAG_STOP_SOLVER)
        for _ in self.solver_ranks:
            solver_stats.append(self.comm.recv(source=MPI.ANY_SOURCE, tag=TAG_SOLVER_STATS))

        with open(self.current_dir + "RL_DDQN_Distributed.txt", "a") as f:
            f.write(f"[Rank0] Collected rewards from workers: {len(all_rewards)} workers\n")
            f.write(f"-------End------- {datetime.datetime.now()}\n")

        with open(self.current_dir + "RL_DDQN_Results_AWP.txt", "a") as f:
            f.write(f"-------Start-------  Start time: {datetime.datetime.now()}\nNumber of size: {self.size}\n")
            f.write(f"[Rank 0] Total rewards from all: {all_rewards}\n")
            f.write(f"-------End-------  End time: {datetime.datetime.now()}\n")

        write_summary(
            self.current_dir,
            merge_stats([serializable_stats(self.log_stats)] + worker_stats + solver_stats),
        )
        merge_shards(self.current_dir)

    def dqn_worker(self, policy_weights, episodes, max_steps, state_size, action_size):
        policy_net = DQN(state_size, action_size)
        target_net = DQN(state_size, action_size)
        policy_net.load_state_dict(policy_weights)
        target_net.load_state_dict(policy_weights)

        optimizer = optim.Adam(policy_net.parameters(), lr=1)
        memory = deque(maxlen=10000)
        total_rewards = []

        epsilon = 0.9999
        epsilon_min = 0.995
        epsilon_decay = 0.9995
        if self.policy_mode == "random":
            epsilon = epsilon_min = 1.0
        elif self.policy_mode == "learned":
            # Explicit alternative, not a replacement for the historical schedule.
            epsilon_min = 0.05
            epsilon_decay = (epsilon_min / epsilon) ** (1.0 / max(1, episodes - 1))
        target_update_freq = 1000
        discount_factor = 0.9
        batch_size = 500

        novelty_beta = float(os.environ.get("NOVELTY_BETA", "0.9"))
        migrate_every = int(os.environ.get("MIGRATE_EVERY", "20000"))
        migrate_pull_every = int(os.environ.get("MIGRATE_PULL_EVERY", "20000"))
        best_ep_reward = -1e18
        distributed_on = self.size > 1 and self.rank != 0 and len(self.solver_ranks) > 0

        for episode in range(episodes):
            seq_y = []
            state_y = []
            total_reward = 0.0
            episode_best_loss = float("inf")
            episode_best_expression = ""
            terminal_reason = "max_steps"
            number_of_steps = 0

            for step in range(max_steps):
                number_of_steps = step + 1
                s_y = torch.tensor([pad_state(state_y)], dtype=torch.float32)

                exploratory = random.uniform(0, 1) < epsilon
                if exploratory:
                    a_y = random.choice(range(action_size))
                else:
                    a_y = policy_net(s_y).argmax().item()

                seq_y.append(a_y)
                state_y.append(a_y)

                expr_y = generate_expression(seq_y.copy())
                h = expr_hash_of(expr_y)
                valid_expr = is_valid_expression(expr_y)
                assigned_solver = -1
                planned_solver = -1
                locally_rejected = False
                from_cache = ""
                eval_start = time.perf_counter()

                if not distributed_on:
                    loss, sol = self.fitness(expr_y)
                    eval_status = self.last_status
                    request_delay = ""
                    loss = float(loss)
                    novelty = 0.0
                    expr_used = expr_y
                    evaluation_time = time.perf_counter() - eval_start
                else:
                    if self.disable_novelty:
                        novelty = 0.0
                    else:
                        self.comm.send(
                            {"hash": h, "island": self.my_island},
                            dest=0,
                            tag=TAG_NOV_QUERY,
                        )
                        nov_res = self.comm.recv(source=0, tag=TAG_NOV_RES)
                        novelty = float(nov_res["novel"])

                    assigned_solver, planned_solver, locally_rejected, res = self.route_evaluation(
                        seq_y, expr_y, h, valid_expr
                    )
                    evaluation_time = time.perf_counter() - eval_start
                    loss = float(res["loss"])
                    sol = res.get("sol", "")
                    expr_used = res.get("expr", expr_y)
                    from_cache = res.get("cached", "")
                    solver_solve_time = res.get("solver_solve_time_seconds", "")
                    eval_status = res["eval_status"]
                    request_delay = res["request_to_receive_seconds"]
                if not distributed_on:
                    solver_solve_time = evaluation_time

                reward = min(self.reward_cap, 1.0 / (loss + 1e-9)) + novelty_beta * novelty
                if loss < episode_best_loss:
                    episode_best_loss = loss
                    episode_best_expression = expr_used

                note_expression(
                    self.log_stats,
                    h,
                    novelty,
                    loss,
                    expr_used,
                    sol,
                    self.wall_start,
                    episode + 1,
                    assigned_solver,
                    from_cache if from_cache != "" else None,
                    valid_expr,
                )
                append_csv(self.current_dir, self.expression_log_file, {
                    "rank": self.rank,
                    "island": self.my_island,
                    "episode": episode + 1,
                    "step": step + 1,
                    "action_sequence": seq_y,
                    "expression": expr_used,
                    "solution": sol,
                    "eval_status": eval_status,
                    "exploratory": exploratory,
                    "request_to_receive_seconds": request_delay,
                    "expression_hash": h,
                    "assigned_solver": assigned_solver,
                    "planned_solver": planned_solver,
                    "locally_rejected": locally_rejected,
                    "novelty": novelty,
                    "loss": loss,
                    "reward": reward,
                    "valid_expression": valid_expr,
                    "from_cache": from_cache,
                    "worker_eval_roundtrip_seconds": evaluation_time,
                    "solver_solve_time_seconds": solver_solve_time,
                    "expression_length": len(expr_used),
                    "number_of_coefficients": coefficient_count(expr_used),
                })

                if self.policy_mode == "learned":
                    done = has_only_terminal(expr_used) or step + 1 == max_steps
                    memory.append((s_y.squeeze(0).tolist(), a_y, reward, pad_state(state_y), done))
                else:
                    # Historical transition is retained in legacy mode for a faithful comparison.
                    done = loss < 10
                    memory.append((pad_state(state_y), a_y, reward, pad_state(state_y + [a_y]), done))
                total_reward += reward

                if self.policy_mode != "random" and len(memory) >= batch_size:
                    batch = random.sample(memory, batch_size)
                    s, a, r, s2, d = zip(*batch)
                    s = torch.tensor(s, dtype=torch.float32)
                    a = torch.tensor(a).unsqueeze(1)
                    r = torch.tensor(r).unsqueeze(1)
                    s2 = torch.tensor(s2, dtype=torch.float32)
                    d = torch.tensor([bool(x) for x in d], dtype=torch.bool).unsqueeze(1)

                    q = policy_net(s).gather(1, a)
                    if self.policy_mode == "learned":
                        with torch.no_grad():
                            next_a = policy_net(s2).argmax(1).unsqueeze(1)
                            next_q = target_net(s2).gather(1, next_a)
                            target = r + discount_factor * next_q * (~d.bool()).float()
                    else:
                        next_a = policy_net(s2).argmax(1).unsqueeze(1)
                        next_q = target_net(s2).gather(1, next_a)
                        target = r + discount_factor * next_q * (~d.bool()).float()
                    loss_value = nn.MSELoss()(q, target)
                    optimizer.zero_grad()
                    loss_value.backward()
                    optimizer.step()

                if loss < 0.1:
                    with open(self.current_dir + f"DDQN_Results_{self.rank}.txt", "a") as f:
                        f.write(
                            f"[Rank {self.rank}] Episode: {episode + 1} | Step: {step + 1} | "
                            f"Time: {datetime.datetime.now()}\n"
                        )
                        if self.rank in self.worker_ranks:
                            f.write(f"Island: {self.my_island}\n")
                        f.write(f"ActionSeq: {seq_y}\n")
                        f.write(f"Expression: {expr_used}\nSolution: {sol}\n")
                        f.write(
                            f"MAE(loss): {loss:.8f} | Reward: {reward:.4f} | "
                            f"Novel: {int(novelty)}\n"
                        )
                        f.write("-" * 40 + "\n")

                if has_only_terminal(expr_used):
                    terminal_reason = "terminal_expression"
                    break

            total_rewards.append(total_reward)
            best_ep_reward = max(best_ep_reward, total_reward)
            append_csv(self.current_dir, self.episode_log_file, {
                "rank": self.rank,
                "island": self.my_island,
                "episode": episode + 1,
                "total_reward": total_reward,
                "best_episode_reward_so_far": best_ep_reward,
                "epsilon": epsilon,
                "number_of_steps": number_of_steps,
                "best_loss_in_episode": (
                    episode_best_loss if episode_best_loss != float("inf") else ""
                ),
                "best_expression_in_episode": episode_best_expression,
                "terminal_reason": terminal_reason,
            })

            if episode % target_update_freq == 0:
                target_net.load_state_dict(policy_net.state_dict())

            epsilon = max(epsilon_min, epsilon * epsilon_decay)

            if self.policy_mode != "random" and distributed_on and not self.disable_migration:
                if (episode + 1) % migrate_every == 0:
                    self.comm.send(
                        {
                            "island": self.my_island,
                            "score": best_ep_reward,
                            "weights": policy_net.state_dict(),
                        },
                        dest=0,
                        tag=TAG_MIGRATE_SEND,
                    )

                if (episode + 1) % migrate_pull_every == 0:
                    self.comm.send({"island": self.my_island}, dest=0, tag=TAG_MIGRATE_PULL)
                    mig = self.comm.recv(source=0, tag=TAG_MIGRATE_RES)
                    weights = mig.get("weights", None)
                    if weights is not None:
                        policy_net.load_state_dict(weights)
                        target_net.load_state_dict(weights)

        return policy_net.state_dict(), total_rewards

    def rank_role_map(self):
        return {str(rank): self.role_of(rank) for rank in range(self.size)}

    def experiment_env(self):
        names = [
            "FP_SEED", "SEED", "FP_RUN_LABEL", "FP_RL_EPISODES", "FP_MAX_STEPS",
            "FP_EPOCHS", "NOVELTY_BETA", "MIGRATE_EVERY", "MIGRATE_PULL_EVERY",
            "SOLVER_CACHE_MAX", "USE_CUDA", "NUM_SOLVERS", "NUM_ISLANDS",
            "DISABLE_NOVELTY", "DISABLE_CACHE", "DISABLE_MIGRATION",
            "DISABLE_HASH_ROUTING", "FP_LOCAL_REJECT", "FP_POLICY", "FP_REWARD_CAP", "FP_NUM_X", "FP_NUM_T",
            "FP_TEST_X", "FP_TEST_T", "FP_ALPHA", "FP_LR", "FP_T", "FP_X",
            "FP_W_PDE", "FP_W_IC", "FP_W_BC", "FP_FRACTIONAL_BACKEND",
        ]
        return {name: os.environ.get(name, "") for name in names if name in os.environ}

    def runtime_metadata(self):
        cuda_available = torch.cuda.is_available()
        cuda_device_name = torch.cuda.get_device_name(0) if cuda_available else ""
        return {
            "output_dir": os.path.abspath(self.current_dir),
            "run_timestamp": self.run_timestamp,
            "disable_novelty": self.disable_novelty,
            "disable_cache": self.disable_cache,
            "disable_migration": self.disable_migration,
            "disable_hash_routing": self.disable_hash_routing,
            "local_reject": self.local_reject,
            "command_line": " ".join(sys.argv),
            "environment_variables": self.experiment_env(),
            "hostname": socket.gethostname(),
            "os": platform.platform(),
            "python_version": sys.version.replace("\n", " "),
            "pytorch_version": torch.__version__,
            "cuda_available": cuda_available,
            "cuda_device_name": cuda_device_name,
            "mpi_size": self.size,
            "rank_role_map": self.rank_role_map(),
        }

    def write_run_config(self, episodes, max_steps):
        if self.rank != 0:
            return
        end_time = utc_now()
        active_solvers = [r for r in self.solver_ranks if r < self.size]
        metadata = self.runtime_metadata()
        append_csv(self.current_dir, "run_config.csv", {
            "case": self.case_name,
            "policy": self.policy_mode,
            "reward_cap": self.reward_cap,
            "physics_revision": "corrected_fractional" if self.case_name in ("Case6", "Case7") else "original",
            "seed": self.base_seed,
            "seed_policy": self.seed_formula,
            "mpi_size": self.size,
            "num_solvers": len(active_solvers),
            "num_workers": len(self.worker_ranks) if self.size > 1 else 1,
            "num_islands": self.num_islands,
            "episodes": episodes,
            "max_steps": max_steps,
            "fp_epochs": os.environ.get("FP_EPOCHS", self.default_fp_epochs),
            "novelty_beta": os.environ.get("NOVELTY_BETA", "0.9"),
            "migrate_every": os.environ.get("MIGRATE_EVERY", "20000"),
            "migrate_pull_every": os.environ.get("MIGRATE_PULL_EVERY", "20000"),
            "cache_max": os.environ.get("SOLVER_CACHE_MAX", "50000"),
            "use_cuda": os.environ.get("USE_CUDA", "0"),
            "disable_novelty": self.disable_novelty,
            "disable_cache": self.disable_cache,
            "disable_migration": self.disable_migration,
            "disable_hash_routing": self.disable_hash_routing,
            "local_reject": self.local_reject,
            "command_line": metadata["command_line"],
            "environment_variables": metadata["environment_variables"],
            "hostname": metadata["hostname"],
            "os": metadata["os"],
            "python_version": metadata["python_version"],
            "pytorch_version": metadata["pytorch_version"],
            "cuda_available": metadata["cuda_available"],
            "cuda_device_name": metadata["cuda_device_name"],
            "rank_role_map": metadata["rank_role_map"],
            "start_time": self.start_time.isoformat(),
            "end_time": end_time.isoformat(),
            "wall_time_seconds": time.perf_counter() - self.wall_start,
        })
        append_manifest(self.current_dir, metadata)

    def run(self, default_episodes, default_max_steps):
        episodes = int(os.environ.get("FP_RL_EPISODES", str(default_episodes)))
        max_steps = int(os.environ.get("FP_MAX_STEPS", str(default_max_steps)))
        action_size = 5
        state_size = 30

        with open(self.current_dir + f"DDQN_Results_{self.rank}.txt", "a") as f:
            f.write(
                f"-------Start-------  Start time: {datetime.datetime.now()}\n"
                f"Number of size: {self.size}\n"
            )

        if self.size == 1:
            base_net = DQN(state_size, action_size)
            _, rewards = self.dqn_worker(
                base_net.state_dict(), episodes, max_steps, state_size, action_size
            )
            with open(self.current_dir + "RL_DDQN_Results_AWP.txt", "a") as f:
                f.write(
                    f"-------Start-------  Start time: {datetime.datetime.now()}\n"
                    f"Number of size: {self.size}\n"
                )
                f.write(f"[Rank 0] Total rewards: {rewards}\n")
                f.write(f"-------End-------  End time: {datetime.datetime.now()}\n")
            write_summary(self.current_dir, serializable_stats(self.log_stats))
            merge_shards(self.current_dir)
        else:
            if self.rank == 0:
                base_net = DQN(state_size, action_size)
                base_weights = base_net.state_dict()
                for worker in self.worker_ranks:
                    self.comm.send(base_weights, dest=worker, tag=TAG_INIT_WEIGHTS)
                self.root_loop(expected_workers=len(self.worker_ranks))
            elif self.rank in self.solver_set:
                self.solver_loop()
            else:
                weights = self.comm.recv(source=0, tag=TAG_INIT_WEIGHTS)
                updated_weights, rewards = self.dqn_worker(
                    weights, episodes, max_steps, state_size, action_size
                )
                self.comm.send(
                    {
                        "weights": updated_weights,
                        "rewards": rewards,
                        "log_stats": serializable_stats(self.log_stats),
                    },
                    dest=0,
                    tag=TAG_RESULT_WEIGHTS,
                )

        with open(self.current_dir + f"DDQN_Results_{self.rank}.txt", "a") as f:
            f.write(f"\n-------End-------  End time: {datetime.datetime.now()}\n")
        self.write_run_config(episodes, max_steps)


def run_case(case_name, default_label, default_episodes, default_max_steps, default_fp_epochs, solve_func):
    run_label = os.environ.get("FP_RUN_LABEL", default_label)
    runtime = ExperimentRuntime(case_name, run_label, default_fp_epochs, solve_func)
    try:
        runtime.run(default_episodes, default_max_steps)
    except Exception:
        import traceback
        traceback.print_exc()
        if runtime.size > 1:
            runtime.comm.Abort(1)
        raise
