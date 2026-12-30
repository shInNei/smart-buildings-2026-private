#!/usr/bin/env python3
"""Phase 13 Step 1.2: Read-only diagnostic on 7-day rec_L3 (minneapolis_h1 & phoenix_h2).
Measures:
  - Comfort loss C breakdown by N_total bucket: 1<=N<=3, 4<=N<=10, N>10
  - planner.py optimise() solve time (ms/call) and planner calls per day.
"""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
_NUMBA_CACHE = PROJECT_ROOT / ".cache" / "numba"
_NUMBA_CACHE.mkdir(parents=True, exist_ok=True)
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_var, "1")
os.environ.setdefault("NUMBA_CACHE_DIR", str(_NUMBA_CACHE))

import concurrent.futures
import json
import sys
import time
from typing import Any

import numpy as np

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

HOLDOUT_DIR = PROJECT_ROOT / "smart_buildings" / "eval_splits" / "holdout_gen"


def _run_one(sc: str, steps: int = 2016) -> dict[str, Any]:
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ[var] = "1"
    os.environ.setdefault("NUMBA_CACHE_DIR", str(_NUMBA_CACHE))
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))
    os.chdir(PROJECT_ROOT)

    from smart_buildings import evaluate
    from smart_buildings.policies.rom_mpc import RomMpcRecL3Policy
    from smart_buildings.policies.rom_mpc.layers import controller as ctrl_mod
    from smart_buildings.policies.rom_mpc.layers.guard import Budget
    from smart_buildings.policies.rom_mpc.layers.memory import MatCache, Memory

    Memory.enabled = False
    MatCache.enabled = False
    Memory.book.clear()
    MatCache.book.clear()
    Budget.start = time.time()
    Budget.steps = 0
    Budget.rung = 0
    Budget.used = [0] * 6
    Budget.last = None
    Budget.planned = 0
    Budget.sums = [[0.0, 0] for _ in range(3)]
    Budget.here = [[0.0, 0] for _ in range(3)]

    # Wrap controller.optimise to time every planner call
    opt_ms: list[float] = []
    orig_opt = ctrl_mod.optimise

    def _timed_opt(*args: Any, **kwargs: Any) -> Any:
        t0 = time.perf_counter()
        res = orig_opt(*args, **kwargs)
        opt_ms.append((time.perf_counter() - t0) * 1000.0)
        return res

    ctrl_mod.optimise = _timed_opt

    cdir = HOLDOUT_DIR / sc
    env = evaluate.load_hybrid_environment(cdir / "config.gin")
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0

    cap: list[Any] = [None]
    orig_cr = env.reward_function.compute_reward

    def _spy(ri: Any) -> Any:
        rr = orig_cr(ri)
        cap[0] = rr
        return rr

    env.reward_function.compute_reward = _spy

    obs, _ = env.reset()
    meta = evaluate.create_building_meta_data(env, cdir)
    spec = env.action_spec()
    policy = RomMpcRecL3Policy(meta, spec)

    rf = env.reward_function
    w_p, w_e, w_c = float(rf.productivity_weight), float(rf.energy_cost_weight), float(rf.carbon_emission_weight)
    w_sum = w_p + w_e + w_c

    c_tot = 0.0
    c_b1 = 0.0  # 1 <= N <= 3
    c_b2 = 0.0  # 4 <= N <= 10
    c_b3 = 0.0  # N > 10
    n_run = 0

    t0 = time.perf_counter()
    for _ in range(steps):
        raw_act = evaluate.get_policy_action(policy, obs)
        act = evaluate.validate_action(raw_act, spec)
        obs, _, term, trunc, _ = env.step(act)
        rr = cap[0]
        n_run += 1
        c_step = (w_p * max(-float(rr.normalized_productivity_regret), 0.0)) / w_sum
        ntot = int(round(float(rr.total_occupancy)))
        c_tot += c_step
        if 1 <= ntot <= 3:
            c_b1 += c_step
        elif 4 <= ntot <= 10:
            c_b2 += c_step
        elif ntot > 10:
            c_b3 += c_step
        if term or trunc:
            break

    ctrl_mod.optimise = orig_opt
    days = n_run / 288.0
    opt_arr = np.asarray(opt_ms, dtype=np.float64)
    # Exclude first call (JIT/cold) for steady solve time
    steady_opt = opt_arr[1:] if len(opt_arr) > 1 else opt_arr
    return {
        "scenario": sc,
        "steps": n_run,
        "wall_s": round(time.perf_counter() - t0, 1),
        "C_mean": float(c_tot / n_run),
        "C_share_N_1_3_pct": round(100.0 * c_b1 / max(c_tot, 1e-12), 2),
        "C_share_N_4_10_pct": round(100.0 * c_b2 / max(c_tot, 1e-12), 2),
        "C_share_N_gt10_pct": round(100.0 * c_b3 / max(c_tot, 1e-12), 2),
        "planner_calls_total": int(len(opt_ms)),
        "planner_calls_per_day": round(len(opt_ms) / max(days, 1e-9), 1),
        "planner_ms_mean": round(float(steady_opt.mean()), 2) if len(steady_opt) else 0.0,
        "planner_ms_p95": round(float(np.percentile(steady_opt, 95)), 2) if len(steady_opt) else 0.0,
    }


if __name__ == "__main__":
    scs = ["building_holdout_0704/minneapolis_h1", "building_holdout_0710/phoenix_h2"]
    with concurrent.futures.ProcessPoolExecutor(max_workers=2) as ex:
        res = list(ex.map(_run_one, scs))
    for r in res:
        print(json.dumps(r), flush=True)
