#!/usr/bin/env python3
"""Phase 21 Step 1.3: Fast 3-day Day-1 Cold-Start Cost Audit (workers=3) on
minneapolis_h1, phoenix_h2, and atlanta_h2 using rec_L3.
Logs per-day (Day 1, Day 2, Day 3) score, C/E/G, mean_T_out, F.ver rebuild step numbers,
and steps spent before ROM stabilizes (F.err < 0.005).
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
BASE_RECL3 = {"recourse": True, "rec_lag": 3.0, "rec_beta": 1.0, "rec_blend": 0.0}


def _audit_one(sc: str) -> dict[str, Any]:
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ[var] = "1"
    os.environ.setdefault("NUMBA_CACHE_DIR", str(_NUMBA_CACHE))
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))
    os.chdir(PROJECT_ROOT)

    from smart_buildings import evaluate
    from smart_buildings.policies.rom_mpc.layers.guard import Budget, Guarded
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

    t0 = time.perf_counter()
    cdir = HOLDOUT_DIR / sc
    env = evaluate.load_hybrid_environment(cdir / "config.gin")
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0
    cap: list[Any] = [None]
    orig_cr = env.reward_function.compute_reward
    def _spy(ri: Any) -> Any:
        rr = orig_cr(ri); cap[0] = rr; return rr
    env.reward_function.compute_reward = _spy

    obs, _ = env.reset()
    meta = evaluate.create_building_meta_data(env, cdir)
    spec = env.action_spec()
    core = Guarded(meta, spec, cfg=BASE_RECL3)

    rf = env.reward_function
    w_p, w_e, w_c = float(rf.productivity_weight), float(rf.energy_cost_weight), float(rf.carbon_emission_weight)
    w_sum = w_p + w_e + w_c

    days: dict[int, dict[str, Any]] = {d: {"c": 0.0, "e": 0.0, "g": 0.0, "n": 0, "toas": []} for d in (1, 2, 3)}
    ver_steps: list[tuple[int, int, float]] = []
    last_ver = -1
    first_stable_step = None

    for st in range(864):
        raw_act = core.get_action(obs)
        act = evaluate.validate_action(raw_act, spec)
        c = core.main
        if c is not None:
            if c.F.ver != last_ver:
                last_ver = c.F.ver
                ver_steps.append((st, int(c.F.rebuilt), round(float(c.F.err), 5)))
            if first_stable_step is None and st >= 2 and c.F.err < 0.005:
                first_stable_step = st
            toa = float(c.F.toa[st])
        else:
            toa = 295.0

        obs, _, term, trunc, _ = env.step(act)
        rr = cap[0]
        d = st // 288 + 1
        days[d]["c"] += (w_p * max(-float(rr.normalized_productivity_regret), 0.0)) / w_sum
        days[d]["e"] += (w_e * max(float(rr.normalized_energy_cost), 0.0)) / w_sum
        days[d]["g"] += (w_c * max(float(rr.normalized_carbon_emission), 0.0)) / w_sum
        days[d]["n"] += 1
        days[d]["toas"].append(toa)
        if term or trunc:
            break

    day_out = {}
    for d in (1, 2, 3):
        n = max(days[d]["n"], 1)
        c_m, e_m, g_m = days[d]["c"] / n, days[d]["e"] / n, days[d]["g"] / n
        day_out[f"Day{d}"] = {
            "score": round(c_m + e_m + g_m, 5),
            "C": round(c_m, 5),
            "E": round(e_m, 5),
            "G": round(g_m, 5),
            "mean_T_out": round(float(np.mean(days[d]["toas"])), 1),
        }
    return {
        "scenario": sc,
        "days": day_out,
        "ver_updates_step_rebuilt_err": ver_steps,
        "first_stable_step_err_lt_005": first_stable_step,
        "wall_s": round(time.perf_counter() - t0, 1),
    }


if __name__ == "__main__":
    scs = [
        "building_holdout_0704/minneapolis_h1",
        "building_holdout_0710/phoenix_h2",
        "building_holdout_0705/atlanta_h2",
    ]
    with concurrent.futures.ProcessPoolExecutor(max_workers=3) as ex:
        res = list(ex.map(_audit_one, scs))
    for r in res:
        print(json.dumps(r), flush=True)
