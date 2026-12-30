#!/usr/bin/env python3
"""Phase 13 Step 2 Smoke Tests:
1. st_mpc=False parity check on 288-step 0701/fairbanks_h1 (expect 0.008109).
2. st_mpc=True smoke test on 288-step 0701/fairbanks_h1 (fail/nan/oob=0, Stage-1 exact equality, Stage-2 divergence).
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

import sys
import time
import numpy as np

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
os.chdir(PROJECT_ROOT)

from smart_buildings import evaluate
from smart_buildings.policies.rom_mpc.layers.guard import Budget, Guarded
from smart_buildings.policies.rom_mpc.layers.memory import MatCache, Memory


def run_smoke(label: str, cfg: dict | None) -> None:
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

    cdir = PROJECT_ROOT / "smart_buildings" / "eval_splits" / "holdout_gen" / "building_holdout_0701" / "fairbanks_h1"
    env = evaluate.load_hybrid_environment(cdir / "config.gin")
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0

    cap = [None]
    orig_cr = env.reward_function.compute_reward

    def _spy(ri):
        rr = orig_cr(ri)
        cap[0] = rr
        return rr

    env.reward_function.compute_reward = _spy
    obs, _ = env.reset()
    meta = evaluate.create_building_meta_data(env, cdir)
    spec = env.action_spec()
    core = Guarded(meta, spec, cfg=cfg)

    rf = env.reward_function
    w_p, w_e, w_c = float(rf.productivity_weight), float(rf.energy_cost_weight), float(rf.carbon_emission_weight)
    w_sum = w_p + w_e + w_c

    c_sum = e_sum = g_sum = 0.0
    nan_cnt = oob_cnt = 0
    pol_ms = []
    max_s1_diff = 0.0
    max_s2_diff = 0.0
    tree_calls = 0

    t0 = time.perf_counter()
    for _ in range(288):
        tp0 = time.perf_counter()
        raw_act = core.get_action(obs)
        pol_ms.append((time.perf_counter() - tp0) * 1000.0)
        act = evaluate.validate_action(raw_act, spec)
        ca, da = act["continuous_action"], act["discrete_action"]
        if not (np.all(np.isfinite(ca)) and np.all(np.isfinite(da))):
            nan_cnt += 1
        if bool(np.any(np.abs(ca) > 1.0 + 1e-6) or not np.all(np.isin(da, (0, 1)))):
            oob_cnt += 1
        if core.main is not None and core.main.last_tree_Q is not None:
            Qk = core.main.last_tree_Q
            S = int(core.main.cfg["st_shared"])
            tree_calls += 1
            if Qk.shape[0] > 1:
                d1 = float(np.abs(Qk[:, :S, :] - Qk[0:1, :S, :]).max())
                d2 = float(np.abs(Qk[:, S:, :] - Qk[0:1, S:, :]).max()) if Qk.shape[1] > S else 0.0
                max_s1_diff = max(max_s1_diff, d1)
                max_s2_diff = max(max_s2_diff, d2)
            core.main.last_tree_Q = None
        obs, _, term, trunc, _ = env.step(act)
        rr = cap[0]
        c_sum += (w_p * max(-float(rr.normalized_productivity_regret), 0.0)) / w_sum
        e_sum += (w_e * max(float(rr.normalized_energy_cost), 0.0)) / w_sum
        g_sum += (w_c * max(float(rr.normalized_carbon_emission), 0.0)) / w_sum
        if term or trunc:
            break

    sc = (c_sum + e_sum + g_sum) / 288
    print(
        f"[{label}] score={sc:.6f} C={c_sum/288:.6f} E={e_sum/288:.6f} G={g_sum/288:.6f} | "
        f"fail/nan/oob={core.fail}/{nan_cnt}/{oob_cnt} | pol_ms={np.mean(pol_ms):.2f} wall={time.perf_counter()-t0:.1f}s | "
        f"tree_calls={tree_calls} max_S1_diff={max_s1_diff:.2e} max_S2_diff={max_s2_diff:.2f}W",
        flush=True,
    )


if __name__ == "__main__":
    run_smoke("v5_clean_parity", None)
    run_smoke("st_k3_s1_pure", {"st_mpc": True, "st_k": 3, "st_shared": 1, "st_hol": True, "st_keep_lag": False})
