#!/usr/bin/env python3
"""Phase 15 Step 1 Forensics:
1. Scan all 12 holdout_gen scenarios for US federal holidays (weekday where max N == 0 / US holiday).
2. Inspect 05:50, 05:55, 06:00, 06:05 dispatch.py surge on 2 mornings of 0704/minneapolis_h1 (first 600 steps).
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

import re
import sys
import time
import numpy as np
import pandas as pd

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
os.chdir(PROJECT_ROOT)

HOLDOUT_DIR = PROJECT_ROOT / "smart_buildings" / "eval_splits" / "holdout_gen"


def scan_holidays() -> None:
    print("=== STEP 1.3: US HOLIDAY SCAN ACROSS ALL 12 holdout_gen SCENARIOS ===", flush=True)
    import holidays as hol_lib
    for gin in sorted(HOLDOUT_DIR.rglob("config.gin")):
        txt = gin.read_text()
        m = re.search(r"start_timestamp\s*=\s*['\"]([^'\"]+)", txt)
        if not m:
            continue
        ts0 = pd.Timestamp(m.group(1))
        hol7, hol30 = [], []
        for d in range(30):
            t = ts0 + pd.Timedelta(days=d)
            if t.dayofweek < 5:
                us_hols = hol_lib.US(years=t.year)
                if t.date() in us_hols:
                    tag = f"Day{d}({t.strftime('%Y-%m-%d %a')}:{us_hols[t.date()]})"
                    hol30.append(tag)
                    if d < 7:
                        hol7.append(tag)
        sc = str(gin.parent.relative_to(HOLDOUT_DIR)).replace("\\", "/")
        print(f"  {sc:42s} start={ts0.strftime('%Y-%m-%d %a')} | 7d={hol7} | 30d={hol30}", flush=True)


def trace_0555_surge() -> None:
    print("\n=== STEP 1.2: 05:50-06:05 SURGE TRACE (0704/minneapolis_h1, 2 mornings, rec_L3) ===", flush=True)
    from smart_buildings import evaluate
    from smart_buildings.policies.rom_mpc import RomMpcRecL3Policy
    from smart_buildings.policies.rom_mpc.layers.dispatch import FMAX
    from smart_buildings.policies.rom_mpc.layers.estimator import air_side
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

    cdir = HOLDOUT_DIR / "building_holdout_0704" / "minneapolis_h1"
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
    policy = RomMpcRecL3Policy(meta, spec)
    c = policy.core.main
    rf = env.reward_function
    w_p = float(rf.productivity_weight)
    w_sum = w_p + float(rf.energy_cost_weight) + float(rf.carbon_emission_weight)

    # Run 600 steps (covers Day 1 Mon 05:50-06:05 and Day 2 Tue 05:50-06:05)
    for st in range(600):
        raw_act = evaluate.get_policy_action(policy, obs)
        act = evaluate.validate_action(raw_act, spec)
        hr = float(c.hour[st])
        dow = int(c.dow[st])
        day = int((int(c.first) + st) // 288)
        T_cur = c.F.T[-1] if len(c.F.T) > 0 else np.full(c.nz, 295.0)
        A = c.F.A[-1]
        _, _, rh_z = air_side(T_cur, float(c.F.toa[st]), float(c.F.wat[st]), A, c.Z, c.na, FMAX)
        q0_sum = 0.0
        if c.plan is not None:
            Q_blk, t_blk, _, _, _ = c.plan
            jb = max(0, min(int(np.searchsorted(t_blk, st + 1)) - 1, len(Q_blk) - 1))
            q0_sum = float(Q_blk[jb].sum())
        Lo_next, _, _, _, _, _ = c.band_recourse([st + 1])
        obs, _, term, trunc, _ = env.step(act)
        rr = cap[0]
        c_step = (w_p * max(-float(rr.normalized_productivity_regret), 0.0)) / w_sum
        if dow < 5 and 5.75 <= hr <= 6.15:
            print(
                f"  Day{day}(dow={dow}) st={st:3d} hr={hr:5.2f} | T_min={T_cur.min():.2f}K T_med={np.median(T_cur):.2f}K "
                f"Lo_next={Lo_next[0]:.1f}K | q0_plan={q0_sum/1e3:6.1f}kW rh_disp={rh_z.sum()/1e3:6.1f}kW "
                f"N_tot={rr.total_occupancy:.0f} C={c_step:.5f}",
                flush=True,
            )
        if term or trunc:
            break


if __name__ == "__main__":
    scan_holidays()
    trace_0555_surge()
