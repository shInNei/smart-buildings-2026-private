#!/usr/bin/env python3
"""Phase 19 Step 1: Fast 3-day (864-step) blocker diagnostic on singapore_h2, atlanta_h2, minneapolis_h1.
Quantifies which condition blocks passive AHU shut-off on 0 < Fm < 0.632 steps,
and compares median 0.5 * ka * qs^2 against median saved (fan + chiller + reheat) energy+carbon cost.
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


def _diag_one(task: tuple[str, str, int]) -> dict[str, Any]:
    sc, mode, steps = task
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ[var] = "1"
    os.environ.setdefault("NUMBA_CACHE_DIR", str(_NUMBA_CACHE))
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))
    os.chdir(PROJECT_ROOT)

    from smart_buildings import evaluate
    from smart_buildings.policies.rom_mpc.layers.controller import COLD, HOT
    from smart_buildings.policies.rom_mpc.layers.dispatch import COP, FAN, FMAX, RA
    from smart_buildings.policies.rom_mpc.layers.estimator import air_side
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
    obs, _ = env.reset()
    meta = evaluate.create_building_meta_data(env, cdir)
    spec = env.action_spec()
    core = Guarded(meta, spec, cfg=BASE_RECL3)

    # Counts for 0 < Fm < 0.632 AHU-ON steps
    n_pl = 0
    blk = {}
    ka_qs_vals: list[float] = []
    eg_saved_vals: list[float] = []

    for st in range(steps):
        raw_act = core.get_action(obs)
        act = evaluate.validate_action(raw_act, spec)
        c = core.main
        if c is not None and len(c.F.A) > 0:
            A = c.F.A[-1]
            T_cur = c.F.T[-1] if len(c.F.T) > 0 else np.full(c.nz, 295.0)
            toa = float(c.F.toa[st])
            wat = float(c.F.wat[st])
            G_z, ts_z, rh_z = air_side(T_cur, toa, wat, A, c.Z, c.na, FMAX)
            on = np.asarray(A["on"], dtype=bool)
            P_h = np.where(on, np.maximum(np.asarray(A["pr"], dtype=np.float64), 200.0), 0.0)
            r_h = np.clip(np.asarray(A["rec"], dtype=np.float64), 0.0, 0.7)
            hr = float(c.hour[st])
            wE_k = float(c.wE[st + 1])
            wG_k = float(c.wG[st + 1])
            # Exact Tf = M.free(x_now, toa, gains)
            x_cur = c.F.x
            Tf = c.M.free(x_cur, toa, c.gains([st])[0])
            (Lo_s,), (Hi_s,), (W_lo,), (W_hi,), (Wq_lo,), (Wq_hi,) = c.band_recourse([st + 1])
            Lo = np.full(c.nz, float(Lo_s), dtype=np.float64)
            Hi = np.full(c.nz, float(Hi_s), dtype=np.float64)
            ka = wG_k * c.M.own / c.cfg["theta"]
            if c.plan is not None:
                Q_blk, t_blk, _, _, _ = c.plan
                jb = max(0, min(int(np.searchsorted(t_blk, st + 1)) - 1, len(Q_blk) - 1))
                qs = Q_blk[jb].astype(float)
            else:
                qs = np.zeros(c.nz)

            for h in range(c.na):
                if not on[h]:
                    continue
                zm = c.Z == h
                Fm_h = float(G_z[zm].max()) / RA
                if not (0.0 < Fm_h < 0.6325):
                    continue
                n_pl += 1
                T_mean_h = float(T_cur[zm].mean())
                q_net_h = float((rh_z[zm] + G_z[zm] * (ts_z[zm] - T_cur[zm])).sum())
                rh_h = float(rh_z[zm].sum())
                occ_m = zm & (c.n > 0.5)
                # Saved EG if AHU turned OFF
                air_h = float(G_z[zm].sum())
                Tr_h = float((G_z[zm] * T_cur[zm]).sum() / max(air_h, 1e-9))
                mix_h = r_h[h] * Tr_h + (1.0 - r_h[h]) * toa
                fan_w = (air_h / RA) * P_h[h] / FAN * (2.0 - r_h[h])
                chill_w = air_h * max(mix_h - float(A["sat"][h]), 0.0) / COP
                eg_saved = wE_k * (fan_w + chill_w) + wG_k * rh_h
                ka_pen = float(0.5 * np.sum(ka[zm] * (qs[zm] ** 2)))

                if mode == "cool":
                    emp_m = zm & (c.n <= 0.5) & ((W_hi > 0.0) | (Wq_hi > 0.0))
                    if toa <= T_mean_h + 0.5:
                        k_b = "tout_le_tzone_p05"
                    elif q_net_h >= -10.0:
                        k_b = "q_ahu_ge_0"
                    elif rh_h > 1.0:
                        k_b = "reheat_gt_1W"
                    elif bool(c.work[st]) and (5.75 <= hr < 6.25) and bool(np.any(Tf[zm] > Hi[zm] - 0.05)):
                        k_b = "pre_open_ramp"
                    elif occ_m.any() and bool(np.any(Tf[occ_m] > Hi[occ_m] - 0.05)):
                        ex = float(np.max(Tf[occ_m] - Hi[occ_m]))
                        if ex <= 0.0:
                            k_b = "occ_Toff_in_(HOT-0.05,HOT]"
                        elif ex <= 0.05:
                            k_b = "occ_Toff_in_(HOT,HOT+0.05]"
                        elif ex <= 0.15:
                            k_b = "occ_Toff_in_(HOT+0.05,HOT+0.15]"
                        else:
                            k_b = "occ_Toff_gt_HOT+0.15"
                    elif emp_m.any() and bool(np.any(Tf[emp_m] > Hi[emp_m] + 0.15)):
                        k_b = "emp_Toff_gt_HOT+0.15"
                    else:
                        k_b = "ELIGIBLE_PASS"
                        ka_qs_vals.append(ka_pen)
                        eg_saved_vals.append(eg_saved)
                    blk[k_b] = blk.get(k_b, 0) + 1
                else:
                    emp_m = zm & (c.n <= 0.5) & ((W_lo > 0.0) | (Wq_lo > 0.0))
                    if not (7.0 <= hr < 20.0):
                        k_b = "outside_07_20"
                    elif toa >= T_mean_h - 0.5:
                        k_b = "tout_ge_tzone_m05"
                    elif rh_h <= 1.0:
                        k_b = "reheat_le_1W"
                    elif q_net_h <= 10.0:
                        k_b = "q_ahu_le_0"
                    elif occ_m.any() and bool(np.any(Tf[occ_m] < Lo[occ_m] + 0.05)):
                        df = float(np.max(Lo[occ_m] - Tf[occ_m]))
                        if df <= 0.0:
                            k_b = "occ_Toff_in_[COLD,COLD+0.05)"
                        elif df <= 0.05:
                            k_b = "occ_Toff_in_[COLD-0.05,COLD)"
                        else:
                            k_b = "occ_Toff_lt_COLD-0.05"
                    elif emp_m.any() and bool(np.any(Tf[emp_m] < Lo[emp_m] - 0.15)):
                        k_b = "emp_Toff_lt_COLD-0.15"
                    else:
                        k_b = "ELIGIBLE_PASS"
                        ka_qs_vals.append(ka_pen)
                        eg_saved_vals.append(eg_saved)
                    blk[k_b] = blk.get(k_b, 0) + 1

        obs, _, term, trunc, _ = env.step(act)
        if term or trunc:
            break

    blk_pct = {k: round(100.0 * v / max(n_pl, 1), 2) for k, v in sorted(blk.items(), key=lambda x: -x[1])}
    return {
        "scenario": sc,
        "mode": mode,
        "partload_ahu_steps": n_pl,
        "blockers_pct": blk_pct,
        "blockers_cnt": blk,
        "median_ka_qs2": float(np.median(ka_qs_vals)) if ka_qs_vals else 0.0,
        "median_saved_EG": float(np.median(eg_saved_vals)) if eg_saved_vals else 0.0,
        "wall_s": round(time.perf_counter() - t0, 1),
    }


if __name__ == "__main__":
    tasks = [
        ("building_holdout_0710/singapore_h2", "cool", 864),
        ("building_holdout_0705/atlanta_h2", "cool", 864),
        ("building_holdout_0704/minneapolis_h1", "heat", 864),
    ]
    with concurrent.futures.ProcessPoolExecutor(max_workers=3) as ex:
        res = list(ex.map(_diag_one, tasks))
    for r in res:
        print(json.dumps(r), flush=True)
