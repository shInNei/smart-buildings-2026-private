#!/usr/bin/env python3
"""Phase 20 Step 1: Fast 3-day mu*Q & hpwm forensics (2 parallel workers).
  - phoenix_h2 (cpwm_63_m05): on cpwm-suppressed AHU steps, decompose best vs off into saved_EG, 0.5*ka*qs^2, and -mu*Q.
  - minneapolis_h1 (hpwm_63_m05): inspect hpwm-suppressed steps (hours, T_out, T_off-COLD) and outside_07_20 part-load hours.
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


def _run_diag(task: tuple[str, str, int]) -> dict[str, Any]:
    sc, mode, steps = task
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ[var] = "1"
    os.environ.setdefault("NUMBA_CACHE_DIR", str(_NUMBA_CACHE))
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))
    os.chdir(PROJECT_ROOT)

    from smart_buildings import evaluate
    from smart_buildings.policies.rom_mpc.layers.dispatch import COP, FAN, FMAX, RA, dispatch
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

    cfg = (
        {**BASE_RECL3, "cpwm": True, "cpwm_fm_lo": 0.632, "cpwm_margin_k": 0.05, "cpwm_emp_tol_k": 0.15}
        if mode == "cool"
        else {**BASE_RECL3, "cpwm": True, "cpwm_fm_lo": 0.632, "cpwm_margin_k": 0.05, "cpwm_emp_tol_k": 0.15, "hpwm": True, "hpwm_fm_lo": 0.632, "hpwm_margin_k": 0.05, "hpwm_emp_tol_k": 0.15}
    )

    t0 = time.perf_counter()
    cdir = HOLDOUT_DIR / sc
    env = evaluate.load_hybrid_environment(cdir / "config.gin")
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0
    obs, _ = env.reset()
    meta = evaluate.create_building_meta_data(env, cdir)
    spec = env.action_spec()
    core = Guarded(meta, spec, cfg=cfg)

    # Phoenix mu*Q lists
    eg_list, ka_list, mu_q_list, best_list, off_list = [], [], [], [], []
    mu_driver_cnt = ka_driver_cnt = 0
    # Minneapolis hpwm lists
    hpwm_events = []
    out_07_20_hrs = {"00-05.5": 0, "05.5-07": 0, "20-24": 0}

    for st in range(steps):
        raw_act = core.get_action(obs)
        act = evaluate.validate_action(raw_act, spec)
        c = core.main
        if c is not None and getattr(c, "E", None) is not None and len(c.F.A) > 0:
            hr = float(c.hour[st])
            toa = float(c.F.toa[st])
            wat = float(c.F.wat[st])
            T_cur = c.F.T[-1] if len(c.F.T) > 0 else np.full(c.nz, 295.0)
            wE_k, wG_k = float(c.wE[st + 1]), float(c.wG[st + 1])

            if mode == "cool" and int(getattr(c.E, "last_cpwm_sup", 0)) > 0:
                # Re-run dispatch() without cpwm on this step to inspect exact best, off, saved_EG, 0.5*ka*qs^2, -mu*Q
                M = c.M
                Tf = M.free(c.F.x, toa, c.gains([st])[0])
                (Lo_s,), (Hi_s,), (W_lo,), (W_hi,), (Wq_lo,), (Wq_hi,) = c.band_recourse([st + 1])
                Lo = np.full(c.nz, float(Lo_s)) + c.cfg["margin"] - np.minimum(c.bias, 0)
                Hi = np.full(c.nz, float(Hi_s)) - c.cfg["margin"] - np.maximum(c.bias, 0)
                d_lo = np.maximum(0.0, Lo - T_cur)
                d_hi = np.maximum(0.0, T_cur - Hi)
                W = np.minimum(np.where(d_lo >= d_hi, W_lo + Wq_lo * d_lo, W_hi + Wq_hi * d_hi), 0.12)
                if c.plan is not None:
                    Q_blk, t_blk, m_blk, own_blk, _ = c.plan
                    jb = max(0, min(int(np.searchsorted(t_blk, st + 1)) - 1, len(Q_blk) - 1))
                    qs = Q_blk[jb].astype(float)
                    mu = (m_blk[jb] - (own_blk[jb] / (t_blk[jb + 1] - t_blk[jb]) if jb < len(own_blk) else 0)).astype(float)
                else:
                    qs = mu = np.zeros(c.nz)
                ka = wG_k * M.own / c.cfg["theta"]
                lo_q = (Lo - Tf) / M.own
                hi_q = np.maximum(lo_q, (Hi - Tf) / M.own)
                on = np.zeros(M.na, bool)
                sat = np.full(M.na, 298.0)
                pr = np.full(M.na, 200.0)
                rec = np.full(M.na, 0.7)
                G, R, Q, K = np.zeros((4, M.nz))
                site = (toa, toa, wE_k, wG_k, wat)
                cc = np.ascontiguousarray
                dispatch((cc(Tf), M.own, lo_q, hi_q, W * M.own, mu, qs, ka), site, cc(T_cur), M.members, M.ptr, on, sat, pr, rec, G, R, Q, K, ka)
                A_final = c.F.A[-1]
                on_final = np.asarray(A_final["on"], dtype=bool)
                for h in range(M.na):
                    if on[h] and not on_final[h]:
                        zm = M.zahu == h
                        air = float(G[zm].sum())
                        if air <= 1e-9:
                            continue
                        Tr = float((G[zm] * T_cur[zm]).sum() / air)
                        mix = rec[h] * Tr + (1.0 - rec[h]) * toa
                        eg = wE_k * ((air / RA) * pr[h] / FAN * (2.0 - rec[h]) + air * max(mix - sat[h], 0.0) / COP) + wG_k * float(R[zm].sum())
                        ka_off_val = float(0.5 * np.sum(ka[zm] * (qs[zm] ** 2)))
                        ka_on_val = float(0.5 * np.sum(ka[zm] * ((Q[zm] - qs[zm]) ** 2)))
                        mu_q_val = float(np.sum(-mu[zm] * Q[zm]))  # negative when rewarding Q
                        off_val = ka_off_val + float(np.sum(W[zm] * M.own[zm] * np.maximum(0.0, np.maximum(lo_q[zm], -hi_q[zm]))))
                        best_val = eg + ka_on_val + mu_q_val + float(np.sum(W[zm] * M.own[zm] * np.maximum(0.0, np.maximum(lo_q[zm] - Q[zm], Q[zm] - hi_q[zm]))))
                        eg_list.append(eg)
                        ka_list.append(ka_off_val)
                        mu_q_list.append(mu_q_val)
                        best_list.append(best_val)
                        off_list.append(off_val)
                        # Compare magnitude of -mu*Q gain vs (ka_off - ka_on) tracking gain
                        if (-mu_q_val) > (ka_off_val - ka_on_val):
                            mu_driver_cnt += 1
                        else:
                            ka_driver_cnt += 1

            elif mode == "heat":
                A = c.F.A[-1]
                on = np.asarray(A["on"], dtype=bool)
                G_z, _, _ = air_side(T_cur, toa, wat, A, c.Z, c.na, FMAX)
                if not (7.0 <= hr < 20.0):
                    for h in range(c.na):
                        if on[h] and 0.0 < float(G_z[c.Z == h].max()) / RA < 0.6325:
                            if hr < 5.5:
                                out_07_20_hrs["00-05.5"] += 1
                            elif hr < 7.0:
                                out_07_20_hrs["05.5-07"] += 1
                            else:
                                out_07_20_hrs["20-24"] += 1
                if int(getattr(c.E, "last_hpwm_sup", 0)) > 0:
                    Tf = c.M.free(c.F.x, toa, c.gains([st])[0])
                    hpwm_events.append({"step": st, "hr": round(hr, 2), "T_out": round(toa, 1), "min_Toff_m_COLD": round(float((Tf - 294.0).min()), 2)})

        obs, _, term, trunc, _ = env.step(act)
        if term or trunc:
            break

    if mode == "cool":
        n_sup = len(eg_list)
        return {
            "scenario": sc,
            "n_suppressed_inspected": n_sup,
            "median_best": round(float(np.median(best_list)), 6) if n_sup else 0.0,
            "median_off": round(float(np.median(off_list)), 6) if n_sup else 0.0,
            "median_saved_EG": round(float(np.median(eg_list)), 6) if n_sup else 0.0,
            "median_ka_qs2": round(float(np.median(ka_list)), 6) if n_sup else 0.0,
            "median_neg_mu_Q": round(float(np.median(mu_q_list)), 6) if n_sup else 0.0,
            "mu_driver_pct": round(100.0 * mu_driver_cnt / max(n_sup, 1), 1),
            "ka_driver_pct": round(100.0 * ka_driver_cnt / max(n_sup, 1), 1),
            "wall_s": round(time.perf_counter() - t0, 1),
        }
    return {
        "scenario": sc,
        "hpwm_suppressed_events_3d": len(hpwm_events),
        "hpwm_sample_events": hpwm_events[:10],
        "outside_07_20_partload_by_hour": out_07_20_hrs,
        "wall_s": round(time.perf_counter() - t0, 1),
    }


if __name__ == "__main__":
    tasks = [
        ("building_holdout_0710/phoenix_h2", "cool", 864),
        ("building_holdout_0704/minneapolis_h1", "heat", 864),
    ]
    with concurrent.futures.ProcessPoolExecutor(max_workers=2) as ex:
        res = list(ex.map(_run_diag, tasks))
    for r in res:
        print(json.dumps(r), flush=True)
