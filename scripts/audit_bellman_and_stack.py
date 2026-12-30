#!/usr/bin/env python3
"""Phase 12 (exp-bellman-audit) — 1D Bellman DP Ceiling Audit, MIN_DAMPER Check,
and Closed-Loop Phase 10 Stack / Asymmetric rec_lag Sweep.

Strictly clean and stateless (Memory.enabled=False, MatCache.enabled=False).
Does NOT modify rom_mpc_v5_clean defaults, MatCache, planner.py, notebooks, or stress_gen.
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

import argparse
import concurrent.futures
import json
import re
import sys
import time
from typing import Any

import numpy as np
from scipy.optimize import minimize

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

HOLDOUT_DIR = PROJECT_ROOT / "smart_buildings" / "eval_splits" / "holdout_gen"
RESULTS_PATH = PROJECT_ROOT / "results" / "phase12_bellman_and_stack.json"

ANCHORS = {
    "building_holdout_0704/minneapolis_h1": 0.037620,
    "building_holdout_0710/phoenix_h2": 0.021536,
    "building_holdout_0704/denver_h2": 0.006880,
}

VARIANTS: dict[str, dict[str, Any]] = {
    "stack_p10": {
        "recourse": True,
        "rec_lag": 3.0,
        "rec_beta": 1.0,
        "rec_blend": 0.0,
        "aft_taper": True,
        "aft_start": 16.0,
        "aft_floor": 0.30,
        "wx_hl_days": 5.0,
        "wx_persist_h": 36.0,
        "tw_dp_cap": 16.0,
        "tw_horizon_steps": 16,
    },
    "asym_hi10": {
        "recourse": True,
        "rec_lag": 3.0,
        "rec_lag_hi": 1.0,
        "rec_beta": 1.0,
        "rec_blend": 0.0,
    },
    "asym_hi05": {
        "recourse": True,
        "rec_lag": 3.0,
        "rec_lag_hi": 0.5,
        "rec_beta": 1.0,
        "rec_blend": 0.0,
    },
}


def _init_worker() -> None:
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ[var] = "1"
    os.environ.setdefault("NUMBA_CACHE_DIR", str(_NUMBA_CACHE))
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))
    os.chdir(PROJECT_ROOT)


def _reset_budget_and_memory() -> None:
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


def _zone_num(name: str) -> int:
    m = re.search(r"(\d+)$", str(name))
    return int(m.group(1)) if m else -1


# =============================================================================
# STEP 1 + PARAMETER EXTRACTION FOR STEP 2 (3-day rec_L3 run)
# =============================================================================
def _run_step1_diag(task: tuple[str, int]) -> dict[str, Any]:
    sc, steps = task
    _init_worker()
    _reset_budget_and_memory()
    t0 = time.perf_counter()

    from smart_buildings import evaluate
    from smart_buildings.policies.rom_mpc import RomMpcRecL3Policy
    from smart_buildings.policies.rom_mpc.layers.dispatch import FMAX, RA, TD
    from smart_buildings.policies.rom_mpc.layers.estimator import air_side

    cdir = HOLDOUT_DIR / sc
    env = evaluate.load_hybrid_environment(cdir / "config.gin")
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0

    cap: list[Any] = [None, None]
    orig_cr = env.reward_function.compute_reward

    def _spy(ri: Any) -> Any:
        rr = orig_cr(ri)
        cap[0], cap[1] = ri, rr
        return rr

    env.reward_function.compute_reward = _spy

    obs, _ = env.reset()
    meta = evaluate.create_building_meta_data(env, cdir)
    spec = env.action_spec()
    policy = RomMpcRecL3Policy(meta, spec)
    c = policy.core.main

    rf = env.reward_function
    w_p, w_e, w_c = float(rf.productivity_weight), float(rf.energy_cost_weight), float(rf.carbon_emission_weight)
    w_sum = w_p + w_e + w_c

    nz, na, Z = int(c.nz), int(c.na), c.Z.copy()
    z_nums = [_zone_num(z) for z in c.zones]
    zri_order: list[str] | None = None

    # Accumulators for empty morning zone-steps while AHU ON
    emp_zsteps_on = 0
    forced_min_zsteps = 0
    active_req_zsteps = 0

    air_forced_min_m3 = 0.0
    air_active_req_m3 = 0.0
    air_dam_le105_m3 = 0.0
    air_dam_gt105_m3 = 0.0

    rh_forced_min_wh = 0.0
    rh_active_req_wh = 0.0
    rh_dam_le105_wh = 0.0
    rh_dam_gt105_wh = 0.0

    tot_score_sum = 0.0
    emp_morn_score_est = 0.0

    morn_toas: list[float] = []
    morn_wE: list[float] = []
    morn_wG: list[float] = []
    morn_ts: list[float] = []
    morn_T_emp: list[float] = []

    dt_h = 300.0 / 3600.0
    n_run = 0
    for st in range(steps):
        raw_act = evaluate.get_policy_action(policy, obs)
        act = evaluate.validate_action(raw_act, spec)

        A = c.F.A[-1]
        T_cur = c.F.T[-1] if len(c.F.T) > 0 else np.full(nz, 295.0)
        toa = float(c.F.toa[st])
        wat = float(c.F.wat[st])
        _, ts_z, rh_z = air_side(T_cur, toa, wat, A, Z, na, FMAX)

        on = np.asarray(A["on"], dtype=bool)
        P_h = np.where(on, np.maximum(np.asarray(A["pr"], dtype=np.float64), 200.0), 0.0)
        d_z = np.clip(np.asarray(A["dam"], dtype=np.float64), 0.1, 1.0)
        f_z = np.where(on[Z], np.maximum(d_z * 2.0 * np.sqrt(P_h[Z] / 2000.0), 1e-5), 0.0)

        hr_st = float(c.hour[st])
        is_work_morn = bool(c.work[st]) and (6.0 <= hr_st < 13.0)

        obs, _, term, trunc, _ = env.step(act)
        ri, rr = cap
        n_run = st + 1

        if zri_order is None:
            by_num = {_zone_num(k): k for k in ri.zone_reward_infos.keys()}
            zri_order = [by_num[n] for n in z_nums]

        occ_z = np.array(
            [int(round(float(ri.zone_reward_infos[rid].average_occupancy))) for rid in zri_order],
            dtype=np.int32,
        )

        c_step = (w_p * max(-float(rr.normalized_productivity_regret), 0.0)) / w_sum
        e_step = (w_e * max(float(rr.normalized_energy_cost), 0.0)) / w_sum
        g_step = (w_c * max(float(rr.normalized_carbon_emission), 0.0)) / w_sum
        tot_score_sum += c_step + e_step + g_step

        if is_work_morn:
            morn_toas.append(toa)
            morn_wE.append(float(c.wE[st + 1]))
            morn_wG.append(float(c.wG[st + 1]))
            if on.any():
                morn_ts.append(float(ts_z[on[Z]].mean()))

            emp_on = (occ_z == 0) & on[Z]
            if emp_on.any():
                morn_T_emp.append(float(T_cur[emp_on].mean()))
                emp_zsteps_on += int(emp_on.sum())
                # Forced minimum: damper <= 0.105 AND reheat <= 10 W
                fmin = emp_on & (d_z <= 0.105) & (rh_z <= 10.0)
                areq = emp_on & ((d_z > 0.105) | (rh_z > 10.0))
                forced_min_zsteps += int(fmin.sum())
                active_req_zsteps += int(areq.sum())

                air_forced_min_m3 += float(f_z[fmin].sum()) * 300.0
                air_active_req_m3 += float(f_z[areq].sum()) * 300.0
                rh_forced_min_wh += float(rh_z[fmin].sum()) * dt_h
                rh_active_req_wh += float(rh_z[areq].sum()) * dt_h

                dle = emp_on & (d_z <= 0.105)
                dgt = emp_on & (d_z > 0.105)
                air_dam_le105_m3 += float(f_z[dle].sum()) * 300.0
                air_dam_gt105_m3 += float(f_z[dgt].sum()) * 300.0
                rh_dam_le105_wh += float(rh_z[dle].sum()) * dt_h
                rh_dam_gt105_wh += float(rh_z[dgt].sum()) * dt_h

                # Approximate score spent on empty morning zones
                wE_k = float(c.wE[st + 1])
                wG_k = float(c.wG[st + 1])
                # Chiller cooling + reheat + fan on empty zones
                mix_z = 0.7 * T_cur + 0.3 * toa
                chill_emp_w = float((f_z[emp_on] * RA * np.maximum(mix_z[emp_on] - ts_z[emp_on], 0.0) / 3.5).sum())
                fan_emp_w = float((f_z[emp_on] * P_h[Z[emp_on]] / 0.9 * 1.3).sum())
                rh_emp_w = float(rh_z[emp_on].sum())
                emp_morn_score_est += wG_k * rh_emp_w + wE_k * (chill_emp_w + fan_emp_w)

        if term or trunc:
            break

    # Extract converged median zone RC parameters for Step 2 Bellman DP
    M = c.M
    S_h = float(np.median(np.diag(M.heat)))
    S_c = float(np.median(np.diag(M.air)))
    b_env = float(np.median(M.se @ (M.am * M.lam1)))
    area_med = float(np.median(c.area))
    perz = int(c.perz)

    tot_air_emp = air_forced_min_m3 + air_active_req_m3
    tot_rh_emp = rh_forced_min_wh + rh_active_req_wh
    return {
        "scenario": sc,
        "steps": n_run,
        "wall_s": round(time.perf_counter() - t0, 1),
        "score_3d": float(tot_score_sum / n_run),
        "emp_morn_score_share_pct": float(100.0 * emp_morn_score_est / max(tot_score_sum, 1e-12)),
        "min_damper_split": {
            "emp_zsteps_ahu_on": int(emp_zsteps_on),
            "forced_min_zsteps_pct": float(100.0 * forced_min_zsteps / max(emp_zsteps_on, 1)),
            "active_req_zsteps_pct": float(100.0 * active_req_zsteps / max(emp_zsteps_on, 1)),
            "air_forced_min_pct": float(100.0 * air_forced_min_m3 / max(tot_air_emp, 1e-9)),
            "air_active_req_pct": float(100.0 * air_active_req_m3 / max(tot_air_emp, 1e-9)),
            "air_dam_le105_pct": float(100.0 * air_dam_le105_m3 / max(air_dam_le105_m3 + air_dam_gt105_m3, 1e-9)),
            "air_dam_gt105_pct": float(100.0 * air_dam_gt105_m3 / max(air_dam_le105_m3 + air_dam_gt105_m3, 1e-9)),
            "rh_forced_min_pct": float(100.0 * rh_forced_min_wh / max(tot_rh_emp, 1e-9)),
            "rh_active_req_pct": float(100.0 * rh_active_req_wh / max(tot_rh_emp, 1e-9)),
            "rh_dam_le105_pct": float(100.0 * rh_dam_le105_wh / max(rh_dam_le105_wh + rh_dam_gt105_wh, 1e-9)),
            "rh_dam_gt105_pct": float(100.0 * rh_dam_gt105_wh / max(rh_dam_le105_wh + rh_dam_gt105_wh, 1e-9)),
            "emp_morn_reheat_kwh": float(tot_rh_emp / 1000.0),
        },
        "rc_params": {
            "nz": nz,
            "perz": perz,
            "S_h": S_h,
            "S_c": S_c,
            "b_env": b_env,
            "area_med": area_med,
            "T_out_morn": float(np.mean(morn_toas)) if morn_toas else 285.0,
            "wE_morn": float(np.mean(morn_wE)) if morn_wE else 1e-7,
            "wG_morn": float(np.mean(morn_wG)) if morn_wG else 1e-7,
            "ts_morn": float(np.mean(morn_ts)) if morn_ts else 287.0,
            "T_emp_morn_mean": float(np.mean(morn_T_emp)) if morn_T_emp else 295.0,
        },
    }


# =============================================================================
# STEP 2 — STANDALONE 1D EXACT BELLMAN DP vs 1D rec_L3 SURROGATE
# =============================================================================
def _solve_1d_bellman(rc: dict[str, Any], mode: str, emp_share_pct: float) -> dict[str, Any]:
    """Solve exact 84-step 1D finite-horizon Bellman DP for a single empty zone
    during [06:00, 13:00), and compare apples-to-apples against 1D rec_L3 surrogate.
    """
    from smart_buildings.policies.rom_mpc.layers.controller import COLD, COMFORT, HOT, P_STAY, reheat_limit
    from smart_buildings.policies.rom_mpc.layers.dispatch import COP, FAN, LEAST, RA, TD

    H = 84  # 7 hours * 12 steps/hr [06:00, 13:00)
    nz = int(rc["nz"])
    perz = int(rc["perz"])
    S_h = float(rc["S_h"])
    S_c = float(rc["S_c"])
    b_env = float(rc["b_env"])
    a_rc = 1.0 - b_env
    q_base = 10.0 * float(rc["area_med"])
    T_out = float(rc["T_out_morn"])
    wE = float(rc["wE_morn"])
    wG = float(rc["wG_morn"])
    q = float(P_STAY)
    p_arr = 1.0 - q**perz  # exact first-arrival probability per step for an empty zone

    # Expected other occupants at step t (t=0..83) -> exact comfort penalty rate alpha(t)
    t_idx = np.arange(H + 20, dtype=np.float64)
    E_other = (nz - 1) * perz * (1.0 - q ** (t_idx + 1.0))
    alpha = COMFORT / np.maximum(1.0 + E_other, 1.0)

    G_min = LEAST * RA  # W/K minimum damper flow at 200 Pa
    if mode == "heat":
        T_ref = COLD  # 294.0 K
        S_z = S_h
        ts_sup = 0.7 * COLD + 0.3 * T_out
        qcap = float(reheat_limit(340.0, ts_sup))
        T_grid = np.linspace(COLD - 6.0, COLD + 1.0, 141)  # 0.05 K grid
        T_init = COLD - 1.5  # realistic 06:00 start if allowed to float
    else:
        T_ref = HOT  # 297.0 K
        S_z = S_c
        ts_sup = min(286.0, 0.7 * HOT + 0.3 * T_out)
        qcap = float(2.0 * RA * max(HOT - ts_sup, 2.0))
        T_grid = np.linspace(HOT - 1.0, HOT + 6.0, 141)  # 0.05 K grid
        T_init = HOT + 1.5

    nT = len(T_grid)
    dT = float(T_grid[1] - T_grid[0])

    def step_dynamics(T: np.ndarray | float, u: np.ndarray | float) -> np.ndarray | float:
        return a_rc * T + b_env * T_out + S_z * (q_base + u)

    def u_bounds(T: np.ndarray | float) -> tuple[np.ndarray | float, np.ndarray | float]:
        # Passive heat transfer from MIN_DAMPER = 0.10 at ts_sup
        u_pass = G_min * (ts_sup - T) / (1.0 + G_min * S_z)
        if mode == "heat":
            return u_pass, np.full_like(T, qcap, dtype=np.float64) if np.ndim(T) else qcap
        else:
            return np.full_like(T, -qcap, dtype=np.float64) if np.ndim(T) else -qcap, u_pass

    def step_energy_cost(T: np.ndarray | float, u: np.ndarray | float) -> np.ndarray | float:
        if mode == "heat":
            # Gas reheat lifts supply air ts_sup to deliver net heat u (above passive G_min*(ts_sup-T))
            rh = np.maximum(u + G_min * (T - ts_sup), 0.0)
            # Fan incremental cost for airflow above G_min
            f_req = np.maximum(LEAST, np.maximum(u, 0.0) / (max(TD - COLD, 3.0) * RA))
            fan_w = f_req * 200.0 / FAN * 1.3
            return wG * rh + wE * fan_w
        else:
            # Cooling: airflow f = max(LEAST, -u / (RA * max(T - ts_sup, 0.5)))
            f_req = np.maximum(LEAST, np.maximum(-u, 0.0) / (RA * np.maximum(T - ts_sup, 0.5)))
            mix = 0.7 * T + 0.3 * T_out
            chill_w = f_req * RA * np.maximum(mix - ts_sup, 0.0) / COP
            fan_w = f_req * 200.0 / FAN * 1.3
            return wE * (chill_w + fan_w)

    # Exact post-arrival recourse cost R_arr[t, i] if first arrival occurs at step t with temp T_grid[i]
    # Includes: 3-step lag (passive MIN_DAMPER), then max-rate recovery back to T_ref, then hold at T_ref until H
    LAG_STEPS = 3
    R_arr = np.zeros((H + 1, nT), dtype=np.float64)
    for t in range(H + 1):
        for i, T0 in enumerate(T_grid):
            Tc = float(T0)
            cost = 0.0
            for k in range(t, H):
                tau = k - t
                u_lo, u_hi = u_bounds(Tc)
                if tau < LAG_STEPS:
                    # Unobserved / lag steps: controller still applies passive MIN_DAMPER
                    u_k = u_lo if mode == "heat" else u_hi
                else:
                    # Full-power recovery to T_ref, then hold exactly at T_ref
                    u_need = (T_ref - (a_rc * Tc + b_env * T_out + S_z * q_base)) / S_z
                    u_k = float(np.clip(u_need, u_lo, u_hi))
                cost += float(step_energy_cost(Tc, u_k))
                Tc = float(step_dynamics(Tc, u_k))
                viol = max(0.0, COLD - Tc) if mode == "heat" else max(0.0, Tc - HOT)
                cost += float(alpha[k]) * viol
            R_arr[t, i] = cost

    # Discretize action fraction f in [0, 1] -> u = u_lo + f * (u_hi - u_lo)
    nU = 61
    u_frac = np.linspace(0.0, 1.0, nU)

    V = np.zeros((H + 1, nT), dtype=np.float64)
    pol_u = np.zeros((H, nT), dtype=np.float64)

    for t in range(H - 1, -1, -1):
        u_lo, u_hi = u_bounds(T_grid)  # (nT,)
        U_mat = u_lo[:, None] + (u_hi - u_lo)[:, None] * u_frac[None, :]  # (nT, nU)
        T_mat = T_grid[:, None]
        C_mat = step_energy_cost(T_mat, U_mat)
        Tn_mat = np.clip(step_dynamics(T_mat, U_mat), T_grid[0], T_grid[-1])

        # Linear interpolation of V[t+1] and R_arr[t+1] on T_grid
        pos = (Tn_mat - T_grid[0]) / dT
        idx0 = np.clip(np.floor(pos).astype(np.int64), 0, nT - 2)
        w1 = pos - idx0
        V_next = (1.0 - w1) * V[t + 1, idx0] + w1 * V[t + 1, idx0 + 1]
        R_next = (1.0 - w1) * R_arr[t + 1, idx0] + w1 * R_arr[t + 1, idx0 + 1]

        Q_mat = C_mat + p_arr * R_next + (1.0 - p_arr) * V_next
        best_u_idx = np.argmin(Q_mat, axis=1)
        V[t] = Q_mat[np.arange(nT), best_u_idx]
        pol_u[t] = U_mat[np.arange(nT), best_u_idx]

    # Forward-simulate optimal Bellman trajectory (conditional on staying empty) from optimal 06:00 start
    # Also allow choosing optimal T(06:00) (since pre-start 00:00-06:00 can position T(06:00))
    # For fair comparison, start both Bellman and rec_L3 from the same pre-start-optimal T0 = COLD (heat) / HOT (cool)
    # AND also report from floating T0 (start at V[0].argmin())
    def eval_exact_bellman_cost(T0: float, u_seq: np.ndarray) -> tuple[float, np.ndarray]:
        Tc = float(T0)
        traj = np.zeros(H + 1, dtype=np.float64)
        traj[0] = Tc
        surv = 1.0
        tot_cost = 0.0
        for t in range(H):
            u_lo, u_hi = u_bounds(Tc)
            u_k = float(np.clip(u_seq[t], u_lo, u_hi))
            tot_cost += surv * float(step_energy_cost(Tc, u_k))
            Tc = float(step_dynamics(Tc, u_k))
            traj[t + 1] = Tc
            # Interpolate R_arr[t+1, Tc]
            pos = np.clip((Tc - T_grid[0]) / dT, 0.0, nT - 1.0001)
            i0 = int(np.floor(pos))
            w1 = pos - i0
            r_val = (1.0 - w1) * R_arr[t + 1, i0] + w1 * R_arr[t + 1, i0 + 1]
            tot_cost += surv * p_arr * r_val
            surv *= (1.0 - p_arr)
        return tot_cost, traj

    # Optimal Bellman rollout starting from T_start = T_ref (or free T0)
    T_start = T_ref
    Tc = float(T_start)
    u_bell = np.zeros(H, dtype=np.float64)
    for t in range(H):
        pos = np.clip((Tc - T_grid[0]) / dT, 0.0, nT - 1.0001)
        i0 = int(np.floor(pos))
        w1 = pos - i0
        u_bell[t] = (1.0 - w1) * pol_u[t, i0] + w1 * pol_u[t, i0 + 1]
        Tc = float(step_dynamics(Tc, u_bell[t]))
    cost_bell, traj_bell = eval_exact_bellman_cost(T_start, u_bell)

    # Now optimize the exact same 1D trajectory under rec_L3's quadratic surrogate objective (L=3, beta=1)
    # Using exact controller.py:band_recourse() formulas!
    lam_t = (q ** (np.arange(H) * perz)) * (1.0 - q**perz)
    c_e = (wG / S_h) if mode == "heat" else (wE / (COP * S_c))
    L_lag = 3.0
    beta = 1.0
    w_lin = lam_t * (alpha[:H] * L_lag + beta * c_e)
    r_max = max(S_h * qcap, 0.15) if mode == "heat" else max(S_c * qcap, 0.15)
    w_q = lam_t * alpha[:H] / r_max

    def rec_l3_surrogate_obj(u_frac_seq: np.ndarray) -> float:
        Tc = float(T_start)
        obj = 0.0
        for t in range(H):
            u_lo, u_hi = u_bounds(Tc)
            u_k = float(u_lo + u_frac_seq[t] * (u_hi - u_lo))
            obj += float(step_energy_cost(Tc, u_k))
            Tc = float(step_dynamics(Tc, u_k))
            delta = max(0.0, COLD - Tc) if mode == "heat" else max(0.0, Tc - HOT)
            obj += float(w_lin[t]) * delta + 0.5 * float(w_q[t]) * (delta**2)
        return obj

    res = minimize(
        rec_l3_surrogate_obj,
        x0=np.full(H, 0.2 if mode == "heat" else 0.8),
        method="L-BFGS-B",
        bounds=[(0.0, 1.0)] * H,
        options={"maxiter": 400, "ftol": 1e-12},
    )
    # Convert optimal surrogate u_frac_seq -> actual u_seq
    Tc = float(T_start)
    u_rec = np.zeros(H, dtype=np.float64)
    for t in range(H):
        u_lo, u_hi = u_bounds(Tc)
        u_rec[t] = float(u_lo + res.x[t] * (u_hi - u_lo))
        Tc = float(step_dynamics(Tc, u_rec[t]))
    cost_rec, traj_rec = eval_exact_bellman_cost(T_start, u_rec)

    # Also evaluate "hold T_ref strictly" (v5_clean upper reference)
    Tc = float(T_start)
    u_hold = np.zeros(H, dtype=np.float64)
    for t in range(H):
        u_lo, u_hi = u_bounds(Tc)
        u_need = (T_ref - (a_rc * Tc + b_env * T_out + S_z * q_base)) / S_z
        u_hold[t] = float(np.clip(u_need, u_lo, u_hi))
        Tc = float(step_dynamics(Tc, u_hold[t]))
    cost_hold, _ = eval_exact_bellman_cost(T_start, u_hold)

    sub_gap_pct = 100.0 * (cost_bell - cost_rec) / max(cost_rec, 1e-12)
    # Scale subproblem % gap to total building score using empirical empty-morning score share
    scaled_total_pct = sub_gap_pct * (emp_share_pct / 100.0)
    # Also check optimal free-start T(06:00)
    best_i0 = int(np.argmin(V[0]))
    T0_opt_bell = float(T_grid[best_i0])

    sample_idx = {"06:00": 0, "08:00": 24, "10:00": 48, "12:00": 72}
    return {
        "mode": mode,
        "T_ref": T_ref,
        "T_out_morn": round(T_out, 2),
        "T0_opt_bellman_free": round(T0_opt_bell, 2),
        "cost_hold_ref": float(cost_hold),
        "cost_rec_L3_exact": float(cost_rec),
        "cost_bellman_exact": float(cost_bell),
        "bellman_vs_hold_sub_pct": round(100.0 * (cost_bell - cost_hold) / max(cost_hold, 1e-12), 3),
        "bellman_vs_recL3_sub_pct": round(sub_gap_pct, 3),
        "bellman_vs_recL3_total_scaled_pct": round(scaled_total_pct, 4),
        "T_bellman": {k: round(float(traj_bell[idx]), 2) for k, idx in sample_idx.items()},
        "T_rec_L3": {k: round(float(traj_rec[idx]), 2) for k, idx in sample_idx.items()},
    }


# =============================================================================
# STEP 3 — CLOSED-LOOP SWEEP (7 days = 2,016 steps)
# =============================================================================
def _run_closed_loop(task: tuple[str, str, dict[str, Any], int]) -> dict[str, Any]:
    var_name, sc, cfg_overrides, steps = task
    _init_worker()
    _reset_budget_and_memory()
    t0 = time.perf_counter()

    from smart_buildings import evaluate
    from smart_buildings.policies.rom_mpc.layers.guard import Guarded
    from smart_buildings.policies.rom_mpc.layers.memory import MatCache, Memory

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
    core = Guarded(meta, spec, cfg=cfg_overrides)

    assert Memory.enabled is False and MatCache.enabled is False

    rf = env.reward_function
    w_p, w_e, w_c = float(rf.productivity_weight), float(rf.energy_cost_weight), float(rf.carbon_emission_weight)
    w_sum = w_p + w_e + w_c

    c_sum = e_sum = g_sum = 0.0
    nan_cnt = oob_cnt = 0
    pol_ms_all: list[float] = []
    n_run = 0

    for _ in range(steps):
        tp0 = time.perf_counter()
        raw_act = core.get_action(obs)
        pol_ms_all.append((time.perf_counter() - tp0) * 1000.0)

        act = evaluate.validate_action(raw_act, spec)
        ca, da = act["continuous_action"], act["discrete_action"]
        if not (np.all(np.isfinite(ca)) and np.all(np.isfinite(da))):
            nan_cnt += 1
        if bool(np.any(np.abs(ca) > 1.0 + 1e-6) or not np.all(np.isin(da, (0, 1)))):
            oob_cnt += 1

        obs, _, term, trunc, _ = env.step(act)
        rr = cap[0]
        n_run += 1

        c_sum += (w_p * max(-float(rr.normalized_productivity_regret), 0.0)) / w_sum
        e_sum += (w_e * max(float(rr.normalized_energy_cost), 0.0)) / w_sum
        g_sum += (w_c * max(float(rr.normalized_carbon_emission), 0.0)) / w_sum

        if term or trunc:
            break

    score = (c_sum + e_sum + g_sum) / n_run
    anchor = ANCHORS.get(sc)
    pct_vs_anchor = (100.0 * (score - anchor) / anchor) if anchor else None
    return {
        "variant": var_name,
        "scenario": sc,
        "steps": n_run,
        "score": float(score),
        "C": float(c_sum / n_run),
        "E": float(e_sum / n_run),
        "G": float(g_sum / n_run),
        "pct_vs_recL3": round(pct_vs_anchor, 4) if pct_vs_anchor is not None else None,
        "pol_ms": round(float(np.mean(pol_ms_all)), 2),
        "wall_s": round(time.perf_counter() - t0, 1),
        "fail": int(core.fail),
        "nan": int(nan_cnt),
        "oob": int(oob_cnt),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--diag-steps", type=int, default=864, help="Step 1 diag steps (864 = 3 days)")
    ap.add_argument("--sweep-steps", type=int, default=2016, help="Step 3 sweep steps (2016 = 7 days)")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    t_all = time.perf_counter()
    diag_scenarios = [
        ("building_holdout_0704/minneapolis_h1", "heat"),
        ("building_holdout_0710/phoenix_h2", "cool"),
    ]

    # --- STEP 1: 3-day MIN_DAMPER & RC parameter extraction ---
    print(f"=== STEP 1: 3-day MIN_DAMPER diagnostic ({args.diag_steps} steps, 2 workers) ===", flush=True)
    step1_res: dict[str, Any] = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=2) as ex:
        futs = {ex.submit(_run_step1_diag, (sc, args.diag_steps)): sc for sc, _ in diag_scenarios}
        for fut in concurrent.futures.as_completed(futs):
            sc = futs[fut]
            r = fut.result()
            step1_res[sc] = r
            md = r["min_damper_split"]
            print(
                f"  {sc}: emp_zsteps_on={md['emp_zsteps_ahu_on']} | "
                f"forced_min={md['forced_min_zsteps_pct']:.1f}% zsteps / {md['air_forced_min_pct']:.1f}% air / {md['rh_forced_min_pct']:.1f}% rh | "
                f"active_req={md['active_req_zsteps_pct']:.1f}% zsteps / {md['air_active_req_pct']:.1f}% air / {md['rh_active_req_pct']:.1f}% rh | "
                f"dam<=0.105 air={md['air_dam_le105_pct']:.1f}% | emp_morn_score_share={r['emp_morn_score_share_pct']:.2f}% ({r['wall_s']}s)",
                flush=True,
            )

    # --- STEP 2: 1D Exact Bellman DP vs 1D rec_L3 Surrogate ---
    print("\n=== STEP 2: 1D Exact Bellman DP vs 1D rec_L3 Surrogate ===", flush=True)
    step2_res: dict[str, Any] = {}
    for sc, mode in diag_scenarios:
        r1 = step1_res[sc]
        b = _solve_1d_bellman(r1["rc_params"], mode, r1["emp_morn_score_share_pct"])
        step2_res[sc] = b
        print(
            f"  {sc} ({mode}): T_bellman={b['T_bellman']} vs T_rec_L3={b['T_rec_L3']} | "
            f"Bellman vs rec_L3: subproblem={b['bellman_vs_recL3_sub_pct']:+.3f}%, "
            f"scaled_total={b['bellman_vs_recL3_total_scaled_pct']:+.4f}% (vs hold={b['bellman_vs_hold_sub_pct']:+.3f}%)",
            flush=True,
        )

    # --- STEP 3: Closed-Loop 7-day Sweep (3 variants x 2 scenarios, 4 workers) ---
    print(f"\n=== STEP 3: Closed-Loop Sweep ({args.sweep_steps} steps, workers={args.workers}) ===", flush=True)
    tasks = []
    for sc in ("building_holdout_0704/minneapolis_h1", "building_holdout_0710/phoenix_h2"):
        for vname, cfg in VARIANTS.items():
            tasks.append((vname, sc, cfg, args.sweep_steps))

    step3_res: dict[str, dict[str, Any]] = {v: {} for v in VARIANTS}
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(_run_closed_loop, t): (t[0], t[1]) for t in tasks}
        for fut in concurrent.futures.as_completed(futs):
            vname, sc = futs[fut]
            r = fut.result()
            step3_res[vname][sc] = r
            print(
                f"  DONE {vname:10s} | {sc}: score={r['score']:.5f} ({r['pct_vs_recL3']:+.3f}%) "
                f"C={r['C']:.5f} E={r['E']:.5f} G={r['G']:.5f} pol_ms={r['pol_ms']} fail/nan/oob={r['fail']}/{r['nan']}/{r['oob']} ({r['wall_s']}s)",
                flush=True,
            )

    # Compute weighted mean vs rec_L3 anchor (0.037620 + 0.021536 = 0.059156)
    anchor_sum = ANCHORS["building_holdout_0704/minneapolis_h1"] + ANCHORS["building_holdout_0710/phoenix_h2"]
    summary_step3: dict[str, Any] = {}
    for vname in VARIANTS:
        rm = step3_res[vname]["building_holdout_0704/minneapolis_h1"]
        rp = step3_res[vname]["building_holdout_0710/phoenix_h2"]
        w_sum = rm["score"] + rp["score"]
        w_pct = 100.0 * (w_sum - anchor_sum) / anchor_sum
        summary_step3[vname] = {
            "minneapolis_h1": rm,
            "phoenix_h2": rp,
            "weighted_sum": float(w_sum),
            "weighted_pct_vs_recL3": round(w_pct, 4),
        }

    # Conditional Denver check if stack_p10 improves weighted % by <= -0.05%
    denver_res = None
    if summary_step3["stack_p10"]["weighted_pct_vs_recL3"] <= -0.05:
        print("\n=== STEP 3b: stack_p10 cleared -0.05% -> running 0704/denver_h2 ===", flush=True)
        denver_res = _run_closed_loop(
            ("stack_p10", "building_holdout_0704/denver_h2", VARIANTS["stack_p10"], args.sweep_steps)
        )
        print(
            f"  DONE stack_p10 | building_holdout_0704/denver_h2: score={denver_res['score']:.5f} "
            f"({denver_res['pct_vs_recL3']:+.3f}% vs rec_L3_b3) C={denver_res['C']:.5f}",
            flush=True,
        )

    out = {
        "total_wall_s": round(time.perf_counter() - t_all, 1),
        "anchors": ANCHORS,
        "step1_min_damper": step1_res,
        "step2_bellman_dp": step2_res,
        "step3_closed_loop": summary_step3,
        "step3_denver_h2": denver_res,
    }
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(out, indent=2))
    print(f"\nSaved {RESULTS_PATH} in {out['total_wall_s']}s", flush=True)

    print("\n--- STEP 3 SUMMARY ---")
    for vname, s in summary_step3.items():
        rm, rp = s["minneapolis_h1"], s["phoenix_h2"]
        print(
            f"  {vname:10s} | Minn={rm['score']:.5f} ({rm['pct_vs_recL3']:+.3f}%) | "
            f"Phx={rp['score']:.5f} ({rp['pct_vs_recL3']:+.3f}%) | "
            f"Weighted={s['weighted_pct_vs_recL3']:+.3f}%"
        )


if __name__ == "__main__":
    main()
