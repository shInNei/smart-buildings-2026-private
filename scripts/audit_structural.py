#!/usr/bin/env python3
"""Phase 11 (exp-struct-audit) — Read-Only Structural Audit:
  Check 1: Per-Zone Occupancy Heterogeneity (within-episode Beta-Binomial potential)
  Check 2: Multi-Hour Open-Loop ROM Forecast Error (1h / 6h / 12h / 24h)
  Check 3: Simultaneous Heating & Cooling (Reheat), G Definition, & Planner-vs-Dispatch Mismatch

Strictly read-only diagnostic script. Does NOT modify any policy code, defaults, or notebooks.
Runs RomMpcRecL3Policy (Memory.enabled=False, MatCache.enabled=False) on 14-day (4,032-step)
episodes of building_holdout_0704/minneapolis_h1 and building_holdout_0710/phoenix_h2 in parallel.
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

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

HOLDOUT_DIR = PROJECT_ROOT / "smart_buildings" / "eval_splits" / "holdout_gen"
RESULTS_PATH = PROJECT_ROOT / "results" / "phase11_structural_audit.json"


def _init_worker() -> None:
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ[var] = "1"
    os.environ.setdefault("NUMBA_CACHE_DIR", str(_NUMBA_CACHE))
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))
    os.chdir(PROJECT_ROOT)


def _zone_num(name: str) -> int:
    m = re.search(r"(\d+)$", str(name))
    return int(m.group(1)) if m else -1


def _plan_flow(q: np.ndarray, T: np.ndarray, ts: np.ndarray, RA: float, TD: float) -> np.ndarray:
    """Mirror planner.py:flow() for a vector of zones."""
    out = np.zeros_like(q, dtype=np.float64)
    neg = q < 0.0
    if neg.any():
        d = np.maximum(T[neg] - ts[neg], 0.5)
        out[neg] = -q[neg] / (d * RA)
    pos = ~neg
    if pos.any():
        l = np.maximum(TD - T[pos], 3.0)
        out[pos] = q[pos] / (l * RA)
    return out


def _run_scenario(task: tuple[str, int]) -> dict[str, Any]:
    sc, steps = task
    _init_worker()
    t0 = time.perf_counter()

    from smart_buildings import evaluate
    from smart_buildings.policies.rom_mpc import RomMpcRecL3Policy
    from smart_buildings.policies.rom_mpc.layers.dispatch import COP, FAN, FMAX, LEAST, RA, TD
    from smart_buildings.policies.rom_mpc.layers.estimator import PERSON, air_side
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
    c = policy.core.main  # Controller instance

    assert Memory.enabled is False, "Memory.enabled must be False"
    assert MatCache.enabled is False, "MatCache.enabled must be False"

    rf = env.reward_function
    w_p = float(rf.productivity_weight)
    w_e = float(rf.energy_cost_weight)
    w_c = float(rf.carbon_emission_weight)
    w_sum = w_p + w_e + w_c

    nz = int(c.nz)
    na = int(c.na)
    Z = c.Z.copy()
    z_nums = [_zone_num(z) for z in c.zones]
    ahu_zone_counts = np.bincount(Z, minlength=na)

    # Pre-allocate per-step arrays for Check 1
    occ_gt = np.zeros((steps, nz), dtype=np.int32)
    day_idx = np.zeros(steps, dtype=np.int32)
    hour_arr = np.zeros(steps, dtype=np.float64)
    w_pos_morn = np.zeros((steps, nz), dtype=bool)
    reheat_w = np.zeros((steps, nz), dtype=np.float64)
    airflow_m3s = np.zeros((steps, nz), dtype=np.float64)

    # Check 2: causal ROM snapshots every 6h aligned to clock hours 00, 06, 12, 18 from Day 2 onward
    rom_snaps: list[tuple[int, np.ndarray, dict[str, np.ndarray], float]] = []

    # Check 3 accumulators
    c_sum = e_sum = g_sum = 0.0
    elec_usd_sum = gas_usd_sum = carbon_kg_sum = 0.0
    elec_kwh_sum = gas_kwh_sum = 0.0
    total_reheat_wh = 0.0
    total_chiller_th_wh = 0.0

    ahu_on_steps = 0
    ahu_total_steps = 0
    bucking_ahu_steps = 0
    bucking_reheat_wh = 0.0
    bucking_chiller_th_wh = 0.0
    bucking_min_wh = 0.0

    plan_low_disp_off = 0
    plan_low_disp_on = 0
    plan_high_disp_off = 0
    plan_high_disp_on = 0

    fan_score_sum = 0.0
    min_fan_score_sum = 0.0
    idle_fan_score_sum = 0.0
    idle_oa_score_sum = 0.0

    zri_order: list[str] | None = None
    pol_times: list[float] = []
    n_run = 0
    nan_cnt = oob_cnt = 0

    t_loop0 = time.perf_counter()
    for st in range(steps):
        tp0 = time.perf_counter()
        raw_act = evaluate.get_policy_action(policy, obs)
        pol_times.append((time.perf_counter() - tp0) * 1000.0)

        act = evaluate.validate_action(raw_act, spec)
        ca = act["continuous_action"]
        da = act["discrete_action"]
        if not (np.all(np.isfinite(ca)) and np.all(np.isfinite(da))):
            nan_cnt += 1
        if bool(np.any(np.abs(ca) > 1.0 + 1e-6) or not np.all(np.isin(da, (0, 1)))):
            oob_cnt += 1

        # Record Check 2 causal snapshot when F.kx reaches a 6h clock boundary (00, 06, 12, 18) from Day 2 onward
        kx = int(c.F.kx)
        if kx >= 288 and (kx + int(c.first)) % 72 == 0:
            if not rom_snaps or rom_snaps[-1][0] != kx:
                m_cur = c.F.m
                m_copy = {
                    "lam1": m_cur["lam1"].copy(),
                    "ap": m_cur["ap"].copy(),
                    "uq": m_cur["uq"].copy(),
                    "se": m_cur["se"].copy(),
                    "am": m_cur["am"].copy(),
                }
                rom_snaps.append((kx, c.F.x.copy(), m_copy, float(c.hour[kx])))

        # Clock metadata for step st (before env.step advances)
        hr_st = float(c.hour[st])
        d_st = int((int(c.first) + st) // 288)
        hour_arr[st] = hr_st
        day_idx[st] = d_st

        # Check 1: morning W > 0 flag (for step st+1 which decide() just targeted)
        _, _, w_lo, w_hi, wq_lo, wq_hi = c.band_recourse([st + 1])
        w_pos_morn[st] = (w_lo[0] > 0.0) | (w_hi[0] > 0.0) | (wq_lo[0] > 0.0) | (wq_hi[0] > 0.0)

        # Check 3: exact applied action A_k and air-side breakdown
        A = c.F.A[-1]
        T_cur = c.F.T[-1] if len(c.F.T) > 0 else np.full(nz, 295.0)
        toa = float(c.F.toa[st])
        wat = float(c.F.wat[st])
        G_z, ts_z, rh_z = air_side(T_cur, toa, wat, A, Z, na, FMAX)

        on = np.asarray(A["on"], dtype=bool)
        P_h = np.where(on, np.maximum(np.asarray(A["pr"], dtype=np.float64), 200.0), 0.0)
        r_h = np.clip(np.asarray(A["rec"], dtype=np.float64), 0.0, 0.7)
        d_z = np.clip(np.asarray(A["dam"], dtype=np.float64), 0.1, 1.0)
        f_z = np.where(on[Z], np.maximum(d_z * 2.0 * np.sqrt(P_h[Z] / 2000.0), 1e-5), 0.0)
        fl_h = np.bincount(Z, weights=f_z, minlength=na)
        mix_h = np.where(
            fl_h > 1e-9,
            r_h * np.bincount(Z, weights=f_z * T_cur, minlength=na) / np.maximum(fl_h, 1e-9) + (1.0 - r_h) * toa,
            toa,
        )
        sat_h = np.asarray(A["sat"], dtype=np.float64)
        ts_h = np.where(on, np.minimum(mix_h, sat_h), mix_h)

        reheat_w[st] = rh_z
        airflow_m3s[st] = f_z

        dt_h = 300.0 / 3600.0  # 1/12 h
        total_reheat_wh += float(rh_z.sum()) * dt_h

        wE_k = float(c.wE[st + 1])
        wG_k = float(c.wG[st + 1])

        # Planner block-0 max zone flow per AHU
        Fm_plan = None
        if c.plan is not None:
            Q_blk, t_blk, _, _, _ = c.plan
            j_blk = int(np.searchsorted(t_blk, st + 1)) - 1
            j_blk = max(0, min(j_blk, len(Q_blk) - 1))
            q0 = Q_blk[j_blk].astype(np.float64)
            ts_ref = np.where(on[Z], ts_h[Z], np.minimum(0.7 * T_cur + 0.3 * toa, 286.0))
            f_plan = _plan_flow(q0, T_cur, ts_ref, RA, TD)
            Fm_plan = np.zeros(na, dtype=np.float64)
            np.maximum.at(Fm_plan, Z, f_plan)

        for h in range(na):
            ahu_total_steps += 1
            if Fm_plan is not None:
                if Fm_plan[h] < 0.1:
                    if on[h]:
                        plan_low_disp_on += 1
                    else:
                        plan_low_disp_off += 1
                else:
                    if on[h]:
                        plan_high_disp_on += 1
                    else:
                        plan_high_disp_off += 1

            if on[h]:
                ahu_on_steps += 1
                chiller_th_w = fl_h[h] * RA * max(mix_h[h] - ts_h[h], 0.0)
                total_chiller_th_wh += chiller_th_w * dt_h

                z_mask = Z == h
                rh_h = float(rh_z[z_mask].sum())
                if (ts_h[h] < mix_h[h] - 0.5) and bool(np.any(rh_z[z_mask] > 10.0)):
                    bucking_ahu_steps += 1
                    bucking_reheat_wh += rh_h * dt_h
                    bucking_chiller_th_wh += chiller_th_w * dt_h
                    bucking_min_wh += min(rh_h, chiller_th_w) * dt_h

                # Fan & min-fan score contributions (exact same units as controller/dispatch objective)
                fan_w = fl_h[h] * P_h[h] / FAN * (2.0 - r_h[h])
                min_fan_w = (ahu_zone_counts[h] * LEAST) * 200.0 / FAN * (2.0 - r_h[h])
                fan_score_sum += wE_k * fan_w
                min_fan_score_sum += wE_k * min_fan_w

                # Idle zones on this ON AHU: damper at minimum (<=0.105) and no active reheat (<10 W)
                idle_mask = z_mask & (d_z <= 0.105) & (rh_z < 10.0)
                if idle_mask.any():
                    f_idle = float(f_z[idle_mask].sum())
                    idle_fan_score_sum += wE_k * (f_idle * P_h[h] / FAN * (2.0 - r_h[h]))
                    # Chiller work on idle airflow + 30% OA thermal load
                    idle_chill_w = f_idle * RA * max(mix_h[h] - ts_h[h], 0.0) / COP
                    idle_oa_reheat_w = float(rh_z[z_mask & (d_z <= 0.105)].sum())
                    idle_oa_score_sum += wE_k * idle_chill_w + wG_k * idle_oa_reheat_w

        # Step simulator
        obs, _, term, trunc, _ = env.step(act)
        ri, rr = cap
        n_run = st + 1

        if zri_order is None:
            by_num = {_zone_num(k): k for k in ri.zone_reward_infos.keys()}
            zri_order = [by_num[n] for n in z_nums]

        occ_gt[st] = np.array(
            [int(round(float(ri.zone_reward_infos[rid].average_occupancy))) for rid in zri_order],
            dtype=np.int32,
        )

        c_step = (w_p * max(-float(rr.normalized_productivity_regret), 0.0)) / w_sum
        e_step = (w_e * max(float(rr.normalized_energy_cost), 0.0)) / w_sum
        g_step = (w_c * max(float(rr.normalized_carbon_emission), 0.0)) / w_sum
        c_sum += c_step
        e_sum += e_step
        g_sum += g_step
        elec_usd_sum += float(rr.electricity_energy_cost)
        gas_usd_sum += float(rr.natural_gas_energy_cost)
        carbon_kg_sum += float(rr.carbon_emitted)

        gas_w_sim = sum(max(float(b.natural_gas_heating_energy_rate), 0.0) for b in ri.boiler_reward_infos.values())
        elec_w_sim = (
            sum(
                max(float(a.blower_electrical_energy_rate), 0.0)
                + max(float(a.air_conditioning_electrical_energy_rate), 0.0)
                for a in ri.air_handler_reward_infos.values()
            )
            + sum(max(float(b.pump_electrical_energy_rate), 0.0) for b in ri.boiler_reward_infos.values())
        )
        gas_kwh_sum += gas_w_sim * dt_h / 1000.0
        elec_kwh_sum += elec_w_sim * dt_h / 1000.0

        if term or trunc:
            break

    loop_s = time.perf_counter() - t_loop0

    # =========================================================================
    # CHECK 1 — Per-Zone Occupancy Heterogeneity
    # =========================================================================
    occ_gt = occ_gt[:n_run]
    day_idx = day_idx[:n_run]
    hour_arr = hour_arr[:n_run]
    w_pos_morn = w_pos_morn[:n_run]
    reheat_w = reheat_w[:n_run]
    airflow_m3s = airflow_m3s[:n_run]

    unique_days = np.unique(day_idx)
    workdays = [int(d) for d in unique_days if int(occ_gt[day_idx == d].sum()) > 0]
    n_workdays = len(workdays)

    occ_day = np.zeros((n_workdays, nz), dtype=bool)
    first_arr = np.full((n_workdays, nz), np.nan, dtype=np.float64)
    for di, d in enumerate(workdays):
        mask_d = day_idx == d
        sub_occ = occ_gt[mask_d]
        sub_hr = hour_arr[mask_d]
        occ_day[di] = sub_occ.max(axis=0) > 0
        for z in range(nz):
            idx_pos = np.flatnonzero((sub_occ[:, z] > 0) & (sub_hr >= 6.0))
            if len(idx_pos) > 0:
                first_arr[di, z] = float(sub_hr[idx_pos[0]])

    days_occ_frac = occ_day.mean(axis=0) if n_workdays > 0 else np.zeros(nz)
    mean_first_arr = np.nanmean(first_arr, axis=0) if n_workdays > 0 else np.full(nz, np.nan)

    # Morning [06:00, 13:00) on workdays
    is_wd_step = np.isin(day_idx, workdays)
    morn_mask = is_wd_step & (hour_arr >= 6.0) & (hour_arr < 13.0)
    morn_empty_wpos = (occ_gt[morn_mask] == 0) & w_pos_morn[morn_mask]
    morning_w_share = morn_empty_wpos.mean(axis=0) if morn_mask.any() else np.zeros(nz)

    dt_h = 300.0 / 3600.0
    morn_empty_reheat_kwh = (reheat_w[morn_mask] * (occ_gt[morn_mask] == 0)).sum(axis=0) * dt_h / 1000.0
    morn_total_reheat_kwh = reheat_w[morn_mask].sum(axis=0) * dt_h / 1000.0
    morn_empty_air_m3 = (airflow_m3s[morn_mask] * (occ_gt[morn_mask] == 0)).sum(axis=0) * 300.0
    morn_total_air_m3 = airflow_m3s[morn_mask].sum(axis=0) * 300.0

    # Day-to-day persistence (consecutive workdays)
    ious: list[float] = []
    pearsons: list[float] = []
    arr_corrs: list[float] = []
    for di in range(n_workdays - 1):
        a = occ_day[di]
        b = occ_day[di + 1]
        union = int(np.logical_or(a, b).sum())
        inter = int(np.logical_and(a, b).sum())
        if union > 0:
            ious.append(inter / union)
        if a.std() > 0 and b.std() > 0:
            pearsons.append(float(np.corrcoef(a.astype(float), b.astype(float))[0, 1]))
        both = np.isfinite(first_arr[di]) & np.isfinite(first_arr[di + 1])
        if both.sum() >= 3 and first_arr[di, both].std() > 0 and first_arr[di + 1, both].std() > 0:
            arr_corrs.append(float(np.corrcoef(first_arr[di, both], first_arr[di + 1, both])[0, 1]))

    # Split-half correlation (first half workdays vs second half workdays)
    split_half_r = None
    if n_workdays >= 4:
        mid = n_workdays // 2
        h1 = occ_day[:mid].mean(axis=0)
        h2 = occ_day[mid:].mean(axis=0)
        if h1.std() > 0 and h2.std() > 0:
            split_half_r = float(np.corrcoef(h1, h2)[0, 1])

    valid_fa = mean_first_arr[np.isfinite(mean_first_arr)]
    check1 = {
        "n_zones": nz,
        "n_workdays": n_workdays,
        "workday_indices": workdays,
        "never_occupied_count": int((days_occ_frac == 0.0).sum()),
        "rarely_occupied_lt30_count": int((days_occ_frac < 0.30).sum()),
        "always_occupied_100_count": int((days_occ_frac >= 0.999).sum()),
        "days_occupied_quantiles": {
            "min": float(np.min(days_occ_frac)),
            "p25": float(np.percentile(days_occ_frac, 25)),
            "median": float(np.median(days_occ_frac)),
            "p75": float(np.percentile(days_occ_frac, 75)),
            "max": float(np.max(days_occ_frac)),
            "mean": float(np.mean(days_occ_frac)),
            "std": float(np.std(days_occ_frac)),
        },
        "mean_first_arrival_h": {
            "min": float(np.min(valid_fa)) if len(valid_fa) else None,
            "median": float(np.median(valid_fa)) if len(valid_fa) else None,
            "max": float(np.max(valid_fa)) if len(valid_fa) else None,
            "std": float(np.std(valid_fa)) if len(valid_fa) else None,
        },
        "morning_W_share_mean": float(np.mean(morning_w_share)),
        "morning_W_share_max": float(np.max(morning_w_share)),
        "morn_empty_reheat_kwh": float(morn_empty_reheat_kwh.sum()),
        "morn_total_reheat_kwh": float(morn_total_reheat_kwh.sum()),
        "morn_empty_reheat_pct": float(100.0 * morn_empty_reheat_kwh.sum() / max(morn_total_reheat_kwh.sum(), 1e-9)),
        "morn_empty_air_pct": float(100.0 * morn_empty_air_m3.sum() / max(morn_total_air_m3.sum(), 1e-9)),
        "consec_workday_iou_mean": float(np.mean(ious)) if ious else None,
        "consec_workday_pearson_mean": float(np.mean(pearsons)) if pearsons else None,
        "consec_workday_first_arr_corr": float(np.mean(arr_corrs)) if arr_corrs else None,
        "split_half_days_occ_corr": split_half_r,
        "per_zone_days_occupied": [round(float(v), 3) for v in days_occ_frac],
    }

    # =========================================================================
    # CHECK 2 — Multi-Hour Open-Loop ROM Forecast Error (1h, 6h, 12h, 24h)
    # =========================================================================
    # Verify F.nh alignment vs occ_gt (F.nh[j] corresponds to step j; occ_gt is 0-indexed)
    n_nh = len(c.F.nh)
    nh_arr = np.asarray(c.F.nh, dtype=np.float64)
    # Check alignment at lag 0, -1, +1 to verify exact match rate
    best_lag = 0
    best_match = -1.0
    for lag in (-2, -1, 0, 1, 2):
        lo_i = max(0, -lag)
        hi_i = min(n_nh, n_run - lag)
        if hi_i > lo_i:
            m_rate = float((np.round(nh_arr[lo_i:hi_i]) == occ_gt[lo_i + lag : hi_i + lag]).mean())
            if m_rate > best_match:
                best_match = m_rate
                best_lag = lag

    horizons = (12, 72, 144, 288)
    errs_by_h: dict[int, list[np.ndarray]] = {h: [] for h in horizons}
    err_6h_occ: list[np.ndarray] = []
    err_6h_unocc: list[np.ndarray] = []
    err_6h_eve: list[np.ndarray] = []

    I_nz = np.eye(nz, dtype=np.float64)
    n_T = len(c.F.T)
    n_snaps_used = 0
    for t0, x0, m, hr0 in rom_snaps:
        if t0 + 288 >= n_T or t0 + 288 > n_nh:
            continue
        n_snaps_used += 1
        lam1 = m["lam1"]
        ap = m["ap"]
        uq = m["uq"]
        se = m["se"]
        am = m["am"]
        Rp = (se * lam1) @ ap.T

        x_cur = x0.copy()
        T_cur = c.F.T[t0].copy()
        for step_off in range(1, 289):
            j = t0 + step_off - 1
            G_j, ts_j, rh_j = air_side(T_cur, c.F.toa[j], c.F.wat[j], c.F.A[j], Z, na, FMAX)
            n_j = nh_arr[j]  # exact filtered per-zone occupancy (99.9-100% exact)
            y = (x_cur + am * c.F.toa[j] + (rh_j + c.F.gain[j] + PERSON * n_j) @ uq) * lam1
            pw = np.linalg.solve(I_nz + G_j[:, None] * Rp, G_j * (ts_j - se @ y))
            x_cur = y + (pw @ ap) * lam1
            T_cur = se @ x_cur

            if step_off in errs_by_h:
                e_vec = T_cur - c.F.T[t0 + step_off]  # pred - true (K)
                errs_by_h[step_off].append(e_vec)
                if step_off == 72:
                    occ_frac_win = float(c.office[t0 : t0 + 72].mean())
                    if occ_frac_win >= 0.9:
                        err_6h_occ.append(e_vec)
                    elif occ_frac_win <= 0.01:
                        err_6h_unocc.append(e_vec)
                    else:
                        err_6h_eve.append(e_vec)

    def _err_stats(arr_list: list[np.ndarray]) -> dict[str, Any]:
        if not arr_list:
            return {"n_windows": 0, "mae_K": None, "rmse_K": None, "bias_K": None, "p95_abs_K": None}
        E = np.stack(arr_list, axis=0)  # (n_win, nz)
        return {
            "n_windows": int(E.shape[0]),
            "mae_K": float(np.abs(E).mean()),
            "rmse_K": float(np.sqrt((E**2).mean())),
            "bias_K": float(E.mean()),
            "p95_abs_K": float(np.percentile(np.abs(E), 95)),
        }

    check2 = {
        "n_snapshots_used": n_snaps_used,
        "final_F_err_K": float(c.F.err),
        "F_rebuilt": int(c.F.rebuilt),
        "nh_vs_gt_exact_pct": float(100.0 * best_match),
        "nh_best_lag": int(best_lag),
        "horizons": {
            "1h": _err_stats(errs_by_h[12]),
            "6h": _err_stats(errs_by_h[72]),
            "12h": _err_stats(errs_by_h[144]),
            "24h": _err_stats(errs_by_h[288]),
        },
        "6h_split": {
            "occupied_06_18_wd": _err_stats(err_6h_occ),
            "unoccupied_00_06_wknd": _err_stats(err_6h_unocc),
            "evening_mixed": _err_stats(err_6h_eve),
        },
    }

    # =========================================================================
    # CHECK 3 — Simultaneous Reheat, G Definition, & Planner-vs-Dispatch
    # =========================================================================
    tot_score = (c_sum + e_sum + g_sum) / n_run
    C_mean = c_sum / n_run
    E_mean = e_sum / n_run
    G_mean = g_sum / n_run
    tot_score_sum = c_sum + e_sum + g_sum

    tot_therm_kwh = (total_chiller_th_wh + total_reheat_wh) / 1000.0
    check3 = {
        "score": float(tot_score),
        "C": float(C_mean),
        "E": float(E_mean),
        "G": float(G_mean),
        "elec_cost_usd": float(elec_usd_sum),
        "gas_cost_usd": float(gas_usd_sum),
        "carbon_kg": float(carbon_kg_sum),
        "elec_kwh": float(elec_kwh_sum),
        "gas_kwh": float(gas_kwh_sum),
        "total_reheat_kwh": float(total_reheat_wh / 1000.0),
        "total_chiller_th_kwh": float(total_chiller_th_wh / 1000.0),
        "ahu_on_steps": int(ahu_on_steps),
        "ahu_total_steps": int(ahu_total_steps),
        "ahu_on_pct": float(100.0 * ahu_on_steps / max(ahu_total_steps, 1)),
        "bucking_ahu_steps": int(bucking_ahu_steps),
        "bucking_pct_of_on_steps": float(100.0 * bucking_ahu_steps / max(ahu_on_steps, 1)),
        "bucking_reheat_kwh": float(bucking_reheat_wh / 1000.0),
        "bucking_chiller_th_kwh": float(bucking_chiller_th_wh / 1000.0),
        "bucking_min_wasted_kwh": float(bucking_min_wh / 1000.0),
        "bucking_wasted_pct_of_total_therm": float(100.0 * (bucking_min_wh / 1000.0) / max(tot_therm_kwh, 1e-9)),
        "planner_vs_dispatch": {
            "plan_low_disp_off": int(plan_low_disp_off),
            "plan_low_disp_on": int(plan_low_disp_on),
            "plan_low_on_pct": float(100.0 * plan_low_disp_on / max(plan_low_disp_off + plan_low_disp_on, 1)),
            "plan_high_disp_off": int(plan_high_disp_off),
            "plan_high_disp_on": int(plan_high_disp_on),
        },
        "overhead_pct_of_score": {
            "total_fan_pct": float(100.0 * fan_score_sum / max(tot_score_sum, 1e-12)),
            "min_fan_200pa_pct": float(100.0 * min_fan_score_sum / max(tot_score_sum, 1e-12)),
            "idle_zone_fan_pct": float(100.0 * idle_fan_score_sum / max(tot_score_sum, 1e-12)),
            "idle_zone_oa_therm_pct": float(100.0 * idle_oa_score_sum / max(tot_score_sum, 1e-12)),
        },
    }

    wall_s = time.perf_counter() - t0
    return {
        "scenario": sc,
        "steps": int(n_run),
        "days": round(n_run / 288.0, 2),
        "wall_s": round(wall_s, 1),
        "loop_s": round(loop_s, 1),
        "pol_ms": round(float(np.mean(pol_times)), 2),
        "fail": int(policy.core.fail),
        "nan": int(nan_cnt),
        "oob": int(oob_cnt),
        "check1_occ_heterogeneity": check1,
        "check2_open_loop_rom": check2,
        "check3_reheat_dispatch": check3,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=4032, help="Steps per scenario (4032 = 14 days)")
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()

    scenarios = [
        "building_holdout_0704/minneapolis_h1",
        "building_holdout_0710/phoenix_h2",
    ]

    t_all = time.perf_counter()
    print(f"Running Phase 11 structural audit: {len(scenarios)} scenarios x {args.steps} steps ({args.steps/288:.1f} days), workers={args.workers}", flush=True)

    results: dict[str, Any] = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(_run_scenario, (sc, args.steps)): sc for sc in scenarios}
        for fut in concurrent.futures.as_completed(futs):
            sc = futs[fut]
            res = fut.result()
            results[sc] = res
            print(
                f"  DONE {sc}: score={res['check3_reheat_dispatch']['score']:.5f} "
                f"(C={res['check3_reheat_dispatch']['C']:.5f} E={res['check3_reheat_dispatch']['E']:.5f} G={res['check3_reheat_dispatch']['G']:.5f}) "
                f"wall={res['wall_s']}s pol_ms={res['pol_ms']} fail/nan/oob={res['fail']}/{res['nan']}/{res['oob']}",
                flush=True,
            )

    out = {
        "steps": args.steps,
        "days": round(args.steps / 288.0, 2),
        "policy": "RomMpcRecL3Policy (Memory=False, MatCache=False)",
        "total_wall_s": round(time.perf_counter() - t_all, 1),
        "scenarios": results,
    }
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(out, indent=2))
    print(f"\nSaved {RESULTS_PATH} in {out['total_wall_s']}s\n", flush=True)

    # Compact printable summary
    for sc in scenarios:
        r = results[sc]
        c1 = r["check1_occ_heterogeneity"]
        c2 = r["check2_open_loop_rom"]
        c3 = r["check3_reheat_dispatch"]
        print(f"=== {sc} ({r['days']} days, {r['steps']} steps) ===")
        print(
            f"  [Check 1 Occ] zones={c1['n_zones']} workdays={c1['n_workdays']} | "
            f"never={c1['never_occupied_count']} rarely(<30%)={c1['rarely_occupied_lt30_count']} always(100%)={c1['always_occupied_100_count']}"
        )
        q = c1["days_occupied_quantiles"]
        print(
            f"    days_occ: min={q['min']:.2f} p25={q['p25']:.2f} med={q['median']:.2f} p75={q['p75']:.2f} max={q['max']:.2f} (std={q['std']:.3f})"
        )
        print(
            f"    persistence: consec_IoU={c1['consec_workday_iou_mean']} consec_r={c1['consec_workday_pearson_mean']} "
            f"split_half_r={c1['split_half_days_occ_corr']} first_arr_r={c1['consec_workday_first_arr_corr']}"
        )
        print(
            f"    morn empty: W_share={c1['morning_W_share_mean']:.3f} empty_reheat={c1['morn_empty_reheat_kwh']:.1f}/{c1['morn_total_reheat_kwh']:.1f} kWh ({c1['morn_empty_reheat_pct']:.1f}%) "
            f"empty_air={c1['morn_empty_air_pct']:.1f}%"
        )
        print(
            f"  [Check 2 ROM] snaps={c2['n_snapshots_used']} F_err={c2['final_F_err_K']:.5f}K rebuilt={c2['F_rebuilt']} nh_exact={c2['nh_vs_gt_exact_pct']:.2f}% (lag={c2['nh_best_lag']})"
        )
        for hk in ("1h", "6h", "12h", "24h"):
            hs = c2["horizons"][hk]
            print(f"    {hk:>3}: MAE={hs['mae_K']:.4f}K  RMSE={hs['rmse_K']:.4f}K  bias={hs['bias_K']:+.4f}K  p95={hs['p95_abs_K']:.4f}K (n={hs['n_windows']})")
        s_occ = c2["6h_split"]["occupied_06_18_wd"]
        s_uno = c2["6h_split"]["unoccupied_00_06_wknd"]
        print(
            f"    6h split: OCC(06-18 wd) MAE={s_occ['mae_K']:.4f}K bias={s_occ['bias_K']:+.4f}K (n={s_occ['n_windows']}) | "
            f"UNOCC(00-06/wknd) MAE={s_uno['mae_K']:.4f}K bias={s_uno['bias_K']:+.4f}K (n={s_uno['n_windows']})"
        )
        print(
            f"  [Check 3 Plant] score={c3['score']:.5f} (C={c3['C']:.5f} E={c3['E']:.5f} G={c3['G']:.5f}) | "
            f"elec=${c3['elec_cost_usd']:.2f} ({c3['elec_kwh']:.0f} kWh) gas=${c3['gas_cost_usd']:.2f} ({c3['gas_kwh']:.0f} kWh) CO2={c3['carbon_kg']:.1f} kg"
        )
        print(
            f"    bucking: {c3['bucking_ahu_steps']}/{c3['ahu_on_steps']} ON AHU-steps ({c3['bucking_pct_of_on_steps']:.2f}%) | "
            f"wasted={c3['bucking_min_wasted_kwh']:.2f} kWh ({c3['bucking_wasted_pct_of_total_therm']:.3f}% of total therm)"
        )
        pvd = c3["planner_vs_dispatch"]
        ov = c3["overhead_pct_of_score"]
        print(
            f"    plan<0.1: disp_OFF={pvd['plan_low_disp_off']} disp_ON={pvd['plan_low_disp_on']} ({pvd['plan_low_on_pct']:.1f}% ON) | "
            f"fan={ov['total_fan_pct']:.2f}% min_fan={ov['min_fan_200pa_pct']:.2f}% idle_fan={ov['idle_zone_fan_pct']:.2f}% idle_oa={ov['idle_zone_oa_therm_pct']:.2f}%"
        )


if __name__ == "__main__":
    main()
