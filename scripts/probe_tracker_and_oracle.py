#!/usr/bin/env python3
"""Read-only Deep-Dive: Exact Reward/KKT Break-Even, Closed-Loop Oracle n_v Ceilings,
DigitalTwinJumpTracker Miss Decomposition, and 00-06 Pre-Start Trajectory.

Strictly diagnostic offline script (NO edits to any policy file; NO n_v inside any policy).
Two-stage execution guarantees 100% bit-for-bit identical occupancy RNG (never touches
env.building._occupancy):
  Stage 1: Run 3 baseline v2_slab65_cool episodes (minneapolis_h1, phoenix_h2, fairbanks_h1)
           recording exact per-step RewardInfo occupancy occ_gt[t, v] and computing Q1, Q3, Q4.
  Stage 2: Run 6 closed-loop oracle episodes (aft_oracle, day_oracle, causal_now_oracle on
           minneapolis_h1 & phoenix_h2) using Stage 1's exact occ_gt (verified with bit-for-bit
           assertion against RewardInfo on every step).

Usage:
    python scripts/probe_tracker_and_oracle.py --steps 2016 --workers 4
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
import sys
import time
from collections import defaultdict
from typing import Any

import numpy as np
import pandas as pd

HOLDOUT_DIR = PROJECT_ROOT / "smart_buildings" / "eval_splits" / "holdout_gen"


def _init_worker() -> None:
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ[var] = "1"
    os.environ.setdefault("NUMBA_CACHE_DIR", str(_NUMBA_CACHE))
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))


def _build_oracle_mask(occ: np.ndarray, hrs: np.ndarray, day_idxs: np.ndarray, mode: str) -> np.ndarray:
    """Build exact [steps, V] release mask for aft_oracle, day_oracle, or causal_now_oracle."""
    steps, V = occ.shape
    stays_zero_rest_of_day = np.zeros((steps, V), dtype=bool)
    for d in np.unique(day_idxs):
        idx = np.flatnonzero(day_idxs == d)
        sub = occ[idx]
        suf_max = np.maximum.accumulate(sub[::-1], axis=0)[::-1]
        stays_zero_rest_of_day[idx] = suf_max == 0

    if mode == "aft_oracle":
        return stays_zero_rest_of_day & (hrs[:, None] >= 13.0)
    if mode == "day_oracle":
        return stays_zero_rest_of_day
    if mode == "causal_now_oracle":
        return occ == 0
    raise ValueError(f"Unknown oracle mode: {mode}")


def run_oracle_one(task: tuple[str, str, int, np.ndarray, np.ndarray, np.ndarray]) -> dict[str, Any]:
    """Run closed-loop v2_slab65_cool with temporary in-script oracle release mask."""
    sc, mode, steps, occ_gt, hrs_gt, day_gt = task
    _init_worker()
    t0 = time.perf_counter()

    from smart_buildings import evaluate
    from smart_buildings.policies.v1_hml import V2Slab65CoolPolicy

    cdir = HOLDOUT_DIR / sc
    env = evaluate.load_hybrid_environment(cdir / "config.gin")
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0

    cap: list[Any] = [None, None]
    orig_cr = env.reward_function.compute_reward

    def _spy(ri):
        rr = orig_cr(ri)
        cap[0], cap[1] = ri, rr
        return rr

    env.reward_function.compute_reward = _spy

    obs, _ = env.reset()
    meta = evaluate.create_building_meta_data(env, cdir)
    spec = env.action_spec()
    policy = V2Slab65CoolPolicy(meta, spec)
    jt = policy.jump_tracker
    assert jt is not None
    room_ids = list(policy.room_ids)

    oracle_mask = _build_oracle_mask(occ_gt, hrs_gt, day_gt, mode)

    step_ptr = [0]
    orig_obs = jt.observe

    def _oracle_observe(t_obs, oat_ahu, raw_occ, hour, day, comfort_now):
        orig_obs(t_obs, oat_ahu, raw_occ, hour, day, comfort_now)
        st = min(step_ptr[0], steps - 1)
        if comfort_now:
            return oracle_mask[st].copy()
        return np.zeros(policy.V, dtype=bool)

    jt.observe = _oracle_observe

    rf = env.reward_function
    w_p, w_e, w_c = float(rf.productivity_weight), float(rf.energy_cost_weight), float(rf.carbon_emission_weight)
    w_sum = w_p + w_e + w_c
    c_sum = e_sum = g_sum = 0.0
    n_run = 0
    occ_mismatches = 0

    for st in range(steps):
        step_ptr[0] = st
        act = evaluate.validate_action(policy.get_action(obs), spec)
        obs, _, term, trunc, _ = env.step(act)
        ri, rr = cap
        ri_nv = np.array([int(round(float(ri.zone_reward_infos[rid].average_occupancy))) for rid in room_ids])
        if not np.array_equal(ri_nv, occ_gt[st]):
            occ_mismatches += 1
        c_sum += (w_p * max(-float(rr.normalized_productivity_regret), 0.0)) / w_sum
        e_sum += (w_e * max(float(rr.normalized_energy_cost), 0.0)) / w_sum
        g_sum += (w_c * max(float(rr.normalized_carbon_emission), 0.0)) / w_sum
        n_run = st + 1
        if term or trunc:
            break

    return {
        "kind": "oracle",
        "scenario": sc,
        "mode": mode,
        "steps": n_run,
        "occ_mismatches": occ_mismatches,
        "wall_s": time.perf_counter() - t0,
        "score": (c_sum + e_sum + g_sum) / max(n_run, 1),
        "C": c_sum / max(n_run, 1),
        "E": e_sum / max(n_run, 1),
        "G": g_sum / max(n_run, 1),
    }


def run_baseline_diag(task: tuple[str, int]) -> dict[str, Any]:
    """Run baseline v2_slab65_cool cleanly (zero RNG interference) to record occ_gt and compute Q1, Q3, Q4."""
    sc, steps = task
    _init_worker()
    t0 = time.perf_counter()

    from smart_buildings import evaluate
    from smart_buildings.policies.v1_hml import V2Slab65CoolPolicy

    cdir = HOLDOUT_DIR / sc
    env = evaluate.load_hybrid_environment(cdir / "config.gin")
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0

    cap: list[Any] = [None, None]
    orig_cr = env.reward_function.compute_reward

    def _spy(ri):
        rr = orig_cr(ri)
        cap[0], cap[1] = ri, rr
        return rr

    env.reward_function.compute_reward = _spy

    obs, _ = env.reset()
    meta = evaluate.create_building_meta_data(env, cdir)
    spec = env.action_spec()
    policy = V2Slab65CoolPolicy(meta, spec)
    jt = policy.jump_tracker
    assert jt is not None

    rf = env.reward_function
    w_p, w_e, w_c = float(rf.productivity_weight), float(rf.energy_cost_weight), float(rf.carbon_emission_weight)
    w_sum = w_p + w_e + w_c
    ec = rf._electricity_energy_cost
    gc = rf._natural_gas_energy_cost

    # Q1: Exact KKT break-even calculation from simulator's own RewardFunction
    ts0 = env.building.current_timestamp
    ts_wd = ts0
    while ts_wd.dayofweek >= 5:
        ts_wd = ts_wd + pd.Timedelta(days=1)
    kkt = {
        "weights": {"w_p": w_p, "w_e": w_e, "w_c": w_c, "w_sum": w_sum},
        "max_elec_W": float(rf._max_electricity_rate),
        "max_gas_W": float(rf._max_natural_gas_rate),
        "dev_ref_K": float(rf._productivity_deviation_ref),
        "month": int(ts0.month),
        "by_tariff": {},
    }
    dt5 = pd.Timedelta(seconds=300)
    for label, hr_i in (("off_peak_04h", 4), ("mid_peak_09h", 9), ("on_peak_14h", 14)):
        ts_a = ts_wd.replace(hour=hr_i, minute=0, second=0)
        ts_b = ts_a + dt5
        max_usd = float(ec.cost(ts_a, ts_b, rf._max_electricity_rate)) + float(gc.cost(ts_a, ts_b, rf._max_natural_gas_rate))
        max_kg = float(ec.carbon(ts_a, ts_b, rf._max_electricity_rate)) + float(gc.carbon(ts_a, ts_b, rf._max_natural_gas_rate))
        e_1kwh_score = (
            (w_e / w_sum) * (float(ec.cost(ts_a, ts_b, 12000.0)) / max_usd)
            + (w_c / w_sum) * (float(ec.carbon(ts_a, ts_b, 12000.0)) / max_kg)
        )
        g_1kwh_score = (
            (w_e / w_sum) * (float(gc.cost(ts_a, ts_b, 12000.0)) / max_usd)
            + (w_c / w_sum) * (float(gc.carbon(ts_a, ts_b, 12000.0)) / max_kg)
        )
        be = {}
        for nt in (1, 10, 30):
            dc = (w_p / w_sum) * (1.0 / nt) * (1.0 / float(rf._productivity_deviation_ref))
            be[f"N={nt}"] = {
                "dC": round(dc, 6),
                "elec_kwh": round(dc / e_1kwh_score, 2),
                "gas_kwh": round(dc / g_1kwh_score, 2),
            }
        kkt["by_tariff"][label] = {
            "score_per_elec_kwh": round(e_1kwh_score, 7),
            "score_per_gas_kwh": round(g_1kwh_score, 7),
            "breakeven_1K_n1": be,
        }

    room_ids = list(policy.room_ids)
    V = policy.V

    # Instrument DigitalTwinJumpTracker (read-only spy; zero behavior change)
    last_rel: list[np.ndarray] = [np.zeros(V, dtype=bool)]
    taint_aft_from_multi = np.zeros(V, dtype=bool)
    had_multi_dep_today = [False]
    last_tr_day = [-1]

    orig_obs = jt.observe
    orig_pj = jt._process_jump

    def _spy_pj(dQ, dN, hr_event, N_prev, dT_jump, dQrh_jump):
        ta_b = jt.taint_aft.copy()
        orig_pj(dQ, dN, hr_event, N_prev, dT_jump, dQrh_jump)
        if dN <= -2:
            had_multi_dep_today[0] = True
            newly = jt.taint_aft & (~ta_b)
            taint_aft_from_multi[newly] = True

    def _spy_obs(t_obs, oat_ahu, raw_occ, hour, day, comfort_now):
        if day != last_tr_day[0]:
            last_tr_day[0] = day
            taint_aft_from_multi[:] = False
            had_multi_dep_today[0] = False
        r = orig_obs(t_obs, oat_ahu, raw_occ, hour, day, comfort_now)
        last_rel[0] = r.copy()
        return r

    jt._process_jump = _spy_pj
    jt.observe = _spy_obs

    # Step-level arrays recorded directly from RewardInfo (100% exact ground truth!)
    occ_gt = np.zeros((steps, V), dtype=np.int32)
    hrs_arr = np.zeros(steps, dtype=np.float64)
    day_arr = np.zeros(steps, dtype=np.int32)
    cm_arr = np.zeros(steps, dtype=bool)
    rel_arr = np.zeros((steps, V), dtype=bool)
    fit1_arr = np.zeros(steps, dtype=bool)
    aft_arr_arr = np.zeros(steps, dtype=bool)
    pend_dn_arr = np.zeros(steps, dtype=np.int32)
    n_est_arr = np.zeros((steps, V), dtype=np.int32)
    tm_arr = np.zeros((steps, V), dtype=bool)
    ta_arr = np.zeros((steps, V), dtype=bool)
    ta_multi_arr = np.zeros((steps, V), dtype=bool)
    multi_day_arr = np.zeros(steps, dtype=bool)

    # Q4 accumulators (hours 00..06 on weekdays)
    q4_hr = {
        h: {
            "steps": 0,
            "hws_on": 0.0,
            "ahu_on": 0.0,
            "gas_s": 0.0,
            "elec_s": 0.0,
            "t_zone_sum": 0.0,
            "t_slab_sum": 0.0,
            "wt_sat_steps": 0,
            "valve_sat_steps": 0,
            "ramp_steps": 0,
        }
        for h in range(7)
    }
    prestart_on_hours: dict[int, float] = {}

    sim = env.building.simulator
    vavs = [sim._hvac._vavs[vid] for vid in policy.vav_ids]
    c_sum = e_sum = g_sum = 0.0
    tot_score_sum = 0.0
    n_run = 0
    didx = 0
    prev_dow: int | None = None

    for st in range(steps):
        hr, dow = policy._hour_day(obs)
        if prev_dow is not None and dow != prev_dow:
            didx += 1
        prev_dow = dow
        is_wd = dow < 5
        cm = float(obs[policy.comfort_now_idx]) > 0.5 if policy.comfort_now_idx is not None else False
        ts_start = env.building.current_timestamp

        act = evaluate.validate_action(policy.get_action(obs), spec)
        rel = last_rel[0]

        hrs_arr[st] = hr
        day_arr[st] = didx
        cm_arr[st] = cm
        rel_arr[st] = rel
        fit1_arr[st] = bool(jt.fit1_done)
        aft_arr_arr[st] = bool(jt.aft_arr_seen)
        pend_dn_arr[st] = int(jt.pending_dN)
        n_est_arr[st] = jt.n_est.copy()
        tm_arr[st] = jt.taint_morn.copy()
        ta_arr[st] = jt.taint_aft.copy()
        ta_multi_arr[st] = taint_aft_from_multi.copy()
        multi_day_arr[st] = bool(had_multi_dep_today[0])

        obs, _, term, trunc, _ = env.step(act)
        ts_end = env.building.current_timestamp
        ri, rr = cap
        n_run = st + 1

        occ_gt[st] = np.array([int(round(float(ri.zone_reward_infos[rid].average_occupancy))) for rid in room_ids], dtype=np.int32)

        c_step = (w_p * max(-float(rr.normalized_productivity_regret), 0.0)) / w_sum
        e_step = (w_e * max(float(rr.normalized_energy_cost), 0.0)) / w_sum
        g_step = (w_c * max(float(rr.normalized_carbon_emission), 0.0)) / w_sum
        c_sum += c_step
        e_sum += e_step
        g_sum += g_step
        tot_score_sum += c_step + e_step + g_step

        gas_w = sum(max(float(b.natural_gas_heating_energy_rate), 0.0) for b in ri.boiler_reward_infos.values())
        elec_w = (
            sum(abs(float(b.pump_electrical_energy_rate)) for b in ri.boiler_reward_infos.values())
            + sum(
                abs(float(a.blower_electrical_energy_rate)) + abs(float(a.air_conditioning_electrical_energy_rate))
                for a in ri.air_handler_reward_infos.values()
            )
        )
        usd_g = float(gc.cost(ts_start, ts_end, gas_w)) if gas_w > 0 else 0.0
        usd_e = float(ec.cost(ts_start, ts_end, elec_w)) if elec_w > 0 else 0.0
        kg_g = float(gc.carbon(ts_start, ts_end, gas_w)) if gas_w > 0 else 0.0
        kg_e = float(ec.carbon(ts_start, ts_end, elec_w)) if elec_w > 0 else 0.0
        s_g = e_step * (usd_g / max(usd_g + usd_e, 1e-12)) + g_step * (kg_g / max(kg_g + kg_e, 1e-12))
        s_e = e_step * (usd_e / max(usd_g + usd_e, 1e-12)) + g_step * (kg_e / max(kg_g + kg_e, 1e-12))

        h_int = int(hr) % 24
        if is_wd and h_int <= 6:
            d4 = q4_hr[h_int]
            disc = act["discrete_action"]
            hws_on = 1.0 if int(disc[policy.water_disc_act]) > 0 else 0.0
            ahu_frac = float(np.mean(disc[: policy.K] > 0))
            d4["steps"] += 1
            d4["hws_on"] += hws_on
            d4["ahu_on"] += ahu_frac
            d4["gas_s"] += s_g
            d4["elec_s"] += s_e
            t_ri = np.array([float(ri.zone_reward_infos[rid].zone_air_temperature) for rid in room_ids])
            d4["t_zone_sum"] += float(np.mean(t_ri))
            b_obj = getattr(sim, "_building", None)
            mass_t = getattr(b_obj, "interior_mass_temp", None) if b_obj is not None else None
            if mass_t is not None and np.size(mass_t) > 0:
                valid_m = mass_t[mass_t > 200.0]
                d4["t_slab_sum"] += float(np.mean(valid_m)) if len(valid_m) else float(np.mean(policy.t_slow))
            else:
                d4["t_slab_sum"] += float(np.mean(policy.t_slow))
            if h_int < 6 and ahu_frac > 0.0:
                if didx not in prestart_on_hours:
                    prestart_on_hours[didx] = round(hr, 2)
                d4["ramp_steps"] += 1
                wt_cmd = policy.wt_lo + 0.5 * (float(act["continuous_action"][policy.water_temp_act]) + 1.0) * (policy.wt_hi - policy.wt_lo)
                if wt_cmd >= policy.wt_hi - 2.0:
                    d4["wt_sat_steps"] += 1
                if max(float(v.reheat_valve_setting) for v in vavs) >= 0.99:
                    d4["valve_sat_steps"] += 1

        if term or trunc:
            break

    # Post-episode Q3 decomposition using exact RewardInfo occ_gt (100% mutually exclusive!)
    stays_zero = _build_oracle_mask(occ_gt[:n_run], hrs_arr[:n_run], day_arr[:n_run], "day_oracle")
    q3_tot_aft_empty = 0
    q3_released_tp = 0
    q3_missed_buckets: dict[str, int] = defaultdict(int)
    for st in range(n_run):
        if cm_arr[st] and hrs_arr[st] >= 13.0:
            empty_idx = np.flatnonzero(occ_gt[st] == 0)
            q3_tot_aft_empty += len(empty_idx)
            for vi in empty_idx:
                if rel_arr[st, vi]:
                    q3_released_tp += 1
                    continue
                if not stays_zero[st, vi]:
                    q3_missed_buckets["re_entered_later"] += 1
                elif not fit1_arr[st]:
                    q3_missed_buckets["not_fit1_done"] += 1
                elif aft_arr_arr[st]:
                    q3_missed_buckets["aft_arr_seen_gate"] += 1
                elif pend_dn_arr[st] > 0:
                    q3_missed_buckets["pending_dN_pos_gate"] += 1
                elif n_est_arr[st, vi] > 0:
                    if multi_day_arr[st]:
                        q3_missed_buckets["n_est>=1_missed_dep_multi_day"] += 1
                    else:
                        q3_missed_buckets["n_est>=1_missed_dep_single_day"] += 1
                elif tm_arr[st, vi] and ta_arr[st, vi]:
                    q3_missed_buckets["taint_both_morn_and_aft"] += 1
                elif tm_arr[st, vi]:
                    q3_missed_buckets["taint_morn_only"] += 1
                elif ta_arr[st, vi]:
                    if ta_multi_arr[st, vi]:
                        q3_missed_buckets["taint_aft_only_multi_dN<=-2"] += 1
                    else:
                        q3_missed_buckets["taint_aft_only_single_dN==-1"] += 1
                else:
                    q3_missed_buckets["other"] += 1

    # Q4 occupancy ramp & all-day empty zones across workdays
    target_times = [
        ("05:55", 5.917),
        ("06:00", 6.000),
        ("06:30", 6.500),
        ("07:00", 7.000),
        ("08:00", 8.000),
        ("09:00", 9.000),
        ("12:00", 12.000),
        ("13:00", 13.000),
        ("15:00", 15.000),
        ("17:00", 17.000),
        ("18:30", 18.500),
    ]
    occ_ramp: dict[str, list[int]] = {lbl: [] for lbl, _ in target_times}
    all_day_empty_counts: list[int] = []
    for d in np.unique(day_arr[:n_run]):
        idx = np.flatnonzero(day_arr[:n_run] == d)
        if len(idx) < 200:
            continue
        tot_d = np.sum(occ_gt[idx], axis=1)
        if np.max(tot_d) == 0:
            continue
        all_day_empty_counts.append(int(np.sum(np.max(occ_gt[idx], axis=0) == 0)))
        for lbl, h_t in target_times:
            j = idx[int(np.argmin(np.abs(hrs_arr[idx] - h_t)))]
            if abs(hrs_arr[j] - h_t) < 0.06:
                occ_ramp[lbl].append(int(np.sum(occ_gt[j])))

    q3_missed_tot = sum(q3_missed_buckets.values())
    return {
        "kind": "baseline",
        "scenario": sc,
        "V": V,
        "K": policy.K,
        "steps": n_run,
        "wall_s": time.perf_counter() - t0,
        "score": (c_sum + e_sum + g_sum) / max(n_run, 1),
        "C": c_sum / max(n_run, 1),
        "E": e_sum / max(n_run, 1),
        "G": g_sum / max(n_run, 1),
        "occ_gt": occ_gt[:n_run],
        "hrs_arr": hrs_arr[:n_run],
        "day_arr": day_arr[:n_run],
        "kkt": kkt,
        "q3_tracker": {
            "tot_aft_empty_zsteps": q3_tot_aft_empty,
            "released_tp_zsteps": q3_released_tp,
            "recall_pct": q3_released_tp / max(q3_tot_aft_empty, 1),
            "missed_tot_zsteps": q3_missed_tot,
            "missed_pct_breakdown": {
                k: round(100.0 * v / max(q3_missed_tot, 1), 2)
                for k, v in sorted(q3_missed_buckets.items(), key=lambda x: -x[1])
            },
            "missed_counts": dict(q3_missed_buckets),
        },
        "q4_prestart": {
            "prestart_first_on_hr_by_day": prestart_on_hours,
            "hourly": {
                f"{h:02d}h": {
                    "hws_on": round(v["hws_on"] / max(v["steps"], 1), 3),
                    "ahu_on": round(v["ahu_on"] / max(v["steps"], 1), 3),
                    "gas_score_pct": round(100.0 * v["gas_s"] / max(tot_score_sum, 1e-12), 2),
                    "elec_score_pct": round(100.0 * v["elec_s"] / max(tot_score_sum, 1e-12), 2),
                    "mean_T_zone": round(v["t_zone_sum"] / max(v["steps"], 1), 2),
                    "mean_T_slab": round(v["t_slab_sum"] / max(v["steps"], 1), 2),
                    "wt_sat_pct": round(100.0 * v["wt_sat_steps"] / max(v["ramp_steps"], 1), 1) if v["ramp_steps"] else 0.0,
                    "valve_sat_pct": round(100.0 * v["valve_sat_steps"] / max(v["ramp_steps"], 1), 1) if v["ramp_steps"] else 0.0,
                }
                for h, v in q4_hr.items()
            },
            "occ_ramp_mean": {lbl: round(float(np.mean(vals)), 1) if vals else 0.0 for lbl, vals in occ_ramp.items()},
            "occ_ramp_sample_day": {lbl: (vals[0] if vals else 0) for lbl, vals in occ_ramp.items()},
            "all_day_empty_zones_by_workday": all_day_empty_counts,
            "all_day_empty_mean": round(float(np.mean(all_day_empty_counts)), 2) if all_day_empty_counts else 0.0,
        },
    }


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--steps", type=int, default=2016)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--save-json", type=Path, default=PROJECT_ROOT / "results" / "probe_tracker_and_oracle.json")
    args = ap.parse_args()

    t0 = time.perf_counter()
    base_tasks = [
        ("building_holdout_0704/minneapolis_h1", args.steps),
        ("building_holdout_0710/phoenix_h2", args.steps),
        ("building_holdout_0701/fairbanks_h1", args.steps),
    ]

    print(f"Stage 1: Running {len(base_tasks)} clean baseline episodes x {args.steps} steps (workers={min(args.workers, 3)})...", flush=True)
    baselines: dict[str, dict[str, Any]] = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=min(args.workers, 3), initializer=_init_worker) as pool:
        futs = [pool.submit(run_baseline_diag, bt) for bt in base_tasks]
        for fut in concurrent.futures.as_completed(futs):
            r = fut.result()
            baselines[r["scenario"]] = r
            print(f"  done BASE   {r['scenario']:<36} score={r['score']:.5f} [C={r['C']:.5f}, E={r['E']:.5f}, G={r['G']:.5f}] wall={r['wall_s']:.1f}s", flush=True)

    oracle_tasks = []
    for sc in ("building_holdout_0704/minneapolis_h1", "building_holdout_0710/phoenix_h2"):
        b = baselines[sc]
        for mode in ("aft_oracle", "day_oracle", "causal_now_oracle"):
            oracle_tasks.append((sc, mode, args.steps, b["occ_gt"], b["hrs_arr"], b["day_arr"]))

    print(f"\nStage 2: Running {len(oracle_tasks)} closed-loop oracle episodes x {args.steps} steps (workers={args.workers})...", flush=True)
    oracles: dict[tuple[str, str], dict[str, Any]] = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker) as pool:
        futs = [pool.submit(run_oracle_one, ot) for ot in oracle_tasks]
        for fut in concurrent.futures.as_completed(futs):
            r = fut.result()
            oracles[(r["scenario"], r["mode"])] = r
            print(
                f"  done ORACLE {r['scenario']:<36} [{r['mode']:<17}] score={r['score']:.5f} "
                f"[C={r['C']:.5f}, E={r['E']:.5f}, G={r['G']:.5f}] mismatches={r['occ_mismatches']} wall={r['wall_s']:.1f}s",
                flush=True,
            )

    # Print Q1 KKT
    print("\n=== Q1: EXACT REWARD & KKT BREAK-EVEN (1 zone-step of 1 K violation, n_v=1) ===", flush=True)
    for sc in ("building_holdout_0704/minneapolis_h1", "building_holdout_0710/phoenix_h2"):
        k = baselines[sc]["kkt"]
        print(f"  {sc} (K={baselines[sc]['K']}, maxE={k['max_elec_W']/1e3:.0f}kW, maxG={k['max_gas_W']/1e3:.0f}kW, month={k['month']}):", flush=True)
        for tlbl, tv in k["by_tariff"].items():
            be = tv["breakeven_1K_n1"]
            print(
                f"    {tlbl:<13}: N=1 -> {be['N=1']['gas_kwh']:6.1f} kWh gas / {be['N=1']['elec_kwh']:5.1f} kWh elec | "
                f"N=10 -> {be['N=10']['gas_kwh']:5.1f} gas / {be['N=10']['elec_kwh']:4.1f} elec | "
                f"N=30 -> {be['N=30']['gas_kwh']:5.1f} gas / {be['N=30']['elec_kwh']:4.1f} elec",
                flush=True,
            )

    # Print Q2 Closed-Loop Oracles
    print("\n=== Q2: CLOSED-LOOP ORACLE n_v CEILINGS (vs v2_slab65_cool) ===", flush=True)
    for sc in ("building_holdout_0704/minneapolis_h1", "building_holdout_0710/phoenix_h2"):
        b = baselines[sc]
        print(f"  {sc}: BASE={b['score']:.5f} [C={b['C']:.5f}, E={b['E']:.5f}, G={b['G']:.5f}]", flush=True)
        for mode in ("aft_oracle", "day_oracle", "causal_now_oracle"):
            o = oracles[(sc, mode)]
            pct = 100.0 * (o["score"] - b["score"]) / b["score"]
            print(
                f"    {mode:<18}: {o['score']:.5f} ({pct:+6.2f}%) [C={o['C']:.5f}, E={o['E']:.5f}, G={o['G']:.5f}] mismatches={o['occ_mismatches']}",
                flush=True,
            )

    # Print Q3 Tracker Miss Decomposition
    print("\n=== Q3: AFTERNOON MISSED EMPTY ZONE-STEP DECOMPOSITION (sum = 100%) ===", flush=True)
    for sc in ("building_holdout_0704/minneapolis_h1", "building_holdout_0710/phoenix_h2"):
        q3 = baselines[sc]["q3_tracker"]
        print(
            f"  {sc}: recall={100*q3['recall_pct']:.1f}% ({q3['released_tp_zsteps']}/{q3['tot_aft_empty_zsteps']}), "
            f"missed={q3['missed_tot_zsteps']} -> {q3['missed_pct_breakdown']}",
            flush=True,
        )

    # Print Q4 Pre-start trajectory & occupancy ramp
    print("\n=== Q4: 00:00-06:00 PRE-START TRAJECTORY & OCCUPANCY RAMP ===", flush=True)
    for sc in ("building_holdout_0704/minneapolis_h1", "building_holdout_0701/fairbanks_h1"):
        q4 = baselines[sc]["q4_prestart"]
        print(f"  {sc}: prestart_on_hr={q4['prestart_first_on_hr_by_day']} | all_day_empty={q4['all_day_empty_zones_by_workday']} (mean={q4['all_day_empty_mean']}/{baselines[sc]['V']})", flush=True)
        print(f"    occ_ramp_mean: {q4['occ_ramp_mean']}", flush=True)
        for h_k, hv in q4["hourly"].items():
            print(
                f"    {h_k}: hws={hv['hws_on']:.2f} ahu={hv['ahu_on']:.2f} | gas={hv['gas_score_pct']:4.1f}% elec={hv['elec_score_pct']:4.1f}% | "
                f"Tz={hv['mean_T_zone']:.2f}K Ts={hv['mean_T_slab']:.2f}K | wt_sat={hv['wt_sat_pct']:4.1f}% vlv_sat={hv['valve_sat_pct']:4.1f}%",
                flush=True,
            )
    phx_q4 = baselines["building_holdout_0710/phoenix_h2"]["q4_prestart"]
    print(f"  phoenix_h2 all_day_empty={phx_q4['all_day_empty_zones_by_workday']} (mean={phx_q4['all_day_empty_mean']}/{baselines['building_holdout_0710/phoenix_h2']['V']}) | occ_ramp_mean={phx_q4['occ_ramp_mean']}", flush=True)

    # Strip large numpy arrays before JSON dump
    b_json = {sc: {k: v for k, v in d.items() if k not in ("occ_gt", "hrs_arr", "day_arr")} for sc, d in baselines.items()}
    payload = {
        "steps": args.steps,
        "wall_s": time.perf_counter() - t0,
        "baselines": b_json,
        "oracles": {f"{sc}|{m}": v for (sc, m), v in oracles.items()},
    }
    args.save_json.parent.mkdir(parents=True, exist_ok=True)
    args.save_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved to {args.save_json} (wall={payload['wall_s']:.1f}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
