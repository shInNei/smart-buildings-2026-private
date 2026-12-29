#!/usr/bin/env python3
"""Offline deep diagnostics for v1_analytic (DigitalTwinJumpTracker + AHU/heating breakdown).

Strictly offline diagnostic script: reads ground-truth per-zone occupancy ONLY
from the already-evaluated step's ``RewardInfo`` (never queries occupancy again,
never touches RNG, never leaks ground truth into the policy). Does NOT alter
``v1_analytic``'s actions by a single bit.

Default scenarios (2,016 steps = 7 days, parallel workers=3):
  - building_holdout_0704/minneapolis_h1  (cold winter)
  - building_holdout_0701/fairbanks_h1    (arctic winter)
  - building_holdout_0705/phoenix_h1      (warm reference)

Usage:
    python scripts/diagnose_tracker.py --steps 2016 --workers 3 --save-json results/diag_v1_analytic_7d.json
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
import math
import sys
import time
from collections import defaultdict
from typing import Any

import numpy as np

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from smart_buildings import evaluate
from smart_buildings.policies.v1_hml import (
    ExpAftConfirmV2Policy,
    ExpArxJumpPolicy,
    ExpPrestartSlab65Policy,
    ExpTzPolicy,
    V1AnalyticPolicy,
    V2Slab65CoolPolicy,
    _assign_jump_exact,
)

POLICY_CLASSES = {
    "v1_analytic": V1AnalyticPolicy,
    "exp_tz": ExpTzPolicy,
    "exp_prestart_slab65": ExpPrestartSlab65Policy,
    "v2_slab65_cool": V2Slab65CoolPolicy,
    "exp_aft_confirm_v2": ExpAftConfirmV2Policy,
    "exp_arx_jump": ExpArxJumpPolicy,
}

HOLDOUT_DIR = PROJECT_ROOT / "smart_buildings" / "eval_splits" / "holdout_gen"
DEFAULT_SCENARIOS = (
    "building_holdout_0704/minneapolis_h1",
    "building_holdout_0701/fairbanks_h1",
    "building_holdout_0705/phoenix_h1",
)


def _init_worker() -> None:
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ[var] = "1"
    os.environ.setdefault("NUMBA_CACHE_DIR", str(_NUMBA_CACHE))


def _zone_shortfall(temp_k: float, lo_k: float, hi_k: float, dev_ref: float = 5.0) -> float:
    """Exact comfort shortfall per person matching SetpointEnergyCarbonRegretFunction."""
    if temp_k < lo_k:
        dev = lo_k - temp_k
    elif temp_k > hi_k:
        dev = temp_k - hi_k
    else:
        return 0.0
    if dev <= dev_ref:
        return dev / dev_ref
    return 1.0 + ((dev - dev_ref) / dev_ref) ** 2


def diagnose_one(scenario_key: str, steps: int = 2016, policy_name: str = "v1_analytic") -> dict[str, Any]:
    _init_worker()
    t0 = time.perf_counter()
    cdir = HOLDOUT_DIR / scenario_key
    env = evaluate.load_hybrid_environment(cdir / "config.gin")
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0

    # Spy on compute_reward to capture BOTH RewardInfo (ground-truth zone occupancy & temps)
    # and RewardResponse with ZERO extra simulator calls.
    captured: list[Any] = [None, None]
    orig_compute_reward = env.reward_function.compute_reward

    def _spy(reward_info):
        rr = orig_compute_reward(reward_info)
        captured[0] = reward_info
        captured[1] = rr
        return rr

    env.reward_function.compute_reward = _spy

    obs, _ = env.reset()
    meta = evaluate.create_building_meta_data(env, cdir)
    action_spec = env.action_spec()
    policy = POLICY_CLASSES[policy_name](meta, action_spec)
    jt = policy.jump_tracker
    assert jt is not None

    # Instrument DigitalTwinJumpTracker._process_jump and observe WITHOUT changing behavior
    jump_stats: dict[str, int] = defaultdict(int)
    last_released: list[np.ndarray] = [np.zeros(policy.V, dtype=bool)]

    orig_observe = jt.observe

    def _spy_observe(t_obs, oat_ahu, raw_occ, hour, day, comfort_now):
        was_fit1 = jt.fit1_done
        was_fit2 = jt.fit2_done
        was_arx = getattr(jt, "_arx_active", False)
        had_confirm = (jt._aft_confirm is not None) or (len(jt._aft_confirm_v2) > 0)
        ta_before_obs = jt.taint_aft.copy()
        rel = orig_observe(t_obs, oat_ahu, raw_occ, hour, day, comfort_now)
        last_released[0] = rel.copy()
        if (not was_fit1) and jt.fit1_done:
            jump_stats["fit1_step"] = jt.step_idx - 1
            jump_stats["fit1_day"] = int(day)
            jump_stats["fit1_hour_x100"] = int(round(hour * 100))
        if (not was_fit2) and jt.fit2_done:
            jump_stats["fit2_step"] = jt.step_idx - 1
            jump_stats["fit2_day"] = int(day)
            jump_stats["fit2_hour_x100"] = int(round(hour * 100))
        if (not was_arx) and getattr(jt, "_arx_active", False):
            jump_stats["arx_active_step"] = jt.step_idx - 1
            jump_stats["arx_active_day"] = int(day)
            jump_stats["arx_active_n_steps"] = int(getattr(jt, "_arx_n_steps", 0))
        if had_confirm and (int(round(max(raw_occ, 0.0))) > 0):
            cleared = int(np.sum(ta_before_obs & (~jt.taint_aft)))
            if cleared > 0:
                jump_stats["aft_confirm_cleared_zones"] += cleared
        return rel

    orig_process_jump = jt._process_jump

    def _spy_process_jump(dQ, dN, hr_event, N_prev, dT_jump, dQrh_jump):
        # Mirror exact diagnostic conditions BEFORE calling orig_process_jump (read-only!)
        if dN > 0:
            jump_stats["morn_arrival_events"] += 1
            if hr_event >= 13.25:
                jump_stats["aft_arr_triggered_events"] += 1
            cap_cur = max(jt.cap_est, int(math.ceil(max(N_prev, 1) / max(jt.V, 1))))
            cap = np.maximum(0, cap_cur - jt.n_est)
            if int(np.sum(cap)) < dN:
                cap = np.full(jt.V, dN, dtype=np.int32)
            cnt, min_sel, max_unsel, _ = _assign_jump_exact(dQ, dN, cap)
            margin = min_sel - max_unsel
            unsel_mask = (cnt == 0) & (cap > 0)
            if int(np.sum(unsel_mask)) >= 5:
                u_vals = dQ[unsel_mask]
                sig_step = 1.4826 * float(np.median(np.abs(u_vals - np.median(u_vals))))
            else:
                sig_step = 5.0
            is_early = hr_event <= 6.42
            is_cat = (sig_step > 18.0) or ((min_sel + 35.0) < 28.0)
            is_noisy = (margin < 24.0) or ((max_unsel + 35.0) > 24.0) or ((min_sel + 35.0) < 38.0)
            if is_early:
                jump_stats["morn_is_early_ramp"] += 1
            if is_cat:
                jump_stats["morn_is_catastrophic"] += 1
            elif is_noisy:
                jump_stats["morn_is_noisy"] += 1
                dqrh_cnt = int(np.sum((np.abs(dQrh_jump) > 250.0) & (cnt == 0) & (jt.n_est + cnt < cap_cur)))
                if dqrh_cnt > 0:
                    jump_stats["morn_dqrh_gt_250_events"] += 1
                    jump_stats["morn_dqrh_gt_250_zones"] += dqrh_cnt
        else:
            jump_stats["aft_departure_events"] += 1
            k_dep = -dN
            elig = (jt.n_est > 0) | jt.taint_morn
            cap = np.where(elig, np.maximum(jt.n_est, 1), 0).astype(np.int32)
            if int(np.sum(cap)) < k_dep:
                cap = np.maximum(cap, 1)
            cnt, min_sel, max_unsel, _ = _assign_jump_exact(-dQ, k_dep, cap)
            margin = min_sel - max_unsel
            sel_zones = np.flatnonzero(cnt > 0)
            if (margin < 22.0) or ((min_sel + 35.0) < 38.0) or ((max_unsel + 35.0) > 28.0):
                jump_stats["aft_taint_margin_events"] += 1
                jump_stats["aft_taint_margin_zones"] += len(sel_zones)
            else:
                bad70 = sum(1 for vz in sel_zones if abs(float(-dQ[vz]) - 70.0 * float(cnt[vz])) > 34.0)
                if bad70 > 0:
                    jump_stats["aft_taint_70w_events"] += 1
                    jump_stats["aft_taint_70w_zones"] += bad70
        return orig_process_jump(dQ, dN, hr_event, N_prev, dT_jump, dQrh_jump)

    jt.observe = _spy_observe
    jt._process_jump = _spy_process_jump

    # Per-room IDs in policy order (room_N)
    room_ids = list(policy.room_ids)
    V = policy.V
    K = policy.K
    w_p = float(env.reward_function.productivity_weight)
    w_e = float(env.reward_function.energy_cost_weight)
    w_c = float(env.reward_function.carbon_emission_weight)
    w_sum = w_p + w_e + w_c

    # Afternoon release & rejection accumulators
    aft_total_zsteps = 0
    aft_empty_zsteps = 0
    aft_occ_zsteps = 0
    aft_released_zsteps = 0
    aft_tp_zsteps = 0
    aft_fp_zsteps = 0
    aft_fp_comfort_loss_sum = 0.0
    total_comfort_loss_sum = 0.0

    # Rejection reasons on actual-empty afternoon zone-steps that were NOT released
    rej_not_fit1 = 0
    rej_aft_arr = 0
    rej_pending_pos = 0
    rej_n_est_pos = 0
    rej_taint_morn = 0
    rej_taint_aft = 0
    rej_taint_both = 0

    # Morning opportunity (06:00-13:00 comfort_now)
    morn_total_zsteps = 0
    morn_empty_zsteps = 0
    morn_hourly_total: dict[int, int] = defaultdict(int)
    morn_hourly_empty: dict[int, int] = defaultdict(int)

    # AHU ON/OFF and cost breakdown by time period
    periods = ("pre_start", "morning", "afternoon", "idle_overnight")
    per_steps = {p: 0 for p in periods}
    per_ahu_on = {p: 0 for p in periods}
    per_ahu_tot = {p: 0 for p in periods}
    per_gas_usd = {p: 0.0 for p in periods}
    per_elec_usd = {p: 0.0 for p in periods}
    per_score_sum = {p: 0.0 for p in periods}
    per_comf_sum = {p: 0.0 for p in periods}
    per_ener_sum = {p: 0.0 for p in periods}
    per_carb_sum = {p: 0.0 for p in periods}

    n_steps = 0
    for _ in range(steps):
        hour, day = policy._hour_day(obs)
        comfort_now = float(obs[policy.comfort_now_idx]) > 0.5 if policy.comfort_now_idx is not None else False

        raw_action = policy.get_action(obs)
        action = evaluate.validate_action(raw_action, action_spec)
        rel_mask = last_released[0]

        # Classify period using policy's own active flag + comfort_now + hour
        if not policy.last_is_active:
            period = "idle_overnight"
        elif not comfort_now:
            period = "pre_start"
        elif hour < 13.0:
            period = "morning"
        else:
            period = "afternoon"

        obs, reward, terminated, truncated, _ = env.step(action)
        ri, rr = captured[0], captured[1]

        p_loss = abs((w_p * float(rr.normalized_productivity_regret)) / w_sum)
        e_loss = abs((-w_e * float(rr.normalized_energy_cost)) / w_sum)
        c_loss = abs((-w_c * float(rr.normalized_carbon_emission)) / w_sum)
        total_comfort_loss_sum += p_loss

        per_steps[period] += 1
        per_ahu_on[period] += int(np.sum(action["discrete_action"][:K]))
        per_ahu_tot[period] += K
        per_gas_usd[period] += float(rr.natural_gas_energy_cost)
        per_elec_usd[period] += float(rr.electricity_energy_cost)
        per_score_sum[period] += abs(float(reward))
        per_comf_sum[period] += p_loss
        per_ener_sum[period] += e_loss
        per_carb_sum[period] += c_loss

        # Extract ground-truth per-zone occupancy & shortfall from RewardInfo (offline only!)
        zmap_ri = ri.zone_reward_infos
        true_occ = np.zeros(V, dtype=np.float64)
        z_sf = np.zeros(V, dtype=np.float64)
        for v, rid in enumerate(room_ids):
            zinfo = zmap_ri.get(rid)
            if zinfo is None:
                continue
            occ_v = float(zinfo.average_occupancy)
            true_occ[v] = occ_v
            if occ_v > 0.0:
                z_sf[v] = occ_v * _zone_shortfall(
                    float(zinfo.zone_air_temperature),
                    float(zinfo.heating_setpoint_temperature),
                    float(zinfo.cooling_setpoint_temperature),
                    5.0,
                )
        tot_occ_step = float(np.sum(true_occ))

        if comfort_now and hour < 13.0:
            hr_bin = int(math.floor(hour))
            n_emp = int(np.sum(true_occ < 0.5))
            morn_total_zsteps += V
            morn_empty_zsteps += n_emp
            morn_hourly_total[hr_bin] += V
            morn_hourly_empty[hr_bin] += n_emp
        elif comfort_now and hour >= 13.0:
            emp_mask = true_occ < 0.5
            occ_mask = ~emp_mask
            aft_total_zsteps += V
            aft_empty_zsteps += int(np.sum(emp_mask))
            aft_occ_zsteps += int(np.sum(occ_mask))
            aft_released_zsteps += int(np.sum(rel_mask))
            aft_tp_zsteps += int(np.sum(rel_mask & emp_mask))
            fp_mask = rel_mask & occ_mask
            aft_fp_zsteps += int(np.sum(fp_mask))
            if np.any(fp_mask) and tot_occ_step > 0.0:
                # Exact contribution of falsely released zones to step comfort loss:
                # normalized_productivity_regret = -sum(occ_v * sf_v) / tot_occ
                aft_fp_comfort_loss_sum += (w_p / w_sum) * (float(np.sum(z_sf[fp_mask])) / tot_occ_step)

            # Rejection breakdown on actual-empty afternoon zone-steps NOT released
            missed = emp_mask & (~rel_mask)
            n_missed = int(np.sum(missed))
            if n_missed > 0:
                if not jt.fit1_done:
                    rej_not_fit1 += n_missed
                elif jt.aft_arr_seen:
                    rej_aft_arr += n_missed
                elif jt.pending_dN > 0:
                    rej_pending_pos += n_missed
                else:
                    # Per-zone blocking reason
                    m_nest = missed & (jt.n_est > 0)
                    m_zero = missed & (jt.n_est == 0)
                    rej_n_est_pos += int(np.sum(m_nest))
                    tm = m_zero & jt.taint_morn
                    ta = m_zero & jt.taint_aft
                    rej_taint_both += int(np.sum(tm & ta))
                    rej_taint_morn += int(np.sum(tm & (~ta)))
                    rej_taint_aft += int(np.sum(ta & (~tm)))

        n_steps += 1
        if terminated or truncated:
            break

    wall_s = time.perf_counter() - t0
    tot_score = sum(per_score_sum.values()) / max(n_steps, 1)
    tot_gas = sum(per_gas_usd.values())
    tot_elec = sum(per_elec_usd.values())

    return {
        "scenario": scenario_key,
        "steps": n_steps,
        "wall_s": wall_s,
        "V": V,
        "K": K,
        "score": tot_score,
        "comfort_loss": total_comfort_loss_sum / max(n_steps, 1),
        "energy_loss": sum(per_ener_sum.values()) / max(n_steps, 1),
        "carbon_loss": sum(per_carb_sum.values()) / max(n_steps, 1),
        "fit1_done": bool(jt.fit1_done),
        "fit1_step": jump_stats.get("fit1_step", -1),
        "fit1_day": jump_stats.get("fit1_day", -1),
        "fit1_hour": jump_stats.get("fit1_hour_x100", -100) / 100.0,
        "fit2_done": bool(jt.fit2_done),
        "fit2_step": jump_stats.get("fit2_step", -1),
        "fit2_day": jump_stats.get("fit2_day", -1),
        "fit2_hour": jump_stats.get("fit2_hour_x100", -100) / 100.0,
        "fitted_params": [round(float(x), 4) for x in jt.params],
        "afternoon": {
            "total_zsteps": aft_total_zsteps,
            "actual_empty_zsteps": aft_empty_zsteps,
            "actual_empty_frac": aft_empty_zsteps / max(aft_total_zsteps, 1),
            "released_zsteps": aft_released_zsteps,
            "released_frac_of_all": aft_released_zsteps / max(aft_total_zsteps, 1),
            "true_pos_zsteps": aft_tp_zsteps,
            "empty_recall": aft_tp_zsteps / max(aft_empty_zsteps, 1),
            "false_pos_zsteps": aft_fp_zsteps,
            "false_release_rate_of_released": aft_fp_zsteps / max(aft_released_zsteps, 1),
            "false_release_rate_of_occupied": aft_fp_zsteps / max(aft_occ_zsteps, 1),
            "fp_comfort_loss": aft_fp_comfort_loss_sum / max(n_steps, 1),
            "fp_share_of_total_comfort": aft_fp_comfort_loss_sum / max(total_comfort_loss_sum, 1e-12),
        },
        "morning_opportunity": {
            "total_zsteps": morn_total_zsteps,
            "empty_zsteps": morn_empty_zsteps,
            "empty_frac": morn_empty_zsteps / max(morn_total_zsteps, 1),
            "by_hour_empty_frac": {
                str(h): round(morn_hourly_empty[h] / max(morn_hourly_total[h], 1), 4)
                for h in sorted(morn_hourly_total)
            },
        },
        "rejections_on_empty_aft": {
            "total_missed_empty": aft_empty_zsteps - aft_tp_zsteps,
            "not_fit1_done": rej_not_fit1,
            "aft_arr_seen": rej_aft_arr,
            "pending_dN_pos": rej_pending_pos,
            "n_est_gt_0": rej_n_est_pos,
            "taint_morn_only": rej_taint_morn,
            "taint_aft_only": rej_taint_aft,
            "taint_both": rej_taint_both,
        },
        "jump_event_stats": dict(jump_stats),
        "periods": {
            p: {
                "steps": per_steps[p],
                "ahu_on_frac": per_ahu_on[p] / max(per_ahu_tot[p], 1),
                "score_share": per_score_sum[p] / max(sum(per_score_sum.values()), 1e-12),
                "gas_share": per_gas_usd[p] / max(tot_gas, 1e-12) if tot_gas > 0 else 0.0,
                "elec_share": per_elec_usd[p] / max(tot_elec, 1e-12) if tot_elec > 0 else 0.0,
                "score_contrib": per_score_sum[p] / max(n_steps, 1),
                "comf_contrib": per_comf_sum[p] / max(n_steps, 1),
                "ener_contrib": per_ener_sum[p] / max(n_steps, 1),
                "carb_contrib": per_carb_sum[p] / max(n_steps, 1),
            }
            for p in periods
        },
        "overall_ahu_on_frac": sum(per_ahu_on.values()) / max(sum(per_ahu_tot.values()), 1),
    }


def print_report(results: list[dict[str, Any]]) -> None:
    for r in results:
        print(f"\n{'=' * 92}", flush=True)
        print(
            f"DIAGNOSTIC: {r['scenario']}  (V={r['V']}, K={r['K']}, steps={r['steps']}, wall={r['wall_s']:.1f}s)",
            flush=True,
        )
        print(
            f"  Score={r['score']:.5f} [C={r['comfort_loss']:.5f}, E={r['energy_loss']:.5f}, G={r['carbon_loss']:.5f}] | "
            f"Overall AHU ON={100*r['overall_ahu_on_frac']:.1f}%",
            flush=True,
        )
        print(
            f"  Fit1: done={r['fit1_done']} (step={r['fit1_step']}, day={r['fit1_day']}, hr={r['fit1_hour']:.2f}) | "
            f"Fit2: done={r['fit2_done']} (step={r['fit2_step']}, day={r['fit2_day']}, hr={r['fit2_hour']:.2f})",
            flush=True,
        )
        aft = r["afternoon"]
        print(
            f"  Afternoon (13-19): actual_empty={100*aft['actual_empty_frac']:.1f}%, "
            f"released={100*aft['released_frac_of_all']:.1f}%, "
            f"empty_recall={100*aft['empty_recall']:.1f}% ({aft['true_pos_zsteps']}/{aft['actual_empty_zsteps']})",
            flush=True,
        )
        print(
            f"  False releases   : {aft['false_pos_zsteps']} zsteps "
            f"({100*aft['false_release_rate_of_released']:.2f}% of released, "
            f"{100*aft['false_release_rate_of_occupied']:.2f}% of occ) -> "
            f"FP comfort loss={aft['fp_comfort_loss']:.6f} ({100*aft['fp_share_of_total_comfort']:.1f}% of total C)",
            flush=True,
        )
        morn = r["morning_opportunity"]
        hrs_str = ", ".join(f"{h}h:{100*v:.0f}%" for h, v in morn["by_hour_empty_frac"].items())
        print(
            f"  Morning (06-13)  : actual_empty={100*morn['empty_frac']:.1f}% ({morn['empty_zsteps']}/{morn['total_zsteps']}) | {hrs_str}",
            flush=True,
        )
        rej = r["rejections_on_empty_aft"]
        tot_m = max(rej["total_missed_empty"], 1)
        print(
            f"  Missed empty aft ({rej['total_missed_empty']} zsteps): "
            f"not_fit1={100*rej['not_fit1_done']/tot_m:.1f}%, "
            f"aft_arr={100*rej['aft_arr_seen']/tot_m:.1f}%, "
            f"pend_dN>0={100*rej['pending_dN_pos']/tot_m:.1f}%, "
            f"n_est>0={100*rej['n_est_gt_0']/tot_m:.1f}%, "
            f"taint_morn={100*rej['taint_morn_only']/tot_m:.1f}%, "
            f"taint_aft={100*rej['taint_aft_only']/tot_m:.1f}%, "
            f"taint_both={100*rej['taint_both']/tot_m:.1f}%",
            flush=True,
        )
        js = r["jump_event_stats"]
        print(
            f"  Jump events      : morn_ev={js.get('morn_arrival_events',0)} "
            f"(cat={js.get('morn_is_catastrophic',0)}, noisy={js.get('morn_is_noisy',0)}, "
            f"early={js.get('morn_is_early_ramp',0)}, dQrh>250_ev={js.get('morn_dqrh_gt_250_events',0)}/"
            f"z={js.get('morn_dqrh_gt_250_zones',0)}, aft_arr={js.get('aft_arr_triggered_events',0)}) | "
            f"aft_dep_ev={js.get('aft_departure_events',0)} "
            f"(margin_taint={js.get('aft_taint_margin_events',0)}, 70w_taint={js.get('aft_taint_70w_events',0)}, "
            f"confirm_cleared_z={js.get('aft_confirm_cleared_zones',0)})",
            flush=True,
        )
        print("  Period breakdown :", flush=True)
        for p, pv in r["periods"].items():
            print(
                f"    {p:<15} steps={pv['steps']:>4}  AHU_ON={100*pv['ahu_on_frac']:>5.1f}%  "
                f"score={pv['score_contrib']:.5f} ({100*pv['score_share']:>4.1f}%)  "
                f"gas={100*pv['gas_share']:>4.1f}%  elec={100*pv['elec_share']:>4.1f}%  "
                f"[C={pv['comf_contrib']:.5f}, E={pv['ener_contrib']:.5f}, G={pv['carb_contrib']:.5f}]",
                flush=True,
            )


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenarios", nargs="+", default=list(DEFAULT_SCENARIOS))
    ap.add_argument("--policy", default="v1_analytic", help="Policy name or comma-separated list of policy names.")
    ap.add_argument("--steps", type=int, default=2016)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--save-json", type=Path, default=PROJECT_ROOT / "results" / "diag_v1_analytic_7d.json")
    args = ap.parse_args()

    policies = [p.strip() for p in args.policy.split(",") if p.strip()]
    for p in policies:
        if p not in POLICY_CLASSES:
            raise ValueError(f"Unknown policy '{p}'. Choices: {sorted(POLICY_CLASSES.keys())}")
    jobs = [(sc, p) for sc in args.scenarios for p in policies]

    t0 = time.perf_counter()
    print(f"Running tracker diagnostics ({policies}) on {len(args.scenarios)} scenarios x {args.steps} steps (workers={args.workers})...", flush=True)
    results: list[dict[str, Any]] = []
    if args.workers > 1 and len(jobs) > 1:
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker) as pool:
            futs = {pool.submit(diagnose_one, sc, args.steps, pol): (sc, pol) for sc, pol in jobs}
            for fut in concurrent.futures.as_completed(futs):
                sc, pol = futs[fut]
                r = fut.result()
                r["policy"] = pol
                results.append(r)
                print(f"  completed {r['scenario']} [{pol}] in {r['wall_s']:.1f}s (score={r['score']:.5f})", flush=True)
    else:
        for sc, pol in jobs:
            r = diagnose_one(sc, args.steps, pol)
            r["policy"] = pol
            results.append(r)
            print(f"  completed {r['scenario']} [{pol}] in {r['wall_s']:.1f}s (score={r['score']:.5f})", flush=True)

    results.sort(key=lambda x: (args.scenarios.index(x["scenario"]), policies.index(x["policy"])))
    print_report(results)
    wall = time.perf_counter() - t0
    print(f"\nDiagnostics finished in {wall:.1f}s ({wall/60:.2f} min).", flush=True)

    args.save_json.parent.mkdir(parents=True, exist_ok=True)
    args.save_json.write_text(json.dumps({"steps": args.steps, "wall_s": wall, "results": results}, indent=2), encoding="utf-8")
    print(f"Saved diagnostics to {args.save_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
