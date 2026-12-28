#!/usr/bin/env python3
"""Phase 2B (Part 2) Step 1 Micro-Audit (offline, 576 steps = 2 days).

Measures:
  1.2 pre_start timing, 06:00 zone temps, MIN_DAMPER=0.10 / MIN_STATIC_PA=200 Pa shares,
      and reheat gas wasted on 30% OA / min-damper zones.
  1.3 Exact comparison of DigitalTwinJumpTracker._reconstruct_hvac(T_start, u_q2)
      against true simulator VAV/AHU/HWS step quantities on minneapolis_h1,
      plus exact failure reasons for _aft_confirm (why confirm_cleared == 0).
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
    ExpTzPolicy,
    MIN_DAMPER,
    MIN_STATIC_PA,
    RHO_CP_AIR,
    _assign_jump_exact,
)

HOLDOUT_DIR = PROJECT_ROOT / "smart_buildings" / "eval_splits" / "holdout_gen"


def audit_scenario(scenario_key: str, steps: int = 576, check_reconstruct: bool = False) -> dict[str, Any]:
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ[var] = "1"
    os.environ.setdefault("NUMBA_CACHE_DIR", str(_NUMBA_CACHE))

    t0 = time.perf_counter()
    cdir = HOLDOUT_DIR / scenario_key
    env = evaluate.load_hybrid_environment(cdir / "config.gin")
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0

    captured = [None, None]
    orig_cr = env.reward_function.compute_reward

    def _spy_cr(ri):
        rr = orig_cr(ri)
        captured[0] = ri
        captured[1] = rr
        return rr

    env.reward_function.compute_reward = _spy_cr

    obs, _ = env.reset()
    meta = evaluate.create_building_meta_data(env, cdir)
    action_spec = env.action_spec()
    policy = ExpTzPolicy(meta, action_spec)
    jt = policy.jump_tracker
    assert jt is not None

    sim = env.building.simulator
    hvac = sim._hvac
    ahus = hvac.air_handler._ahus
    vavs = hvac._vavs
    hws = hvac.hot_water_system
    vav_list = [vavs[vid] for vid in policy.vav_ids]

    # Spy on simulator true step HVAC quantities (during execute_step_sim!)
    true_step_hvac: list[dict[str, Any]] = []
    if check_reconstruct:
        orig_exec = sim.execute_step_sim

        def _spy_exec(*args, **kwargs):
            # Snapshot pre-step tank temp
            tw_pre = float(hws._heat_source.supply_water_temperature_sensor)
            res = orig_exec(*args, **kwargs)
            tw_post = float(hws._heat_source.supply_water_temperature_sensor)
            G_true = np.array([RHO_CP_AIR * float(v.flow_rate_demand) for v in vav_list], dtype=np.float64)
            # Supply air temp per VAV from its AHU
            Tsup_true = np.array(
                [float(v.air_handler.supply_air_temperature_sensor) for v in vav_list], dtype=np.float64
            )
            # Note: compute_reheat_energy_rate during step used pre-draw tank temp (before apply_heat_draw!)
            Qrh_true_pre = np.array(
                [float(v.compute_reheat_energy_rate(Tsup_true[i], tw_pre)) for i, v in enumerate(vav_list)],
                dtype=np.float64,
            )
            Qrh_true_post = np.array(
                [float(v.compute_reheat_energy_rate(Tsup_true[i], tw_post)) for i, v in enumerate(vav_list)],
                dtype=np.float64,
            )
            damp_true = np.array([float(v.damper_setting) for v in vav_list], dtype=np.float64)
            valve_true = np.array([float(v.reheat_valve_setting) for v in vav_list], dtype=np.float64)
            dp_true = float(hws.differential_pressure_sensor)
            pstat_true = np.array([float(a.supply_air_static_pressure_sensor) for a in ahus], dtype=np.float64)
            ahu_on_true = np.array([1.0 if a.supply_air_static_pressure_sensor > 0.0 else 0.0 for a in ahus])
            true_step_hvac.append(
                {
                    "tw_pre": tw_pre,
                    "tw_post": tw_post,
                    "G": G_true,
                    "Tsup": Tsup_true,
                    "Qrh_pre": Qrh_true_pre,
                    "Qrh_post": Qrh_true_post,
                    "damp": damp_true,
                    "valve": valve_true,
                    "dp": dp_true,
                    "pstat": pstat_true,
                    "ahu_on": ahu_on_true,
                }
            )
            return res

        sim.execute_step_sim = _spy_exec

    # Spy on _reconstruct_hvac and _aft_confirm
    recon_errs: list[dict[str, float]] = []
    aft_confirm_log: dict[str, int] = defaultdict(int)

    if check_reconstruct:
        orig_recon = jt._reconstruct_hvac

        def _spy_recon(T_start, u_entry):
            G_r, Tsup_r, Qrh_r, oat_z, cm_step = orig_recon(T_start, u_entry)
            # Notice jt.observe runs at step t AFTER env.step(t-1) completed!
            # Which simulator step does u_q2 correspond to?
            # u_q1 was pushed at t-1 (action for step t-1 -> obs t), u_q2 was pushed at t-2 (action for step t-2 -> obs t-1)!
            # Wait: let's compare against BOTH true_step_hvac[-1] (step t-1) AND true_step_hvac[-2] (step t-2)!
            if len(true_step_hvac) >= 2:
                tr_m1 = true_step_hvac[-1]  # step that JUST produced t_obs (t-1 -> t)
                tr_m2 = true_step_hvac[-2]  # step BEFORE that (t-2 -> t-1)
                recon_errs.append(
                    {
                        "step": jt.step_idx,
                        "tw_used": float(u_entry[1]),
                        "tw_m1_pre": tr_m1["tw_pre"],
                        "tw_m2_pre": tr_m2["tw_pre"],
                        "err_G_m1": float(np.max(np.abs(G_r - tr_m1["G"]))),
                        "err_G_m2": float(np.max(np.abs(G_r - tr_m2["G"]))),
                        "err_Tsup_m1": float(np.max(np.abs(Tsup_r - tr_m1["Tsup"]))),
                        "err_Tsup_m2": float(np.max(np.abs(Tsup_r - tr_m2["Tsup"]))),
                        "err_Qrh_m1": float(np.max(np.abs(Qrh_r - tr_m1["Qrh_pre"]))),
                        "err_Qrh_m2": float(np.max(np.abs(Qrh_r - tr_m2["Qrh_pre"]))),
                        "mean_Qrh_m1": float(np.mean(np.abs(Qrh_r - tr_m1["Qrh_pre"]))),
                        "mean_Qrh_m2": float(np.mean(np.abs(Qrh_r - tr_m2["Qrh_pre"]))),
                        "max_Qrh_true_m1": float(np.max(tr_m1["Qrh_pre"])),
                        "max_Qrh_true_m2": float(np.max(tr_m2["Qrh_pre"])),
                    }
                )
            return G_r, Tsup_r, Qrh_r, oat_z, cm_step

        jt._reconstruct_hvac = _spy_recon

        orig_obs = jt.observe

        def _spy_obs(t_obs, oat_ahu, raw_occ, hour, day, comfort_now):
            ac = jt._aft_confirm
            if ac is not None:
                aft_confirm_log["total_pending_confirm"] += 1
                if jt.pending_dN != 0:
                    aft_confirm_log["fail_pending_dN_nonzero"] += 1
                else:
                    # Also check what happens inside observe
                    pass
            before_ac = jt._aft_confirm
            ta_before = jt.taint_aft.copy()
            res = orig_obs(t_obs, oat_ahu, raw_occ, hour, day, comfort_now)
            if before_ac is None and jt._aft_confirm is not None:
                aft_confirm_log["created_aft_confirm"] += 1
            if before_ac is not None:
                cleared = int(np.sum(ta_before & (~jt.taint_aft)))
                if cleared > 0:
                    aft_confirm_log["cleared_success"] += 1
                elif jt.pending_dN == 0:
                    aft_confirm_log["failed_criteria_or_cm"] += 1
            return res

        jt.observe = _spy_obs

    # 1.2 Tracking structures
    prestart_first_on: dict[tuple[int, int], float] = {}  # (day, ahu_k) -> earliest hour ON
    at_0600_temps: list[dict[str, Any]] = []
    prestart_steps_in_band = 0
    prestart_total_zsteps = 0

    on_zsteps = 0
    on_min_damper_zsteps = 0
    on_ahu_steps = 0
    on_min_pstat_ahu_steps = 0
    on_qrh_total_W = 0.0
    on_qrh_min_damper_W = 0.0
    on_qrh_above_band_min_damper_W = 0.0
    on_qrh_oa_tax_est_W = 0.0  # heat needed to lift 30% OA from OAT to T_zone on min-damper zones

    V = policy.V
    K = policy.K
    for s_idx in range(steps):
        hour, day = policy._hour_day(obs)
        comfort_now = float(obs[policy.comfort_now_idx]) > 0.5
        t_obs = obs[policy.z_temp_obs].astype(np.float64) * policy.zt_std + policy.zt_mean
        oat = float(obs[policy.a_oat_idx[0]])

        raw_act = policy.get_action(obs)
        action = evaluate.validate_action(raw_act, action_spec)
        disc = action["discrete_action"]
        cont = action["continuous_action"]

        # Pre-start profiling
        if (not comfort_now) and policy.last_is_active:
            prestart_total_zsteps += V
            prestart_steps_in_band += int(np.sum(t_obs >= policy.comfort_lo))
            for k in range(K):
                if disc[k] == 1 and (day, k) not in prestart_first_on:
                    prestart_first_on[(day, k)] = round(hour, 2)

        # Snapshot right at 06:00 on weekdays
        if day < 5 and abs(hour - 6.0) < 0.05:
            at_0600_temps.append(
                {
                    "step": s_idx,
                    "day": day,
                    "oat_C": round(oat - 273.15, 1),
                    "min_T": round(float(np.min(t_obs)), 2),
                    "mean_T": round(float(np.mean(t_obs)), 2),
                    "max_T": round(float(np.max(t_obs)), 2),
                    "pct_below_294": round(100.0 * float(np.mean(t_obs < 294.0)), 1),
                }
            )

        # Morning / afternoon ON profiling
        if comfort_now and policy.last_is_active:
            tw_now = float(hws._heat_source.supply_water_temperature_sensor)
            for k in range(K):
                if disc[k] == 1:
                    on_ahu_steps += 1
                    p_cmd = 0.5 * (float(cont[policy.a_pres_act[k]]) + 1.0) * (policy.sp_hi - policy.sp_lo) + policy.sp_lo
                    if p_cmd <= MIN_STATIC_PA + 5.0:
                        on_min_pstat_ahu_steps += 1

        obs, reward, terminated, truncated, _ = env.step(action)

        # After step, inspect true damper / reheat on ON AHUs during comfort_now
        if comfort_now and policy.last_is_active:
            tw_post = float(hws._heat_source.supply_water_temperature_sensor)
            for v_i, vav in enumerate(vav_list):
                k = int(policy.zone_to_ahu_arr[v_i])
                if disc[k] == 1:
                    on_zsteps += 1
                    d_actual = float(vav.damper_setting)
                    t_sup = float(vav.air_handler.supply_air_temperature_sensor)
                    q_rh = float(vav.compute_reheat_energy_rate(t_sup, tw_post))
                    on_qrh_total_W += q_rh
                    if d_actual <= MIN_DAMPER + 1e-3:
                        on_min_damper_zsteps += 1
                        on_qrh_min_damper_W += q_rh
                        if t_obs[v_i] >= policy.comfort_lo + 0.05:
                            on_qrh_above_band_min_damper_W += q_rh
                        # 30% OA cooling load introduced into this min-damper zone:
                        flow = float(vav.flow_rate_demand)
                        rec = float(vav.air_handler.recirculation)
                        oa_cooling = (1.0 - rec) * RHO_CP_AIR * flow * max(t_obs[v_i] - oat, 0.0)
                        on_qrh_oa_tax_est_W += oa_cooling

        if terminated or truncated:
            break

    recon_summary = {}
    if recon_errs:
        recon_summary = {
            "n_steps_checked": len(recon_errs),
            "median_max_err_G_vs_m1": round(float(np.median([x["err_G_m1"] for x in recon_errs])), 2),
            "median_max_err_G_vs_m2": round(float(np.median([x["err_G_m2"] for x in recon_errs])), 2),
            "p90_max_err_G_vs_m1": round(float(np.percentile([x["err_G_m1"] for x in recon_errs], 90)), 2),
            "p90_max_err_G_vs_m2": round(float(np.percentile([x["err_G_m2"] for x in recon_errs], 90)), 2),
            "median_max_err_Tsup_vs_m1": round(float(np.median([x["err_Tsup_m1"] for x in recon_errs])), 3),
            "median_max_err_Tsup_vs_m2": round(float(np.median([x["err_Tsup_m2"] for x in recon_errs])), 3),
            "median_max_err_Qrh_vs_m1": round(float(np.median([x["err_Qrh_m1"] for x in recon_errs])), 1),
            "median_max_err_Qrh_vs_m2": round(float(np.median([x["err_Qrh_m2"] for x in recon_errs])), 1),
            "p90_max_err_Qrh_vs_m1": round(float(np.percentile([x["err_Qrh_m1"] for x in recon_errs], 90)), 1),
            "p90_max_err_Qrh_vs_m2": round(float(np.percentile([x["err_Qrh_m2"] for x in recon_errs], 90)), 1),
            "mean_abs_err_Qrh_vs_m1": round(float(np.mean([x["mean_Qrh_m1"] for x in recon_errs])), 1),
            "mean_abs_err_Qrh_vs_m2": round(float(np.mean([x["mean_Qrh_m2"] for x in recon_errs])), 1),
            "sample_high_err_m2": sorted(recon_errs, key=lambda x: -x["err_Qrh_m2"])[:5],
            "sample_high_err_m1": sorted(recon_errs, key=lambda x: -x["err_Qrh_m1"])[:5],
        }

    return {
        "scenario": scenario_key,
        "wall_s": round(time.perf_counter() - t0, 1),
        "prestart_first_on": {f"d{d}_ahu{k}": h for (d, k), h in sorted(prestart_first_on.items())},
        "at_0600_temps": at_0600_temps,
        "prestart_frac_already_ge_294": round(100.0 * prestart_steps_in_band / max(prestart_total_zsteps, 1), 1),
        "on_min_damper_frac": round(100.0 * on_min_damper_zsteps / max(on_zsteps, 1), 1),
        "on_min_pstat_frac": round(100.0 * on_min_pstat_ahu_steps / max(on_ahu_steps, 1), 1),
        "on_qrh_min_damper_share": round(100.0 * on_qrh_min_damper_W / max(on_qrh_total_W, 1.0), 1),
        "on_qrh_above_band_min_damper_share": round(100.0 * on_qrh_above_band_min_damper_W / max(on_qrh_total_W, 1.0), 1),
        "on_oa_tax_vs_total_qrh_pct": round(100.0 * on_qrh_oa_tax_est_W / max(on_qrh_total_W, 1.0), 1),
        "recon_summary": recon_summary,
        "aft_confirm_log": dict(aft_confirm_log),
    }


def main() -> int:
    t0 = time.perf_counter()
    with concurrent.futures.ProcessPoolExecutor(max_workers=2) as pool:
        f1 = pool.submit(audit_scenario, "building_holdout_0704/minneapolis_h1", 576, True)
        f2 = pool.submit(audit_scenario, "building_holdout_0701/fairbanks_h1", 576, False)
        r1, r2 = f1.result(), f2.result()

    for r in (r1, r2):
        print(f"\n{'=' * 88}", flush=True)
        print(f"MICRO-AUDIT: {r['scenario']} (wall={r['wall_s']}s)", flush=True)
        print(f"  pre_start first ON hour : {r['prestart_first_on']}", flush=True)
        print(f"  pre_start zsteps >=294K : {r['prestart_frac_already_ge_294']}%", flush=True)
        print(f"  06:00 zone temp snaps   : {r['at_0600_temps']}", flush=True)
        print(
            f"  ON steps MIN_DAMPER=0.10: {r['on_min_damper_frac']}% of zsteps | "
            f"MIN_STATIC_PA=200Pa: {r['on_min_pstat_frac']}% of AHU-steps",
            flush=True,
        )
        print(
            f"  Reheat gas share on MIN_DAMPER zones: {r['on_qrh_min_damper_share']}% "
            f"(already >294.05K: {r['on_qrh_above_band_min_damper_share']}%) | "
            f"30% OA cooling load on min-damper zones = {r['on_oa_tax_vs_total_qrh_pct']}% of total Q_rh",
            flush=True,
        )
        if r["recon_summary"]:
            rs = r["recon_summary"]
            print(f"  --- _reconstruct_hvac vs TRUE sim (m1=just-completed step, m2=1-step-older) ---", flush=True)
            print(
                f"    G error (W/K)   : median max vs m1={rs['median_max_err_G_vs_m1']} (p90={rs['p90_max_err_G_vs_m1']}) | "
                f"vs m2={rs['median_max_err_G_vs_m2']} (p90={rs['p90_max_err_G_vs_m2']})",
                flush=True,
            )
            print(
                f"    Tsup error (K)  : median max vs m1={rs['median_max_err_Tsup_vs_m1']} | vs m2={rs['median_max_err_Tsup_vs_m2']}",
                flush=True,
            )
            print(
                f"    Q_rh error (W)  : median max vs m1={rs['median_max_err_Qrh_vs_m1']} (p90={rs['p90_max_err_Qrh_vs_m1']}, mean={rs['mean_abs_err_Qrh_vs_m1']}) | "
                f"vs m2={rs['median_max_err_Qrh_vs_m2']} (p90={rs['p90_max_err_Qrh_vs_m2']}, mean={rs['mean_abs_err_Qrh_vs_m2']})",
                flush=True,
            )
            print("    Top 3 Q_rh mismatches vs m2 (u_q2 alignment):", flush=True)
            for s in rs["sample_high_err_m2"][:3]:
                print(f"      step={s['step']} tw_used={s['tw_used']:.2f} tw_m2={s['tw_m2_pre']:.2f} tw_m1={s['tw_m1_pre']:.2f} err_G_m2={s['err_G_m2']:.1f} err_Tsup_m2={s['err_Tsup_m2']:.2f} err_Qrh_m2={s['err_Qrh_m2']:.1f}W (err_m1={s['err_Qrh_m1']:.1f}W)", flush=True)
            print(f"  --- _aft_confirm log: {r['aft_confirm_log']} ---", flush=True)
    print(f"\nTotal micro-audit wall time: {time.perf_counter() - t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
