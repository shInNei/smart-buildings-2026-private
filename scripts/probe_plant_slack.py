#!/usr/bin/env python3
"""Phase 3B Step 3 — Tier 2C Offline Plant-Level Control Slack Audit (NO policy changes).

Runs v2_slab65_cool for 7 days (2,016 steps) on:
  - building_holdout_0704/minneapolis_h1
  - building_holdout_0701/fairbanks_h1
  - building_holdout_0710/phoenix_h2
  - building_holdout_0704/singapore_h1

Reports:
  1. Legal action bounds & % of active steps sitting at min/max bounds (T_sup, T_water, P_stat, recirc, damper, valve, dp).
  2. Exact score breakdown into: boiler gas, chiller elec, fan elec, pump elec, and comfort.
  3. Cubic fan & P_stat > 200 Pa bottleneck: % steps > 200 Pa, mean/p95 P_stat, fan % of score,
     outlier zone ratios (max/median, max/p90), and rough fan+OA loss driven by 1-2 outlier zones.
  4. Simultaneous heating & cooling, T_sup slack in pure cooling, T_water slack in peak heating.
  5. 06:00-07:00 vs rest-of-day comfort loss and occupied vs unoccupied status of <294K zones at 06:00.

Usage:
    python scripts/probe_plant_slack.py --steps 2016 --workers 3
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
from typing import Any

import numpy as np

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from smart_buildings import evaluate
from smart_buildings.policies.v1_hml import (
    DESIGN_STATIC_PA,
    DT_SEC,
    FAN_EFF,
    MAX_AIR_FLOW_VAV,
    MIN_DAMPER,
    MIN_STATIC_PA,
    V2Slab65CoolPolicy,
)

HOLDOUT_DIR = PROJECT_ROOT / "smart_buildings" / "eval_splits" / "holdout_gen"
DEFAULT_SCENARIOS = (
    "building_holdout_0704/minneapolis_h1",
    "building_holdout_0701/fairbanks_h1",
    "building_holdout_0710/phoenix_h2",
    "building_holdout_0704/singapore_h1",
)


def _init_worker() -> None:
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ[var] = "1"
    os.environ.setdefault("NUMBA_CACHE_DIR", str(_NUMBA_CACHE))


def audit_one(task: tuple[str, int]) -> dict[str, Any]:
    sc, steps = task
    _init_worker()
    t0 = time.perf_counter()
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

    rf = env.reward_function
    w_p = float(rf.productivity_weight)
    w_e = float(rf.energy_cost_weight)
    w_c = float(rf.carbon_emission_weight)
    w_sum = w_p + w_e + w_c

    sim = env.building.simulator
    ahus = sim._hvac.air_handler._ahus
    vavs = [sim._hvac._vavs[vid] for vid in policy.vav_ids]
    hws = sim._hvac.hot_water_system
    room_ids = list(policy.room_ids)

    # Action bounds summary (native)
    act_bounds = {
        "n_discrete": int(meta["n_discrete_action"]),
        "n_continuous": int(meta["n_continuous_action"]),
        "sat_sp_K": [policy.sat_lo, policy.sat_hi],
        "p_stat_Pa": [policy.sp_lo, policy.sp_hi],
        "recirc_frac": [0.0, 0.70],
        "wt_sp_K": [policy.wt_lo, policy.wt_hi],
        "dp_bar": [policy.dp_lo, policy.dp_hi],
        "vav_damper": [0.10, 1.0],
        "vav_reheat_valve": [0.0, 1.0],
    }

    # Exact score attribution via cost/carbon rates per component
    c_sum = 0.0
    e_sum = 0.0
    g_sum = 0.0
    comp_score = {"boiler_gas": 0.0, "chiller_elec": 0.0, "fan_elec": 0.0, "pump_elec": 0.0, "comfort": 0.0}

    # Bound saturation counters (on active AHU / HWS steps)
    ahu_on_steps = 0
    sat_at_lo = 0
    sat_at_hi = 0
    pstat_at_lo = 0
    pstat_gt200 = 0
    pstat_at_hi = 0
    recirc_at_max = 0
    recirc_at_min = 0
    pstat_vals: list[float] = []

    hws_on_steps = 0
    wt_at_lo = 0
    wt_at_hi = 0
    dp_at_hi = 0

    z_on_steps = 0
    damp_at_lo = 0
    damp_at_hi = 0
    valve_pos = 0
    valve_at_hi = 0

    # Cubic fan / outlier-zone diagnostics (on AHU-ON steps where P_stat > 200 Pa)
    max_med_ratios: list[float] = []
    max_p90_ratios: list[float] = []
    fan_excess_1z_score = 0.0
    fan_excess_2z_score = 0.0
    fan_total_on_score = 0.0

    # Simultaneous heat & cool / T_sup & T_water slack
    sim_hc_ahu_steps = 0
    sim_hc_cool_kwh = 0.0
    pure_cool_ahu_steps = 0
    pure_cool_sat_gt_lo = 0
    peak_heat_steps = 0
    peak_heat_wt_lt_max = 0

    # Comfort hourly + 06:00 occupied vs unoccupied cold zones
    c_06_07 = 0.0
    c_by_hr = [0.0] * 24
    cold06_occ = 0
    cold06_unocc = 0
    tot06_occ = 0
    tot06_unocc = 0

    for _ in range(steps):
        hr, dow = policy._hour_day(obs)
        is_wd = dow < 5
        ts_start = env.building.current_timestamp
        raw_act = policy.get_action(obs)
        act = evaluate.validate_action(raw_act, spec)
        obs, _, term, trunc, _ = env.step(act)
        ts_end = env.building.current_timestamp
        ri, rr = cap

        c_step = (w_p * max(-float(rr.normalized_productivity_regret), 0.0)) / w_sum
        e_step = (w_e * max(float(rr.normalized_energy_cost), 0.0)) / w_sum
        g_step = (w_c * max(float(rr.normalized_carbon_emission), 0.0)) / w_sum
        c_sum += c_step
        e_sum += e_step
        g_sum += g_step
        comp_score["comfort"] += c_step
        c_by_hr[int(hr) % 24] += c_step
        if 6.0 <= hr < 7.0:
            c_06_07 += c_step

        # Exact per-component electricity & gas cost + carbon shares
        gas_w = sum(max(float(b.natural_gas_heating_energy_rate), 0.0) for b in ri.boiler_reward_infos.values())
        pump_w = sum(abs(float(b.pump_electrical_energy_rate)) for b in ri.boiler_reward_infos.values())
        fan_w = sum(abs(float(a.blower_electrical_energy_rate)) for a in ri.air_handler_reward_infos.values())
        chill_w = sum(abs(float(a.air_conditioning_electrical_energy_rate)) for a in ri.air_handler_reward_infos.values())

        # Exact USD & kgC via reward_function's own cost models
        ec = rf._electricity_energy_cost
        gc = rf._natural_gas_energy_cost
        usd_gas = float(gc.cost(ts_start, ts_end, gas_w)) if gas_w > 0 else 0.0
        usd_chill = float(ec.cost(ts_start, ts_end, chill_w)) if chill_w > 0 else 0.0
        usd_fan = float(ec.cost(ts_start, ts_end, fan_w)) if fan_w > 0 else 0.0
        usd_pump = float(ec.cost(ts_start, ts_end, pump_w)) if pump_w > 0 else 0.0
        tot_usd = max(usd_gas + usd_chill + usd_fan + usd_pump, 1e-12)

        kg_gas = float(gc.carbon(ts_start, ts_end, gas_w)) if gas_w > 0 else 0.0
        kg_chill = float(ec.carbon(ts_start, ts_end, chill_w)) if chill_w > 0 else 0.0
        kg_fan = float(ec.carbon(ts_start, ts_end, fan_w)) if fan_w > 0 else 0.0
        kg_pump = float(ec.carbon(ts_start, ts_end, pump_w)) if pump_w > 0 else 0.0
        tot_kg = max(kg_gas + kg_chill + kg_fan + kg_pump, 1e-12)

        s_gas = e_step * (usd_gas / tot_usd) + g_step * (kg_gas / tot_kg)
        s_chill = e_step * (usd_chill / tot_usd) + g_step * (kg_chill / tot_kg)
        s_fan = e_step * (usd_fan / tot_usd) + g_step * (kg_fan / tot_kg)
        s_pump = e_step * (usd_pump / tot_usd) + g_step * (kg_pump / tot_kg)
        comp_score["boiler_gas"] += s_gas
        comp_score["chiller_elec"] += s_chill
        comp_score["fan_elec"] += s_fan
        comp_score["pump_elec"] += s_pump

        # Action bound saturation & outlier zone P_stat analysis
        disc = act["discrete_action"]
        cont = act["continuous_action"]
        hws_on = int(disc[policy.water_disc_act]) > 0
        wt_cmd = policy.wt_lo + 0.5 * (float(cont[policy.water_temp_act]) + 1.0) * (policy.wt_hi - policy.wt_lo)
        dp_cmd = policy.dp_lo + 0.5 * (float(cont[policy.water_dp_act]) + 1.0) * (policy.dp_hi - policy.dp_lo)
        if hws_on:
            hws_on_steps += 1
            if wt_cmd <= policy.wt_lo + 0.5:
                wt_at_lo += 1
            if wt_cmd >= policy.wt_hi - 0.5:
                wt_at_hi += 1
            if dp_cmd >= policy.dp_hi - 0.2:
                dp_at_hi += 1
            if gas_w > 50000.0:
                peak_heat_steps += 1
                if float(hws._heat_source.supply_water_temperature_sensor) < policy.wt_hi - 2.0:
                    peak_heat_wt_lt_max += 1

        # Per-AHU analysis
        ahu_fan_list = [abs(float(a.blower_electrical_energy_rate)) for a in ri.air_handler_reward_infos.values()]
        ahu_chill_list = [abs(float(a.air_conditioning_electrical_energy_rate)) for a in ri.air_handler_reward_infos.values()]
        tot_fan_step = max(sum(ahu_fan_list), 1e-9)

        for k in range(policy.K):
            if int(disc[k]) <= 0:
                continue
            ahu_on_steps += 1
            sat_cmd = policy.sat_lo + 0.5 * (float(cont[policy.a_temp_act[k]]) + 1.0) * (policy.sat_hi - policy.sat_lo)
            ps_cmd = max(MIN_STATIC_PA, policy.sp_lo + 0.5 * (float(cont[policy.a_pres_act[k]]) + 1.0) * (policy.sp_hi - policy.sp_lo))
            rec_cmd = min(0.70, max(0.0, 0.5 * (float(cont[policy.a_recirc_act[k]]) + 1.0)))
            pstat_vals.append(ps_cmd)
            if sat_cmd <= policy.sat_lo + 0.2:
                sat_at_lo += 1
            if sat_cmd >= policy.sat_hi - 0.2:
                sat_at_hi += 1
            if ps_cmd <= MIN_STATIC_PA + 1.0:
                pstat_at_lo += 1
            else:
                pstat_gt200 += 1
            if ps_cmd >= policy.sp_hi - 5.0:
                pstat_at_hi += 1
            if rec_cmd >= 0.695:
                recirc_at_max += 1
            if rec_cmd <= 0.01:
                recirc_at_min += 1

            zpos = policy.ahu_zones[k]
            z_flows = np.array([float(vavs[vi].flow_rate_demand) for vi in zpos], dtype=np.float64)
            z_damps = np.array([float(vavs[vi].damper_setting) for vi in zpos], dtype=np.float64)
            z_valves = np.array([float(vavs[vi].reheat_valve_setting) for vi in zpos], dtype=np.float64)
            z_on_steps += len(zpos)
            damp_at_lo += int(np.sum(z_damps <= MIN_DAMPER + 0.005))
            damp_at_hi += int(np.sum(z_damps >= 0.995))
            valve_pos += int(np.sum(z_valves > 0.005))
            valve_at_hi += int(np.sum(z_valves >= 0.995))

            has_rh = bool(np.any(z_valves > 0.01)) and hws_on
            c_w_k = ahu_chill_list[k] if k < len(ahu_chill_list) else 0.0
            f_w_k = ahu_fan_list[k] if k < len(ahu_fan_list) else 0.0
            if c_w_k > 100.0 and has_rh:
                sim_hc_ahu_steps += 1
                sim_hc_cool_kwh += c_w_k * DT_SEC / 3.6e6
            if c_w_k > 100.0 and (not has_rh):
                pure_cool_ahu_steps += 1
                if sat_cmd > policy.sat_lo + 0.3:
                    pure_cool_sat_gt_lo += 1

            s_fan_k = s_fan * (f_w_k / tot_fan_step)
            fan_total_on_score += s_fan_k
            if ps_cmd > MIN_STATIC_PA + 1.0 and len(z_flows) >= 3:
                sf = np.sort(z_flows)
                f_max = float(sf[-1])
                f_med = max(float(np.median(sf)), 1e-4)
                f_p90 = max(float(np.percentile(sf, 90)), 1e-4)
                max_med_ratios.append(f_max / f_med)
                max_p90_ratios.append(f_max / f_p90)
                # Counterfactual P_stat if 1 or 2 worst zones capped to 2nd/3rd highest zone flow
                p_no1 = max(MIN_STATIC_PA, DESIGN_STATIC_PA * (float(sf[-2]) / MAX_AIR_FLOW_VAV) ** 2)
                p_no2 = max(MIN_STATIC_PA, DESIGN_STATIC_PA * (float(sf[-3]) / MAX_AIR_FLOW_VAV) ** 2)
                fan_excess_1z_score += s_fan_k * max(0.0, 1.0 - p_no1 / ps_cmd)
                fan_excess_2z_score += s_fan_k * max(0.0, 1.0 - p_no2 / ps_cmd)

        if is_wd and abs(hr - 6.0) < 0.05:
            for rid in room_ids:
                zd = ri.zone_reward_infos[rid]
                occ = float(zd.average_occupancy) > 0.5
                cold = float(zd.zone_air_temperature) < 294.0
                if occ:
                    tot06_occ += 1
                    if cold:
                        cold06_occ += 1
                else:
                    tot06_unocc += 1
                    if cold:
                        cold06_unocc += 1

        if term or trunc:
            break

    n = max(steps, 1)
    tot_score = (c_sum + e_sum + g_sum) / n
    return {
        "scenario": sc,
        "steps": steps,
        "wall_s": time.perf_counter() - t0,
        "score": tot_score,
        "C": c_sum / n,
        "E": e_sum / n,
        "G": g_sum / n,
        "act_bounds": act_bounds,
        "component_score": {k: v / n for k, v in comp_score.items()},
        "component_share": {k: (v / n) / max(tot_score, 1e-12) for k, v in comp_score.items()},
        "bound_saturation": {
            "ahu_on_steps": ahu_on_steps,
            "sat_at_lo": sat_at_lo / max(ahu_on_steps, 1),
            "sat_at_hi": sat_at_hi / max(ahu_on_steps, 1),
            "pstat_at_200": pstat_at_lo / max(ahu_on_steps, 1),
            "pstat_gt_200": pstat_gt200 / max(ahu_on_steps, 1),
            "pstat_at_2000": pstat_at_hi / max(ahu_on_steps, 1),
            "recirc_at_070": recirc_at_max / max(ahu_on_steps, 1),
            "recirc_at_000": recirc_at_min / max(ahu_on_steps, 1),
            "hws_on_steps": hws_on_steps,
            "wt_at_310": wt_at_lo / max(hws_on_steps, 1),
            "wt_at_350": wt_at_hi / max(hws_on_steps, 1),
            "dp_at_20": dp_at_hi / max(hws_on_steps, 1),
            "damp_at_010": damp_at_lo / max(z_on_steps, 1),
            "damp_at_100": damp_at_hi / max(z_on_steps, 1),
            "valve_pos": valve_pos / max(z_on_steps, 1),
            "valve_at_100": valve_at_hi / max(z_on_steps, 1),
        },
        "fan_bottleneck": {
            "mean_pstat_pa": float(np.mean(pstat_vals)) if pstat_vals else 0.0,
            "p95_pstat_pa": float(np.percentile(pstat_vals, 95)) if pstat_vals else 0.0,
            "mean_max_over_med": float(np.mean(max_med_ratios)) if max_med_ratios else 0.0,
            "mean_max_over_p90": float(np.mean(max_p90_ratios)) if max_p90_ratios else 0.0,
            "fan_excess_1z_score": fan_excess_1z_score / n,
            "fan_excess_1z_pct_score": (fan_excess_1z_score / n) / max(tot_score, 1e-12),
            "fan_excess_2z_score": fan_excess_2z_score / n,
            "fan_excess_2z_pct_score": (fan_excess_2z_score / n) / max(tot_score, 1e-12),
        },
        "sim_hc_and_slack": {
            "sim_hc_ahu_frac": sim_hc_ahu_steps / max(ahu_on_steps, 1),
            "sim_hc_cool_kwh": sim_hc_cool_kwh,
            "pure_cool_sat_gt_lo_frac": pure_cool_sat_gt_lo / max(pure_cool_ahu_steps, 1),
            "peak_heat_wt_lt_max_frac": peak_heat_wt_lt_max / max(peak_heat_steps, 1),
        },
        "comfort_0607": {
            "c_06_07_share": c_06_07 / max(c_sum, 1e-12),
            "c_by_hr": [round(x / n, 6) for x in c_by_hr],
            "cold06_occ_frac": cold06_occ / max(tot06_occ, 1),
            "cold06_unocc_frac": cold06_unocc / max(tot06_unocc, 1),
            "cold06_occ_counts": [cold06_occ, tot06_occ],
            "cold06_unocc_counts": [cold06_unocc, tot06_unocc],
        },
    }


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scenarios", nargs="+", default=list(DEFAULT_SCENARIOS))
    ap.add_argument("--steps", type=int, default=2016)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--save-json", type=Path, default=PROJECT_ROOT / "results" / "probe_plant_slack.json")
    args = ap.parse_args()

    t0 = time.perf_counter()
    print(f"Running Tier 2C plant slack audit on {len(args.scenarios)} scenarios x {args.steps} steps (workers={args.workers})...", flush=True)
    res: list[dict[str, Any]] = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker) as pool:
        futs = {pool.submit(audit_one, (sc, args.steps)): sc for sc in args.scenarios}
        for fut in concurrent.futures.as_completed(futs):
            r = fut.result()
            res.append(r)
            print(f"  done {r['scenario']} (score={r['score']:.5f}, wall={r['wall_s']:.1f}s)", flush=True)
    res.sort(key=lambda x: args.scenarios.index(x["scenario"]))

    print("\n=== TIER 2C PLANT-LEVEL CONTROL SLACK AUDIT (v2_slab65_cool, 7d) ===", flush=True)
    print("Action bounds:", res[0]["act_bounds"], flush=True)
    for r in res:
        cs, sh = r["component_score"], r["component_share"]
        bs = r["bound_saturation"]
        fb = r["fan_bottleneck"]
        hc = r["sim_hc_and_slack"]
        c6 = r["comfort_0607"]
        print(f"\n--- {r['scenario']}  score={r['score']:.5f} [C={r['C']:.5f}, E={r['E']:.5f}, G={r['G']:.5f}] ---", flush=True)
        print(
            f"  Score split: gas={100*sh['boiler_gas']:5.1f}% ({cs['boiler_gas']:.5f}) | "
            f"chill={100*sh['chiller_elec']:5.1f}% ({cs['chiller_elec']:.5f}) | "
            f"fan={100*sh['fan_elec']:5.1f}% ({cs['fan_elec']:.5f}) | "
            f"pump={100*sh['pump_elec']:4.1f}% ({cs['pump_elec']:.5f}) | "
            f"comf={100*sh['comfort']:4.1f}% ({cs['comfort']:.5f})",
            flush=True,
        )
        print(
            f"  Bounds (% ON): SAT@lo/hi={100*bs['sat_at_lo']:.0f}/{100*bs['sat_at_hi']:.0f}% | "
            f"Pstat@200/>200/@2000={100*bs['pstat_at_200']:.0f}/{100*bs['pstat_gt_200']:.0f}/{100*bs['pstat_at_2000']:.0f}% | "
            f"recirc@0.7/0={100*bs['recirc_at_070']:.0f}/{100*bs['recirc_at_000']:.0f}% | "
            f"damp@0.1/1.0={100*bs['damp_at_010']:.0f}/{100*bs['damp_at_100']:.0f}% | "
            f"wt@310/350={100*bs['wt_at_310']:.0f}/{100*bs['wt_at_350']:.0f}% dp@20={100*bs['dp_at_20']:.0f}%",
            flush=True,
        )
        print(
            f"  Fan bottleneck: mean/p95 Pstat={fb['mean_pstat_pa']:.0f}/{fb['p95_pstat_pa']:.0f} Pa | "
            f"max/med={fb['mean_max_over_med']:.2f}x, max/p90={fb['mean_max_over_p90']:.2f}x | "
            f"1-zone excess fan={100*fb['fan_excess_1z_pct_score']:.2f}% of score, 2-zone={100*fb['fan_excess_2z_pct_score']:.2f}%",
            flush=True,
        )
        print(
            f"  Sim H&C / Slack: sim_hc={100*hc['sim_hc_ahu_frac']:.1f}% ({hc['sim_hc_cool_kwh']:.1f} kWh) | "
            f"pure_cool SAT>lo={100*hc['pure_cool_sat_gt_lo_frac']:.1f}% | peak_heat Tw<348K={100*hc['peak_heat_wt_lt_max_frac']:.1f}%",
            flush=True,
        )
        print(
            f"  06-07 Comfort: share={100*c6['c_06_07_share']:.1f}% | "
            f"06:00 <294K occ={c6['cold06_occ_counts'][0]}/{c6['cold06_occ_counts'][1]} ({100*c6['cold06_occ_frac']:.1f}%), "
            f"unocc={c6['cold06_unocc_counts'][0]}/{c6['cold06_unocc_counts'][1]} ({100*c6['cold06_unocc_frac']:.1f}%)",
            flush=True,
        )

    args.save_json.parent.mkdir(parents=True, exist_ok=True)
    args.save_json.write_text(json.dumps({"steps": args.steps, "wall_s": time.perf_counter() - t0, "results": res}, indent=2), encoding="utf-8")
    print(f"\nSaved to {args.save_json} (wall={time.perf_counter()-t0:.1f}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
