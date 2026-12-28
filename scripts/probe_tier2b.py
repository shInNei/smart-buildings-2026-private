#!/usr/bin/env python3
"""Phase 2D Offline Diagnostic & Tier 2B Feasibility Probe (NO policy changes).

Covers:
  Step 2:
    - Minneapolis +0.00015 uptick anatomy (exp_prestart_slab65 vs exp_arx_jump, 2016 steps):
      period breakdown (pre_start 00-06, morning 06-13, afternoon 13-19, overnight 19-24),
      day-by-day delta, gas kWh, and mean T_oat (13-19 vs 02-06).
  Step 3:
    1. Warm-station TOU pre-cooling & carbon headroom (v2_slab65_cool, 2016 steps on
       phoenix_h2, phoenix_h1, denver_h2):
       exact off-peak / mid-peak / on-peak E+G breakdown, pre_start vs morning vs afternoon,
       pre-peak (10:00-12:00) thermal band headroom (t_cur - comfort_lo vs comfort_hi - comfort_lo),
       free economizer precool activation fraction, and oracle upper bound for shifting 1-2h of peak cooling.
    2. Cold-station pre_start & loss anatomy (v2_slab65_cool, 2016 steps on
       minneapolis_h1, fairbanks_h1):
       pre_start (00-06) boiler gas split into (a) tank warmup/standby vs VAV reheat,
       (b) 30% freezing OA heating vs useful sensible zone heat, and (c) early >=294K vs late <294K@06:00;
       diurnal T_oat and heating-efficiency ratio (T_dis - T_room)/(T_dis - T_mix) at 15:00 vs 04:00;
       oracle upper bound on capping cold-afternoon release setback.

Usage:
    python scripts/probe_tier2b.py --steps 2016 --workers 4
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

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from smart_buildings import evaluate
from smart_buildings.policies.v1_hml import (
    C_TANK_J_PER_K,
    DT_SEC,
    MAX_DISCHARGE_K,
    RHO_CP_AIR,
    ExpArxJumpPolicy,
    ExpPrestartSlab65Policy,
    V2Slab65CoolPolicy,
)
from smart_buildings.smart_control.reward.electricity_energy_cost import (
    CARBON_EMISSION_BY_HOUR,
    WEEKDAY_PRICE_BY_HOUR,
)
from smart_buildings.smart_control.reward.natural_gas_energy_cost import GAS_PRICE_BY_MONTH_SOURCE

HOLDOUT_DIR = PROJECT_ROOT / "smart_buildings" / "eval_splits" / "holdout_gen"

POLICY_MAP = {
    "exp_prestart_slab65": ExpPrestartSlab65Policy,
    "exp_arx_jump": ExpArxJumpPolicy,
    "v2_slab65_cool": V2Slab65CoolPolicy,
}


def _init_worker() -> None:
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ[var] = "1"
    os.environ.setdefault("NUMBA_CACHE_DIR", str(_NUMBA_CACHE))


def _period_4(hr: float) -> str:
    if hr < 6.0:
        return "pre_start_00_06"
    if hr < 13.0:
        return "morning_06_13"
    if hr < 19.0:
        return "afternoon_13_19"
    return "overnight_19_24"


def _tou_bucket(hr: float, is_wd: bool) -> str:
    if not is_wd:
        return "off_peak"
    h = int(hr) % 24
    if h < 6 or h >= 19:
        return "off_peak"
    if h < 12:
        return "mid_peak"
    return "on_peak"


def run_probe_one(task: tuple[str, str, int]) -> dict[str, Any]:
    scenario_key, policy_name, steps = task
    _init_worker()
    t0 = time.perf_counter()
    cdir = HOLDOUT_DIR / scenario_key
    env = evaluate.load_hybrid_environment(cdir / "config.gin")
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0

    cap: list[Any] = [None, None]
    orig_cr = env.reward_function.compute_reward

    def _spy_cr(ri):
        rr = orig_cr(ri)
        cap[0], cap[1] = ri, rr
        return rr

    env.reward_function.compute_reward = _spy_cr

    obs, _ = env.reset()
    meta = evaluate.create_building_meta_data(env, cdir)
    spec = env.action_spec()
    policy = POLICY_MAP[policy_name](meta, spec)

    w_p = float(env.reward_function.productivity_weight)
    w_e = float(env.reward_function.energy_cost_weight)
    w_c = float(env.reward_function.carbon_emission_weight)
    w_sum = w_p + w_e + w_c

    p4_keys = ("pre_start_00_06", "morning_06_13", "afternoon_13_19", "overnight_19_24")
    p4 = {
        k: {
            "steps": 0,
            "score": 0.0,
            "C": 0.0,
            "E": 0.0,
            "G": 0.0,
            "gas_kwh": 0.0,
            "elec_kwh": 0.0,
            "ahu_on_frac_sum": 0.0,
        }
        for k in p4_keys
    }
    tou_keys = ("off_peak", "mid_peak", "on_peak")
    tou = {k: {"steps": 0, "score": 0.0, "E": 0.0, "G": 0.0, "elec_kwh": 0.0, "gas_kwh": 0.0} for k in tou_keys}
    by_day: dict[int, dict[str, float]] = defaultdict(lambda: {"score": 0.0, "C": 0.0, "E": 0.0, "G": 0.0, "gas_kwh": 0.0})

    # Pre-peak headroom & economizer precool tracking (warm)
    prepeak_headroom_lo: list[float] = []  # t_cur - comfort_lo during 10:00-12:00 weekdays
    prepeak_headroom_hi: list[float] = []  # comfort_hi - t_cur during 10:00-12:00 weekdays
    prepeak_band = float(policy.comfort_hi - policy.comfort_lo)
    free_precool_steps = 0
    weekday_morn_steps = 0
    onpeak_12_14_score = 0.0
    onpeak_12_15_score = 0.0

    # Cold pre_start anatomy & diurnal T_oat / heating efficiency
    oat_02_06: list[float] = []
    oat_13_19: list[float] = []
    oat_04: list[float] = []
    oat_15: list[float] = []
    eff_04: list[float] = []
    eff_15: list[float] = []

    ps_boiler_j = 0.0
    ps_vav_rh_j = 0.0
    ps_oa_cool_j = 0.0
    ps_useful_zone_j = 0.0
    ps_tank_delta_j = 0.0
    ps_zsteps_tot = 0
    ps_zsteps_ge294 = 0
    at06_z_tot = 0
    at06_z_lt294 = 0
    at06_min_temps: list[float] = []

    prev_tw: float | None = None
    day_idx = 0
    prev_dow: int | None = None
    room_ids = list(policy.room_ids)

    for step in range(steps):
        hr, dow = policy._hour_day(obs)
        if prev_dow is not None and dow != prev_dow:
            day_idx += 1
        prev_dow = dow
        is_wd = dow < 5

        t_obs = obs[policy.z_temp_obs].astype(np.float64) * policy.zt_std + policy.zt_mean
        oat_ahu = np.full(policy.K, 293.15, dtype=np.float64)
        for k in range(policy.K):
            idx = policy.a_oat_idx[k]
            if idx is not None and np.isfinite(float(obs[idx])):
                v = float(obs[idx])
                oat_ahu[k] = v if v > 100.0 else v * 10.0 + 295.0
        mean_oat = float(np.mean(oat_ahu))

        tw_before = 335.0
        if policy.hws_temp_idx is not None and np.isfinite(float(obs[policy.hws_temp_idx])):
            v = float(obs[policy.hws_temp_idx])
            tw_before = v if v > 100.0 else v * 20.0 + 330.0

        # Check whether existing free economizer precool would fire
        if is_wd and (6.0 <= hr < 12.5):
            weekday_morn_steps += 1
            max_oat_24h = max(policy.oat_hist) if policy.oat_hist else mean_oat
            if (max_oat_24h > 298.0) and (mean_oat < 294.5):
                free_precool_steps += 1

        if is_wd and (10.0 <= hr < 12.0):
            prepeak_headroom_lo.append(float(np.mean(t_obs - policy.comfort_lo)))
            prepeak_headroom_hi.append(float(np.mean(policy.comfort_hi - t_obs)))

        if is_wd:
            if 2.0 <= hr < 6.0:
                oat_02_06.append(mean_oat)
            if 13.0 <= hr < 19.0:
                oat_13_19.append(mean_oat)
            if 3.5 <= hr < 4.5:
                oat_04.append(mean_oat)
                t_room_ref = float(np.mean(t_obs))
                t_mix_ref = 0.70 * t_room_ref + 0.30 * mean_oat
                eff_04.append((MAX_DISCHARGE_K - t_room_ref) / max(MAX_DISCHARGE_K - t_mix_ref, 1.0))
            if 14.5 <= hr < 15.5:
                oat_15.append(mean_oat)
                t_room_ref = float(np.mean(t_obs))
                t_mix_ref = 0.70 * t_room_ref + 0.30 * mean_oat
                eff_15.append((MAX_DISCHARGE_K - t_room_ref) / max(MAX_DISCHARGE_K - t_mix_ref, 1.0))

        raw_act = policy.get_action(obs)
        act = evaluate.validate_action(raw_act, spec)
        obs, _, term, trunc, _ = env.step(act)
        ri, rr = cap

        c_step = (w_p * max(-float(rr.normalized_productivity_regret), 0.0)) / w_sum
        e_step = (w_e * max(float(rr.normalized_energy_cost), 0.0)) / w_sum
        g_step = (w_c * max(float(rr.normalized_carbon_emission), 0.0)) / w_sum
        s_step = c_step + e_step + g_step

        # Extract true gas & electricity kWh from RewardInfo
        gas_w = sum(float(b.natural_gas_heating_energy_rate) for b in ri.boiler_reward_infos.values())
        elec_w = (
            sum(float(b.pump_electrical_energy_rate) for b in ri.boiler_reward_infos.values())
            + sum(
                float(a.blower_electrical_energy_rate) + float(a.air_conditioning_electrical_energy_rate)
                for a in ri.air_handler_reward_infos.values()
            )
        )
        gas_kwh = gas_w * DT_SEC / 3.6e6
        elec_kwh = elec_w * DT_SEC / 3.6e6

        pk = _period_4(hr)
        d = p4[pk]
        d["steps"] += 1
        d["score"] += s_step
        d["C"] += c_step
        d["E"] += e_step
        d["G"] += g_step
        d["gas_kwh"] += gas_kwh
        d["elec_kwh"] += elec_kwh
        d["ahu_on_frac_sum"] += float(np.mean(act["discrete_action"][: policy.K] > 0))

        tk = _tou_bucket(hr, is_wd)
        td = tou[tk]
        td["steps"] += 1
        td["score"] += s_step
        td["E"] += e_step
        td["G"] += g_step
        td["elec_kwh"] += elec_kwh
        td["gas_kwh"] += gas_kwh

        if is_wd and (12.0 <= hr < 14.0):
            onpeak_12_14_score += e_step + g_step
        if is_wd and (12.0 <= hr < 15.0):
            onpeak_12_15_score += e_step + g_step

        bd = by_day[day_idx]
        bd["score"] += s_step
        bd["C"] += c_step
        bd["E"] += e_step
        bd["G"] += g_step
        bd["gas_kwh"] += gas_kwh

        # Pre-start (00:00-06:00 weekdays) heating anatomy using policy's reconstructed step flows/Q_rh
        if is_wd and hr < 6.0:
            tw_after = tw_before
            if policy.hws_temp_idx is not None and np.isfinite(float(obs[policy.hws_temp_idx])):
                v = float(obs[policy.hws_temp_idx])
                tw_after = v if v > 100.0 else v * 20.0 + 330.0
            ps_boiler_j += gas_w * DT_SEC
            ps_tank_delta_j += C_TANK_J_PER_K * max(tw_after - tw_before, 0.0)
            if policy.pending_u1 is not None:
                G1, Tsup1, Qrh1, oat1, _, _, _, _ = policy.pending_u1
                ps_vav_rh_j += float(np.sum(Qrh1)) * DT_SEC
                # When AHU runs on cold pre-start, 30% OA cooling load = 0.30 * G * max(T_room - oat, 0)
                ps_oa_cool_j += float(np.sum(0.30 * G1 * np.maximum(t_obs - oat1, 0.0))) * DT_SEC
                # Useful sensible heat net into zones = sum(G*(Tsup - T_room) + Q_rh)
                net_zone = G1 * (Tsup1 - t_obs) + Qrh1
                ps_useful_zone_j += float(np.sum(np.maximum(net_zone, 0.0))) * DT_SEC
            if bool(np.any(act["discrete_action"][: policy.K] > 0)):
                ps_zsteps_tot += policy.V
                ps_zsteps_ge294 += int(np.sum(t_obs >= 294.0))

        if is_wd and abs(hr - 6.0) < 0.05:
            z_temps = np.array([float(ri.zone_reward_infos[rid].zone_air_temperature) for rid in room_ids])
            at06_z_tot += len(z_temps)
            at06_z_lt294 += int(np.sum(z_temps < 294.0))
            at06_min_temps.append(float(np.min(z_temps)))

        prev_tw = tw_before
        if term or trunc:
            break

    n = max(steps, 1)
    tot_score = sum(v["score"] for v in p4.values()) / n
    tot_eg = sum(v["E"] + v["G"] for v in p4.values()) / n

    return {
        "scenario": scenario_key,
        "policy": policy_name,
        "steps": steps,
        "wall_s": time.perf_counter() - t0,
        "score": tot_score,
        "C": sum(v["C"] for v in p4.values()) / n,
        "E": sum(v["E"] for v in p4.values()) / n,
        "G": sum(v["G"] for v in p4.values()) / n,
        "p4": {
            k: {
                "steps": v["steps"],
                "score": v["score"] / n,
                "C": v["C"] / n,
                "E": v["E"] / n,
                "G": v["G"] / n,
                "EG": (v["E"] + v["G"]) / n,
                "gas_kwh": v["gas_kwh"],
                "elec_kwh": v["elec_kwh"],
                "ahu_on": v["ahu_on_frac_sum"] / max(v["steps"], 1),
            }
            for k, v in p4.items()
        },
        "tou": {
            k: {
                "steps": v["steps"],
                "EG": (v["E"] + v["G"]) / n,
                "EG_share": ((v["E"] + v["G"]) / n) / max(tot_eg, 1e-12),
                "E": v["E"] / n,
                "G": v["G"] / n,
                "elec_kwh": v["elec_kwh"],
                "gas_kwh": v["gas_kwh"],
            }
            for k, v in tou.items()
        },
        "by_day": {
            str(dk): {kk: (vv / n if kk != "gas_kwh" else vv) for kk, vv in dv.items()}
            for dk, dv in sorted(by_day.items())
        },
        "warm_precool": {
            "band_k": prepeak_band,
            "mean_t_minus_lo_10_12": float(np.mean(prepeak_headroom_lo)) if prepeak_headroom_lo else None,
            "mean_hi_minus_t_10_12": float(np.mean(prepeak_headroom_hi)) if prepeak_headroom_hi else None,
            "free_precool_frac_morn": free_precool_steps / max(weekday_morn_steps, 1),
            "onpeak_12_14_eg": onpeak_12_14_score / n,
            "onpeak_12_15_eg": onpeak_12_15_score / n,
            "oracle_shift_2h_pct_of_score": (0.10 * (onpeak_12_14_score / n)) / max(tot_score, 1e-12),
            "oracle_shift_2h_offpeak_pct": (0.20 * (onpeak_12_14_score / n)) / max(tot_score, 1e-12),
        },
        "cold_anatomy": {
            "mean_oat_02_06_c": (float(np.mean(oat_02_06)) - 273.15) if oat_02_06 else None,
            "mean_oat_13_19_c": (float(np.mean(oat_13_19)) - 273.15) if oat_13_19 else None,
            "mean_oat_04_c": (float(np.mean(oat_04)) - 273.15) if oat_04 else None,
            "mean_oat_15_c": (float(np.mean(oat_15)) - 273.15) if oat_15 else None,
            "heat_eff_04": float(np.mean(eff_04)) if eff_04 else None,
            "heat_eff_15": float(np.mean(eff_15)) if eff_15 else None,
            "ps_boiler_kwh": ps_boiler_j / 3.6e6,
            "ps_vav_rh_kwh": ps_vav_rh_j / 3.6e6,
            "ps_tank_warmup_kwh": ps_tank_delta_j / 3.6e6,
            "ps_oa_cool_kwh": ps_oa_cool_j / 3.6e6,
            "ps_useful_zone_kwh": ps_useful_zone_j / 3.6e6,
            "ps_zsteps_ge294_frac": ps_zsteps_ge294 / max(ps_zsteps_tot, 1),
            "at06_z_lt294_frac": at06_z_lt294 / max(at06_z_tot, 1),
            "at06_min_temps_k": [round(x, 2) for x in at06_min_temps],
        },
    }


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--steps", type=int, default=2016)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--save-json", type=Path, default=PROJECT_ROOT / "results" / "probe_tier2b.json")
    args = ap.parse_args()

    # Exact tasks needed for Step 2 + Step 3 (6 runs total, 4 workers -> ~1.5 waves = ~7-8 min)
    tasks = [
        ("building_holdout_0704/minneapolis_h1", "exp_prestart_slab65", args.steps),
        ("building_holdout_0704/minneapolis_h1", "exp_arx_jump", args.steps),
        ("building_holdout_0710/phoenix_h2", "v2_slab65_cool", args.steps),
        ("building_holdout_0705/phoenix_h1", "v2_slab65_cool", args.steps),
        ("building_holdout_0704/denver_h2", "v2_slab65_cool", args.steps),
        ("building_holdout_0701/fairbanks_h1", "v2_slab65_cool", args.steps),
    ]

    t0 = time.perf_counter()
    print(f"Running Phase 2D Tier 2B probe ({len(tasks)} runs x {args.steps} steps, workers={args.workers})...", flush=True)
    out: dict[str, dict[str, Any]] = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker) as pool:
        futs = {pool.submit(run_probe_one, t): t for t in tasks}
        for fut in concurrent.futures.as_completed(futs):
            r = fut.result()
            key = f"{r['scenario']}|{r['policy']}"
            out[key] = r
            print(f"  done {key:<58} score={r['score']:.5f} wall={r['wall_s']:.1f}s", flush=True)

    # Print exact tariff summary
    print("\n=== TARIFF & CARBON SCHEDULE (EXACT SIMULATOR SOURCE) ===", flush=True)
    print(f"  Weekday elec (cents/kWh): off(00-05,19-23)=16.0 | mid(06-11)=18.0 | on-peak(12-18)=20.0 (peak/off=1.25x, peak/mid=1.111x)", flush=True)
    print(f"  Elec carbon (kg/MWh)    : min={min(CARBON_EMISSION_BY_HOUR):.1f} (hr 1), max={max(CARBON_EMISSION_BY_HOUR):.1f} (hr 15), ratio={max(CARBON_EMISSION_BY_HOUR)/min(CARBON_EMISSION_BY_HOUR):.3f}x", flush=True)
    print(f"  Natural gas             : FLAT hourly within month ($6.69-$9.02/kft3 by month); carbon strictly FLAT 24/7.", flush=True)

    # Step 2: Minneapolis uptick comparison
    m_base = out["building_holdout_0704/minneapolis_h1|exp_prestart_slab65"]
    m_arx = out["building_holdout_0704/minneapolis_h1|exp_arx_jump"]
    print("\n=== STEP 2: MINNEAPOLIS_H1 DELTA (exp_arx_jump - exp_prestart_slab65) ===", flush=True)
    print(f"  Total score: {m_base['score']:.5f} -> {m_arx['score']:.5f} (delta={m_arx['score']-m_base['score']:+.5f})", flush=True)
    print(f"  Mean T_oat : 02-06={m_base['cold_anatomy']['mean_oat_02_06_c']:.1f}C vs 13-19={m_base['cold_anatomy']['mean_oat_13_19_c']:.1f}C", flush=True)
    for pk in ("pre_start_00_06", "morning_06_13", "afternoon_13_19", "overnight_19_24"):
        a, b = m_base["p4"][pk], m_arx["p4"][pk]
        print(
            f"  {pk:<16}: dEG={b['EG']-a['EG']:+.5f} (dE={b['E']-a['E']:+.5f}, dG={b['G']-a['G']:+.5f}, dC={b['C']-a['C']:+.5f}) | "
            f"gas_kWh {a['gas_kwh']:7.1f}->{b['gas_kwh']:7.1f} ({b['gas_kwh']-a['gas_kwh']:+6.1f})",
            flush=True,
        )
    print("  Day-by-day delta (score, gas_kWh):", flush=True)
    for dk in sorted(m_base["by_day"], key=int):
        a, b = m_base["by_day"][dk], m_arx["by_day"][dk]
        print(
            f"    day {dk}: dScore={b['score']-a['score']:+.5f} (dE+dG={(b['E']+b['G'])-(a['E']+a['G']):+.5f}) | "
            f"dGas={b['gas_kwh']-a['gas_kwh']:+6.1f} kWh",
            flush=True,
        )

    # Step 3.1: Warm TOU breakdown
    print("\n=== STEP 3.1: WARM-STATION TOU & PRE-COOLING HEADROOM (v2_slab65_cool) ===", flush=True)
    for sc in ("building_holdout_0710/phoenix_h2", "building_holdout_0705/phoenix_h1", "building_holdout_0704/denver_h2"):
        r = out[f"{sc}|v2_slab65_cool"]
        wp = r["warm_precool"]
        print(f"  {sc} (score={r['score']:.5f}, E={r['E']:.5f}, G={r['G']:.5f}):", flush=True)
        for tk in ("off_peak", "mid_peak", "on_peak"):
            tv = r["tou"][tk]
            print(f"    {tk:<9}: EG={tv['EG']:.5f} ({100*tv['EG_share']:5.1f}%) | elec={tv['elec_kwh']:7.1f} kWh | gas={tv['gas_kwh']:6.1f} kWh", flush=True)
        print(
            f"    Pre-peak 10-12h: band={wp['band_k']:.1f}K, mean(T-lo)={wp['mean_t_minus_lo_10_12']:.2f}K, "
            f"mean(hi-T)={wp['mean_hi_minus_t_10_12']:.2f}K | free_econ_precool_frac={100*wp['free_precool_frac_morn']:.1f}%",
            flush=True,
        )
        print(
            f"    12-14h on-peak EG={wp['onpeak_12_14_eg']:.5f} ({100*wp['onpeak_12_14_eg']/r['score']:.1f}% of score) | "
            f"12-15h={wp['onpeak_12_15_eg']:.5f} ({100*wp['onpeak_12_15_eg']/r['score']:.1f}%)",
            flush=True,
        )

    # Step 3.2: Cold pre_start anatomy
    print("\n=== STEP 3.2: COLD-STATION PRE-START ANATOMY & DIURNAL EFFICIENCY ===", flush=True)
    for sc, pol in (("building_holdout_0704/minneapolis_h1", "exp_prestart_slab65"), ("building_holdout_0701/fairbanks_h1", "v2_slab65_cool")):
        r = out[f"{sc}|{pol}"]
        ca = r["cold_anatomy"]
        print(f"  {sc} [{pol}] (score={r['score']:.5f}, pre_start_00_06={r['p4']['pre_start_00_06']['score']:.5f} = {100*r['p4']['pre_start_00_06']['score']/r['score']:.1f}%):", flush=True)
        print(
            f"    Pre-start gas: boiler={ca['ps_boiler_kwh']:.1f} kWh | vav_reheat={ca['ps_vav_rh_kwh']:.1f} kWh | "
            f"tank_warmup={ca['ps_tank_warmup_kwh']:.1f} kWh | 30%_OA_load={ca['ps_oa_cool_kwh']:.1f} kWh | "
            f"useful_zone_net={ca['ps_useful_zone_kwh']:.1f} kWh",
            flush=True,
        )
        print(
            f"    Pre-start balance: zsteps>=294K={100*ca['ps_zsteps_ge294_frac']:.1f}% | "
            f"at 06:00 <294K={100*ca['at06_z_lt294_frac']:.1f}% | 06:00 min_T={ca['at06_min_temps_k']}",
            flush=True,
        )
        print(
            f"    Diurnal: T_oat 04h={ca['mean_oat_04_c']:.1f}C vs 15h={ca['mean_oat_15_c']:.1f}C | "
            f"heat_eff (Tdis-Tr)/(Tdis-Tmix): 04h={ca['heat_eff_04']:.3f} vs 15h={ca['heat_eff_15']:.3f} "
            f"(ratio 15h/04h={ca['heat_eff_15']/max(ca['heat_eff_04'],1e-6):.3f}x)",
            flush=True,
        )

    payload = {
        "steps": args.steps,
        "wall_s": time.perf_counter() - t0,
        "tariffs": {
            "weekday_elec_cents_kwh": list(WEEKDAY_PRICE_BY_HOUR),
            "elec_carbon_kg_mwh": [round(x, 2) for x in CARBON_EMISSION_BY_HOUR],
            "gas_usd_per_kft3_by_month": list(GAS_PRICE_BY_MONTH_SOURCE),
        },
        "runs": out,
    }
    args.save_json.parent.mkdir(parents=True, exist_ok=True)
    args.save_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved probe to {args.save_json} (wall={payload['wall_s']:.1f}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
