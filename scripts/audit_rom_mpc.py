#!/usr/bin/env python3
"""Phase 4A Step 1 — Read-only static & empirical audit of rom_mpc_v5_clean vs simulator."""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("NUMBA_CACHE_DIR", str(ROOT / ".cache" / "numba"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "smart_buildings" / "policies" / "rom_mpc" / "layers") not in sys.path:
    sys.path.insert(0, str(ROOT / "smart_buildings" / "policies" / "rom_mpc" / "layers"))

import math
import numpy as np
import pandas as pd

import tariffs as rom_tariffs
from smart_buildings import evaluate
from smart_buildings.policies.rom_mpc import RomMpcV5CleanPolicy
from smart_buildings.smart_control.reward import (
    electricity_energy_cost as eec,
    energy_scale,
    natural_gas_energy_cost as ngec,
)
from smart_buildings.smart_control.utils import constants, conversion_utils


def section(title: str) -> None:
    print(f"\n{'=' * 78}\n{title}\n{'=' * 78}")


def audit_tariffs_and_timezones() -> None:
    section("1. TARIFF / CARBON / TIMEZONE AUDIT")
    # Constants comparison
    wk_diff = np.max(np.abs(rom_tariffs.WEEKDAY * 1e5 - np.array(eec.WEEKDAY_PRICE_BY_HOUR)))
    we_diff = np.max(np.abs(rom_tariffs.WEEKEND * 1e5 - np.array(eec.WEEKEND_PRICE_BY_HOUR)))
    cb_diff = np.max(np.abs(rom_tariffs.CARBON * 1e6 - np.array(eec.CARBON_EMISSION_BY_HOUR)))
    gc_ref = constants.GAS_CO2 / constants.KWH_PER_KFT3_GAS / 1000.0
    gc_diff = abs(rom_tariffs.GAS_CARBON - gc_ref)
    print(f"WEEKDAY max abs diff (c/kWh)   : {wk_diff:.3e}")
    print(f"WEEKEND max abs diff (c/kWh)   : {we_diff:.3e}")
    print(f"CARBON max abs diff (kg/MWh)   : {cb_diff:.3e}")
    print(f"GAS_CARBON diff (kg/Wh)        : {gc_diff:.3e} (rom={rom_tariffs.GAS_CARBON:.9e}, sim={gc_ref:.9e})")
    print(f"C_ELEC_PER_AHU / C_GAS_PER_AHU : rom=(80000, 205000) vs sim=({energy_scale.C_ELECTRICITY_PER_AHU:.0f}, {energy_scale.C_NATURAL_GAS_PER_AHU:.0f})")

    # Check all train30 and holdout_gen gin configs for start_timestamp, tz, holidays, schedule hours
    for split_name, split_dir in [
        ("train30", ROOT / "smart_buildings" / "training_scenarios"),
        ("holdout_gen", ROOT / "smart_buildings" / "eval_splits" / "holdout_gen"),
    ]:
        gins = sorted(split_dir.glob("*/*/config.gin"))
        tz_set = set()
        sched_set = set()
        start_tz_naive = 0
        holiday_hits = []
        us_hols = conversion_utils._us_holidays()
        for gp in gins:
            txt = gp.read_text(encoding="utf-8")
            m_ts = re.search(r"start_timestamp\s*=\s*['\"]([^'\"]+)['\"]", txt)
            m_tz = re.search(r"time_zone\s*=\s*['\"]([^'\"]+)['\"]", txt)
            m_mh = re.search(r"morning_start_hour\s*=\s*([0-9.]+)", txt)
            m_eh = re.search(r"evening_start_hour\s*=\s*([0-9.]+)", txt)
            m_hol = re.search(r"holidays\s*=\s*(\{[^}]*\}|\[[^\]]*\]|None)", txt)
            ts = pd.Timestamp(m_ts.group(1)) if m_ts else None
            if ts is not None and ts.tz is None:
                start_tz_naive += 1
            tz_set.add(m_tz.group(1) if m_tz else None)
            sched_set.add((m_mh.group(1) if m_mh else None, m_eh.group(1) if m_eh else None, m_hol.group(1) if m_hol else None))
            # Check if any US holidays fall inside the 30-day episode
            if ts is not None:
                days = [ts.date() + pd.Timedelta(days=d) for d in range(31)]
                us_in = [str(d) for d in days if d in us_hols and d.weekday() < 5]
                if us_in:
                    holiday_hits.append((f"{gp.parents[1].name}/{gp.parent.name}", us_in))
        print(f"\nSplit {split_name} ({len(gins)} scenarios):")
        print(f"  start_timestamp tz-naive : {start_tz_naive}/{len(gins)}")
        print(f"  time_zone values in gin  : {sorted(str(x) for x in tz_set)}")
        print(f"  (morning, evening, hols) : {sorted(sched_set)}")
        print(f"  scenarios containing US weekday holidays ({len(holiday_hits)}): {holiday_hits[:6]}{' ...' if len(holiday_hits) > 6 else ''}")

    # Live check on one non-UTC timezone scenario (phoenix_h2 & fairbanks_h1)
    for sc in ("building_holdout_0710/phoenix_h2", "building_holdout_0701/fairbanks_h1"):
        gp = ROOT / "smart_buildings" / "eval_splits" / "holdout_gen" / sc / "config.gin"
        env = evaluate.load_hybrid_environment(gp)
        obs, _ = env.reset()
        meta = evaluate.create_building_meta_data(env, gp.parent)
        ix = {k: i for i, k in enumerate(meta["observation_field_names"])}
        h_obs = (math.atan2(obs[ix["hod_sin_000"]], obs[ix["hod_cos_000"]]) % (2 * math.pi)) * 12 / math.pi
        d_obs = int(round((math.atan2(obs[ix["dow_sin_000"]], obs[ix["dow_cos_000"]]) % (2 * math.pi)) * 7 / (2 * math.pi))) % 7
        sim_ts = env.building.current_timestamp
        proto_ts = conversion_utils.pandas_to_proto_timestamp(sim_ts)
        rew_ts = conversion_utils.proto_to_pandas_timestamp(proto_ts)
        print(f"\nLive timestamp trace ({sc}):")
        print(f"  sim_ts={sim_ts!r} (tz={sim_ts.tz}), env.time_zone={env.time_zone!r}")
        print(f"  obs decoded: hour={h_obs:.4f}, dow={d_obs} | rew_ts={rew_ts!r} -> hour={rew_ts.hour}, dow={rew_ts.weekday()}")
        print(f"  Exact match (obs hour == rew_ts.hour & obs dow == rew_ts.weekday): {int(round(h_obs)) % 24 == rew_ts.hour and d_obs == rew_ts.weekday()}")
        # Also verify EnergyScale matches 80e3*K / 205e3*K
        k_ahu = len(meta["ahu_zone_assignments"])
        print(f"  K={k_ahu}, max_elec={env.reward_function._max_electricity_rate:.0f} (80k*K={80e3*k_ahu:.0f}), max_gas={env.reward_function._max_natural_gas_rate:.0f} (205k*K={205e3*k_ahu:.0f})")


def audit_monthly_gas_price() -> None:
    section("2. MONTHLY GAS PRICE AUDIT")
    prices = np.array(ngec.GAS_PRICE_BY_MONTH_SOURCE, dtype=float)
    months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    for m, p in zip(months, prices):
        print(f"  {m}: ${p:.2f}/kft3", end="  " if m not in ("Jun", "Dec") else "\n")
    print(f"Mean={prices.mean():.4f} (tariffs.py GAS_PRICE={rom_tariffs.GAS_PRICE}), Min={prices.min():.2f} (May), Max={prices.max():.2f} (Jan)")
    print(f"Winter (Dec-Feb) mean={prices[[11,0,1]].mean():.2f}, Summer (Jun-Aug) mean={prices[[5,6,7]].mean():.2f}")

    # Compute exact % error in wG and wG/wE ratio across months & TOU tiers
    for label, pe_c in [("off-peak (16c)", 16.0), ("mid-peak (18c)", 18.0), ("on-peak (20c)", 20.0)]:
        pe = pe_c / 1e5
        cb = float(np.mean(rom_tariffs.CARBON))
        gc = rom_tariffs.GAS_CARBON

        def w_eg(gp: float):
            pg = gp / 293.07107 / 1000.0
            f = 0.2 / (pe * 80e3 + pg * 205e3)
            g = 0.2 / (cb * 80e3 + gc * 205e3)
            return f * pe + g * cb, f * pg + g * gc

        wE_fix, wG_fix = w_eg(rom_tariffs.GAS_PRICE)
        r_fix = wG_fix / wE_fix
        wG_errs = []
        r_errs = []
        for gp in prices:
            wE_t, wG_t = w_eg(gp)
            wG_errs.append((wG_fix - wG_t) / wG_t * 100.0)
            r_errs.append((r_fix - (wG_t / wE_t)) / (wG_t / wE_t) * 100.0)
        print(
            f"  {label}: wG err range [{min(wG_errs):+.2f}%, {max(wG_errs):+.2f}%] | "
            f"wG/wE ratio err range [{min(r_errs):+.2f}%, {max(r_errs):+.2f}%]"
        )

    # Check obs/meta keys for any month/day-of-year exposure
    gp = ROOT / "smart_buildings" / "eval_splits" / "holdout_gen" / "building_holdout_0701" / "fairbanks_h1" / "config.gin"
    env = evaluate.load_hybrid_environment(gp)
    env.reset()
    meta = evaluate.create_building_meta_data(env, gp.parent)
    print("\nbuilding_meta_data keys:", sorted(meta.keys()))
    print("holidays in meta:", meta.get("holidays"))
    time_obs = [k for k in meta["observation_field_names"] if any(t in k.lower() for t in ("hod", "dow", "day", "month", "year", "time", "date", "comfort", "occ"))]
    print("time/schedule/occ obs fields:", time_obs)


def audit_planner_and_lag() -> None:
    section("3. PLANNER APPROXIMATIONS, BAND WEIGHTS, MULTI-AHU OAT & LAG ALIGNMENT")

    # 3a. air = 0.7*max(T_mean, 289) + 0.3*out and rho scalar toa vs out
    print("--- 3a. Reheat limit & rho distortion when T_room in [275, 285] K ---")
    TD = 308.15
    COLD = 294.0
    KV = 4180e3 * 0.108 / 3600.0
    UMAX = KV * math.sqrt(20.0) * 0.99

    def reheat_limit(water, air):
        return UMAX * 0.98 * max(water - air, 5.0) * min(1.0, (TD - 292.0) / max(TD - air, 1.0))

    for T_room, T_out, T_wat in [(275.0, 245.0, 315.0), (280.0, 250.0, 320.0), (285.0, 255.0, 330.0), (289.0, 255.0, 330.0)]:
        air_true = 0.7 * T_room + 0.3 * T_out
        air_clip = 0.7 * max(T_room, 289.0) + 0.3 * T_out
        q_true = reheat_limit(T_wat, air_true)
        q_clip = reheat_limit(T_wat, air_clip)
        # ahead coil duty multiplier: (TD - air) / (TD - COLD)
        m_true = (TD - air_true) / (TD - COLD)
        m_clip = (TD - air_clip) / (TD - COLD)
        print(
            f"  T_room={T_room:.0f}K, T_out={T_out:.0f}K, wat={T_wat:.0f}K: "
            f"air true={air_true:.2f} vs clip={air_clip:.2f} (+{air_clip-air_true:.2f}K) | "
            f"qcap true={q_true/1e3:.2f}kW vs clip={q_clip/1e3:.2f}kW ({(q_clip/q_true-1)*100:+.1f}%) | "
            f"ahead_mult true={m_true:.3f} vs clip={m_clip:.3f} ({(m_clip/m_true-1)*100:+.1f}%)"
        )
    # Also check rho sensitivity for 12 K diurnal swing (e.g., toa=260 vs out=248 or 272)
    for toa_now, toa_fut in [(265.0, 250.0), (250.0, 265.0), (280.0, 265.0)]:
        rho_now = (TD - 0.7 * COLD - 0.3 * toa_now) / (TD - COLD)
        rho_fut = (TD - 0.7 * COLD - 0.3 * toa_fut) / (TD - COLD)
        print(f"  rho(toa={toa_now:.0f}K)={rho_now:.3f} vs rho(out={toa_fut:.0f}K)={rho_fut:.3f} (err {(rho_now/rho_fut-1)*100:+.1f}%)")

    # 3b. band() approximation vs exact E[1_{N>0} * n_z / N] for nz=30, perz=1
    print("\n--- 3b. band() comfort weight approx vs exact E[n_z / N_t * 1_{N_t>0}] (nz=30, perz=1) ---")
    nz = 30
    q = 35.0 / 36.0
    COMFORT = 0.12
    print("  Case A: Symmetric (all 30 zones i.i.d. before anyone seen, forecast from before 06:00):")
    for label, steps_since_6 in [("06:00 (step 1)", 1), ("06:15 (step 4)", 4), ("06:30 (step 7)", 7), ("07:00 (step 13)", 13), ("09:00 (step 37)", 37)]:
        p = 1.0 - q ** steps_since_6
        anybody = 1.0 - (1.0 - p) ** nz
        w_approx = COMFORT * p * (anybody / max(nz * p, 1e-9))
        # Exact E[n_z / N_t * 1_{N_t > 0}] = sum_{k=0}^{nz-1} C(nz-1,k) p^{k+1} (1-p)^{nz-1-k} / (k+1) = (1-(1-p)^nz)/nz
        w_exact = COMFORT * anybody / nz
        print(f"    {label:<16}: p={p:.4f}, P(N>0)={anybody:.4f}, approx={w_approx:.6f}, exact={w_exact:.6f}, ratio={w_approx/w_exact:.6f}")

    print("  Case B: Asymmetric (e.g., 1 zone already occupied n_0=1, 29 zones empty n_j=0, evaluating 1 step ahead):")
    for n_occ in (1, 2, 5):
        n_emp = nz - n_occ
        p = 1.0 - q  # 1 step arrival prob = 1/36
        # Occupied zone has n=1 with prob 1; empty zones have Binomial(n_emp, p)
        E_occ = 1.0
        E_emp = p
        E_sum = n_occ * E_occ + n_emp * E_emp
        anybody = 1.0  # since n_occ >= 1
        w_occ_approx = COMFORT * E_occ * (anybody / E_sum)
        w_emp_approx = COMFORT * E_emp * (anybody / E_sum)
        # Exact via Binomial(n_emp, p) for M = number of new arrivals among n_emp empty zones
        probs = np.array([math.comb(n_emp, m) * (p ** m) * ((1 - p) ** (n_emp - m)) for m in range(n_emp + 1)])
        w_occ_exact = COMFORT * float(np.sum(probs * (1.0 / (n_occ + np.arange(n_emp + 1)))))
        # For a specific empty zone: prob p that it arrives, then total is n_occ + 1 + M' where M' ~ Bin(n_emp-1, p)
        probs2 = np.array([math.comb(n_emp - 1, m) * (p ** m) * ((1 - p) ** (n_emp - 1 - m)) for m in range(n_emp)])
        w_emp_exact = COMFORT * p * float(np.sum(probs2 * (1.0 / (n_occ + 1 + np.arange(n_emp)))))
        print(
            f"    n_occ={n_occ:2d}, n_emp={n_emp:2d} (1 step ahead): "
            f"occ approx/exact={w_occ_approx/w_occ_exact:.4f} ({w_occ_approx:.5f} vs {w_occ_exact:.5f}) | "
            f"emp approx/exact={w_emp_approx/w_emp_exact:.4f} ({w_emp_approx:.6f} vs {w_emp_exact:.6f})"
        )

    # 3c. Multi-AHU OAT sensor check
    print("\n--- 3c. Multi-AHU outside_air_temperature_sensor check ---")
    gp = ROOT / "smart_buildings" / "eval_splits" / "holdout_gen" / "building_holdout_0704" / "minneapolis_h1" / "config.gin"
    env = evaluate.load_hybrid_environment(gp)
    obs, _ = env.reset()
    meta = evaluate.create_building_meta_data(env, gp.parent)
    oat_fields = [(i, k) for i, k in enumerate(meta["observation_field_names"]) if "outside_air_temperature_sensor" in k]
    ahus = env.building.simulator._hvac.air_handler._ahus
    wc_ids = {id(a._sim_weather_controller) for a in ahus}
    print(f"  minneapolis_h1 AHUs={len(ahus)}, unique weather_controller instances={len(wc_ids)}")
    print(f"  OAT fields ({len(oat_fields)}): {[(k, float(obs[i])) for i, k in oat_fields]}")

    # 3d. Live sensor lag & s.bias alignment verification on fairbanks_h1 (first 40 steps)
    print("\n--- 3d. Live sensor lag & s.E.pred vs T (s.bias) alignment check (fairbanks_h1, 40 steps) ---")
    gp_f = ROOT / "smart_buildings" / "eval_splits" / "holdout_gen" / "building_holdout_0701" / "fairbanks_h1" / "config.gin"
    env = evaluate.load_hybrid_environment(gp_f)
    obs, _ = env.reset()
    meta = evaluate.create_building_meta_data(env, gp_f.parent)
    action_spec = env.action_spec()
    pol = RomMpcV5CleanPolicy(meta, action_spec)
    c = pol.core.main

    true_T_before_step = []
    obs_T_list = []
    pred_list = []
    bias_diffs_k_vs_km1 = []  # T_obs(k) - pred(k-1)  [what controller.py computes]
    bias_diffs_aligned = []   # T_obs(k) - pred(k-2)  [aligned: T(k-1) - pred_of_T(k-1)]
    true_vs_obs_lag = []

    for step in range(40):
        # Record simulator true zone avg temps BEFORE env.step
        avg_t = env.building.simulator.building.get_zone_average_temps()
        # Map in c.zones order
        t_true_vec = np.array([avg_t[f"zone_id_{int(re.search(r'(\d+)$', z).group(1))}"] if f"zone_id_{int(re.search(r'(\d+)$', z).group(1))}" in avg_t else np.nan for z in c.zones])
        if np.isnan(t_true_vec).any():
            # fallback via vav map
            vavs = env.building.simulator._hvac.vavs
            t_true_vec = np.array([
                np.mean([avg_t[zname] for zname in env.building.simulator._hvac.get_zones_for_vav(z) if zname in avg_t])
                for z in c.zones
            ])
        true_T_before_step.append(t_true_vec)

        o = np.asarray(obs, float)
        T_obs = o[c.oT]
        T_obs = np.where((T_obs > 150) & (T_obs < 450), T_obs, T_obs * c.ts + c.tm)
        obs_T_list.append(T_obs.copy())

        if step >= 1:
            true_vs_obs_lag.append((
                float(np.max(np.abs(T_obs - true_T_before_step[step]))),      # lag 0
                float(np.max(np.abs(T_obs - true_T_before_step[step - 1]))),  # lag 1
            ))
        if step >= 2 and len(pred_list) >= 2:
            # What controller.py does: T_obs(step) - pred_list[step - 1]
            bias_diffs_k_vs_km1.append(float(np.sqrt(np.mean((T_obs - pred_list[step - 1]) ** 2))))
            # Properly aligned: T_obs(step) == T_true(step - 1), which was predicted at step - 2!
            bias_diffs_aligned.append(float(np.sqrt(np.mean((T_obs - pred_list[step - 2]) ** 2))))

        action = pol.get_action(obs)
        pred_list.append(c.E.pred.copy())
        obs, reward, term, trunc, _ = env.step(action)

    lag0_max = max(x[0] for x in true_vs_obs_lag)
    lag1_max = max(x[1] for x in true_vs_obs_lag)
    print(f"  max |T_obs(k) - T_true(k)|   (lag 0): {lag0_max:.6f} K")
    print(f"  max |T_obs(k) - T_true(k-1)| (lag 1): {lag1_max:.6f} K")
    print(f"  s.bias RMSE using controller.py's T_obs(k) - pred(k-1) [steps 10..39]: {np.mean(bias_diffs_k_vs_km1[8:]):.5f} K")
    print(f"  s.bias RMSE using aligned         T_obs(k) - pred(k-2) [steps 10..39]: {np.mean(bias_diffs_aligned[8:]):.5f} K")
    print(f"  Filter.advance() internal F.err at step 40                           : {c.F.err:.5f} K")
    # Also check Filter.T vs true_T_before_step
    fT_err = [float(np.max(np.abs(c.F.T[j] - true_T_before_step[j]))) for j in range(len(c.F.T))]
    print(f"  Filter.T[j] vs T_true[j] max abs error across j=0..{len(c.F.T)-1}           : {max(fT_err):.6e} K")

    # Check if comfort_mode_now / comfort_mode_soon is observed in obs and whether controller.py uses it
    ctrl_src = (ROOT / "smart_buildings" / "policies" / "rom_mpc" / "layers" / "controller.py").read_text(encoding="utf-8")
    print(f"  comfort_mode_now in obs? {'comfort_mode_now' in meta['observation_field_names']} | used in controller.py? {'comfort_mode' in ctrl_src}")


def audit_budget() -> None:
    section("4. RUNTIME & BUDGET LADDER STATE AUDIT")
    guard_src = (ROOT / "smart_buildings" / "policies" / "rom_mpc" / "layers" / "guard.py").read_text(encoding="utf-8")
    for ln in guard_src.splitlines():
        if any(k in ln for k in ("class Budget", "LADDER", "LIMIT", "start=", "def scenario", "def choose", "Budget.")):
            print(" ", ln)
    print("\nNote: Budget.start, Budget.steps, Budget.rung, Budget.used, Budget.sums are CLASS-LEVEL attributes.")
    print("  - In multi-scenario sequential runs (1 process), Budget persists across scenarios (by design on Kaggle).")
    print("  - In harness.py with --workers 4, each worker has its own process copy; resetting Budget per scenario isolates timing.")


if __name__ == "__main__":
    audit_tariffs_and_timezones()
    audit_monthly_gas_price()
    audit_planner_and_lag()
    audit_budget()
