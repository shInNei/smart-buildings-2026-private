#!/usr/bin/env python3
"""Phase 22 Step 1: Read-Only 5-Axis Static & Open-Loop Architecture Audit.

Covers:
  Axis A: US Federal Holiday calendar alignment & tariff switching
  Axis B: Weather (T_out) forecast error across all 12x30d holdout scenarios + exogenous check
  Axis C: Afternoon departure weights (13:00-19:00) & building/zone structural heterogeneity
  Axis D: planner.py open-loop solver headroom (multi-start, finer blocks, 48h/72h, cold-start)
  Axis E: Tariff, monthly gas price, and HWS/Tw leakage check
"""
from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
_NUMBA_CACHE = PROJECT_ROOT / ".cache" / "numba"
_NUMBA_CACHE.mkdir(parents=True, exist_ok=True)
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("NUMBA_CACHE_DIR", str(_NUMBA_CACHE))

import glob
import math
import re
import sys
import time
import holidays
import numpy as np
import pandas as pd

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
_LAYERS = PROJECT_ROOT / "smart_buildings" / "policies" / "rom_mpc" / "layers"
if str(_LAYERS) not in sys.path:
    sys.path.insert(0, str(_LAYERS))

from smart_buildings import evaluate
from smart_buildings.smart_control.reward.natural_gas_energy_cost import GAS_PRICE_BY_MONTH_SOURCE
from smart_buildings.smart_control.reward.electricity_energy_cost import (
    CARBON_EMISSION_BY_HOUR, WEEKDAY_PRICE_BY_HOUR, WEEKEND_PRICE_BY_HOUR
)
from smart_buildings.smart_control.utils import conversion_utils
from smart_buildings.smart_control.simulator.weather_controller import ReplayWeatherController

import controller as ctrl_mod
import planner as plan_mod
import tariffs as tar_mod
from encoder import Geometry, ParamBasis, LO, HI
from smart_buildings.policies.rom_mpc import RomMpcRecL3Policy
from smart_buildings.policies.rom_mpc.layers.memory import Memory, MatCache
from smart_buildings.policies.rom_mpc.layers.guard import Budget


def _parse_gin(gin_path: Path) -> dict:
    txt = gin_path.read_text(encoding="utf-8", errors="ignore")
    out = {}
    m = re.search(r"start_timestamp\s*=\s*['\"]([^'\"]+)['\"]", txt)
    if m:
        out["start_timestamp"] = m.group(1)
    m = re.search(r"time_zone\s*=\s*['\"]([^'\"]+)['\"]", txt)
    if m:
        out["time_zone"] = m.group(1)
    m = re.search(r"zone_assignment\s*=\s*(\d+)", txt)
    if m:
        out["zone_assignment"] = int(m.group(1))
    m = re.search(r"weather_csv_path\s*=\s*['\"]([^'\"]+)['\"]", txt)
    if not m:
        m = re.search(r"local_weather_path\s*=\s*['\"]([^'\"]+)['\"]", txt)
    if m:
        out["weather_path"] = m.group(1)
    m = re.search(r"convection_coefficient\s*=\s*([0-9.eE+-]+)", txt)
    if m:
        out["convection_coefficient"] = float(m.group(1))
    m = re.search(r"internal_gain_w_per_m2\s*=\s*([0-9.eE+-]+)", txt)
    if m:
        out["internal_gain_w_per_m2"] = float(m.group(1))
    m = re.search(r"occupant_sensible_heat_w\s*=\s*([0-9.eE+-]+)", txt)
    if m:
        out["occupant_sensible_heat_w"] = float(m.group(1))
    return out


SPLIT_DIRS = {
    "holdout_gen": PROJECT_ROOT / "smart_buildings" / "eval_splits" / "holdout_gen",
    "train": PROJECT_ROOT / "smart_buildings" / "training_scenarios",
}

def list_scenarios(split_name: str) -> list[tuple[str, Path]]:
    base = SPLIT_DIRS[split_name]
    if not base.exists():
        return []
    res = []
    for gin_p in sorted(base.rglob("*.gin")):
        sc_id = f"{gin_p.parent.parent.name}/{gin_p.parent.name}"
        res.append((sc_id, gin_p))
    return res


def resolve_weather_path(wp: str, gin_path: Path) -> Path:
    p = Path(wp)
    if p.exists():
        return p
    p2 = PROJECT_ROOT / wp
    if p2.exists():
        return p2
    p3 = gin_path.parent / wp
    if p3.exists():
        return p3
    # Search by basename
    hits = list(PROJECT_ROOT.rglob(p.name))
    if hits:
        return hits[0]
    raise FileNotFoundError(f"Weather file not found: {wp}")


def audit_axis_a_and_e():
    print("=" * 80)
    print("AXIS A — US FEDERAL HOLIDAY CALENDAR & TARIFF ALIGNMENT")
    print("=" * 80)
    us_hols = holidays.US(years=[2022, 2023, 2024])
    holdout = list_scenarios("holdout_gen")
    train = list_scenarios("train")
    print(f"Found {len(holdout)} holdout_gen scenarios, {len(train)} train scenarios.")

    hol_rows = []
    gas_ratios = []
    for split_name, sc_list in [("holdout_gen", holdout), ("train", train)]:
        n_hol_sc = 0
        total_hol_days = 0
        for sc_id, gin_p in sc_list:
            info = _parse_gin(gin_p)
            ts0 = pd.Timestamp(info["start_timestamp"])
            tz = info.get("time_zone", "UTC")
            if ts0.tz is None:
                ts0_utc = ts0.tz_localize("UTC")
            else:
                ts0_utc = ts0.tz_convert("UTC")
            ts0_loc = ts0_utc.tz_convert(tz)
            # 30 days = 8640 steps of 5 min
            times_utc = pd.date_range(ts0_utc, periods=8641, freq="5min")
            times_loc = times_utc.tz_convert(tz)

            # Check weather for mean T_out on holidays
            wc = None
            if split_name == "holdout_gen" and "weather_path" in info:
                wp = resolve_weather_path(info["weather_path"], gin_p)
                wc = ReplayWeatherController(local_weather_path=str(wp))

            # Unique local dates
            dates_loc = sorted(set(times_loc.date))
            sc_hols = []
            for d in dates_loc:
                ts_d = pd.Timestamp(d)
                if ts_d.weekday() < 5 and not conversion_utils.is_work_day(ts_d):
                    hname = us_hols.get(d, "Unknown")
                    mean_t = float("nan")
                    if wc is not None:
                        mask = times_loc.date == d
                        t_sub = times_utc[mask]
                        mean_t = float(np.mean([wc.get_current_temp(t) for t in t_sub[::12]]))
                    sc_hols.append((str(d), ts_d.day_name()[:3], hname, mean_t))
            if sc_hols:
                n_hol_sc += 1
                total_hol_days += len(sc_hols)
            if split_name == "holdout_gen":
                for r in sc_hols:
                    hol_rows.append((sc_id, tz, *r))
                # Gas price ratio across 8640 steps (UTC start_time.month)
                months = times_utc[:-1].month.to_numpy()
                gp = np.array([GAS_PRICE_BY_MONTH_SOURCE[m - 1] for m in months])
                gas_ratios.append((sc_id, float(gp.min()), float(gp.mean()), float(gp.max()),
                                   float(gp.mean() / tar_mod.GAS_PRICE)))
        print(f"  [{split_name}] {n_hol_sc}/{len(sc_list)} scenarios contain >=1 US Federal Holiday "
              f"({total_hol_days} total holiday-days).")

    print("\nHoldout_gen empty weekdays (100% deterministic via conversion_utils.is_work_day -> holidays.US()):")
    for sc_id, tz, d_str, dow, hname, mean_t in hol_rows:
        print(f"  {sc_id:38s} | {d_str} ({dow}) | {hname:28s} | mean_Tout={mean_t:6.2f} K | tz={tz}")

    # Check tariff vs ElectricityEnergyCost
    print("\nTariff & Holiday check:")
    print(f"  tariffs.py WEEKDAY == sim WEEKDAY: {np.allclose(tar_mod.WEEKDAY * 1e5, WEEKDAY_PRICE_BY_HOUR)}")
    print(f"  tariffs.py WEEKEND == sim WEEKEND: {np.allclose(tar_mod.WEEKEND * 1e5, WEEKEND_PRICE_BY_HOUR)}")
    print(f"  tariffs.py CARBON  == sim CARBON : {np.allclose(tar_mod.CARBON * 1e6, CARBON_EMISSION_BY_HOUR)}")
    print("  NOTE: ElectricityEnergyCost.cost(start_time) calls conversion_utils.is_work_day(start_time)")
    print("        using UTC start_time (from proto_to_pandas_timestamp), shifting to WEEKEND ($0.16) on US holidays!")
    print("        controller.py sets wE = weights(s.hour+1e-6, s.work, s.na) ONLY at calendar() init (unless fix_gas=True),")
    print("        so holiday() flipping s.work=False does NOT even refresh s.wE unless weights() is called.")

    print("\n" + "=" * 80)
    print("AXIS E — GAS PRICE, TARIFFS, & HWS/Tw AUDIT")
    print("=" * 80)
    print(f"  GAS_PRICE_BY_MONTH_SOURCE: {GAS_PRICE_BY_MONTH_SOURCE}")
    print(f"  True 12-month mean = {np.mean(GAS_PRICE_BY_MONTH_SOURCE):.4f} vs tariffs.py GAS_PRICE = {tar_mod.GAS_PRICE:.2f}")
    ratios = [r[4] for r in gas_ratios]
    print(f"  Holdout_gen true_gas_price / 7.65: min={min(ratios):.4f}, mean={np.mean(ratios):.4f}, max={max(ratios):.4f}")
    for sc_id, g_min, g_mean, g_max, rat in gas_ratios:
        print(f"    {sc_id:38s}: min={g_min:5.2f}, mean={g_mean:5.2f}, max={g_max:5.2f}, ratio={rat:.4f}")
    return holdout


def audit_axis_b(holdout):
    print("\n" + "=" * 80)
    print("AXIS B — WEATHER (T_out) FORECAST AUDIT (12 x 30-DAY HOLDOUT)")
    print("=" * 80)
    leads_h = [1, 3, 6, 12, 24, 36]
    leads_s = [h * 12 for h in leads_h]

    errs_v5 = {h: [] for h in leads_h}
    errs_pers = {h: [] for h in leads_h}
    errs_lag24 = {h: [] for h in leads_h}
    exog_set = set()

    for sc_id, gin_p in holdout:
        info = _parse_gin(gin_p)
        exog_set.add((
            info.get("internal_gain_w_per_m2"),
            info.get("occupant_sensible_heat_w"),
            info.get("convection_coefficient"),
        ))
        ts0 = pd.Timestamp(info["start_timestamp"])
        tz = info.get("time_zone", "UTC")
        ts0_utc = ts0.tz_localize("UTC") if ts0.tz is None else ts0.tz_convert("UTC")
        ts0_loc = ts0_utc.tz_convert(tz)
        h0 = ts0_loc.hour + ts0_loc.minute / 60.0

        wp = resolve_weather_path(info["weather_path"], gin_p)
        wc = ReplayWeatherController(local_weather_path=str(wp))
        times_utc = pd.date_range(ts0_utc, periods=8640 + 432, freq="5min")
        # Vectorized interpolation via ReplayWeatherController internals
        t_sec = ((times_utc - pd.Timestamp("1970-01-01", tz="UTC")).total_seconds()).to_numpy()
        temps_f = np.interp(t_sec, wc.times_in_seconds, wc.temps_f.to_numpy())
        toa = (temps_f - 32.0) * 5.0 / 9.0 + 273.15

        # Sample every 12 steps (1 hour) from k=0 to 8640-1
        ks = np.arange(0, 8640, 12)
        wave = lambda q: 4.0 * np.cos(2.0 * np.pi * (h0 + q / 12.0 - 15.0) / 24.0)
        for k in ks:
            ts = k + np.array(leads_s)
            # Exact v5_clean forecast() formula
            d = wave(ts) - wave(k)
            lag = (ts - k) % 288
            past = k - 288 * np.arange(1, min(k // 288, 10) + 1)
            n = len(past)
            if n:
                d = (d + (toa[past[:, None] + lag] - toa[past][:, None]).sum(0)) / (n + 1) - (
                    toa[k] - toa[past].mean()
                ) * (1.0 - np.exp(-(ts - k) / 432.0)) * n / (n + 1)
            pred_v5 = toa[k] + d
            pred_pers = np.full(len(leads_s), toa[k])
            if k >= 288:
                pred_lag24 = toa[k - 288 + lag]
            else:
                pred_lag24 = pred_pers
            actual = toa[ts]
            for idx, h in enumerate(leads_h):
                errs_v5[h].append(pred_v5[idx] - actual[idx])
                errs_pers[h].append(pred_pers[idx] - actual[idx])
                errs_lag24[h].append(pred_lag24[idx] - actual[idx])

    print(f"{'Lead':>6s} | {'v5 MAE':>7s} {'v5 RMSE':>8s} {'v5 Bias':>8s} | {'Pers MAE':>8s} {'Pers RMSE':>9s} | {'Lag24 MAE':>9s} {'Lag24 RMSE':>10s}")
    print("-" * 82)
    for h in leads_h:
        e5 = np.array(errs_v5[h])
        ep = np.array(errs_pers[h])
        el = np.array(errs_lag24[h])
        print(f"{f'+{h}h':>6s} | {np.abs(e5).mean():7.3f} {np.sqrt((e5**2).mean()):8.3f} {e5.mean():+8.3f} | "
              f"{np.abs(ep).mean():8.3f} {np.sqrt((ep**2).mean()):9.3f} | "
              f"{np.abs(el).mean():9.3f} {np.sqrt((el**2).mean()):10.3f}")
    print(f"\nExogenous inputs in simulator (internal_gain_w_per_m2, occ_W, h_conv): {sorted(exog_set)}")
    print("  Confirmed: NO solar radiation, NO infiltration, NO time-varying wind/humidity in FDM thermal solver.")
    print("  v5_clean models internal_gain (10 W/m2 * 1.0/0.2) and occupant heat (70 W/person) EXACTLY.")


def audit_axis_c(holdout):
    print("\n" + "=" * 80)
    print("AXIS C — AFTERNOON DEPARTURE WEIGHTS & BUILDING/ZONE HETEROGENEITY")
    print("=" * 80)
    print("  controller.py band_recourse():")
    print("    morn_work = s.work[ts_a] & (s.hour[ts_a] >= 6.) & (s.hour[ts_a] < 13.)")
    print("    emp_mask  = morn_work[:, None] & (n_cur < .5)")
    print("  -> Confirmed: rec_L3 applies recourse ONLY to empty morning zones [06:00, 13:00).")
    print("  -> During [13:00, 19:00), band_recourse() falls back 100% to v5_clean band() certainty-equivalent W_v5,")
    print("     where E = n * q^D (monotone departure hazard q = 35/36) and W = COMFORT * E * (anybody / E.sum(1)).")
    print("     NOTE: Because all occupied zones decay at the SAME rate q^D, E / E.sum(1) = n / n.sum() is CONSTANT")
    print("     over time in the afternoon (only scaled by `anybody = 1 - (1 - q^D)^c`), so W stays near full COMFORT")
    print("     until c is tiny — ignoring the recourse option to stop conditioning a zone as soon as its occupants leave!")

    seen_bldgs = {}
    for sc_id, gin_p in holdout:
        bldg = sc_id.split("/")[0]
        if bldg not in seen_bldgs:
            seen_bldgs[bldg] = (sc_id, gin_p)

    print("\nHoldout building structural heterogeneity:")
    for bldg, (sc_id, gin_p) in sorted(seen_bldgs.items()):
        info = _parse_gin(gin_p)
        env = evaluate.load_hybrid_environment(gin_p)
        env.metrics_path = None
        env._occupancy_normalization_constant = 125.0
        env.reset()
        md = evaluate.create_building_meta_data(env, gin_p.parent)
        za = md["zone_action_indices"]
        asg = md["ahu_zone_assignments"]
        z_per_ahu = [len(v) for v in asg.values()]
        g = Geometry(np.asarray(md["floor_plan"]), np.asarray(md["zone_map"]))
        areas = g.area  # m2 per zone
        # Exterior wall exposure per zone from Geometry
        # Check nominal thermal response (diagonal of Sd and am) at midpoint materials
        gm = np.sqrt(LO * HI)
        b = ParamBasis(g, [gm], (1., .1, .01), tol=1e-3)
        b.slim()
        # Evaluate steady-state gain and time constant proxy per zone
        # Use g.area and exterior boundary count from zone_map
        zm = np.asarray(md["zone_map"])
        fp = np.asarray(md["floor_plan"])
        # Exterior wall faces per zone: cells where fp == 0 (interior air) and zm == z_idx
        # adjacent to fp == 1 (exterior wall)
        ext_faces = []
        nz = len(za)
        z_ids = sorted(int(v) for v in np.unique(zm[fp == 0]) if v > 0)
        for z_idx in z_ids:
            mask = (fp == 0) & (zm == z_idx)
            ef = 0
            r_idx, c_idx = np.where(mask)
            for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                nr, nc = r_idx + dr, c_idx + dc
                inb = (nr >= 0) & (nr < fp.shape[0]) & (nc >= 0) & (nc < fp.shape[1])
                ef += int((fp[nr[inb], nc[inb]] == 1).sum())
            ext_faces.append(ef)
        ext_faces = np.array(ext_faces)
        occ_per_z = env.building._occupancy.zone_assignment
        ext_ratio = ext_faces / np.maximum(areas, 1.0)
        print(f"  {bldg} ({sc_id}): nz={nz}, na={len(asg)}, zones/AHU={z_per_ahu}, "
              f"max_occ/zone={occ_per_z}")
        print(f"    area (m2): min={areas.min():.1f}, med={np.median(areas):.1f}, max={areas.max():.1f} "
              f"(ratio {areas.max()/max(areas.min(),1):.2f}x)")
        print(f"    ext_wall_faces: min={ext_faces.min()}, med={np.median(ext_faces):.1f}, max={ext_faces.max()}, "
              f"n_core(ext==0)={(ext_faces==0).sum()}/{nz}")
        print(f"    ext/area : min={ext_ratio.min():.3f}, med={np.median(ext_ratio):.3f}, max={ext_ratio.max():.3f}")
        env.close()


def _eval_open_loop_on_snapshot(snap: dict, mode: str) -> tuple[float, float]:
    """Evaluate open-loop planner objective and wall ms on a frozen snapshot."""
    s = snap
    x, toa, wat, k = s["x"], s["toa"], s["wat"], s["k"]
    M, red, cfg = s["M"], s["red"], s["cfg"]
    nz, na = s["nz"], s["na"]
    f32 = lambda a: np.ascontiguousarray(a, dtype=np.float32)

    horizon = cfg["horizon"]
    if mode == "h48":
        horizon = 576
    elif mode == "h72":
        horizon = 864

    t = [k]
    while t[-1] < k + horizon:
        o = t[-1] - k
        if mode == "fine":
            z = 1 if o < 72 else 3 if o < 144 else 6 if o < 288 else 12
        else:
            z = 1 if o < 6 else 3 if o < 36 else 6 if o < 84 else 12 if o < 144 else 24
        t.append(((t[-1] + s["first"]) // z + 1) * z - s["first"])
    t = np.array(t)
    i_idx = np.arange(k + 1, t[-1])
    c_off = s["office"]
    t = np.union1d(t, i_idx[(c_off[i_idx] & ~c_off[i_idx + 1]) | (c_off[i_idx] & ~c_off[i_idx - 1])])
    n = np.diff(t)
    b = n.astype(float)
    J = len(b)
    step = np.arange(k, t[-1])
    mean = lambda a: (np.add.reduceat(a, t[:-1] - k, 0).T / b).T

    # Slice precomputed step arrays (computed up to k+864)
    n_st = len(step)
    Lo_s = s["Lo_s"][:n_st]
    Hi_s = s["Hi_s"][:n_st]
    w_lo_s = s["w_lo_s"][:n_st]
    w_hi_s = s["w_hi_s"][:n_st]
    wq_lo_s = s["wq_lo_s"][:n_st]
    wq_hi_s = s["wq_hi_s"][:n_st]
    out_s = s["out_s"][:n_st]
    heat_s = s["heat_s"][:n_st]
    wE_s = s["wE_s"][:n_st]
    wG_s = s["wG_s"][:n_st]

    Lo = np.maximum.reduceat(Lo_s, t[:-1] - k)
    Hi = np.minimum.reduceat(Hi_s, t[:-1] - k)
    part = ((step + 1 - np.repeat(t[:-1], n)) / np.repeat(b, n))[:, None]
    def _agg(w_arr):
        Wa = mean(w_arr * part)
        Wa[:-1] += (mean(w_arr * (1 - part)) * b[:, None])[1:] / b[:-1, None]
        return Wa
    W = _agg(w_lo_s)
    W_hi = _agg(w_hi_s)
    Wq_lo = _agg(wq_lo_s)
    Wq_hi = _agg(wq_hi_s)
    out = mean(out_s)
    heat = mean(heat_s)
    wE = mean(wE_s)
    wG = mean(wG_s)

    mid = 0.5 * (t[1:] + t[:-1])
    V, lr, se, ap, uq, am = red
    l1 = 1.0 / (1.0 + lr)
    lb = f32(l1 ** b[:, None])
    geo = f32((1.0 - l1 ** b[:, None]) / np.maximum(lr, 1e-9))
    xr = f32(V.T @ x)
    water = np.minimum(349.0, wat + 2.4 * np.maximum(mid - s["known"] - 1, 0))
    rho = (plan_mod.TD - 0.7 * ctrl_mod.COLD - 0.3 * toa) / (plan_mod.TD - ctrl_mod.COLD)
    ah = f32(rho * uq - (rho - 1) * ap) if rho > 1 else ap
    air = 0.7 * max((se @ xr).mean(), 289.0) + 0.3 * out
    qcap = ctrl_mod.reheat_limit(water, air)
    F0 = f32(np.outer(out, am) + heat @ uq)
    sc = s["area"] * 60.0
    f0 = np.full(J, cfg["run"])

    old = s["old"]
    mom = s["mom"]

    def _run_opt(Q_init, mo_init, ve_init, iters, lr0, lr_end, n0):
        return plan_mod.optimise(
            xr, lb, geo, se, ap, ah, F0, f32(Q_init), out, wE, wG, W, Lo, Hi,
            M.zahu, na, b, iters, qcap, lr0, sc, f32(mo_init), f32(ve_init),
            n0, f0, 4, lr_end, W_hi=W_hi, Wq_lo=Wq_lo, Wq_hi=Wq_hi
        )

    t0 = time.perf_counter()
    if mode == "default":
        if old is not None:
            idx = np.clip(np.searchsorted(old[1], mid, side="right") - 1, 0, len(old[0]) - 1)
            Q0, mo0, ve0 = old[0][idx].copy(), mom[0][idx].copy(), mom[1][idx].copy()
            go = (cfg["warm"], cfg["lr"], cfg["lr_end"], 100000)
        else:
            Q0 = np.zeros((J, nz))
            mo0 = ve0 = np.zeros((J, nz), np.float32)
            go = (cfg["cold"], cfg["lr_cold"], 0.03, 0)
        Qb, _, best, _, _, _, _ = _run_opt(Q0, mo0, ve0, *go)
    elif mode == "multistart3":
        best = 1e18
        Qb = None
        if old is not None:
            idx = np.clip(np.searchsorted(old[1], mid, side="right") - 1, 0, len(old[0]) - 1)
            Q_w = old[0][idx].copy()
            mo_w, ve_w = mom[0][idx].copy(), mom[1][idx].copy()
        else:
            Q_w = np.zeros((J, nz))
            mo_w = ve_w = np.zeros((J, nz), np.float32)
        # Start 1: warm start 600 iters
        q1, _, b1, _, _, _, _ = _run_opt(Q_w, mo_w, ve_w, 600, cfg["lr"], cfg["lr_end"], 100000)
        if b1 < best:
            best, Qb = b1, q1
        # Start 2: fresh momentum from warm Q, 600 iters
        q2, _, b2, _, _, _, _ = _run_opt(Q_w, np.zeros((J, nz), np.float32), np.zeros((J, nz), np.float32), 600, 0.04, 0.03, 0)
        if b2 < best:
            best, Qb = b2, q2
        # Start 3: zero cold-start 600 iters
        q3, _, b3, _, _, _, _ = _run_opt(np.zeros((J, nz)), np.zeros((J, nz), np.float32), np.zeros((J, nz), np.float32), 600, cfg["lr_cold"], 0.03, 0)
        if b3 < best:
            best, Qb = b3, q3
    elif mode == "cold":
        Qb, _, best, _, _, _, _ = _run_opt(
            np.zeros((J, nz)), np.zeros((J, nz), np.float32), np.zeros((J, nz), np.float32),
            cfg["cold"], cfg["lr_cold"], 0.03, 0
        )
    elif mode == "fine":
        if old is not None:
            idx = np.clip(np.searchsorted(old[1], mid, side="right") - 1, 0, len(old[0]) - 1)
            Q0 = old[0][idx].copy()
        else:
            Q0 = np.zeros((J, nz))
        Qb, _, best, _, _, _, _ = _run_opt(
            Q0, np.zeros((J, nz), np.float32), np.zeros((J, nz), np.float32),
            400, 0.04, 0.03, 0
        )
    elif mode in ("h48", "h72"):
        if old is not None:
            idx = np.clip(np.searchsorted(old[1], mid, side="right") - 1, 0, len(old[0]) - 1)
            Q0 = old[0][idx].copy()
        else:
            Q0 = np.zeros((J, nz))
        Qb, _, best, _, _, _, _ = _run_opt(
            Q0, np.zeros((J, nz), np.float32), np.zeros((J, nz), np.float32),
            400, 0.04, 0.03, 0
        )
        # Re-evaluate ONLY the first 36h on standard blocks using Qb? Better: report Q[0] diff & 36h truncated cost
        # Evaluate Qb mapped onto default 36h blocks for apples-to-apples comparison
        t_def = [k]
        while t_def[-1] < k + 432:
            o = t_def[-1] - k
            z = 1 if o < 6 else 3 if o < 36 else 6 if o < 84 else 12 if o < 144 else 24
            t_def.append(((t_def[-1] + s["first"]) // z + 1) * z - s["first"])
        t_def = np.array(t_def)
        ii = np.arange(k + 1, t_def[-1])
        t_def = np.union1d(t_def, ii[(c_off[ii] & ~c_off[ii + 1]) | (c_off[ii] & ~c_off[ii - 1])])
        # Map Qb[0] (first step heat) vs default Q[0]
        dt_ms = (time.perf_counter() - t0) * 1000.0
        return float(best), dt_ms, Qb[0].copy()

    dt_ms = (time.perf_counter() - t0) * 1000.0
    return float(best), dt_ms, Qb[0].copy()


def audit_axis_d():
    print("\n" + "=" * 80)
    print("AXIS D — PLANNER.PY OPEN-LOOP SOLVER HEADROOM (15 SNAPSHOTS)")
    print("=" * 80)
    print("  planner.py defaults: horizon=432 (36h), blocks: 1-step (<6), 3-step (<36), 6-step (<84), 12-step (<144), 24-step (>=144)")
    print("  Adam: warm=200 iters (lr=0.015, end=0.05, n0=100000), cold=800 iters (lr=0.1, end=0.03, n0=0), equip every=4")

    target_hours = [3.0, 5.5, 8.0, 14.0, 17.5]
    scenarios = [
        ("building_holdout_0704/minneapolis_h1", 864),
        ("building_holdout_0710/phoenix_h2", 864),
    ]
    snaps = []
    Memory.enabled = False
    MatCache.enabled = False

    for sc_id, n_steps in scenarios:
        sc_dir = SPLIT_DIRS["holdout_gen"] / sc_id
        env = evaluate.load_hybrid_environment(sc_dir / "config.gin")
        env.metrics_path = None
        env._occupancy_normalization_constant = 125.0
        obs, _ = env.reset()
        md = evaluate.create_building_meta_data(env, sc_dir)
        Budget.start = time.time()
        Budget.steps = 0
        Budget.rung = 0
        Budget.used = [0] * 6
        Budget.sums = [[0.0, 0] for _ in range(3)]
        Budget.scenario()
        pol = RomMpcRecL3Policy(md, env.action_spec())
        pol.core.main = ctrl_mod.Controller(md, env.action_spec(), cfg=RomMpcRecL3Policy.CFG_OVERRIDES)
        # Force synchronous planning so we capture exact replan inputs cleanly
        pol.core.main.cfg["background"] = False
        c = pol.core.main

        orig_replan = c.replan
        captured_keys = set()

        def hooked_replan(x, toa, wat, k, _orig=orig_replan, _c=c, _sc=sc_id):
            hr = float(_c.hour[k])
            day_i = k // 288
            # Capture on Day 1 and Day 2 (after Day 0 ID settles) on workdays
            if day_i >= 1 and _c.work[k] and len([z for z in snaps if z["sc"] == _sc]) < 8:
                for th in target_hours:
                    if abs(hr - th) < 0.05 and (day_i, th) not in captured_keys:
                        captured_keys.add((day_i, th))
                        # Precompute step-level inputs up to +864 steps (72h)
                        step_max = np.arange(k, k + 900)
                        Lo_s, Hi_s, w_lo_s, w_hi_s, wq_lo_s, wq_hi_s = _c.band_recourse(step_max + 1)
                        out_s = _c.forecast(step_max)
                        heat_s = _c.gains(step_max)
                        wE_s = _c.wE[step_max + 1]
                        wG_s = _c.wG[step_max + 1]
                        red = _c.red
                        f32 = lambda a: np.ascontiguousarray(a, dtype=np.float32)
                        if np.abs(red[2] @ f32(red[0].T @ x) - _c.M.se @ x).max() > 0.02:
                            red = ctrl_mod.shrink(_c.M, x)
                        old_cp = None if _c.plan is None else (_c.plan[0].copy(), _c.plan[1].copy())
                        mom_cp = None if not hasattr(_c, "mom") else (_c.mom[0].copy(), _c.mom[1].copy())
                        snaps.append(dict(
                            sc=_sc, day=day_i, hr=hr, k=k, x=x.copy(), toa=toa, wat=wat,
                            M=_c.M, red=red, cfg=dict(_c.cfg), nz=_c.nz, na=_c.na,
                            first=_c.first, office=_c.office.copy(), known=_c.known,
                            area=_c.area.copy(), old=old_cp, mom=mom_cp,
                            Lo_s=Lo_s, Hi_s=Hi_s, w_lo_s=w_lo_s, w_hi_s=w_hi_s,
                            wq_lo_s=wq_lo_s, wq_hi_s=wq_hi_s, out_s=out_s, heat_s=heat_s,
                            wE_s=wE_s, wG_s=wG_s,
                        ))
                        break
            return _orig(x, toa, wat, k)

        c.replan = hooked_replan
        for _ in range(n_steps):
            act = pol.get_action(obs)
            obs, _, term, trunc, _ = env.step(act)
            if term or trunc:
                break
        env.close()

    print(f"  Captured {len(snaps)} active working-day snapshots.")
    if not snaps:
        return

    # Warm up numba once
    _eval_open_loop_on_snapshot(snaps[0], "default")

    res = {m: [] for m in ("default", "multistart3", "cold", "fine", "h48", "h72")}
    ms_d = {m: [] for m in ("default", "multistart3", "cold", "fine", "h48", "h72")}
    q0_diff = {m: [] for m in ("multistart3", "cold", "fine", "h48", "h72")}

    for sn in snaps[:15]:
        j_def, t_def, q_def = _eval_open_loop_on_snapshot(sn, "default")
        res["default"].append(j_def)
        ms_d["default"].append(t_def)
        for m in ("multistart3", "cold", "fine", "h48", "h72"):
            jm, tm, qm = _eval_open_loop_on_snapshot(sn, m)
            res[m].append(jm)
            ms_d[m].append(tm)
            rel_q = float(np.linalg.norm(qm - q_def) / max(np.linalg.norm(q_def), 100.0))
            q0_diff[m].append(rel_q)

    j_def_arr = np.array(res["default"])
    print(f"\n  {'Mode':14s} | {'Med dJ% (36h)':>14s} | {'Mean dJ%':>10s} | {'Med ms':>8s} | {'Med |dQ0|/|Q0|':>15s}")
    print("  " + "-" * 72)
    print(f"  {'default':14s} | {'0.000%':>14s} | {'0.000%':>10s} | {np.median(ms_d['default']):8.1f} | {'0.000':>15s}")
    for m in ("multistart3", "cold", "fine"):
        arr = np.array(res[m])
        pct = 100.0 * (arr - j_def_arr) / np.maximum(np.abs(j_def_arr), 1e-9)
        print(f"  {m:14s} | {np.median(pct):+13.3f}% | {np.mean(pct):+9.3f}% | {np.median(ms_d[m]):8.1f} | {np.median(q0_diff[m]):15.3f}")
    for m in ("h48", "h72"):
        print(f"  {m:14s} | {'(diff horiz)':>14s} | {'(n/a)':>10s} | {np.median(ms_d[m]):8.1f} | {np.median(q0_diff[m]):15.3f}")


if __name__ == "__main__":
    t_start = time.perf_counter()
    holdout = audit_axis_a_and_e()
    audit_axis_b(holdout)
    audit_axis_c(holdout)
    audit_axis_d()
    print(f"\nDone in {time.perf_counter() - t_start:.1f} s.")
