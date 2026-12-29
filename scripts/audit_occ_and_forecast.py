#!/usr/bin/env python3
"""Phase 9 — Read-only Audit of Occupancy Tracker, Day-1 ID Cost, & Weather Forecast.

Runs 7 days (2,016 steps) of rec_L3 (Memory.enabled=False, MatCache.enabled=False) on
0704/minneapolis_h1 and 0710/phoenix_h2, saving results/phase9_occ_audit.json.
"""

from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
_NUMBA_CACHE = ROOT / ".cache" / "numba"
os.chdir(ROOT)
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_v] = "1"
os.environ["NUMBA_CACHE_DIR"] = str(_NUMBA_CACHE)
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "smart_buildings" / "policies" / "rom_mpc" / "layers") not in sys.path:
    sys.path.insert(0, str(ROOT / "smart_buildings" / "policies" / "rom_mpc" / "layers"))

import numpy as np


def _init_worker() -> None:
    os.chdir(ROOT)
    for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ[_v] = "1"
    os.environ["NUMBA_CACHE_DIR"] = str(_NUMBA_CACHE)


def audit_one(scenario: str, max_steps: int = 2016) -> dict[str, Any]:
    os.chdir(ROOT)
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    if str(ROOT / "smart_buildings" / "policies" / "rom_mpc" / "layers") not in sys.path:
        sys.path.insert(0, str(ROOT / "smart_buildings" / "policies" / "rom_mpc" / "layers"))

    from memory import MatCache, Memory
    from smart_buildings import evaluate
    from smart_buildings.policies.rom_mpc import Budget, RomMpcRecL3Policy

    assert Memory.enabled is False and MatCache.enabled is False
    Budget.start = time.time()
    Budget.steps = 0
    Budget.rung = 0
    Budget.used = [0] * 6
    Budget.last = None
    Budget.planned = 0
    Budget.sums = [[0.0, 0] for _ in range(3)]
    Budget.here = [[0.0, 0] for _ in range(3)]

    cfg_dir = ROOT / "smart_buildings" / "eval_splits" / "holdout_gen" / scenario
    env = evaluate.load_hybrid_environment(cfg_dir / "config.gin")
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0

    captured_rr = [None]
    captured_ri = [None]
    orig_cr = env.reward_function.compute_reward

    def _spy(ri):
        captured_ri[0] = ri
        rr = orig_cr(ri)
        captured_rr[0] = rr
        return rr

    env.reward_function.compute_reward = _spy
    obs, _ = env.reset()
    meta = evaluate.create_building_meta_data(env, cfg_dir)
    pol = RomMpcRecL3Policy(meta, env.action_spec())
    c = pol.core.main
    hvac = env.building.simulator._hvac
    vav_to_zones = [list(hvac.get_zones_for_vav(z)) for z in c.zones]

    rf = env.reward_function
    w_p = float(rf.productivity_weight)
    w_e = float(rf.energy_cost_weight)
    w_c = float(rf.carbon_emission_weight)
    w_sum = w_p + w_e + w_c

    # Per-step logs
    step_C = np.zeros(max_steps)
    step_E = np.zeros(max_steps)
    step_G = np.zeros(max_steps)
    step_hr = np.zeros(max_steps)
    step_dow = np.zeros(max_steps, dtype=int)
    step_toa = np.zeros(max_steps)
    step_N_true = np.zeros(max_steps)

    # Forecast logs (1h=12, 6h=72, 12h=144)
    fc_1h = np.full(max_steps, np.nan)
    fc_6h = np.full(max_steps, np.nan)
    fc_12h = np.full(max_steps, np.nan)

    # Check 1 counters
    aft_15_19_drop_C = aft_15_19_drop_E = aft_15_19_drop_G = 0.0
    aft_15_19_zero_C = aft_15_19_zero_E = aft_15_19_zero_G = 0.0
    aft_15_19_steps = 0
    aft_15_19_zero_steps = 0
    morn_ahu_on_all_empty_steps = 0
    morn_ahu_on_total_steps = 0
    morn_empty_zone_Wpos_ahu_on = 0
    morn_empty_zone_total = 0

    t0 = time.perf_counter()
    prev_N = 0.0

    for step in range(max_steps):
        a = pol.get_action(obs)
        # Log 1h, 6h, 12h ahead weather forecast from controller.forecast()
        fc = c.forecast(np.array([step + 12, step + 72, step + 144]))
        fc_1h[step] = float(fc[0])
        fc_6h[step] = float(fc[1])
        fc_12h[step] = float(fc[2])

        hr = float(c.hour[step])
        dow = int(c.dow[step])
        toa = float(c.toa[step])
        step_hr[step] = hr
        step_dow[step] = dow
        step_toa[step] = toa

        # Capture W_lo/W_hi at k+1 for Check 1.3
        _, _, W_lo, W_hi, Wq_lo, Wq_hi = c.band_recourse([step + 1])
        W_any_pos = (W_lo[0] > 0) | (W_hi[0] > 0) | (Wq_lo[0] > 0) | (Wq_hi[0] > 0)
        on = c.F.A[-1]["on"]

        obs, rew, term, trunc, _ = env.step(a)
        rr = captured_rr[0]
        ri = captured_ri[0]

        c_l = abs((w_p * float(rr.normalized_productivity_regret)) / w_sum)
        e_l = abs((-w_e * float(rr.normalized_energy_cost)) / w_sum)
        g_l = abs((-w_c * float(rr.normalized_carbon_emission)) / w_sum)
        step_C[step] = c_l
        step_E[step] = e_l
        step_G[step] = g_l

        zris = ri.zone_reward_infos
        nv = np.array(
            [sum(float(zris[zn].average_occupancy) for zn in zlist if zn in zris) for zlist in vav_to_zones],
            dtype=float,
        )
        N_cur = float(nv.sum())
        step_N_true[step] = N_cur

        # Check 1.1: Afternoon [15:00, 19:00)
        if dow < 5 and 15.0 <= hr < 19.0:
            aft_15_19_steps += 1
            if N_cur <= prev_N:
                aft_15_19_drop_C += c_l
                aft_15_19_drop_E += e_l
                aft_15_19_drop_G += g_l
            if N_cur < 0.5:
                aft_15_19_zero_steps += 1
                aft_15_19_zero_C += c_l
                aft_15_19_zero_E += e_l
                aft_15_19_zero_G += g_l

        # Check 1.3: Morning [06:00, 13:00) empty zone with W > 0 while AHU is ON
        if dow < 5 and 6.0 <= hr < 13.0:
            for h_idx in range(c.na):
                if on[h_idx]:
                    morn_ahu_on_total_steps += 1
                    zs = np.where(c.Z == h_idx)[0]
                    if (nv[zs] < 0.5).all() and W_any_pos[zs].any():
                        morn_ahu_on_all_empty_steps += 1
            emp = nv < 0.5
            morn_empty_zone_total += int(emp.sum())
            morn_empty_zone_Wpos_ahu_on += int((emp & W_any_pos & on[c.Z]).sum())

        prev_N = N_cur
        if term or trunc:
            break

    tot_score_sum = float(np.sum(step_C + step_E + step_G))
    tot_score_mean = tot_score_sum / max_steps

    # Check 2: Per-day breakdown (Day 1..7 = 288-step chunks)
    days = []
    for d in range(7):
        sl = slice(d * 288, (d + 1) * 288)
        dC = float(np.mean(step_C[sl]))
        dE = float(np.mean(step_E[sl]))
        dG = float(np.mean(step_G[sl]))
        dTot = dC + dE + dG
        days.append(
            {
                "day": d + 1,
                "dow_start": int(step_dow[d * 288]),
                "max_N_true": int(round(float(np.max(step_N_true[sl])))),
                "mean_T_out_K": round(float(np.mean(step_toa[sl])), 2),
                "score": round(dTot, 5),
                "C": round(dC, 5),
                "E": round(dE, 5),
                "G": round(dG, 5),
            }
        )
    d1_score = days[0]["score"]
    d27_mean = float(np.mean([x["score"] for x in days[1:]]))
    d27_work = [x["score"] for x in days[1:] if x["max_N_true"] > 0]
    d27_work_mean = float(np.mean(d27_work)) if d27_work else d27_mean

    # Check 3: Forecast MAE / RMSE at 1h, 6h, 12h
    def _fc_err(fc_arr, lag):
        pred = fc_arr[:-lag]
        real = step_toa[lag:]
        ok = np.isfinite(pred)
        err = pred[ok] - real[ok]
        return {
            "n": int(ok.sum()),
            "mae_K": round(float(np.mean(np.abs(err))), 3),
            "rmse_K": round(float(np.sqrt(np.mean(err ** 2))), 3),
            "bias_K": round(float(np.mean(err)), 3),
        }

    return {
        "scenario": scenario,
        "steps": max_steps,
        "wall_s": round(time.perf_counter() - t0, 1),
        "total_score": round(tot_score_mean, 5),
        "check1_occupancy": {
            "daily_max_N": [x["max_N_true"] for x in days],
            "aft_15_19_steps": aft_15_19_steps,
            "aft_15_19_drop_score_pct": round((aft_15_19_drop_C + aft_15_19_drop_E + aft_15_19_drop_G) / max(tot_score_sum, 1e-12) * 100.0, 2),
            "aft_15_19_drop_CEG_mean": [round(aft_15_19_drop_C / max_steps, 5), round(aft_15_19_drop_E / max_steps, 5), round(aft_15_19_drop_G / max_steps, 5)],
            "aft_15_19_zero_steps": aft_15_19_zero_steps,
            "aft_15_19_zero_score_pct": round((aft_15_19_zero_C + aft_15_19_zero_E + aft_15_19_zero_G) / max(tot_score_sum, 1e-12) * 100.0, 2),
            "morn_ahu_on_total": morn_ahu_on_total_steps,
            "morn_ahu_on_all_empty_only_rec": morn_ahu_on_all_empty_steps,
            "morn_ahu_on_all_empty_pct": round(morn_ahu_on_all_empty_steps / max(morn_ahu_on_total_steps, 1) * 100.0, 2),
            "morn_empty_zsteps_Wpos_ahu_on_pct": round(morn_empty_zone_Wpos_ahu_on / max(morn_empty_zone_total, 1) * 100.0, 2),
        },
        "check2_day1_id": {
            "days": days,
            "day1_score": round(d1_score, 5),
            "days2_7_mean": round(d27_mean, 5),
            "day1_vs_d27_ratio": round(d1_score / max(d27_mean, 1e-12), 3),
            "days2_7_workdays_mean": round(d27_work_mean, 5),
            "day1_vs_workdays_ratio": round(d1_score / max(d27_work_mean, 1e-12), 3),
        },
        "check3_forecast": {
            "h1_12st": _fc_err(fc_1h, 12),
            "h6_72st": _fc_err(fc_6h, 72),
            "h12_144st": _fc_err(fc_12h, 144),
        },
    }


def main() -> None:
    t0 = time.perf_counter()
    scenarios = ("building_holdout_0704/minneapolis_h1", "building_holdout_0710/phoenix_h2")
    with ProcessPoolExecutor(max_workers=2, initializer=_init_worker) as ex:
        res_list = list(ex.map(audit_one, scenarios))

    out = {"wall_s": round(time.perf_counter() - t0, 1), "scenarios": {r["scenario"]: r for r in res_list}}
    out_path = ROOT / "results" / "phase9_occ_audit.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")

    for r in res_list:
        print(f"\n=== {r['scenario']} (2016 steps, score={r['total_score']:.5f}, {r['wall_s']}s) ===")
        print("  Check 1 (Occ):", r["check1_occupancy"])
        print("  Check 2 (Day-1 ID):", {k: v for k, v in r["check2_day1_id"].items() if k != "days"})
        for d in r["check2_day1_id"]["days"]:
            print(f"    Day {d['day']} (dow={d['dow_start']} maxN={d['max_N_true']:2d} Toa={d['mean_T_out_K']:6.2f}K): score={d['score']:.5f} (C={d['C']:.5f} E={d['E']:.5f} G={d['G']:.5f})")
        print("  Check 3 (Forecast):", r["check3_forecast"])
    print(f"\nSaved {out_path} in {out['wall_s']}s", flush=True)


if __name__ == "__main__":
    main()
