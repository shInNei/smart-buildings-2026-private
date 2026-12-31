#!/usr/bin/env python3
"""Phase 24 Step 3: Closed-Loop sbsim Benchmark for Standalone Monolithic MILP vs v5_clean + oracle_occ_wx.

STRICTLY OFFLINE DIAGNOSTIC CEILING GATE:
  - Uses src/mono_mpc/ (ZERO imports from rom_mpc_v5_clean).
  - Feeds offline Oracle (T_out_true, N_true) to measure whether dropping the
    2-tier planner<->dispatch split beats v5_clean + oracle_occ_wx on TRUE sbsim reward.
  - Test A: 24h Day-2 smoke & objective-fidelity check on 0704/minneapolis_h1.
  - Test B: 3-day (864-step) closed-loop head-to-head on minneapolis_h1 & phoenix_h2 (workers=2).
  - Test C: Conditional exact 5-min unaggregated 288x1 Day-2 MILP ceiling on minneapolis_h1.
"""
from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import concurrent.futures
import json
import re
import sys
import time
import numpy as np
import pandas as pd

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from smart_buildings import evaluate
from smart_buildings.smart_control.reward.natural_gas_energy_cost import GAS_PRICE_BY_MONTH_SOURCE
from smart_buildings.smart_control.simulator.randomized_arrival_departure_occupancy import (
    RandomizedArrivalDepartureOccupancy,
)
from smart_buildings.smart_control.utils import conversion_utils

from src.mono_mpc.thermal import StandaloneThermalROM
from src.mono_mpc.adapter import ActionAdapter
from src.mono_mpc.milp_solver import MonolithicMILPSolver, DEFAULT_BLOCKS, exact_reward_weights


def extract_oracle_series(env, zones_ordered: list[str], na: int, n_steps: int, pad: int = 320):
    """Pre-extract exact T_out, per-zone N_step, office_mode, wE, wG for offline ceiling test."""
    sim = env.building.simulator
    wc = sim._weather_controller
    occ_orig = env.building._occupancy
    dt_sec = int(sim._time_step_sec)
    ts0 = sim._start_timestamp
    tz = occ_orig.time_zone
    total = n_steps + pad
    ts_list = [ts0 + pd.Timedelta(seconds=dt_sec * k) for k in range(total + 1)]

    toa_true = np.array([float(wc.get_current_temp(t)) for t in ts_list], dtype=np.float64)

    # Exact UTC reward timestamps & local office hours
    hour_utc = np.zeros(total, dtype=np.int64)
    work_utc = np.zeros(total, dtype=bool)
    gas_price = np.zeros(total, dtype=np.float64)
    office_loc = np.zeros(total, dtype=bool)
    for k in range(total):
        t = ts_list[k]
        # Note: sbsim timestamps are tz-naive local; proto_to_pandas_timestamp treats epoch as UTC
        t_loc = t.tz_localize(tz, nonexistent="shift_forward", ambiguous=True) if t.tz is None else t.tz_convert(tz)
        office_loc[k] = (t_loc.weekday() < 5) and (6 <= t_loc.hour < 19)
        t_utc = t.tz_localize("UTC") if t.tz is None else t.tz_convert("UTC")
        hour_utc[k] = t_utc.hour
        work_utc[k] = conversion_utils.is_work_day(t_utc)
        gas_price[k] = GAS_PRICE_BY_MONTH_SOURCE[t_utc.month - 1]

    wE, wG = exact_reward_weights(hour_utc, work_utc, gas_price, na)

    # Replicate exact occupancy sequence
    occ_sim = RandomizedArrivalDepartureOccupancy(
        zone_assignment=occ_orig.zone_assignment,
        earliest_expected_arrival_hour=occ_orig.earliest_expected_arrival_hour,
        latest_expected_arrival_hour=occ_orig.latest_expected_arrival_hour,
        earliest_expected_departure_hour=occ_orig.earliest_expected_departure_hour,
        latest_expected_departure_hour=occ_orig.latest_expected_departure_hour,
        time_step_sec=dt_sec,
        seed=17321,
        time_zone=tz,
    )
    t_prev = ts0 - pd.Timedelta(seconds=dt_sec)
    for z in env.building.zones:
        occ_sim.average_zone_occupancy(z.zone_id, t_prev, ts0)

    room_names = [
        rn for rn in env.building.simulator.building.room_dict.keys()
        if rn not in ("exterior_space", "interior_wall")
    ]
    room_map = {}
    for zn in zones_ordered:
        if zn in room_names:
            room_map[zn] = zn
        else:
            m = re.search(r"(\d+)$", str(zn))
            num = m.group(1) if m else ""
            cand = [rn for rn in room_names if re.search(r"(\d+)$", str(rn)) and re.search(r"(\d+)$", str(rn)).group(1) == num]
            room_map[zn] = cand[0] if cand else zn

    nz = len(zones_ordered)
    N_step = np.zeros((total + 1, nz), dtype=np.float64)
    for k in range(total):
        vals = {rn: occ_sim.average_zone_occupancy(rn, ts_list[k], ts_list[k + 1]) for rn in room_names}
        for zi, zn in enumerate(zones_ordered):
            N_step[k, zi] = vals[room_map[zn]]
    # Verified in Phase 22: step k (k=0,1,...) reward occupancy == N_step[k+1]
    return toa_true, N_step[1:], office_loc, wE, wG


def run_closed_loop(task: tuple[str, str, int, int, float, float]) -> dict:
    sc_id, regime, n_steps, replan_every, mip_gap, time_limit = task
    t0_wall = time.perf_counter()
    sc_dir = PROJECT_ROOT / "smart_buildings" / "eval_splits" / "holdout_gen" / sc_id
    env = evaluate.load_hybrid_environment(sc_dir / "config.gin")
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0
    obs, _ = env.reset()
    md = evaluate.create_building_meta_data(env, sc_dir)

    ad = ActionAdapter(md)
    rom = StandaloneThermalROM.from_sbsim(env, md, n_wall_modes=12)
    toa_true, N_occ, office_loc, wE, wG = extract_oracle_series(env, ad.zones, ad.na, n_steps, pad=320)

    solver = MonolithicMILPSolver(
        rom=rom,
        ahu_zones=ad.ahu_zones,
        mode_regime=regime,
        blocks=DEFAULT_BLOCKS,
        mip_rel_gap=mip_gap,
        time_limit=time_limit,
    )

    rf = env.reward_function
    orig_cr = rf.compute_reward
    last_rr = [None]
    def _wrap_cr(ri, _orig=orig_cr):
        res = _orig(ri)
        last_rr[0] = res
        return res
    rf.compute_reward = _wrap_cr

    C_arr = np.zeros(n_steps, dtype=np.float64)
    E_arr = np.zeros(n_steps, dtype=np.float64)
    G_arr = np.zeros(n_steps, dtype=np.float64)
    solve_ms_list = []
    mip_gaps = []
    hit_tl_cnt = 0
    fail_cnt = 0
    nan_cnt = 0
    oob_cnt = 0
    ahu_on_cnt = 0
    ahu_pl_cnt = 0
    ahu_tot_cnt = 0
    rom_errs = []

    last_plan = None
    plan_step = -999
    H_len = sum(DEFAULT_BLOCKS)
    T_pred_hist = []  # track 1-step-lagged predictions to match sbsim sensor lag

    for k in range(n_steps):
        T_obs, toa_obs, Tw_obs, _ = ad.parse_obs(obs)
        # sbsim obs at step k reports zone temp from end of step k-2 (1-step sensor lag)
        if k >= 2 and len(T_pred_hist) >= 2:
            err_lag = T_obs - T_pred_hist[-2]
            rom_errs.append(float(np.abs(err_lag).mean()))
            rom.bias = 0.85 * rom.bias + 0.15 * np.clip(err_lag, -0.5, 0.5)
            # Gentle state correction using lagged residual
            C_a = rom.C_z[:, : rom.n_basis]
            dx_a = np.linalg.lstsq(C_a, err_lag, rcond=None)[0]
            rom.x[: rom.n_basis] += 0.35 * dx_a

        if (k - plan_step) >= replan_every or last_plan is None:
            sol = solver.solve(
                x0=rom.x,
                Tw0=Tw_obs,
                T_out_steps=toa_true[k : k + H_len],
                N_occ_steps=N_occ[k : k + H_len],
                office_steps=office_loc[k : k + H_len],
                wE_steps=wE[k : k + H_len],
                wG_steps=wG[k : k + H_len],
                bias_z=rom.bias,
            )
            solve_ms_list.append(sol["solve_ms"])
            if sol["ok"]:
                last_plan = sol
                plan_step = k
                mip_gaps.append(sol["mip_gap"])
                if sol["hit_tl"]:
                    hit_tl_cnt += 1
            else:
                fail_cnt += 1

        bi = min(k - plan_step, 2)  # first 3 blocks are 1-step (5 min) each
        if last_plan is not None:
            act, dbg = ad.encode(
                y_ahu=last_plan["y_blk"][bi],
                sat_ahu=last_plan["sat_blk"][bi],
                rec_ahu=last_plan["rec_blk"][bi],
                m_zone=last_plan["m_blk"][bi],
                q_rh_zone=last_plan["rh_blk"][bi],
                tws=float(last_plan["Tw_blk"][bi]),
                T_obs=T_obs,
                T_out=toa_obs,
                Tw_obs=Tw_obs,
            )
        else:
            act, dbg = ad.encode(
                y_ahu=np.zeros(ad.na), sat_ahu=np.full(ad.na, 305.0), rec_ahu=np.full(ad.na, 0.7),
                m_zone=np.zeros(ad.nz), q_rh_zone=np.zeros(ad.nz), tws=310.0,
                T_obs=T_obs, T_out=toa_obs, Tw_obs=Tw_obs,
            )

        ca = act["continuous_action"]
        if not np.isfinite(ca).all():
            nan_cnt += 1
        if (ca < -1.0001).any() or (ca > 1.0001).any():
            oob_cnt += 1

        for h in range(ad.na):
            ahu_tot_cnt += 1
            if dbg["on"][h]:
                ahu_on_cnt += 1
                if 0.0 < dbg["fm"][h] < 0.632:
                    ahu_pl_cnt += 1

        # Propagate standalone ROM with actual applied heat + internal gains
        q_int = 10.0 * rom.zone_areas * (1.0 if office_loc[k] else 0.2) + 70.0 * N_occ[k]
        T_pred_k = rom.step(q_int + dbg["q_net"], toa_obs)
        T_pred_hist.append(T_pred_k)

        obs, _, term, trunc, _ = env.step(act)
        rr = last_rr[0]
        w_sum = rr.productivity_weight + rr.energy_cost_weight + rr.carbon_emission_weight
        C_arr[k] = abs(rr.normalized_productivity_regret * rr.productivity_weight / w_sum)
        E_arr[k] = abs(rr.normalized_energy_cost * rr.energy_cost_weight / w_sum)
        G_arr[k] = abs(rr.normalized_carbon_emission * rr.carbon_emission_weight / w_sum)
        if term or trunc:
            break

    env.close()
    wall_s = time.perf_counter() - t0_wall
    tot_arr = C_arr + E_arr + G_arr

    # Day 2 (steps 288..575) if n_steps >= 576
    day2 = None
    if n_steps >= 576:
        day2 = dict(
            tot=float(tot_arr[288:576].mean()),
            C=float(C_arr[288:576].mean()),
            E=float(E_arr[288:576].mean()),
            G=float(G_arr[288:576].mean()),
        )

    return dict(
        sc_id=sc_id,
        regime=regime,
        n_steps=n_steps,
        replan_every=replan_every,
        score=float(tot_arr.mean()),
        C=float(C_arr.mean()),
        E=float(E_arr.mean()),
        G=float(G_arr.mean()),
        day2=day2,
        ahu_on_pct=100.0 * ahu_on_cnt / max(ahu_tot_cnt, 1),
        pl_pct=100.0 * ahu_pl_cnt / max(ahu_on_cnt, 1),
        rom_1step_mae=float(np.mean(rom_errs)) if rom_errs else 0.0,
        med_solve_ms=float(np.median(solve_ms_list)) if solve_ms_list else 0.0,
        p95_solve_ms=float(np.percentile(solve_ms_list, 95)) if solve_ms_list else 0.0,
        mean_mip_gap=float(np.mean(mip_gaps)) if mip_gaps else 0.0,
        tl_hit_pct=100.0 * hit_tl_cnt / max(len(solve_ms_list), 1),
        fail=int(fail_cnt),
        nan=int(nan_cnt),
        oob=int(oob_cnt),
        wall_s=float(wall_s),
    )


def main():
    p22 = json.loads((PROJECT_ROOT / "results" / "phase22_oracle_decomp.json").read_text(encoding="utf-8"))
    anchors = {}
    for sc in ("building_holdout_0704/minneapolis_h1", "building_holdout_0710/phoenix_h2"):
        anchors[sc] = {}
        for mode in ("rec_L3", "oracle_occ_wx"):
            r = p22[f"{sc}__{mode}"]
            anchors[sc][mode] = dict(
                d2_tot=r["days"]["1"]["tot"] * 7.0,
                d3_tot=sum(r["days"][str(i)]["tot"] for i in range(3)) * 7.0 / 3.0,
                d3_C=sum(r["days"][str(i)]["C"] for i in range(3)) * 7.0 / 3.0,
                d3_EG=sum(r["days"][str(i)]["EG"] for i in range(3)) * 7.0 / 3.0,
                pl_pct=r["ahu_partload_pct"],
            )

    t_all = time.perf_counter()
    print(">>> Test B (3-day = 864-step closed-loop head-to-head, workers=2, replan_every=3)...", flush=True)
    tasks_b = [
        ("building_holdout_0704/minneapolis_h1", "heat", 864, 3, 0.01, 1.2),
        ("building_holdout_0710/phoenix_h2", "cool", 864, 3, 0.01, 1.2),
    ]
    res_b = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=2) as ex:
        for r in ex.map(run_closed_loop, tasks_b):
            res_b[r["sc_id"]] = r
            a_o = anchors[r["sc_id"]]["oracle_occ_wx"]
            a_r = anchors[r["sc_id"]]["rec_L3"]
            p_o = 100.0 * (r["score"] - a_o["d3_tot"]) / a_o["d3_tot"]
            p_r = 100.0 * (r["score"] - a_r["d3_tot"]) / a_r["d3_tot"]
            print(
                f"  DONE {r['sc_id']:38s} | 3d={r['score']:.6f} ({p_o:+7.3f}% vs v5_ora, {p_r:+7.3f}% vs r3) | "
                f"C={r['C']:.5f} E={r['E']:.5f} G={r['G']:.5f} | "
                f"ON={r['ahu_on_pct']:.1f}% PL={r['pl_pct']:.1f}% | "
                f"solve={r['med_solve_ms']:.0f}/{r['p95_solve_ms']:.0f}ms TL={r['tl_hit_pct']:.1f}% | "
                f"f/n/o={r['fail']}/{r['nan']}/{r['oob']} | {r['wall_s']:.1f}s",
                flush=True,
            )

    print("\n" + "=" * 116)
    print("PHASE 24 TEST B — 3-DAY (864-STEP) CLOSED-LOOP SBSIM HEAD-TO-HEAD")
    print("=" * 116)
    print(f"{'Scenario':38s} | {'Mono 3d':>8s} | {'v5_ora 3d':>9s} | {'% vs ora':>8s} | {'% vs r3':>8s} | {'Mono C/EG':>15s} | {'ON% / PL%':>11s} | {'ms med/p95':>11s} | {'TL%':>5s}")
    print("-" * 116)
    for sc in ("building_holdout_0704/minneapolis_h1", "building_holdout_0710/phoenix_h2"):
        r = res_b[sc]
        ao = anchors[sc]["oracle_occ_wx"]
        ar = anchors[sc]["rec_L3"]
        po = 100.0 * (r["score"] - ao["d3_tot"]) / ao["d3_tot"]
        pr = 100.0 * (r["score"] - ar["d3_tot"]) / ar["d3_tot"]
        print(
            f"{sc:38s} | {r['score']:8.6f} | {ao['d3_tot']:9.6f} | {po:+7.3f}% | {pr:+7.3f}% | "
            f"{r['C']:.5f}/{r['E']+r['G']:.5f} | {r['ahu_on_pct']:4.1f}%/{r['pl_pct']:4.1f}% | "
            f"{r['med_solve_ms']:4.0f}/{r['p95_solve_ms']:4.0f}ms | {r['tl_hit_pct']:4.1f}%"
        )
        if r["day2"] is not None:
            d2p = 100.0 * (r["day2"]["tot"] - ao["d2_tot"]) / ao["d2_tot"]
            print(f"    Day-2 (288..575): Mono={r['day2']['tot']:.6f} vs v5_ora={ao['d2_tot']:.6f} ({d2p:+7.3f}%), "
                  f"Mono C={r['day2']['C']:.5f}, rom_1step_mae={r['rom_1step_mae']:.5f}K")

    out_p = PROJECT_ROOT / "results" / "phase24_mono_milp_gate.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(dict(anchors=anchors, test_b=res_b), indent=2), encoding="utf-8")
    print(f"\nSaved {out_p} | Total wall time: {time.perf_counter() - t_all:.1f}s")


if __name__ == "__main__":
    main()
