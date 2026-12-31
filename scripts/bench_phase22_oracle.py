#!/usr/bin/env python3
"""Phase 22 Step 2: Closed-Loop 9-Run Oracle Gap Decomposition (7 days = 2,016 steps).

STRICTLY OFFLINE DIAGNOSTIC SCRIPT:
  - Uses oracle_wx / oracle_occ_wx / oracle_hol hooks ONLY inside this benchmark
    to decompose the theoretical gap (rec_L3 - Oracle) by axis and hour-of-day.
  - Zero edits to production controller.py / planner.py / dispatch.py.
  - Memory.enabled = False, MatCache.enabled = False, Budget reset per run.

Runs 3 waves x 3 workers = 9 runs:
  Wave 1 (rec_L3):        minneapolis_h1, phoenix_h2, denver_h2
  Wave 2 (oracle_wx):     minneapolis_h1, phoenix_h2, denver_h2
  Wave 3 (oracle_occ_wx): minneapolis_h1, phoenix_h2; (oracle_hol): denver_h2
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

import concurrent.futures
import json
import re
import sys
import time
import numpy as np
import pandas as pd

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
_LAYERS = PROJECT_ROOT / "smart_buildings" / "policies" / "rom_mpc" / "layers"
if str(_LAYERS) not in sys.path:
    sys.path.insert(0, str(_LAYERS))

from smart_buildings import evaluate
from smart_buildings.smart_control.simulator.randomized_arrival_departure_occupancy import (
    RandomizedArrivalDepartureOccupancy,
)
from smart_buildings.smart_control.utils import conversion_utils
from smart_buildings.policies.rom_mpc import RomMpcRecL3Policy
from smart_buildings.policies.rom_mpc.layers.controller import Controller
from smart_buildings.policies.rom_mpc.layers.memory import Memory, MatCache
from smart_buildings.policies.rom_mpc.layers.guard import Budget
from smart_buildings.policies.rom_mpc.layers.tariffs import weights


N_STEPS = 2016
HORIZON_PAD = 500
BUCKETS = [
    ("00-06", 0.0, 6.0),
    ("06-09", 6.0, 9.0),
    ("09-13", 9.0, 13.0),
    ("13-19", 13.0, 19.0),
    ("19-24", 19.0, 24.0),
]


def _extract_truth(env, zones_ordered: list[str], n_steps: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[pd.Timestamp]]:
    """Pre-extract true T_out[0..n_steps+pad], true N_step[0..n_steps+pad, nz], and true holiday mask."""
    sim = env.building.simulator
    wc = sim._weather_controller
    occ_orig = env.building._occupancy
    dt_sec = int(sim._time_step_sec)
    ts0 = sim._start_timestamp
    tz = occ_orig.time_zone

    total = n_steps + HORIZON_PAD
    ts_list = [ts0 + pd.Timedelta(seconds=dt_sec * k) for k in range(total + 1)]

    # 1. True outdoor temperature at each step timestamp
    toa_true = np.array([float(wc.get_current_temp(t)) for t in ts_list], dtype=float)

    # 2. True holiday mask (local date is weekday & US holiday, matching ZoneOccupant._to_local_time)
    is_hol = np.zeros(total + 1, dtype=bool)
    for k, t in enumerate(ts_list):
        if t.tz is None:
            t_loc = t.tz_localize(tz, nonexistent="shift_forward", ambiguous=True)
        else:
            t_loc = t.tz_convert(tz)
        d = pd.Timestamp(year=t_loc.year, month=t_loc.month, day=t_loc.day)
        if d.weekday() < 5 and not conversion_utils.is_work_day(d):
            is_hol[k] = True

    # 3. True per-zone occupancy replicating exact simulator RNG call order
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
    # Match reset() query order: [ts0 - 5min, ts0) over env.building.zones
    t_prev = ts0 - pd.Timedelta(seconds=dt_sec)
    for z in env.building.zones:
        occ_sim.average_zone_occupancy(z.zone_id, t_prev, ts0)

    room_names = [
        rn for rn in env.building.simulator.building.room_dict.keys()
        if rn not in ("exterior_space", "interior_wall")
    ]
    # Map zone_action_indices names (e.g. 'zone_id_1' or 'room_1') to room_dict keys
    # Check how env maps them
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
    N_step = np.zeros((total, nz), dtype=float)
    for k in range(total):
        t_s = ts_list[k]
        t_e = ts_list[k + 1]
        vals = {}
        for rn in room_names:
            vals[rn] = occ_sim.average_zone_occupancy(rn, t_s, t_e)
        for zi, zn in enumerate(zones_ordered):
            N_step[k, zi] = vals[room_map[zn]]

    return toa_true, N_step, is_hol, ts_list


def _run_one(task: tuple[str, str]) -> dict:
    sc_id, mode = task
    t0_wall = time.perf_counter()
    Memory.enabled = False
    MatCache.enabled = False
    Budget.start = time.time()
    Budget.steps = 0
    Budget.rung = 0
    Budget.used = [0] * 6
    Budget.sums = [[0.0, 0] for _ in range(3)]
    Budget.scenario()

    sc_dir = PROJECT_ROOT / "smart_buildings" / "eval_splits" / "holdout_gen" / sc_id
    env = evaluate.load_hybrid_environment(sc_dir / "config.gin")
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0
    obs, _ = env.reset()
    md = evaluate.create_building_meta_data(env, sc_dir)
    pol = RomMpcRecL3Policy(md, env.action_spec())
    pol.core.main = Controller(md, env.action_spec(), cfg=RomMpcRecL3Policy.CFG_OVERRIDES)
    c = pol.core.main

    toa_true, N_step, is_hol, ts_list = _extract_truth(env, c.zones, N_STEPS)
    # Verified: step k (k=0,1,...) reward total_occupancy == N_step[k+1].sum()
    # And controller.py band([k+1]) evaluates step k -> so N_by_ts[ts] = N_step[ts] directly!
    N_by_ts = N_step

    # Attach offline diagnostic hooks cleanly on this Controller instance
    if mode in ("oracle_wx", "oracle_occ_wx"):
        def _oracle_forecast(ts, _toa=toa_true):
            ts_a = np.clip(np.asarray(ts, dtype=int), 0, len(_toa) - 1)
            return _toa[ts_a]
        c.forecast = _oracle_forecast

        orig_decide = c.decide
        def _decide_wx(x, T, wat, toa, toa1, _orig=orig_decide, _c=c, _toa=toa_true):
            t1 = float(_toa[min(_c.k + 1, len(_toa) - 1)])
            return _orig(x, T, wat, toa, t1)
        c.decide = _decide_wx

    if mode == "oracle_occ_wx":
        c.cfg["recourse"] = False
        orig_cal = c.calendar
        def _cal_occ(h, d, _orig=orig_cal, _c=c, _hol=is_hol):
            _orig(h, d)
            L = min(len(_c.work), len(_hol))
            _c.work[:L] &= ~_hol[:L]
            _c.wE, _c.wG = weights(_c.hour + 1e-6, _c.work, _c.na)
            e = _c.cfg["steps"]
            _c.wE[e + 1:] *= 1e-3
            _c.wG[e + 1:] *= 1e-3
        c.calendar = _cal_occ

        def _oracle_people(ts, _N=N_by_ts):
            ts_a = np.clip(np.asarray(ts, dtype=int), 0, len(_N) - 1)
            E = _N[ts_a]
            return E, (E.sum(1) > 0)
        c.people = _oracle_people
        c.certain = lambda k: True
        c.who = lambda j, _N=N_by_ts: _N[min(max(int(j), 0), len(_N) - 1)]
        c.F.who = c.who
        c.holiday = lambda k, cnt, empty=False: None

    if mode == "oracle_hol":
        orig_cal = c.calendar
        def _cal_hol(h, d, _orig=orig_cal, _c=c, _hol=is_hol):
            _orig(h, d)
            L = min(len(_c.work), len(_hol))
            _c.work[:L] &= ~_hol[:L]
            _c.wE, _c.wG = weights(_c.hour + 1e-6, _c.work, _c.na)
            e = _c.cfg["steps"]
            _c.wE[e + 1:] *= 1e-3
            _c.wG[e + 1:] *= 1e-3
        c.calendar = _cal_hol

    # Capture RewardResponse cleanly via wrapper on reward_function.compute_reward
    rf = env.reward_function
    orig_cr = rf.compute_reward
    last_rr = [None]
    last_ri = [None]
    def _wrap_cr(ri, _orig=orig_cr):
        res = _orig(ri)
        last_rr[0] = res
        last_ri[0] = ri
        return res
    rf.compute_reward = _wrap_cr

    n_nan = 0
    n_oob = 0
    occ_mismatch = 0

    # Per-step logs
    C_arr = np.zeros(N_STEPS, dtype=float)
    E_arr = np.zeros(N_STEPS, dtype=float)
    G_arr = np.zeros(N_STEPS, dtype=float)
    fan_arr = np.zeros(N_STEPS, dtype=float)
    chill_arr = np.zeros(N_STEPS, dtype=float)
    reheat_arr = np.zeros(N_STEPS, dtype=float)
    pump_arr = np.zeros(N_STEPS, dtype=float)
    N_tot_arr = np.zeros(N_STEPS, dtype=float)
    hr_arr = np.zeros(N_STEPS, dtype=float)
    day_arr = np.zeros(N_STEPS, dtype=int)

    ahu_on_steps = 0
    ahu_partload_steps = 0  # 0 < Fm < 0.632

    for step_k in range(N_STEPS):
        act = pol.get_action(obs)
        ca = np.asarray(act["continuous_action"], dtype=float)
        if not np.isfinite(ca).all():
            n_nan += 1
        if (ca < -1.0001).any() or (ca > 1.0001).any():
            n_oob += 1

        # Track AHU Fm from c.F.A[-1]
        if c.F.A:
            last_a = c.F.A[-1]
            on = last_a["on"]
            pr = last_a["pr"]
            dam = last_a["dam"]
            for h_idx in range(c.na):
                if on[h_idx]:
                    ahu_on_steps += 1
                    gmax = 2.0 * np.sqrt(pr[h_idx] / 2000.0)
                    zs = np.where(c.Z == h_idx)[0]
                    fm = float(np.max(dam[zs]) * gmax)
                    if 0.0 < fm < 0.632:
                        ahu_partload_steps += 1

        obs, rew, term, trunc, _ = env.step(act)
        rr = last_rr[0]
        ri = last_ri[0]
        w_sum = rr.productivity_weight + rr.energy_cost_weight + rr.carbon_emission_weight
        C_arr[step_k] = abs(rr.normalized_productivity_regret * rr.productivity_weight / w_sum)
        E_arr[step_k] = abs(rr.normalized_energy_cost * rr.energy_cost_weight / w_sum)
        G_arr[step_k] = abs(rr.normalized_carbon_emission * rr.carbon_emission_weight / w_sum)
        N_tot_arr[step_k] = float(rr.total_occupancy)
        if abs(N_step[step_k + 1].sum() - float(rr.total_occupancy)) > 0.01:
            occ_mismatch += 1

        # Energy power breakdown (W)
        f_w = sum(v.blower_electrical_energy_rate for v in ri.air_handler_reward_infos.values())
        ch_w = sum(v.air_conditioning_electrical_energy_rate for v in ri.air_handler_reward_infos.values())
        rh_w = sum(v.natural_gas_heating_energy_rate for v in ri.boiler_reward_infos.values())
        pm_w = sum(v.pump_electrical_energy_rate for v in ri.boiler_reward_infos.values())
        fan_arr[step_k] = f_w
        chill_arr[step_k] = ch_w
        reheat_arr[step_k] = rh_w
        pump_arr[step_k] = pm_w

        hr_arr[step_k] = float(c.hour[step_k])
        day_arr[step_k] = int(step_k // 288)
        if term or trunc:
            break

    env.close()
    wall_s = time.perf_counter() - t0_wall
    tot_arr = C_arr + E_arr + G_arr

    # Bucket aggregates
    bucket_stats = {}
    for bname, h0, h1 in BUCKETS:
        m = (hr_arr >= h0) & (hr_arr < h1)
        bucket_stats[bname] = dict(
            tot=float(tot_arr[m].sum() / N_STEPS),
            C=float(C_arr[m].sum() / N_STEPS),
            EG=float((E_arr[m] + G_arr[m]).sum() / N_STEPS),
        )

    # Per-day breakdown (useful for Day-5 Thanksgiving on denver_h2)
    day_stats = {}
    for d_i in range(7):
        m = day_arr == d_i
        m_pre = m & (hr_arr < 6.35)
        m_rest = m & (hr_arr >= 6.35)
        day_stats[str(d_i)] = dict(
            tot=float(tot_arr[m].sum() / N_STEPS),
            C=float(C_arr[m].sum() / N_STEPS),
            EG=float((E_arr[m] + G_arr[m]).sum() / N_STEPS),
            pre0620=float(tot_arr[m_pre].sum() / N_STEPS),
            rest=float(tot_arr[m_rest].sum() / N_STEPS),
            max_N=float(N_tot_arr[m].max()),
        )

    return dict(
        sc_id=sc_id,
        mode=mode,
        score=float(tot_arr.mean()),
        C=float(C_arr.mean()),
        E=float(E_arr.mean()),
        G=float(G_arr.mean()),
        fan_kW=float(fan_arr.mean() / 1e3),
        chill_kW=float(chill_arr.mean() / 1e3),
        reheat_kW=float(reheat_arr.mean() / 1e3),
        pump_kW=float(pump_arr.mean() / 1e3),
        ahu_on_steps=int(ahu_on_steps),
        ahu_partload_steps=int(ahu_partload_steps),
        ahu_partload_pct=float(100.0 * ahu_partload_steps / max(ahu_on_steps, 1)),
        fail=int(pol.core.fail),
        nan=int(n_nan),
        oob=int(n_oob),
        occ_mismatch=int(occ_mismatch),
        wall_s=float(wall_s),
        buckets=bucket_stats,
        days=day_stats,
    )


def main():
    waves = [
        ("Wave 1 (rec_L3 baseline)", [
            ("building_holdout_0704/minneapolis_h1", "rec_L3"),
            ("building_holdout_0710/phoenix_h2", "rec_L3"),
            ("building_holdout_0704/denver_h2", "rec_L3"),
        ]),
        ("Wave 2 (oracle_wx)", [
            ("building_holdout_0704/minneapolis_h1", "oracle_wx"),
            ("building_holdout_0710/phoenix_h2", "oracle_wx"),
            ("building_holdout_0704/denver_h2", "oracle_wx"),
        ]),
        ("Wave 3 (oracle_occ_wx + oracle_hol)", [
            ("building_holdout_0704/minneapolis_h1", "oracle_occ_wx"),
            ("building_holdout_0710/phoenix_h2", "oracle_occ_wx"),
            ("building_holdout_0704/denver_h2", "oracle_hol"),
        ]),
    ]

    out_p = PROJECT_ROOT / "results" / "phase22_oracle_decomp.json"
    wave3_only = "--wave3-only" in sys.argv
    if wave3_only and out_p.exists():
        all_res = json.loads(out_p.read_text(encoding="utf-8"))
        waves = [waves[2]]
        print("Loaded Wave 1 & Wave 2 from existing JSON; re-running Wave 3 only...", flush=True)
    else:
        all_res = {}
    t_all = time.perf_counter()
    for wname, tasks in waves:
        print(f"\n>>> Starting {wname} (3 parallel workers)...", flush=True)
        tw = time.perf_counter()
        with concurrent.futures.ProcessPoolExecutor(max_workers=3) as ex:
            for r in ex.map(_run_one, tasks):
                key = f"{r['sc_id']}__{r['mode']}"
                all_res[key] = r
                print(
                    f"  DONE {r['mode']:14s} | {r['sc_id']:38s} | score={r['score']:.6f} "
                    f"(C={r['C']:.5f} E={r['E']:.5f} G={r['G']:.5f}) | "
                    f"fail/nan/oob={r['fail']}/{r['nan']}/{r['oob']} occ_mis={r['occ_mismatch']} | {r['wall_s']:.1f}s",
                    flush=True,
                )
        print(f"<<< Finished {wname} in {time.perf_counter() - tw:.1f}s", flush=True)

    # Save JSON
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(all_res, indent=2), encoding="utf-8")

    # 1. Master Comparison Table
    print("\n" + "=" * 100)
    print("1. MASTER COMPARISON TABLE (7 DAYS = 2,016 STEPS)")
    print("=" * 100)
    print(f"{'Scenario':38s} | {'Mode':14s} | {'Score':>8s} | {'% vs r3':>8s} | {'C':>7s} {'E':>7s} {'G':>7s} | {'PL%':>6s} | {'Wall':>6s}")
    print("-" * 100)
    for sc in ("building_holdout_0704/minneapolis_h1", "building_holdout_0710/phoenix_h2", "building_holdout_0704/denver_h2"):
        r3 = all_res[f"{sc}__rec_L3"]
        for m in ("rec_L3", "oracle_wx", "oracle_occ_wx", "oracle_hol"):
            k = f"{sc}__{m}"
            if k not in all_res:
                continue
            r = all_res[k]
            pct = 100.0 * (r["score"] - r3["score"]) / r3["score"]
            print(
                f"{sc:38s} | {m:14s} | {r['score']:8.6f} | {pct:+7.3f}% | "
                f"{r['C']:7.5f} {r['E']:7.5f} {r['G']:7.5f} | {r['ahu_partload_pct']:5.1f}% | {r['wall_s']:5.1f}s"
            )

    # 2. Hour-of-Day Gap Decomposition
    print("\n" + "=" * 100)
    print("2. HOUR-OF-DAY GAP DECOMPOSITION (rec_L3 - target, as % of rec_L3 total)")
    print("=" * 100)
    for sc in ("building_holdout_0704/minneapolis_h1", "building_holdout_0710/phoenix_h2"):
        r3 = all_res[f"{sc}__rec_L3"]
        for tgt in ("oracle_wx", "oracle_occ_wx"):
            rt = all_res[f"{sc}__{tgt}"]
            print(f"\n  [{sc}] rec_L3 - {tgt} (total gap = {100.0*(r3['score']-rt['score'])/r3['score']:+.3f}%):")
            print(f"    {'Bucket':8s} | {'r3 share%':>9s} | {'dTot (% r3)':>11s} | {'dC':>9s} | {'d(E+G)':>9s}")
            for bname, _, _ in BUCKETS:
                b3 = r3["buckets"][bname]
                bt = rt["buckets"][bname]
                dtot = 100.0 * (b3["tot"] - bt["tot"]) / r3["score"]
                sh = 100.0 * b3["tot"] / r3["score"]
                print(f"    {bname:8s} | {sh:8.2f}% | {dtot:+10.3f}% | {b3['C']-bt['C']:+9.5f} | {b3['EG']-bt['EG']:+9.5f}")

    # 3. Day-5 Thanksgiving Breakdown (denver_h2) & 30-day extrapolation
    print("\n" + "=" * 100)
    print("3. DAY-5 THANKSGIVING BREAKDOWN (0704/denver_h2) & 30-DAY EXTRAPOLATION")
    print("=" * 100)
    d_r3 = all_res["building_holdout_0704/denver_h2__rec_L3"]
    d_hl = all_res["building_holdout_0704/denver_h2__oracle_hol"]
    for d_i in range(7):
        s3 = d_r3["days"][str(d_i)]
        sh = d_hl["days"][str(d_i)]
        if s3["max_N"] == 0 or abs(s3["tot"] - sh["tot"]) > 1e-5:
            print(
                f"  Day {d_i} (max_N={s3['max_N']:.0f}): r3={s3['tot']:.6f} (pre0620={s3['pre0620']:.6f}, rest={s3['rest']:.6f}) | "
                f"oracle_hol={sh['tot']:.6f} (pre0620={sh['pre0620']:.6f}, rest={sh['rest']:.6f}) | "
                f"saved={s3['tot']-sh['tot']:+.6f} ({100*(s3['tot']-sh['tot'])/d_r3['score']:+.3f}% of 7d)"
            )
    print(f"  Full 7-day denver_h2 delta: {100*(d_hl['score']-d_r3['score'])/d_r3['score']:+.3f}%")
    # Extrapolate 1 holiday in a 30-day episode from average 00:00-06:20 pre-start cost on Minn & Phx
    for sc in ("building_holdout_0704/minneapolis_h1", "building_holdout_0710/phoenix_h2"):
        r3 = all_res[f"{sc}__rec_L3"]
        # Workday pre0620 average (days with max_N > 0, excluding day 0 which starts at 06:00)
        wd_pre = [r3["days"][str(i)]["pre0620"] for i in range(1, 7) if r3["days"][str(i)]["max_N"] > 0]
        if wd_pre:
            mean_pre_per_7d = float(np.mean(wd_pre))  # contribution to 7-day mean score
            # 1 holiday in 30 days saves roughly mean_pre_per_7d * (7 / 30) / r3['score']
            est_30d_pct = -100.0 * (mean_pre_per_7d * (7.0 / 30.0)) / r3["score"]
            print(f"  30-day 1-holiday extrapolation [{sc}]: avg workday 00:00-06:20 = {mean_pre_per_7d:.6f} (7d units) -> est 30d saving = {est_30d_pct:+.3f}%")

    print(f"\nSaved {out_p} | Total wall time: {time.perf_counter() - t_all:.1f}s")


if __name__ == "__main__":
    main()
