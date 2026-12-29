#!/usr/bin/env python3
"""Phase 8 — Read-only Plant & Dispatch Audit (PR #3 mixing, dispatch grid, HWS Tw/gas).

Runs 3 days (864 steps) of rec_L3 (Memory.enabled=False, MatCache.enabled=False) on
0704/minneapolis_h1 and 0710/phoenix_h2 in parallel, logging Checks 1, 2, and 3,
and saves results/phase8_plant_audit.json.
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


def _double_grid_dispatch_cost(
    zone, site, T0, members, ptr, orig_on, orig_sat, orig_pr, orig_rec
) -> tuple[float, float, int]:
    """Compare original dispatch() grid+pattern-search cost vs doubled SAT/RECIRC/SHARE grid."""
    import dispatch as dp

    Tf, Sd, lo, hi, w, mu, qs, ka = zone
    toa0 = site[0]
    nz = len(Tf)
    na = len(ptr) - 1
    G, R, Q, K = np.zeros((4, nz))

    # Fine (2x) grids
    SUPPLY_2X = np.linspace(285.0, 298.0, 27)
    SUPPLY_2X = np.append(SUPPLY_2X, 305.0)
    RECIRC_2X = np.linspace(0.7, 0.0, 15)
    SHARE_2X = np.array([1.0, 0.90, 0.80, 0.71, 0.62, 0.55, 0.48, 0.42, 0.36, 0.31, 0.27, 0.23, 0.20])

    # Evaluate exact cost of original dispatch output
    on_o = np.zeros(na, bool)
    sat_o = np.full(na, 298.0)
    pr_o = np.full(na, 200.0)
    rec_o = np.full(na, 0.7)
    dp.dispatch(zone, site, T0, members, ptr, on_o, sat_o, pr_o, rec_o, G, R, Q, K)

    orig_tot = 0.0
    fine_tot = 0.0
    n_on_ahus = 0

    for h in range(na):
        zs = members[ptr[h] : ptr[h + 1]]
        off = float(sum(0.5 * ka[z] * qs[z] ** 2 + w[z] * max(0.0, lo[z], -hi[z]) for z in zs))
        Tr0 = float(T0[zs].mean())
        hot = toa0 > Tr0 + 15.0

        if not on_o[h]:
            c_orig = off
        else:
            n_on_ahus += 1
            r_o, s_o = float(rec_o[h]), float(sat_o[h])
            air = float(np.sum(G[zs]))
            gas = float(np.sum(R[zs]))
            warm = float(np.sum(G[zs] * (Tf[zs] + Sd[zs] * Q[zs])))
            c_orig = float(np.sum(0.5 * ka[zs] * (Q[zs] - qs[zs]) ** 2 - mu[zs] * Q[zs] + w[zs] * np.maximum(0.0, np.maximum(lo[zs] - Q[zs], Q[zs] - hi[zs]))))
            c_orig += site[3] * gas + site[2] * air / dp.RA * pr_o[h] / dp.FAN * (2 - r_o)
            c_orig += site[2] * air * max(0.0, r_o * warm / max(air, 1e-9) + (1 - r_o) * site[1] - s_o) / dp.COP
            c_orig += max(0.0, air / dp.RA / dp.FMAX - 1.0)

        # Now run 2x fine grid search (same pattern search after) using fresh scratch buffers
        Gf, Rf, Qf, Kf = np.zeros((4, nz))
        best = 1e18
        share, r, s = 1.0, 0.7, 305.0
        for r1 in RECIRC_2X:
            if r1 < 0.7 and hot:
                continue
            mix = r1 * Tr0 + (1 - r1) * toa0
            for i in range(len(SUPPLY_2X)):
                if 0 < i < len(SUPPLY_2X) - 1 and mix <= SUPPLY_2X[i - 1]:
                    break
                for f1 in SHARE_2X:
                    c, P, _ = dp.setting(zs, f1, r1, SUPPLY_2X[i], mix, zone, site, T0, Gf, Rf, Qf, Kf)
                    if c < best:
                        best = c
                        share, r, s = f1, r1, SUPPLY_2X[i]
                    if P <= 200.0:
                        break
        if best >= off:
            c_fine = off
        else:
            Tr = Tr0
            d_step = 1.0
            for _ in range(5):
                mix = r * Tr + (1 - r) * toa0
                best, P, back = dp.setting(zs, share, r, s, mix, zone, site, T0, Gf, Rf, Qf, Kf)
                for move in range(6):
                    for _ in range(3):
                        f1, r1, s1 = share, r, s
                        if move == 0: f1 = share * (1 - 0.05 * d_step)
                        elif move == 1: f1 = min(1.0, share * (1 + 0.05 * d_step))
                        elif move == 2: s1 = min(305.0, min(s, mix) + 0.5 * d_step)
                        elif move == 3: s1 = max(285.0, min(s, mix) - 0.5 * d_step)
                        elif move == 4: r1 = max(0.0, r - 0.05 * d_step)
                        else: r1 = min(0.7, r + 0.05 * d_step)
                        if (r1 < 0.7 and hot) or (f1 == share and r1 == r and s1 == s):
                            break
                        m1 = r1 * Tr + (1 - r1) * toa0
                        c, P, b1 = dp.setting(zs, f1, r1, s1, m1, zone, site, T0, Gf, Rf, Qf, Kf)
                        if c >= best - 1e-12:
                            break
                        best, share, r, s, mix, back = c, f1, r1, s1, m1, b1
                Tr = back
                d_step *= 0.5
            for _ in range(3):
                mix = r * Tr + (1 - r) * toa0
                best, P, Tr = dp.setting(zs, share, r, s, mix, zone, site, T0, Gf, Rf, Qf, Kf)
            c_fine = min(best, off)

        orig_tot += c_orig
        fine_tot += c_fine

    return orig_tot, fine_tot, n_on_ahus


def audit_scenario(scenario: str, max_steps: int = 864) -> dict[str, Any]:
    os.chdir(ROOT)
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    if str(ROOT / "smart_buildings" / "policies" / "rom_mpc" / "layers") not in sys.path:
        sys.path.insert(0, str(ROOT / "smart_buildings" / "policies" / "rom_mpc" / "layers"))

    import dispatch as dp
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

    # Check 1 accumulators
    tret_diffs_all = []
    tret_diffs_06_10 = []

    # Check 2 accumulators
    ahu_on_steps = 0
    ahu_sparse_12_steps = 0  # only 1-2 zones with active demand (R > 10W or dam > 0.12)
    sparse_min_fan_oa_cost = 0.0
    sparse_benefit_est = 0.0
    grid_samples = []  # collect up to 200 active steps for 2x grid check

    # Check 3 accumulators
    tot_gas_loss = 0.0
    gas_when_reheat0 = 0.0
    steps_reheat0 = 0
    gas_when_tw_gt10 = 0.0
    steps_tw_gt10 = 0
    tw_excess_list = []
    tw_set_list = []
    tw_obs_list = []
    boiler_loss_coeff_est = []

    w_c = float(env.reward_function.carbon_emission_weight)
    w_e = float(env.reward_function.energy_cost_weight)
    w_sum = float(env.reward_function.productivity_weight) + w_e + w_c

    # Hook Equipment.act to capture exact inputs for 200-step 2x grid check
    grid_target_steps = set(np.linspace(100, max_steps - 10, 220, dtype=int).tolist())
    latest_act_snap = [None]

    def _wrap_equipment():
        E = getattr(c, "E", None)
        if E is None or getattr(E, "_hooked", False):
            return
        orig_act = E.act

        def hooked_act(x, T, wat, toa0, toa1, gains, Lo, Hi, W, wE, wG, qs, mu, ka, ahead):
            res = orig_act(x, T, wat, toa0, toa1, gains, Lo, Hi, W, wE, wG, qs, mu, ka, ahead)
            if c.k in grid_target_steps and res["on"].any() and len(grid_samples) < 200:
                M = c.M
                Tf = M.free(x, toa0, gains)
                lo_q = (Lo - Tf) / M.own
                hi_q = np.maximum(lo_q, (Hi - Tf) / M.own)
                zone = (np.ascontiguousarray(Tf), M.own, lo_q, hi_q, W * M.own, mu, qs, ka)
                site = (float(toa0), float(toa1), float(wE), float(wG), float(wat))
                latest_act_snap[0] = (zone, site, T.copy(), M.members.copy(), M.ptr.copy(), res["on"].copy(), res["sat"].copy(), res["pr"].copy(), res["rec"].copy())
            return res

        c.E.act = hooked_act
        c.E._hooked = True

    t0 = time.perf_counter()
    for step in range(max_steps):
        _wrap_equipment()
        latest_act_snap[0] = None
        a = pol.get_action(obs)
        _wrap_equipment()

        if latest_act_snap[0] is not None:
            o_cost, f_cost, n_on = _double_grid_dispatch_cost(*latest_act_snap[0])
            if n_on > 0:
                grid_samples.append((o_cost, f_cost))

        obs, rew, term, trunc, _ = env.step(a)
        rr = captured_rr[0]
        ri = captured_ri[0]

        # Read applied action & simulator state for Checks 1, 2, 3
        A_rec = c.F.A[-1]
        hr = float(c.hour[step])
        on = A_rec["on"]
        dam = A_rec["dam"]
        val = A_rec["val"]
        pr = A_rec["pr"]
        rec = A_rec["rec"]
        sat = A_rec["sat"]
        dp_bar = float(A_rec["dp"])
        tw_set = float((a["continuous_action"][c.wi] + 1.0) * 20.0 + 310.0)
        tw_obs = float(c.F.wat[-1])
        toa = float(c.F.toa[-1])
        T_cur = c.F.T[-1] if len(c.F.T) else np.full(c.nz, 295.0)
        tw_set_list.append(tw_set)
        tw_obs_list.append(tw_obs)

        # Airflow & reheat per zone
        P_z = np.where(on, np.maximum(pr, 200.0), 0.0)[c.Z]
        f_z = np.maximum(dam * 2.0 * np.sqrt(P_z / 2000.0), 1e-5) * on[c.Z]
        # Cap per AHU
        fl = np.bincount(c.Z, f_z, c.na)
        scale_f = np.where(fl > 0, np.minimum(1.0, 20.0 / np.maximum(fl, 1e-9)), 0.0)
        f_z = f_z * scale_f[c.Z]
        G_z = f_z * dp.RA

        # Check 1: |T_ret_area - T_ret_flow| whenever AHU is ON
        for h_idx in range(c.na):
            if not on[h_idx]:
                continue
            zs = np.where(c.Z == h_idx)[0]
            t_area = float(np.sum(c.area[zs] * T_cur[zs]) / max(np.sum(c.area[zs]), 1e-9))
            t_flow = float(np.sum(f_z[zs] * T_cur[zs]) / max(np.sum(f_z[zs]), 1e-9))
            diff = abs(t_area - t_flow)
            tret_diffs_all.append(diff)
            if 6.0 <= hr < 10.0:
                tret_diffs_06_10.append(diff)

        # Reheat per zone (exact plant formula)
        mix_h = np.zeros(c.na)
        for h_idx in range(c.na):
            zs = np.where(c.Z == h_idx)[0]
            if on[h_idx] and f_z[zs].sum() > 0:
                t_fl = float(np.sum(f_z[zs] * T_cur[zs]) / f_z[zs].sum())
                mix_h[h_idx] = rec[h_idx] * t_fl + (1.0 - rec[h_idx]) * toa
            else:
                mix_h[h_idx] = toa
        ts_z = np.where(on, np.minimum(mix_h, sat), mix_h)[c.Z]
        gap = tw_obs - ts_z
        eff = np.where(G_z > 0, np.minimum(1.0, dp.KV * val * np.sqrt(max(dp_bar, 0.0)) / np.maximum(G_z, 1e-9)), 0.0)
        hr_cap = dp.TD - ts_z
        pos = gap > 0
        eff = np.where(pos, np.where(hr_cap <= 0, 0.0, np.minimum(eff, hr_cap / np.where(pos, gap, 1.0))), eff)
        R_z = np.where((val * max(dp_bar, 0.0) > 0) & (G_z > 0), eff * G_z * gap, 0.0)

        # Check 2: Sparse active demand (only 1-2 zones with R > 10 W or dam > 0.12)
        wE_k = float(c.wE[step + 1])
        wG_k = float(c.wG[step + 1])
        for h_idx in range(c.na):
            if not on[h_idx]:
                continue
            ahu_on_steps += 1
            zs = np.where(c.Z == h_idx)[0]
            active_z = (R_z[zs] > 10.0) | (dam[zs] > 0.12)
            n_act = int(active_z.sum())
            if 1 <= n_act <= 2:
                ahu_sparse_12_steps += 1
                # Min fan + 30% OA leakage cost on idle zones of this AHU
                idle_zs = zs[~active_z]
                air_idle = float(f_z[idle_zs].sum())
                fan_min = wE_k * (2.0 - rec[h_idx]) / dp.FAN * (f_z[zs].sum()) * 200.0
                oa_leak_w = air_idle * dp.RA * (1.0 - rec[h_idx]) * abs(float(T_cur[idle_zs].mean() - toa) if len(idle_zs) else 0.0)
                oa_cost = (wG_k if toa < 294.0 else wE_k / dp.COP) * oa_leak_w
                sparse_min_fan_oa_cost += fan_min + oa_cost
                # Rough active zone thermal delivery value (reheat + cooling delivered to active zones)
                q_act = float(np.sum(R_z[zs[active_z]]) + np.sum(G_z[zs[active_z]] * np.abs(ts_z[zs[active_z]] - T_cur[zs[active_z]])))
                sparse_benefit_est += (wG_k if toa < 294.0 else wE_k / dp.COP) * q_act

        # Check 3: Boiler gas & Tw excess
        # Actual gas energy rate from RewardInfo
        gas_w = sum(float(b.natural_gas_heating_energy_rate) for b in ri.boiler_reward_infos.values())
        # Gas share of total step score (gas cost + gas carbon)
        gas_cost_step = float(rr.natural_gas_energy_cost)
        tot_cost_step = gas_cost_step + float(rr.electricity_energy_cost)
        gas_e_loss = abs(-w_e * float(rr.normalized_energy_cost) / w_sum) * (gas_cost_step / max(tot_cost_step, 1e-12)) if tot_cost_step > 0 else 0.0
        # Gas carbon share
        gas_c_kg = gas_w * 300.0 * (53.12 / 293.07107 / 3.6e6)
        tot_c_kg = float(rr.carbon_emitted)
        gas_g_loss = abs(-w_c * float(rr.normalized_carbon_emission) / w_sum) * (gas_c_kg / max(tot_c_kg, 1e-12)) if tot_c_kg > 0 else 0.0
        step_gas_loss = gas_e_loss + gas_g_loss
        tot_gas_loss += step_gas_loss

        tot_rh = float(R_z.sum())
        if tot_rh <= 1e-3:
            steps_reheat0 += 1
            gas_when_reheat0 += step_gas_loss
            tw_need = 310.0
        else:
            # Min Tw needed to meet max zone reheat at valve=1.0, dP=20 bar: R_z <= KV * sqrt(20) * (Tw - ts_z)
            tw_need = float(np.max(np.where(R_z > 1e-3, ts_z + R_z / (dp.KV * np.sqrt(20.0)), 310.0)))
            tw_need = max(310.0, tw_need)
        tw_exc = tw_obs - tw_need
        tw_excess_list.append(tw_exc)
        if tw_exc > 10.0:
            steps_tw_gt10 += 1
            gas_when_tw_gt10 += step_gas_loss

        if term or trunc:
            break

    # Summarize Check 2 2x grid
    if grid_samples:
        g_orig = sum(x[0] for x in grid_samples)
        g_fine = sum(x[1] for x in grid_samples)
        grid_delta_pct = (g_fine - g_orig) / max(abs(g_orig), 1e-12) * 100.0
        grid_n_improved = sum(1 for o, f in grid_samples if f < o - 1e-6)
    else:
        grid_delta_pct = 0.0
        grid_n_improved = 0

    return {
        "scenario": scenario,
        "steps": max_steps,
        "wall_s": round(time.perf_counter() - t0, 1),
        "check1_mixing": {
            "n_on_ahu_steps": len(tret_diffs_all),
            "all_mean_K": round(float(np.mean(tret_diffs_all)), 4) if tret_diffs_all else 0.0,
            "all_p95_K": round(float(np.percentile(tret_diffs_all, 95)), 4) if tret_diffs_all else 0.0,
            "all_max_K": round(float(np.max(tret_diffs_all)), 4) if tret_diffs_all else 0.0,
            "morn_06_10_n": len(tret_diffs_06_10),
            "morn_06_10_mean_K": round(float(np.mean(tret_diffs_06_10)), 4) if tret_diffs_06_10 else 0.0,
            "morn_06_10_p95_K": round(float(np.percentile(tret_diffs_06_10, 95)), 4) if tret_diffs_06_10 else 0.0,
            "morn_06_10_max_K": round(float(np.max(tret_diffs_06_10)), 4) if tret_diffs_06_10 else 0.0,
        },
        "check2_dispatch": {
            "ahu_on_steps": ahu_on_steps,
            "sparse_1_2_zones_steps": ahu_sparse_12_steps,
            "sparse_1_2_pct": round(ahu_sparse_12_steps / max(ahu_on_steps, 1) * 100.0, 2),
            "sparse_min_fan_oa_cost_sum": round(sparse_min_fan_oa_cost, 5),
            "sparse_active_delivery_cost_sum": round(sparse_benefit_est, 5),
            "grid_2x_samples": len(grid_samples),
            "grid_2x_n_improved": grid_n_improved,
            "grid_2x_obj_delta_pct": round(grid_delta_pct, 4),
        },
        "check3_hws_gas": {
            "tot_gas_loss_sum": round(tot_gas_loss, 5),
            "steps_reheat0": steps_reheat0,
            "steps_reheat0_pct": round(steps_reheat0 / max_steps * 100.0, 2),
            "gas_when_reheat0_pct": round(gas_when_reheat0 / max(tot_gas_loss, 1e-12) * 100.0, 2),
            "steps_tw_gt10_above_need": steps_tw_gt10,
            "steps_tw_gt10_pct": round(steps_tw_gt10 / max_steps * 100.0, 2),
            "gas_when_tw_gt10_pct": round(gas_when_tw_gt10 / max(tot_gas_loss, 1e-12) * 100.0, 2),
            "tw_obs_mean_K": round(float(np.mean(tw_obs_list)), 2),
            "tw_set_mean_K": round(float(np.mean(tw_set_list)), 2),
            "tw_excess_mean_K": round(float(np.mean(tw_excess_list)), 2),
            "tw_excess_p95_K": round(float(np.percentile(tw_excess_list, 95)), 2),
        },
    }


def main() -> None:
    t0 = time.perf_counter()
    scenarios = ("building_holdout_0704/minneapolis_h1", "building_holdout_0710/phoenix_h2")
    with ProcessPoolExecutor(max_workers=2, initializer=_init_worker) as ex:
        res_list = list(ex.map(audit_scenario, scenarios))

    out = {"wall_s": round(time.perf_counter() - t0, 1), "scenarios": {r["scenario"]: r for r in res_list}}
    out_path = ROOT / "results" / "phase8_plant_audit.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")

    for r in res_list:
        print(f"\n=== {r['scenario']} (864 steps, {r['wall_s']}s) ===")
        print("  Check 1 (Mixing):", r["check1_mixing"])
        print("  Check 2 (Dispatch):", r["check2_dispatch"])
        print("  Check 3 (HWS/Gas):", r["check3_hws_gas"])
    print(f"\nSaved {out_path} in {out['wall_s']}s", flush=True)


if __name__ == "__main__":
    main()
