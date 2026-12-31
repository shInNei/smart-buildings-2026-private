#!/usr/bin/env python3
"""Phase 25 Step 3: Closed-Loop sbsim Benchmark for Monolithic Differentiable NLP vs v5_clean + oracle_occ_wx.

STRICTLY OFFLINE DIAGNOSTIC CEILING GATE:
  - Uses src/mono_mpc/diff_solver.py (ZERO imports from rom_mpc_v5_clean).
  - Feeds offline Oracle (T_out_true, N_true) to measure whether dropping the
    2-tier planner<->dispatch split beats v5_clean + oracle_occ_wx on TRUE sbsim reward.
  - Test A: Day-2 (288-step) smoke & objective-fidelity check (workers=2, replan_every=3).
  - Test B: 3-day (864-step) closed-loop head-to-head on minneapolis_h1 & phoenix_h2 (workers=2).
  - Test C: Conditional 36h (J=60) horizon check on minneapolis_h1 (3d).
"""
from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import concurrent.futures
import json
import sys
import time
import numpy as np

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from smart_buildings import evaluate
from src.mono_mpc.thermal import StandaloneThermalROM
from src.mono_mpc.adapter import ActionAdapter, RA
from src.mono_mpc.diff_solver import MonolithicDiffSolver, BLOCKS_24H, BLOCKS_36H
from scripts.bench_phase24_mono import extract_oracle_series


def _step_rom_implicit(rom: StandaloneThermalROM, Sd: np.ndarray, ad: ActionAdapter, act: dict, dbg: dict,
                       T_obs: np.ndarray, toa_obs: float, q_int: np.ndarray) -> np.ndarray:
    """Propagate rom_full using exact implicit air-side coupling matching sbsim."""
    G_z = np.zeros(ad.nz, dtype=np.float64)
    T_sup_z = np.full(ad.nz, 294.0, dtype=np.float64)
    for h in range(ad.na):
        if not dbg["on"][h]:
            continue
        zs = ad.ahu_zones[h]
        gmax = 2.0 * np.sqrt(dbg["pr"][h] / 2000.0)
        m_a = np.clip((act["continuous_action"][ad.di[zs]] + 1.0) * 0.5, 0.1, 1.0) * gmax
        G_z[zs] = RA * m_a
        T_ret = float((m_a * T_obs[zs]).sum() / max(m_a.sum(), 1e-9))
        T_mix = dbg["rec"][h] * T_ret + (1.0 - dbg["rec"][h]) * toa_obs
        T_sup_z[zs] = min(T_mix, dbg["sat"][h])
    x_free = rom.A_d @ rom.x + rom.B_q @ (q_int + dbg["q_rh"]) + rom.B_o * toa_obs
    T_free = rom.C_z @ x_free
    q_air_imp = G_z * (T_sup_z - T_free) / (1.0 + Sd * G_z)
    return rom.step(q_int + dbg["q_rh"] + q_air_imp, toa_obs)


def run_diff_episode(task: tuple[str, bool, int, int, int, list[int]]) -> dict:
    sc_id, use_hws, n_steps, start_score_k, replan_every, blocks = task
    t0_wall = time.perf_counter()
    sc_dir = PROJECT_ROOT / "smart_buildings" / "eval_splits" / "holdout_gen" / sc_id
    env = evaluate.load_hybrid_environment(sc_dir / "config.gin")
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0
    obs, _ = env.reset()
    md = evaluate.create_building_meta_data(env, sc_dir)

    ad = ActionAdapter(md)
    rom = StandaloneThermalROM.from_sbsim(env, md, n_wall_modes=12)
    Sd = np.diag(rom.C_z @ rom.B_q)
    H_len = sum(blocks)
    toa_t, N_occ, off_l, wE, wG = extract_oracle_series(env, ad.zones, ad.na, n_steps, pad=H_len + 32)

    slv = MonolithicDiffSolver(rom, ad.ahu_zones, blocks=blocks, use_hws=use_hws)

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
    pred_EG_list, true_EG_list = [], []
    solve_ms_list, evals_list = [], []
    rom_errs = []
    ahu_on_cnt = ahu_pl_cnt = ahu_tot_cnt = 0
    fail_cnt = nan_cnt = oob_cnt = 0

    T_pred_hist = []
    last_plan = None
    plan_step = -999

    for k in range(n_steps):
        T_obs, toa_obs, Tw_obs, _ = ad.parse_obs(obs)
        if k >= 2 and len(T_pred_hist) >= 2:
            err_lag = T_obs - T_pred_hist[-2]
            if k >= start_score_k:
                rom_errs.append(float(np.abs(err_lag).mean()))
            rom.bias = 0.85 * rom.bias + 0.15 * np.clip(err_lag, -0.5, 0.5)
            C_a = rom.C_z[:, : rom.n_basis]
            rom.x[: rom.n_basis] += 0.35 * np.linalg.lstsq(C_a, err_lag, rcond=None)[0]

        if (k - plan_step) >= replan_every or last_plan is None:
            sol = slv.solve(
                x0=rom.x,
                Tw0=Tw_obs,
                T_out_steps=toa_t[k : k + H_len],
                N_occ_steps=N_occ[k : k + H_len],
                office_steps=off_l[k : k + H_len],
                wE_steps=wE[k : k + H_len],
                wG_steps=wG[k : k + H_len],
                bias_z=rom.bias,
                k_step=k,
            )
            if k >= start_score_k:
                solve_ms_list.append(sol["solve_ms"])
                evals_list.append(sol["evals"])
            if sol["ok"]:
                last_plan = sol
                plan_step = k
            else:
                fail_cnt += 1

        bi = min(k - plan_step, 5)  # first 6 blocks are 1-step (5 min)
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

        ca = act["continuous_action"]
        if not np.isfinite(ca).all():
            nan_cnt += 1
        if (ca < -1.0001).any() or (ca > 1.0001).any():
            oob_cnt += 1

        if k >= start_score_k:
            for h in range(ad.na):
                ahu_tot_cnt += 1
                if dbg["on"][h]:
                    ahu_on_cnt += 1
                    if 0.0 < dbg["fm"][h] < 0.632:
                        ahu_pl_cnt += 1

        q_int = 10.0 * rom.zone_areas * (1.0 if off_l[k] else 0.2) + 70.0 * N_occ[k]
        T_pred_hist.append(_step_rom_implicit(rom, Sd, ad, act, dbg, T_obs, toa_obs, q_int))

        obs, _, term, trunc, _ = env.step(act)
        rr = last_rr[0]
        w_sum = rr.productivity_weight + rr.energy_cost_weight + rr.carbon_emission_weight
        C_arr[k] = abs(rr.normalized_productivity_regret * rr.productivity_weight / w_sum)
        E_arr[k] = abs(rr.normalized_energy_cost * rr.energy_cost_weight / w_sum)
        G_arr[k] = abs(rr.normalized_carbon_emission * rr.carbon_emission_weight / w_sum)
        if k >= start_score_k and bi == 0:
            pred_EG_list.append(last_plan["pred_E0"] + last_plan["pred_G0"])
            true_EG_list.append(E_arr[k] + G_arr[k])
        if term or trunc:
            break

    env.close()
    wall_s = time.perf_counter() - t0_wall
    s_sl = slice(start_score_k, n_steps)
    tot_sl = C_arr[s_sl] + E_arr[s_sl] + G_arr[s_sl]

    day2 = None
    if n_steps >= 576:
        day2 = dict(
            tot=float((C_arr[288:576] + E_arr[288:576] + G_arr[288:576]).mean()),
            C=float(C_arr[288:576].mean()),
            E=float(E_arr[288:576].mean()),
            G=float(G_arr[288:576].mean()),
        )

    med_ms = float(np.median(solve_ms_list)) if solve_ms_list else 0.0
    p95_ms = float(np.percentile(solve_ms_list, 95)) if solve_ms_list else 0.0
    amort_ms = med_ms / replan_every
    proj_30ep_h = (amort_ms * 259200.0 / 1000.0 + 30.0 * 40.0) / 3600.0

    # Objective fidelity on block-0 executed steps
    p_eg = np.array(pred_EG_list)
    t_eg = np.array(true_EG_list)
    eg_corr = float(np.corrcoef(p_eg, t_eg)[0, 1]) if len(p_eg) > 5 and np.std(p_eg) > 1e-12 and np.std(t_eg) > 1e-12 else 0.0
    eg_rel_diff = float(100.0 * (p_eg.mean() - t_eg.mean()) / max(t_eg.mean(), 1e-9)) if len(p_eg) else 0.0

    return dict(
        sc_id=sc_id,
        n_steps=n_steps,
        start_score_k=start_score_k,
        replan_every=replan_every,
        J=len(blocks),
        score=float(tot_sl.mean()),
        C=float(C_arr[s_sl].mean()),
        E=float(E_arr[s_sl].mean()),
        G=float(G_arr[s_sl].mean()),
        day2=day2,
        ahu_on_pct=100.0 * ahu_on_cnt / max(ahu_tot_cnt, 1),
        pl_pct=100.0 * ahu_pl_cnt / max(ahu_on_cnt, 1),
        rom_1step_mae=float(np.mean(rom_errs)) if rom_errs else 0.0,
        med_solve_ms=med_ms,
        p95_solve_ms=p95_ms,
        med_evals=float(np.median(evals_list)) if evals_list else 0.0,
        amort_ms=amort_ms,
        proj_30ep_h=proj_30ep_h,
        eg_corr=eg_corr,
        eg_rel_diff_pct=eg_rel_diff,
        fail=int(fail_cnt),
        nan=int(nan_cnt),
        oob=int(oob_cnt),
        wall_s=float(wall_s),
    )


def main():
    p24 = json.loads((PROJECT_ROOT / "results" / "phase24_mono_milp_gate.json").read_text(encoding="utf-8"))
    anchors = p24["anchors"]
    t_all = time.perf_counter()

    # Run Test B directly (864 steps = Days 1-3, which ALSO gives exact Day-2 stats!)
    print(">>> Test B (3-day = 864-step closed-loop head-to-head, J=48 [24h], replan_every=3, workers=2)...", flush=True)
    tasks_b = [
        ("building_holdout_0704/minneapolis_h1", True, 864, 0, 3, BLOCKS_24H),
        ("building_holdout_0710/phoenix_h2", False, 864, 0, 3, BLOCKS_24H),
    ]
    res_b = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=2) as ex:
        for r in ex.map(run_diff_episode, tasks_b):
            res_b[r["sc_id"]] = r
            ao = anchors[r["sc_id"]]["oracle_occ_wx"]
            ar = anchors[r["sc_id"]]["rec_L3"]
            po = 100.0 * (r["score"] - ao["d3_tot"]) / ao["d3_tot"]
            pr = 100.0 * (r["score"] - ar["d3_tot"]) / ar["d3_tot"]
            print(
                f"  DONE {r['sc_id']:38s} | 3d={r['score']:.6f} ({po:+7.3f}% vs v5_ora, {pr:+7.3f}% vs r3) | "
                f"C={r['C']:.5f} E={r['E']:.5f} G={r['G']:.5f} | ON={r['ahu_on_pct']:.1f}% PL={r['pl_pct']:.1f}% | "
                f"ms={r['med_solve_ms']:.1f}/{r['p95_solve_ms']:.1f} (evals={r['med_evals']:.0f}, 30ep={r['proj_30ep_h']:.2f}h) | "
                f"EG_r={r['eg_corr']:.4f} ({r['eg_rel_diff_pct']:+.1f}%) | mae={r['rom_1step_mae']:.4f}K | f/n/o={r['fail']}/{r['nan']}/{r['oob']} | {r['wall_s']:.1f}s",
                flush=True,
            )

    # Print master comparison table
    print("\n" + "=" * 124)
    print("PHASE 25 TEST B — 3-DAY (864-STEP) CLOSED-LOOP SBSIM HEAD-TO-HEAD (MONO DIFF NLP vs v5_ora & rec_L3)")
    print("=" * 124)
    print(f"{'Scenario':38s} | {'Diff 3d':>8s} | {'v5_ora':>8s} | {'% vs ora':>8s} | {'% vs r3':>8s} | {'Diff C / EG':>15s} | {'ON% / PL%':>11s} | {'ms/step':>7s} | {'30ep':>5s}")
    print("-" * 124)
    for sc in ("building_holdout_0704/minneapolis_h1", "building_holdout_0710/phoenix_h2"):
        r = res_b[sc]
        ao = anchors[sc]["oracle_occ_wx"]
        ar = anchors[sc]["rec_L3"]
        po = 100.0 * (r["score"] - ao["d3_tot"]) / ao["d3_tot"]
        pr = 100.0 * (r["score"] - ar["d3_tot"]) / ar["d3_tot"]
        print(
            f"{sc:38s} | {r['score']:8.6f} | {ao['d3_tot']:8.6f} | {po:+7.3f}% | {pr:+7.3f}% | "
            f"{r['C']:.5f}/{r['E']+r['G']:.5f} | {r['ahu_on_pct']:4.1f}%/{r['pl_pct']:4.1f}% | "
            f"{r['amort_ms']:6.1f}m | {r['proj_30ep_h']:4.2f}h"
        )
        if r["day2"] is not None:
            d2p = 100.0 * (r["day2"]["tot"] - ao["d2_tot"]) / ao["d2_tot"]
            print(f"    Day-2 (288..575): Diff={r['day2']['tot']:.6f} vs v5_ora={ao['d2_tot']:.6f} ({d2p:+7.3f}%), "
                  f"C={r['day2']['C']:.5f}, EG_corr={r['eg_corr']:.4f} ({r['eg_rel_diff_pct']:+.2f}%), rom_mae={r['rom_1step_mae']:.4f}K")

    # Conditional Test C: H=36h (J=60) on minneapolis_h1 if Test B is within +0.5% of v5_ora and elapsed < 15 min
    res_c = None
    minn_r = res_b["building_holdout_0704/minneapolis_h1"]
    minn_po = 100.0 * (minn_r["score"] - anchors["building_holdout_0704/minneapolis_h1"]["oracle_occ_wx"]["d3_tot"]) / anchors["building_holdout_0704/minneapolis_h1"]["oracle_occ_wx"]["d3_tot"]
    if minn_po <= 0.50 and (time.perf_counter() - t_all) < 900.0:
        print("\n>>> Test C (36h / J=60 horizon on minneapolis_h1, 3d, replan_every=3)...", flush=True)
        res_c = run_diff_episode(("building_holdout_0704/minneapolis_h1", True, 864, 0, 3, BLOCKS_36H))
        ao = anchors["building_holdout_0704/minneapolis_h1"]["oracle_occ_wx"]
        pc = 100.0 * (res_c["score"] - ao["d3_tot"]) / ao["d3_tot"]
        print(f"  DONE Test C (36h): 3d={res_c['score']:.6f} ({pc:+7.3f}% vs v5_ora) | C={res_c['C']:.5f} E+G={res_c['E']+res_c['G']:.5f} | ms={res_c['med_solve_ms']:.1f} | {res_c['wall_s']:.1f}s")
    else:
        print(f"\n>>> Test C SKIPPED (minn_pct_vs_ora={minn_po:+.3f}%, elapsed={time.perf_counter()-t_all:.1f}s)")

    out_p = PROJECT_ROOT / "results" / "phase25_mono_diff_gate.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(dict(anchors=anchors, test_b=res_b, test_c=res_c), indent=2), encoding="utf-8")
    print(f"\nSaved {out_p} | Total wall time: {time.perf_counter() - t_all:.1f}s")


if __name__ == "__main__":
    main()
