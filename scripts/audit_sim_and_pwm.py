#!/usr/bin/env python3
"""Phase 16 (exp-pwm-sim-audit):
  - Parity check: 288-step 0701/fairbanks_h1 with pwm_ahu=False (expect 0.008109)
  - Step 2: 12-scenario 3-day (864-step) rec_L3 part-load & Fm < 0.6325 scan (4 workers)
  - Step 3: 2 opt-in AHU PWM duty-cycling variants on 7-day (2,016-step) minneapolis_h1, phoenix_h2, denver_h2 (4 workers)

Strictly clean and stateless (Memory.enabled=False, MatCache.enabled=False).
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
import re
import sys
import time
from typing import Any

import numpy as np
import pandas as pd

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

HOLDOUT_DIR = PROJECT_ROOT / "smart_buildings" / "eval_splits" / "holdout_gen"
RESULTS_PATH = PROJECT_ROOT / "results" / "phase16_pwm_sim_audit.json"

ANCHORS_RECL3_7D = {
    "building_holdout_0704/minneapolis_h1": 0.037620,
    "building_holdout_0710/phoenix_h2": 0.021536,
    "building_holdout_0704/denver_h2": 0.006880,
}

BASE_RECL3 = {"recourse": True, "rec_lag": 3.0, "rec_beta": 1.0, "rec_blend": 0.0}

PWM_VARIANTS: dict[str, dict[str, Any]] = {
    "pwm_35_m35": {**BASE_RECL3, "pwm_ahu": True, "pwm_fm_lo": 0.35, "pwm_margin_k": 0.35, "pwm_after_h": 7.0},
    "pwm_50_m20": {**BASE_RECL3, "pwm_ahu": True, "pwm_fm_lo": 0.50, "pwm_margin_k": 0.20, "pwm_after_h": 0.0},
}


def _init_worker() -> None:
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ[var] = "1"
    os.environ.setdefault("NUMBA_CACHE_DIR", str(_NUMBA_CACHE))
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))
    os.chdir(PROJECT_ROOT)


def _reset_state() -> None:
    from smart_buildings.policies.rom_mpc.layers.guard import Budget
    from smart_buildings.policies.rom_mpc.layers.memory import MatCache, Memory

    Memory.enabled = False
    MatCache.enabled = False
    Memory.book.clear()
    MatCache.book.clear()
    Budget.start = time.time()
    Budget.steps = 0
    Budget.rung = 0
    Budget.used = [0] * 6
    Budget.last = None
    Budget.planned = 0
    Budget.sums = [[0.0, 0] for _ in range(3)]
    Budget.here = [[0.0, 0] for _ in range(3)]


def _list_holdout_scenarios() -> list[str]:
    scs = []
    for gin in sorted(HOLDOUT_DIR.rglob("config.gin")):
        scs.append(str(gin.parent.relative_to(HOLDOUT_DIR)).replace("\\", "/"))
    return scs


def _run_scan_one(task: tuple[str, int]) -> dict[str, Any]:
    """Step 2: 3-day rec_L3 part-load & Fm < 0.6325 scan on one scenario."""
    sc, steps = task
    _init_worker()
    _reset_state()
    t0 = time.perf_counter()

    from smart_buildings import evaluate
    from smart_buildings.policies.rom_mpc.layers.dispatch import FMAX, RA
    from smart_buildings.policies.rom_mpc.layers.estimator import air_side
    from smart_buildings.policies.rom_mpc.layers.guard import Guarded
    from smart_buildings.policies.rom_mpc.layers.memory import MatCache, Memory

    cdir = HOLDOUT_DIR / sc
    txt = (cdir / "config.gin").read_text()
    m = re.search(r"start_timestamp\s*=\s*['\"]([^'\"]+)", txt)
    ts0_str = pd.Timestamp(m.group(1)).strftime("%Y-%m-%d %a") if m else "?"

    env = evaluate.load_hybrid_environment(cdir / "config.gin")
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0

    cap: list[Any] = [None, None]
    orig_cr = env.reward_function.compute_reward

    def _spy(ri: Any) -> Any:
        rr = orig_cr(ri)
        cap[0], cap[1] = ri, rr
        return rr

    env.reward_function.compute_reward = _spy
    obs, _ = env.reset()
    meta = evaluate.create_building_meta_data(env, cdir)
    spec = env.action_spec()
    core = Guarded(meta, spec, cfg=BASE_RECL3)
    c = core.main
    assert Memory.enabled is False and MatCache.enabled is False

    rf = env.reward_function
    w_p, w_e, w_c = float(rf.productivity_weight), float(rf.energy_cost_weight), float(rf.carbon_emission_weight)
    w_sum = w_p + w_e + w_c

    c_sum = e_sum = g_sum = 0.0
    c_0555_sum = 0.0
    pump_score_sum = 0.0
    partload_score_sum = 0.0
    ahu_on_cnt = 0
    fm_lt63 = fm_lt40 = fm_lt25 = 0
    toas: list[float] = []
    n_run = 0

    for st in range(steps):
        raw_act = core.get_action(obs)
        act = evaluate.validate_action(raw_act, spec)

        A = c.F.A[-1]
        T_cur = c.F.T[-1] if len(c.F.T) > 0 else np.full(c.nz, 295.0)
        toa = float(c.F.toa[st])
        wat = float(c.F.wat[st])
        toas.append(toa)
        G_z, _, _ = air_side(T_cur, toa, wat, A, c.Z, c.na, FMAX)
        on = np.asarray(A["on"], dtype=bool)
        hr = float(c.hour[st])
        wE_k = float(c.wE[st + 1])

        any_partload = False
        for h in range(c.na):
            if not on[h]:
                continue
            ahu_on_cnt += 1
            Fm_h = float(G_z[c.Z == h].max()) / RA
            if 0.0 < Fm_h < 0.6325:
                fm_lt63 += 1
                any_partload = True
            if 0.0 < Fm_h < 0.40:
                fm_lt40 += 1
            if 0.0 < Fm_h < 0.25:
                fm_lt25 += 1

        obs, _, term, trunc, _ = env.step(act)
        ri, rr = cap
        n_run = st + 1

        c_step = (w_p * max(-float(rr.normalized_productivity_regret), 0.0)) / w_sum
        e_step = (w_e * max(float(rr.normalized_energy_cost), 0.0)) / w_sum
        g_step = (w_c * max(float(rr.normalized_carbon_emission), 0.0)) / w_sum
        tot_step = c_step + e_step + g_step
        c_sum += c_step
        e_sum += e_step
        g_sum += g_step
        if 5.80 <= hr <= 6.10:
            c_0555_sum += c_step
        if any_partload:
            partload_score_sum += tot_step

        pump_w = sum(max(float(b.pump_electrical_energy_rate), 0.0) for b in ri.boiler_reward_infos.values())
        pump_score_sum += wE_k * pump_w

        if term or trunc:
            break

    tot_sum = c_sum + e_sum + g_sum
    return {
        "scenario": sc,
        "start": ts0_str,
        "steps": n_run,
        "score": float(tot_sum / n_run),
        "C": float(c_sum / n_run),
        "E": float(e_sum / n_run),
        "G": float(g_sum / n_run),
        "C_share_pct": round(100.0 * c_sum / max(tot_sum, 1e-12), 2),
        "C_0555_share_of_C_pct": round(100.0 * c_0555_sum / max(c_sum, 1e-12), 1) if c_sum > 1e-9 else 0.0,
        "mean_T_out": round(float(np.mean(toas)), 1),
        "ahu_on_steps": int(ahu_on_cnt),
        "fm_lt63_pct": round(100.0 * fm_lt63 / max(ahu_on_cnt, 1), 1),
        "fm_lt40_pct": round(100.0 * fm_lt40 / max(ahu_on_cnt, 1), 1),
        "fm_lt25_pct": round(100.0 * fm_lt25 / max(ahu_on_cnt, 1), 1),
        "partload_score_pct": round(100.0 * partload_score_sum / max(tot_sum, 1e-12), 1),
        "pump_score_pct": round(100.0 * pump_score_sum / max(tot_sum, 1e-12), 2),
        "wall_s": round(time.perf_counter() - t0, 1),
        "fail": int(core.fail),
    }


def _run_pwm_one(task: tuple[str, str, dict[str, Any], int]) -> dict[str, Any]:
    """Step 3: 7-day PWM duty-cycling test (or 288-step parity check)."""
    vname, sc, cfg, steps = task
    _init_worker()
    _reset_state()
    t0 = time.perf_counter()

    from smart_buildings import evaluate
    from smart_buildings.policies.rom_mpc.layers.dispatch import FMAX, RA
    from smart_buildings.policies.rom_mpc.layers.estimator import air_side
    from smart_buildings.policies.rom_mpc.layers.guard import Guarded
    from smart_buildings.policies.rom_mpc.layers.memory import MatCache, Memory

    cdir = HOLDOUT_DIR / sc
    env = evaluate.load_hybrid_environment(cdir / "config.gin")
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0

    cap: list[Any] = [None]
    orig_cr = env.reward_function.compute_reward

    def _spy(ri: Any) -> Any:
        rr = orig_cr(ri)
        cap[0] = rr
        return rr

    env.reward_function.compute_reward = _spy
    obs, _ = env.reset()
    meta = evaluate.create_building_meta_data(env, cdir)
    spec = env.action_spec()
    core = Guarded(meta, spec, cfg=cfg)
    assert Memory.enabled is False and MatCache.enabled is False

    rf = env.reward_function
    w_p, w_e, w_c = float(rf.productivity_weight), float(rf.energy_cost_weight), float(rf.carbon_emission_weight)
    w_sum = w_p + w_e + w_c

    c_sum = e_sum = g_sum = 0.0
    nan_cnt = oob_cnt = 0
    fm_on_vals: list[float] = []
    ahu_on_cnt = 0
    n_run = 0

    for st in range(steps):
        raw_act = core.get_action(obs)
        act = evaluate.validate_action(raw_act, spec)
        ca, da = act["continuous_action"], act["discrete_action"]
        if not (np.all(np.isfinite(ca)) and np.all(np.isfinite(da))):
            nan_cnt += 1
        if bool(np.any(np.abs(ca) > 1.0 + 1e-6) or not np.all(np.isin(da, (0, 1)))):
            oob_cnt += 1

        c = core.main
        if c is not None and len(c.F.A) > 0:
            A = c.F.A[-1]
            T_cur = c.F.T[-1] if len(c.F.T) > 0 else np.full(c.nz, 295.0)
            G_z, _, _ = air_side(T_cur, float(c.F.toa[st]), float(c.F.wat[st]), A, c.Z, c.na, FMAX)
            on = np.asarray(A["on"], dtype=bool)
            for h in range(c.na):
                if on[h]:
                    ahu_on_cnt += 1
                    fm_on_vals.append(float(G_z[c.Z == h].max()) / RA)

        obs, _, term, trunc, _ = env.step(act)
        rr = cap[0]
        n_run += 1
        c_sum += (w_p * max(-float(rr.normalized_productivity_regret), 0.0)) / w_sum
        e_sum += (w_e * max(float(rr.normalized_energy_cost), 0.0)) / w_sum
        g_sum += (w_c * max(float(rr.normalized_carbon_emission), 0.0)) / w_sum
        if term or trunc:
            break

    suppressed = int(getattr(core.main.E, "pwm_suppressed", 0)) if core.main and getattr(core.main, "E", None) else 0
    sup_pct = 100.0 * suppressed / max(ahu_on_cnt + suppressed, 1)
    score = (c_sum + e_sum + g_sum) / n_run
    a_r3 = ANCHORS_RECL3_7D.get(sc)
    return {
        "variant": vname,
        "scenario": sc,
        "steps": n_run,
        "score": float(score),
        "C": float(c_sum / n_run),
        "E": float(e_sum / n_run),
        "G": float(g_sum / n_run),
        "pct_vs_recL3": round(100.0 * (score - a_r3) / a_r3, 4) if a_r3 else None,
        "pwm_suppressed": suppressed,
        "pwm_suppressed_pct": round(sup_pct, 2),
        "mean_Fm_when_ON": round(float(np.mean(fm_on_vals)), 3) if fm_on_vals else 0.0,
        "wall_s": round(time.perf_counter() - t0, 1),
        "fail": int(core.fail),
        "nan": int(nan_cnt),
        "oob": int(oob_cnt),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scan-steps", type=int, default=864)
    ap.add_argument("--pwm-steps", type=int, default=2016)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    t_all = time.perf_counter()

    # Parity check
    print("=== PARITY CHECK (288-step 0701/fairbanks_h1, pwm_ahu=False) ===", flush=True)
    par = _run_pwm_one(("v5_clean_parity", "building_holdout_0701/fairbanks_h1", {}, 288))
    print(f"  v5_clean parity: score={par['score']:.6f} (expect 0.008109) fail/nan/oob={par['fail']}/{par['nan']}/{par['oob']} ({par['wall_s']}s)", flush=True)
    assert abs(par["score"] - 0.008109) < 1e-5, f"Parity broken: {par['score']}"

    # Step 2: 12-scenario 3-day scan
    all_scs = _list_holdout_scenarios()
    print(f"\n=== STEP 2: 12-SCENARIO 3-DAY PART-LOAD SCAN ({args.scan_steps} steps, workers={args.workers}) ===", flush=True)
    scan_res: dict[str, Any] = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(_run_scan_one, (sc, args.scan_steps)): sc for sc in all_scs}
        for fut in concurrent.futures.as_completed(futs):
            sc = futs[fut]
            r = fut.result()
            scan_res[sc] = r
            print(
                f"  SCAN {sc:40s} ({r['start']}) | score={r['score']:.5f} C={r['C']:.5f} ({r['C_share_pct']:4.1f}%) "
                f"Tout={r['mean_T_out']:5.1f}K | Fm<63={r['fm_lt63_pct']:4.1f}% <40={r['fm_lt40_pct']:4.1f}% <25={r['fm_lt25_pct']:4.1f}% "
                f"| pl_sc={r['partload_score_pct']:4.1f}% pump={r['pump_score_pct']:.2f}% ({r['wall_s']}s)",
                flush=True,
            )

    mean_12 = {
        "score": float(np.mean([scan_res[s]["score"] for s in all_scs])),
        "C": float(np.mean([scan_res[s]["C"] for s in all_scs])),
        "E": float(np.mean([scan_res[s]["E"] for s in all_scs])),
        "G": float(np.mean([scan_res[s]["G"] for s in all_scs])),
    }
    print(
        f"  12-SCENARIO MEAN (3d): score={mean_12['score']:.5f} (C={mean_12['C']:.5f} E={mean_12['E']:.5f} G={mean_12['G']:.5f})",
        flush=True,
    )

    # Step 3: 2 PWM variants x 3 scenarios (7 days = 2,016 steps)
    pwm_scs = (
        "building_holdout_0704/minneapolis_h1",
        "building_holdout_0710/phoenix_h2",
        "building_holdout_0704/denver_h2",
    )
    tasks = [(v, sc, cfg, args.pwm_steps) for sc in pwm_scs for v, cfg in PWM_VARIANTS.items()]
    print(f"\n=== STEP 3: AHU PWM DUTY-CYCLING POC ({len(tasks)} runs x {args.pwm_steps} steps, workers={args.workers}) ===", flush=True)
    pwm_by_var: dict[str, dict[str, Any]] = {v: {} for v in PWM_VARIANTS}
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(_run_pwm_one, t): (t[0], t[1]) for t in tasks}
        for fut in concurrent.futures.as_completed(futs):
            v, sc = futs[fut]
            r = fut.result()
            pwm_by_var[v][sc] = r
            print(
                f"  PWM  {v:11s} | {sc:38s}: score={r['score']:.5f} ({r['pct_vs_recL3']:+.3f}% vs r3) "
                f"C={r['C']:.5f} E={r['E']:.5f} G={r['G']:.5f} | sup={r['pwm_suppressed_pct']:4.1f}% Fm_ON={r['mean_Fm_when_ON']:.3f} "
                f"wall={r['wall_s']}s fail/nan/oob={r['fail']}/{r['nan']}/{r['oob']}",
                flush=True,
            )

    a_sum = sum(ANCHORS_RECL3_7D[s] for s in pwm_scs)
    pwm_summary: dict[str, Any] = {}
    for v in PWM_VARIANTS:
        ws = sum(pwm_by_var[v][s]["score"] for s in pwm_scs)
        w_pct = 100.0 * (ws - a_sum) / a_sum
        unw_pct = float(np.mean([pwm_by_var[v][s]["pct_vs_recL3"] for s in pwm_scs]))
        pwm_summary[v] = {
            "per_scenario": pwm_by_var[v],
            "weighted_sum": float(ws),
            "weighted_pct_vs_recL3": round(w_pct, 4),
            "unweighted_pct_vs_recL3": round(unw_pct, 4),
        }

    out = {
        "total_wall_s": round(time.perf_counter() - t_all, 1),
        "parity_288_fairbanks": par,
        "step2_12sc_scan": {"scenarios": scan_res, "mean_12": mean_12},
        "step3_pwm_poc": pwm_summary,
    }
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(out, indent=2))
    print(f"\nSaved {RESULTS_PATH} in {out['total_wall_s']}s\n", flush=True)

    print("--- STEP 3 PWM SUMMARY ---")
    for v, s in pwm_summary.items():
        print(
            f"  {v:11s} | weighted={s['weighted_pct_vs_recL3']:+.3f}% | unweighted={s['unweighted_pct_vs_recL3']:+.3f}%"
        )


if __name__ == "__main__":
    main()
