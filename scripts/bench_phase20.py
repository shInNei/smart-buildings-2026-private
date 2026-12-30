#!/usr/bin/env python3
"""Phase 20 (exp-mu-and-hpwm) Step 3: Focused 6-run 7-day benchmark (2 waves, workers=3).
Loads full-precision anchors from results/phase15_soft_holiday.json, phase18_cliff_and_cpwm.json,
and phase19_dispatch_ka_hpwm.json.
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

HOLDOUT_DIR = PROJECT_ROOT / "smart_buildings" / "eval_splits" / "holdout_gen"
RESULTS_PATH = PROJECT_ROOT / "results" / "phase20_mu_and_hpwm.json"

BASE_RECL3 = {"recourse": True, "rec_lag": 3.0, "rec_beta": 1.0, "rec_blend": 0.0}

VARIANTS: dict[str, dict[str, Any]] = {
    "hpwm_broad": {
        **BASE_RECL3,
        "cpwm": True,
        "cpwm_fm_lo": 0.632,
        "cpwm_margin_k": 0.05,
        "cpwm_emp_tol_k": 0.15,
        "hpwm": True,
        "hpwm_fm_lo": 0.632,
        "hpwm_margin_k": 0.05,
        "hpwm_emp_tol_k": 0.15,
        "hpwm_all_day": True,
    },
    "cpwm_m00": {
        **BASE_RECL3,
        "cpwm": True,
        "cpwm_fm_lo": 0.632,
        "cpwm_margin_k": 0.00,
        "cpwm_emp_tol_k": 0.15,
        "cpwm_cg_max": 0.0,
    },
    "cpwm_e30": {
        **BASE_RECL3,
        "cpwm": True,
        "cpwm_fm_lo": 0.632,
        "cpwm_margin_k": 0.05,
        "cpwm_emp_tol_k": 0.30,
        "cpwm_cg_max": 0.0,
    },
    "mu_db_05": {
        **BASE_RECL3,
        "cpwm": False,
        "hpwm": False,
        "mu_db_scale": 0.5,
    },
}


def _load_anchors() -> tuple[dict[str, float], dict[str, float], dict[str, float]]:
    rec_l3 = {
        "building_holdout_0704/minneapolis_h1": 0.037620,
        "building_holdout_0710/phoenix_h2": 0.021536,
        "building_holdout_0704/denver_h2": 0.006880,
    }
    p15 = PROJECT_ROOT / "results" / "phase15_soft_holiday.json"
    if p15.exists():
        d15 = json.loads(p15.read_text())
        if "real_holiday_denver_h2" in d15:
            rec_l3["building_holdout_0704/denver_h2"] = float(d15["real_holiday_denver_h2"]["rec_L3_base"]["score"])
    p18 = PROJECT_ROOT / "results" / "phase18_cliff_and_cpwm.json"
    cpwm63 = dict(rec_l3)
    if p18.exists():
        d18 = json.loads(p18.read_text())
        for sc, r in d18.get("step1_cpwm", {}).get("cpwm_63_m05", {}).get("per_scenario", {}).items():
            cpwm63[sc] = float(r["score"])
    p19 = PROJECT_ROOT / "results" / "phase19_dispatch_ka_hpwm.json"
    hpwm63 = dict(cpwm63)
    if p19.exists():
        d19 = json.loads(p19.read_text())
        for sc, r in d19.get("variants", {}).get("hpwm_63_m05", {}).get("per_scenario", {}).items():
            hpwm63[sc] = float(r["score"])
    return rec_l3, cpwm63, hpwm63


def _run_one(task: tuple[str, str, dict[str, Any], int]) -> dict[str, Any]:
    vname, sc, cfg, steps = task
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ[var] = "1"
    os.environ.setdefault("NUMBA_CACHE_DIR", str(_NUMBA_CACHE))
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))
    os.chdir(PROJECT_ROOT)

    from smart_buildings import evaluate
    from smart_buildings.policies.rom_mpc.layers.guard import Budget, Guarded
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

    t0 = time.perf_counter()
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
    sup_c = sup_h = sup_mu = 0
    n_run = 0
    for _ in range(steps):
        raw_act = core.get_action(obs)
        act = evaluate.validate_action(raw_act, spec)
        ca, da = act["continuous_action"], act["discrete_action"]
        if not (np.all(np.isfinite(ca)) and np.all(np.isfinite(da))):
            nan_cnt += 1
        if bool(np.any(np.abs(ca) > 1.0 + 1e-6) or not np.all(np.isin(da, (0, 1)))):
            oob_cnt += 1
        c = core.main
        if c is not None and getattr(c, "E", None) is not None:
            sup_c += int(getattr(c.E, "last_cpwm_sup", 0))
            sup_h += int(getattr(c.E, "last_hpwm_sup", 0))
            sup_mu += int(getattr(c.E, "last_mu_sup", 0))
        obs, _, term, trunc, _ = env.step(act)
        rr = cap[0]
        n_run += 1
        c_sum += (w_p * max(-float(rr.normalized_productivity_regret), 0.0)) / w_sum
        e_sum += (w_e * max(float(rr.normalized_energy_cost), 0.0)) / w_sum
        g_sum += (w_c * max(float(rr.normalized_carbon_emission), 0.0)) / w_sum
        if term or trunc:
            break

    return {
        "variant": vname,
        "scenario": sc,
        "steps": n_run,
        "score": float((c_sum + e_sum + g_sum) / n_run),
        "C": float(c_sum / n_run),
        "E": float(e_sum / n_run),
        "G": float(g_sum / n_run),
        "sup_c": int(sup_c),
        "sup_h": int(sup_h),
        "sup_mu": int(sup_mu),
        "wall_s": round(time.perf_counter() - t0, 1),
        "fail": int(core.fail),
        "nan": int(nan_cnt),
        "oob": int(oob_cnt),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=2016)
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()

    t_all = time.perf_counter()
    rec_l3, cpwm63, hpwm63 = _load_anchors()

    print("=== PARITY CHECK (288-step 0701/fairbanks_h1, all defaults off) ===", flush=True)
    par = _run_one(("v5_clean_parity", "building_holdout_0701/fairbanks_h1", {}, 288))
    print(f"  v5_clean parity: score={par['score']:.6f} (expect 0.008109) fail/nan/oob={par['fail']}/{par['nan']}/{par['oob']} ({par['wall_s']}s)", flush=True)
    assert abs(par["score"] - 0.008109) < 1e-5, f"Parity broken: {par['score']}"

    tasks = [
        ("hpwm_broad", "building_holdout_0704/minneapolis_h1", VARIANTS["hpwm_broad"], args.steps),
        ("hpwm_broad", "building_holdout_0704/denver_h2", VARIANTS["hpwm_broad"], args.steps),
        ("cpwm_m00", "building_holdout_0710/phoenix_h2", VARIANTS["cpwm_m00"], args.steps),
        ("cpwm_e30", "building_holdout_0710/phoenix_h2", VARIANTS["cpwm_e30"], args.steps),
        ("mu_db_05", "building_holdout_0710/phoenix_h2", VARIANTS["mu_db_05"], args.steps),
        ("mu_db_05", "building_holdout_0704/minneapolis_h1", VARIANTS["mu_db_05"], args.steps),
    ]

    print(f"\n=== STEP 3: 6 TARGETED 7-DAY RUNS (2 waves, workers={args.workers}) ===", flush=True)
    by_var: dict[str, dict[str, Any]] = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(_run_one, t): (t[0], t[1]) for t in tasks}
        for fut in concurrent.futures.as_completed(futs):
            v, sc = futs[fut]
            r = fut.result()
            r["pct_vs_recL3"] = round(100.0 * (r["score"] - rec_l3[sc]) / rec_l3[sc], 4)
            r["pct_vs_cpwm63"] = round(100.0 * (r["score"] - cpwm63[sc]) / cpwm63[sc], 4)
            r["pct_vs_hpwm63"] = round(100.0 * (r["score"] - hpwm63[sc]) / hpwm63[sc], 4)
            by_var.setdefault(v, {})[sc] = r
            print(
                f"  DONE {v:11s} | {sc:36s}: score={r['score']:.5f} ({r['pct_vs_recL3']:+.3f}% vs r3, {r['pct_vs_cpwm63']:+.3f}% vs cpwm63) "
                f"C={r['C']:.5f} E={r['E']:.5f} G={r['G']:.5f} | sup_c={r['sup_c']} sup_h={r['sup_h']} sup_mu={r['sup_mu']} "
                f"wall={r['wall_s']}s fail/nan/oob={r['fail']}/{r['nan']}/{r['oob']}",
                flush=True,
            )

    out = {
        "total_wall_s": round(time.perf_counter() - t_all, 1),
        "parity_288_fairbanks": par,
        "anchors_recL3": rec_l3,
        "anchors_cpwm63": cpwm63,
        "anchors_hpwm63": hpwm63,
        "variants": by_var,
    }
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(out, indent=2))
    print(f"\nSaved {RESULTS_PATH} in {out['total_wall_s']}s", flush=True)


if __name__ == "__main__":
    main()
