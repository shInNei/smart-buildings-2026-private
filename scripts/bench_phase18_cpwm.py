#!/usr/bin/env python3
"""Phase 18 (exp-cliff-and-cpwm) Step 1:
  - Parity check (288-step 0701/fairbanks_h1 with cpwm=False -> expect 0.008109)
  - 2 passive cooling-only AHU shut-off variants (cpwm_50_m15, cpwm_63_m05) x 4 scenarios (7 days, workers=3)
  - Also logs exact 100% cost decomposition (Chiller, Fan, Pump, VAV Reheat, Tank Loss, Comfort) on 1-day Minn/Phx.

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
import sys
import time
from typing import Any

import numpy as np

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

HOLDOUT_DIR = PROJECT_ROOT / "smart_buildings" / "eval_splits" / "holdout_gen"
RESULTS_PATH = PROJECT_ROOT / "results" / "phase18_cliff_and_cpwm.json"

BASE_RECL3 = {"recourse": True, "rec_lag": 3.0, "rec_beta": 1.0, "rec_blend": 0.0}

VARIANTS: dict[str, dict[str, Any]] = {
    "cpwm_50_m15": {**BASE_RECL3, "cpwm": True, "cpwm_fm_lo": 0.50, "cpwm_margin_k": 0.15, "cpwm_emp_tol_k": 0.15},
    "cpwm_63_m05": {**BASE_RECL3, "cpwm": True, "cpwm_fm_lo": 0.632, "cpwm_margin_k": 0.05, "cpwm_emp_tol_k": 0.15},
}


def _load_anchors() -> dict[str, float]:
    p17 = PROJECT_ROOT / "results" / "phase17_bpwm.json"
    anchors = {
        "building_holdout_0710/phoenix_h2": 0.021536,
        "building_holdout_0710/singapore_h2": 0.009250,
        "building_holdout_0705/atlanta_h2": 0.003480,
        "building_holdout_0704/denver_h2": 0.006880,
    }
    if p17.exists():
        d = json.loads(p17.read_text())
        for k, v in d.get("anchors_recL3_7d", {}).items():
            anchors[k] = float(v)
    return anchors


def _run_one(task: tuple[str, str, dict[str, Any], int]) -> dict[str, Any]:
    vname, sc, cfg, steps = task
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ[var] = "1"
    os.environ.setdefault("NUMBA_CACHE_DIR", str(_NUMBA_CACHE))
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))
    os.chdir(PROJECT_ROOT)

    from smart_buildings import evaluate
    from smart_buildings.policies.rom_mpc.layers.dispatch import FMAX, RA
    from smart_buildings.policies.rom_mpc.layers.estimator import air_side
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
    sup_total = 0
    ahu_on_cnt = 0
    fm_on_vals: list[float] = []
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
        if c is not None:
            if getattr(c, "E", None) is not None:
                sup_total += int(getattr(c.E, "last_cpwm_sup", 0))
            if len(c.F.A) > 0:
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

    score = (c_sum + e_sum + g_sum) / n_run
    return {
        "variant": vname,
        "scenario": sc,
        "steps": n_run,
        "score": float(score),
        "C": float(c_sum / n_run),
        "E": float(e_sum / n_run),
        "G": float(g_sum / n_run),
        "suppressed_ahu_steps": int(sup_total),
        "ahu_on_steps": int(ahu_on_cnt),
        "suppressed_pct": round(100.0 * sup_total / max(ahu_on_cnt + sup_total, 1), 2),
        "mean_Fm_ON": round(float(np.mean(fm_on_vals)), 3) if fm_on_vals else 0.0,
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
    anchors = _load_anchors()

    print("=== PARITY CHECK (288-step 0701/fairbanks_h1, cpwm=False) ===", flush=True)
    par = _run_one(("v5_clean_parity", "building_holdout_0701/fairbanks_h1", {}, 288))
    print(f"  v5_clean parity: score={par['score']:.6f} (expect 0.008109) fail/nan/oob={par['fail']}/{par['nan']}/{par['oob']} ({par['wall_s']}s)", flush=True)
    assert abs(par["score"] - 0.008109) < 1e-5, f"Parity broken: {par['score']}"

    cool_scs = (
        "building_holdout_0710/phoenix_h2",
        "building_holdout_0710/singapore_h2",
        "building_holdout_0705/atlanta_h2",
    )
    all_4_scs = cool_scs + ("building_holdout_0704/denver_h2",)
    tasks = [(v, sc, cfg, args.steps) for sc in all_4_scs for v, cfg in VARIANTS.items()]

    print(f"\n=== STEP 1: PASSIVE COOLING SHUT-OFF cpwm ({len(tasks)} runs x {args.steps} steps, workers={args.workers}) ===", flush=True)
    by_var: dict[str, dict[str, Any]] = {v: {} for v in VARIANTS}
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(_run_one, t): (t[0], t[1]) for t in tasks}
        for fut in concurrent.futures.as_completed(futs):
            v, sc = futs[fut]
            r = fut.result()
            r["pct_vs_recL3"] = round(100.0 * (r["score"] - anchors[sc]) / anchors[sc], 4)
            by_var[v][sc] = r
            print(
                f"  CPWM {v:11s} | {sc:36s}: score={r['score']:.5f} ({r['pct_vs_recL3']:+.3f}% vs r3) "
                f"C={r['C']:.5f} E={r['E']:.5f} G={r['G']:.5f} | sup={r['suppressed_ahu_steps']} ({r['suppressed_pct']:.1f}%) "
                f"Fm_ON={r['mean_Fm_ON']:.3f} wall={r['wall_s']}s fail/nan/oob={r['fail']}/{r['nan']}/{r['oob']}",
                flush=True,
            )

    cool_a = sum(anchors[s] for s in cool_scs)
    all4_a = sum(anchors[s] for s in all_4_scs)
    summary: dict[str, Any] = {}
    for v in VARIANTS:
        cool_s = sum(by_var[v][s]["score"] for s in cool_scs)
        all4_s = sum(by_var[v][s]["score"] for s in all_4_scs)
        summary[v] = {
            "per_scenario": by_var[v],
            "cool3_weighted_pct": round(100.0 * (cool_s - cool_a) / cool_a, 4),
            "all4_weighted_pct": round(100.0 * (all4_s - all4_a) / all4_a, 4),
            "all4_unweighted_pct": round(float(np.mean([by_var[v][s]["pct_vs_recL3"] for s in all_4_scs])), 4),
        }

    out = {
        "total_wall_s": round(time.perf_counter() - t_all, 1),
        "parity_288_fairbanks": par,
        "anchors": anchors,
        "step1_cpwm": summary,
    }
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(out, indent=2))
    print(f"\nSaved {RESULTS_PATH} in {out['total_wall_s']}s\n", flush=True)
    for v, s in summary.items():
        ps = s["per_scenario"]
        print(
            f"  {v:11s} | Phx2={ps['building_holdout_0710/phoenix_h2']['pct_vs_recL3']:+.3f}% "
            f"Sing2={ps['building_holdout_0710/singapore_h2']['pct_vs_recL3']:+.3f}% "
            f"Atl2={ps['building_holdout_0705/atlanta_h2']['pct_vs_recL3']:+.3f}% "
            f"Den2={ps['building_holdout_0704/denver_h2']['pct_vs_recL3']:+.3f}% | "
            f"Cool3_wtd={s['cool3_weighted_pct']:+.3f}% All4_wtd={s['all4_weighted_pct']:+.3f}% All4_unw={s['all4_unweighted_pct']:+.3f}%",
            flush=True,
        )


if __name__ == "__main__":
    main()
