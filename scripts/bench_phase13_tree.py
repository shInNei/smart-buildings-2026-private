#!/usr/bin/env python3
"""Phase 13 Step 3: 3-Variant Closed-Loop Scenario-Tree MPC Benchmark (7 days = 2,016 steps, 4 workers).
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
RESULTS_PATH = PROJECT_ROOT / "results" / "phase13_scenario_tree.json"

ANCHORS_RECL3 = {
    "building_holdout_0704/minneapolis_h1": 0.037620,
    "building_holdout_0710/phoenix_h2": 0.021536,
}
ANCHORS_V5 = {
    "building_holdout_0704/minneapolis_h1": 0.037840,
    "building_holdout_0710/phoenix_h2": 0.021630,
}

VARIANTS: dict[str, dict[str, Any]] = {
    "st_k3_s1_pure": {
        "st_mpc": True,
        "st_k": 3,
        "st_shared": 1,
        "st_hol": True,
        "st_keep_lag": False,
        "recourse": False,
    },
    "st_k3_s1_lag": {
        "st_mpc": True,
        "st_k": 3,
        "st_shared": 1,
        "st_hol": True,
        "st_keep_lag": True,
        "recourse": True,
        "rec_lag": 3.0,
        "rec_beta": 1.0,
        "rec_blend": 0.0,
    },
    "st_k4_s2_pure": {
        "st_mpc": True,
        "st_k": 4,
        "st_shared": 2,
        "st_hol": True,
        "st_keep_lag": False,
        "recourse": False,
    },
}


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
    pol_ms_all: list[float] = []
    steady_ms_list: list[float] = []
    tree_calls = 0
    n_run = 0

    for k in range(steps):
        tp0 = time.perf_counter()
        raw_act = core.get_action(obs)
        dt_ms = (time.perf_counter() - tp0) * 1000.0
        pol_ms_all.append(dt_ms)
        if k >= 300 and dt_ms < 500.0:
            steady_ms_list.append(dt_ms)

        if core.main is not None and core.main.last_tree_Q is not None:
            tree_calls += 1
            core.main.last_tree_Q = None

        act = evaluate.validate_action(raw_act, spec)
        ca, da = act["continuous_action"], act["discrete_action"]
        if not (np.all(np.isfinite(ca)) and np.all(np.isfinite(da))):
            nan_cnt += 1
        if bool(np.any(np.abs(ca) > 1.0 + 1e-6) or not np.all(np.isin(da, (0, 1)))):
            oob_cnt += 1

        obs, _, term, trunc, _ = env.step(act)
        rr = cap[0]
        n_run += 1

        c_sum += (w_p * max(-float(rr.normalized_productivity_regret), 0.0)) / w_sum
        e_sum += (w_e * max(float(rr.normalized_energy_cost), 0.0)) / w_sum
        g_sum += (w_c * max(float(rr.normalized_carbon_emission), 0.0)) / w_sum
        if term or trunc:
            break

    score = (c_sum + e_sum + g_sum) / n_run
    a_r3 = ANCHORS_RECL3[sc]
    a_v5 = ANCHORS_V5[sc]
    return {
        "variant": vname,
        "scenario": sc,
        "steps": n_run,
        "score": float(score),
        "C": float(c_sum / n_run),
        "E": float(e_sum / n_run),
        "G": float(g_sum / n_run),
        "pct_vs_recL3": round(100.0 * (score - a_r3) / a_r3, 4),
        "pct_vs_v5": round(100.0 * (score - a_v5) / a_v5, 4),
        "pol_ms": round(float(np.mean(pol_ms_all)), 2),
        "steady_ms": round(float(np.mean(steady_ms_list)), 2) if steady_ms_list else 0.0,
        "wall_s": round(time.perf_counter() - t0, 1),
        "tree_calls": int(tree_calls),
        "fail": int(core.fail),
        "nan": int(nan_cnt),
        "oob": int(oob_cnt),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=2016)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    t_all = time.perf_counter()
    tasks = []
    for sc in ("building_holdout_0704/minneapolis_h1", "building_holdout_0710/phoenix_h2"):
        for vname, cfg in VARIANTS.items():
            tasks.append((vname, sc, cfg, args.steps))

    print(f"Running Phase 13 Step 3: {len(tasks)} runs x {args.steps} steps, workers={args.workers}", flush=True)
    by_var: dict[str, dict[str, Any]] = {v: {} for v in VARIANTS}
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(_run_one, t): (t[0], t[1]) for t in tasks}
        for fut in concurrent.futures.as_completed(futs):
            vname, sc = futs[fut]
            r = fut.result()
            by_var[vname][sc] = r
            print(
                f"  DONE {vname:14s} | {sc}: score={r['score']:.5f} "
                f"({r['pct_vs_recL3']:+.3f}% vs recL3, {r['pct_vs_v5']:+.3f}% vs v5) "
                f"C={r['C']:.5f} E={r['E']:.5f} G={r['G']:.5f} "
                f"pol_ms={r['pol_ms']} steady_ms={r['steady_ms']} wall={r['wall_s']}s "
                f"tree={r['tree_calls']} fail/nan/oob={r['fail']}/{r['nan']}/{r['oob']}",
                flush=True,
            )

    a_sum_r3 = sum(ANCHORS_RECL3.values())
    a_sum_v5 = sum(ANCHORS_V5.values())
    summary: dict[str, Any] = {}
    for vname in VARIANTS:
        rm = by_var[vname]["building_holdout_0704/minneapolis_h1"]
        rp = by_var[vname]["building_holdout_0710/phoenix_h2"]
        ws = rm["score"] + rp["score"]
        summary[vname] = {
            "minneapolis_h1": rm,
            "phoenix_h2": rp,
            "weighted_sum": float(ws),
            "weighted_pct_vs_recL3": round(100.0 * (ws - a_sum_r3) / a_sum_r3, 4),
            "weighted_pct_vs_v5": round(100.0 * (ws - a_sum_v5) / a_sum_v5, 4),
        }

    out = {
        "total_wall_s": round(time.perf_counter() - t_all, 1),
        "anchors_recL3": ANCHORS_RECL3,
        "anchors_v5": ANCHORS_V5,
        "step1_coupling_diag": {
            "building_holdout_0704/minneapolis_h1": {
                "C_mean": 0.000623,
                "C_share_N_1_3_pct": 14.56,
                "C_share_N_4_10_pct": 31.10,
                "C_share_N_gt10_pct": 54.34,
            },
            "building_holdout_0710/phoenix_h2": {
                "C_mean": 0.000019,
                "C_share_N_1_3_pct": 1.16,
                "C_share_N_4_10_pct": 5.80,
                "C_share_N_gt10_pct": 93.04,
            },
        },
        "variants": summary,
    }
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(out, indent=2))
    print(f"\nSaved {RESULTS_PATH} in {out['total_wall_s']}s\n", flush=True)

    print("--- PHASE 13 SUMMARY ---")
    for vname, s in summary.items():
        rm, rp = s["minneapolis_h1"], s["phoenix_h2"]
        print(
            f"  {vname:14s} | Minn={rm['score']:.5f} ({rm['pct_vs_recL3']:+.3f}% vs r3) | "
            f"Phx={rp['score']:.5f} ({rp['pct_vs_recL3']:+.3f}% vs r3) | "
            f"Weighted={s['weighted_pct_vs_recL3']:+.3f}% vs r3 ({s['weighted_pct_vs_v5']:+.3f}% vs v5) | "
            f"steady_ms={rm['steady_ms']}/{rp['steady_ms']} wall={rm['wall_s']}s/{rp['wall_s']}s"
        )


if __name__ == "__main__":
    main()
