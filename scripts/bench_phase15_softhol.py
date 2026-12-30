#!/usr/bin/env python3
"""Phase 15 (exp-soft-holiday):
  - Parity check (288-step 0701/fairbanks_h1 with soft_hol=False -> expect 0.008109)
  - 3-variant 7-day closed-loop sweep on minneapolis_h1 & phoenix_h2 (4 workers)
  - Real-holiday test (0704/denver_h2, which has Thanksgiving Day on Day 5): rec_L3 vs best soft_hol variant.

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
RESULTS_PATH = PROJECT_ROOT / "results" / "phase15_soft_holiday.json"

ANCHORS_RECL3 = {
    "building_holdout_0704/minneapolis_h1": 0.037620,
    "building_holdout_0710/phoenix_h2": 0.021536,
    "building_holdout_0704/denver_h2": 0.006880,
}

BASE_RECL3 = {"recourse": True, "rec_lag": 3.0, "rec_beta": 1.0, "rec_blend": 0.0}

VARIANTS: dict[str, dict[str, Any]] = {
    "rec_L3_sh_live": {**BASE_RECL3, "soft_hol": True, "soft_hol_pre": False, "soft_hol_odds": 0.0},
    "rec_L3_sh_exact": {**BASE_RECL3, "soft_hol": True, "soft_hol_pre": True, "soft_hol_odds": 0.0},
    "rec_L3_sh_smooth": {**BASE_RECL3, "soft_hol": True, "soft_hol_pre": True, "soft_hol_odds": 10.0},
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
    n_run = 0
    for _ in range(steps):
        tp0 = time.perf_counter()
        raw_act = core.get_action(obs)
        pol_ms_all.append((time.perf_counter() - tp0) * 1000.0)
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
    a_r3 = ANCHORS_RECL3.get(sc)
    return {
        "variant": vname,
        "scenario": sc,
        "steps": n_run,
        "score": float(score),
        "C": float(c_sum / n_run),
        "E": float(e_sum / n_run),
        "G": float(g_sum / n_run),
        "pct_vs_recL3": round(100.0 * (score - a_r3) / a_r3, 4) if a_r3 else None,
        "pol_ms": round(float(np.mean(pol_ms_all)), 2),
        "wall_s": round(time.perf_counter() - t0, 1),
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
    print("=== PARITY CHECK (288-step 0701/fairbanks_h1, soft_hol=False) ===", flush=True)
    par = _run_one(("v5_clean_parity", "building_holdout_0701/fairbanks_h1", {}, 288))
    print(f"  v5_clean parity: score={par['score']:.6f} (expect 0.008109) fail/nan/oob={par['fail']}/{par['nan']}/{par['oob']} ({par['wall_s']}s)", flush=True)
    assert abs(par["score"] - 0.008109) < 1e-5, f"Parity broken: {par['score']}"

    # Run 6 main tasks (3 variants x Minn/Phx) + 2 real-holiday tasks on 0704/denver_h2 (rec_L3 & rec_L3_sh_exact) in parallel!
    tasks = []
    for sc in ("building_holdout_0704/minneapolis_h1", "building_holdout_0710/phoenix_h2"):
        for vname, cfg in VARIANTS.items():
            tasks.append((vname, sc, cfg, args.steps))
    tasks.append(("rec_L3_base", "building_holdout_0704/denver_h2", BASE_RECL3, args.steps))
    tasks.append(("rec_L3_sh_exact", "building_holdout_0704/denver_h2", VARIANTS["rec_L3_sh_exact"], args.steps))

    print(f"\n=== RUNNING {len(tasks)} 7-DAY TASKS (workers={args.workers}) ===", flush=True)
    by_var: dict[str, dict[str, Any]] = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(_run_one, t): (t[0], t[1]) for t in tasks}
        for fut in concurrent.futures.as_completed(futs):
            vname, sc = futs[fut]
            r = fut.result()
            by_var.setdefault(vname, {})[sc] = r
            print(
                f"  DONE {vname:17s} | {sc}: score={r['score']:.5f} ({r['pct_vs_recL3']:+.3f}% vs recL3) "
                f"C={r['C']:.5f} E={r['E']:.5f} G={r['G']:.5f} wall={r['wall_s']}s fail/nan/oob={r['fail']}/{r['nan']}/{r['oob']}",
                flush=True,
            )

    a_sum = ANCHORS_RECL3["building_holdout_0704/minneapolis_h1"] + ANCHORS_RECL3["building_holdout_0710/phoenix_h2"]
    summary: dict[str, Any] = {}
    for vname in VARIANTS:
        rm = by_var[vname]["building_holdout_0704/minneapolis_h1"]
        rp = by_var[vname]["building_holdout_0710/phoenix_h2"]
        ws = rm["score"] + rp["score"]
        summary[vname] = {
            "minneapolis_h1": rm,
            "phoenix_h2": rp,
            "weighted_sum": float(ws),
            "weighted_pct_vs_recL3": round(100.0 * (ws - a_sum) / a_sum, 4),
        }

    denver_base = by_var["rec_L3_base"]["building_holdout_0704/denver_h2"]
    denver_sh = by_var["rec_L3_sh_exact"]["building_holdout_0704/denver_h2"]
    denver_pct = round(100.0 * (denver_sh["score"] - denver_base["score"]) / denver_base["score"], 4)

    out = {
        "total_wall_s": round(time.perf_counter() - t_all, 1),
        "parity_288_fairbanks": par,
        "anchors_recL3": ANCHORS_RECL3,
        "variants": summary,
        "real_holiday_denver_h2": {
            "rec_L3_base": denver_base,
            "rec_L3_sh_exact": denver_sh,
            "pct_vs_recL3_base": denver_pct,
        },
    }
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(out, indent=2))
    print(f"\nSaved {RESULTS_PATH} in {out['total_wall_s']}s\n", flush=True)

    print("--- PHASE 15 SUMMARY ---")
    for vname, s in summary.items():
        rm, rp = s["minneapolis_h1"], s["phoenix_h2"]
        print(
            f"  {vname:17s} | Minn={rm['score']:.5f} ({rm['pct_vs_recL3']:+.3f}%) | "
            f"Phx={rp['score']:.5f} ({rp['pct_vs_recL3']:+.3f}%) | "
            f"Weighted={s['weighted_pct_vs_recL3']:+.3f}% | wall={rm['wall_s']}s/{rp['wall_s']}s"
        )
    print(
        f"  [Real Holiday 0704/denver_h2 Thanksgiving Day5] rec_L3={denver_base['score']:.5f} vs "
        f"rec_L3_sh_exact={denver_sh['score']:.5f} ({denver_pct:+.3f}%)"
    )


if __name__ == "__main__":
    main()
