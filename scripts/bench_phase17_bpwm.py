#!/usr/bin/env python3
"""Phase 17 (exp-pwm-batch):
  - Smoke tests (288 steps): fairbanks_h1 v5_clean parity (expect 0.008109) + phoenix_h2 bpwm cycling check
  - 7-day (2,016-step) closed-loop benchmark (workers=3):
      * Fresh rec_L3 anchors for 0710/singapore_h2 & 0705/atlanta_h2 (reusing phoenix_h2=0.021536, denver_h2=0.006880)
      * 3 Batch-PWM variants (bpwm_c_b04, bpwm_c_b08, bpwm_c_b14) x 4 scenarios (phoenix_h2, singapore_h2, atlanta_h2, denver_h2)
      * Conditional follow-up on minneapolis_h1, singapore_h1, phoenix_h1 if best variant <= -0.50% on 3 cooling scenarios & denver_h2 <= +0.05%.

Strictly clean and stateless across episodes (Memory.enabled=False, MatCache.enabled=False).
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
RESULTS_PATH = PROJECT_ROOT / "results" / "phase17_bpwm.json"

BASE_RECL3 = {"recourse": True, "rec_lag": 3.0, "rec_beta": 1.0, "rec_blend": 0.0}

KNOWN_ANCHORS = {
    "building_holdout_0710/phoenix_h2": 0.021536,
    "building_holdout_0704/denver_h2": 0.006880,
    "building_holdout_0704/minneapolis_h1": 0.037620,
}

VARIANTS: dict[str, dict[str, Any]] = {
    "bpwm_c_b04": {**BASE_RECL3, "bpwm": True, "bpwm_cool_only": True, "bpwm_band": 0.4, "bpwm_fm_lo": 0.60, "bpwm_fm_cap": 0.632},
    "bpwm_c_b08": {**BASE_RECL3, "bpwm": True, "bpwm_cool_only": True, "bpwm_band": 0.8, "bpwm_fm_lo": 0.62, "bpwm_fm_cap": 0.632},
    "bpwm_c_b14": {**BASE_RECL3, "bpwm": True, "bpwm_cool_only": True, "bpwm_band": 1.4, "bpwm_fm_lo": 0.62, "bpwm_fm_cap": 0.632},
}


def _run_one(task: tuple[str, str, dict[str, Any], int, bool]) -> dict[str, Any]:
    vname, sc, cfg, steps, trace_cycles = task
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
    ahu_on_cnt = 0
    fm_on_vals: list[float] = []
    # Track ON/OFF transitions on AHU 0 for cycling verification
    ahu0_on_hist: list[int] = []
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
            if trace_cycles:
                ahu0_on_hist.append(int(on[0]))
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

    sup = int(getattr(core.main.E, "bpwm_suppressed", 0)) if core.main and getattr(core.main, "E", None) else 0
    pulsed = int(getattr(core.main.E, "bpwm_pulsed", 0)) if core.main and getattr(core.main, "E", None) else 0
    ahu_off_pct = 100.0 * sup / max(ahu_on_cnt + sup, 1)

    transitions = 0
    if trace_cycles and len(ahu0_on_hist) > 1:
        transitions = int(sum(1 for i in range(1, len(ahu0_on_hist)) if ahu0_on_hist[i] != ahu0_on_hist[i - 1]))

    score = (c_sum + e_sum + g_sum) / n_run
    return {
        "variant": vname,
        "scenario": sc,
        "steps": n_run,
        "score": float(score),
        "C": float(c_sum / n_run),
        "E": float(e_sum / n_run),
        "G": float(g_sum / n_run),
        "ahu_on_steps": int(ahu_on_cnt),
        "bpwm_suppressed": sup,
        "bpwm_pulsed": pulsed,
        "ahu_off_pct": round(ahu_off_pct, 2),
        "mean_Fm_ON": round(float(np.mean(fm_on_vals)), 3) if fm_on_vals else 0.0,
        "ahu0_transitions": transitions,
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

    # Step 2 Smoke Tests: 288-step parity + Phoenix cycling verification
    print("=== SMOKE TESTS (288 steps, workers=2) ===", flush=True)
    smoke_tasks = [
        ("v5_clean_parity", "building_holdout_0701/fairbanks_h1", {}, 288, False),
        ("bpwm_c_b08_smoke", "building_holdout_0710/phoenix_h2", VARIANTS["bpwm_c_b08"], 288, True),
    ]
    with concurrent.futures.ProcessPoolExecutor(max_workers=2) as ex:
        s_res = list(ex.map(_run_one, smoke_tasks))
    par, phx_sm = s_res[0], s_res[1]
    print(f"  [PARITY] fairbanks_h1: score={par['score']:.6f} (expect 0.008109) fail/nan/oob={par['fail']}/{par['nan']}/{par['oob']} ({par['wall_s']}s)", flush=True)
    print(
        f"  [CYCLE]  phoenix_h2 bpwm_c_b08: score={phx_sm['score']:.6f} C={phx_sm['C']:.6f} | "
        f"OFF%={phx_sm['ahu_off_pct']:.1f}% sup={phx_sm['bpwm_suppressed']} pulsed={phx_sm['bpwm_pulsed']} "
        f"Fm_ON={phx_sm['mean_Fm_ON']:.3f} ahu0_trans={phx_sm['ahu0_transitions']} fail/nan/oob={phx_sm['fail']}/{phx_sm['nan']}/{phx_sm['oob']} ({phx_sm['wall_s']}s)",
        flush=True,
    )
    assert abs(par["score"] - 0.008109) < 1e-5, f"Parity broken: {par['score']}"
    assert phx_sm["fail"] == 0 and phx_sm["nan"] == 0 and phx_sm["oob"] == 0

    # Step 3: 7-day closed-loop benchmark (workers=3)
    cool_scs = (
        "building_holdout_0710/phoenix_h2",
        "building_holdout_0710/singapore_h2",
        "building_holdout_0705/atlanta_h2",
    )
    all_4_scs = cool_scs + ("building_holdout_0704/denver_h2",)

    tasks: list[tuple[str, str, dict[str, Any], int, bool]] = []
    # Fresh 7-day rec_L3 anchors for singapore_h2 and atlanta_h2
    for sc in ("building_holdout_0710/singapore_h2", "building_holdout_0705/atlanta_h2"):
        tasks.append(("rec_L3_anchor", sc, BASE_RECL3, args.steps, False))
    for sc in all_4_scs:
        for vname, cfg in VARIANTS.items():
            tasks.append((vname, sc, cfg, args.steps, False))

    print(f"\n=== STEP 3: 7-DAY BENCHMARK ({len(tasks)} runs x {args.steps} steps, workers={args.workers}) ===", flush=True)
    by_var: dict[str, dict[str, Any]] = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(_run_one, t): (t[0], t[1]) for t in tasks}
        for fut in concurrent.futures.as_completed(futs):
            vname, sc = futs[fut]
            r = fut.result()
            by_var.setdefault(vname, {})[sc] = r
            print(
                f"  DONE {vname:14s} | {sc:36s}: score={r['score']:.5f} C={r['C']:.5f} E={r['E']:.5f} G={r['G']:.5f} | "
                f"OFF%={r['ahu_off_pct']:4.1f}% Fm_ON={r['mean_Fm_ON']:.3f} wall={r['wall_s']}s fail/nan/oob={r['fail']}/{r['nan']}/{r['oob']}",
                flush=True,
            )

    anchors = dict(KNOWN_ANCHORS)
    for sc in ("building_holdout_0710/singapore_h2", "building_holdout_0705/atlanta_h2"):
        anchors[sc] = by_var["rec_L3_anchor"][sc]["score"]

    cool_anchor_sum = sum(anchors[s] for s in cool_scs)
    all4_anchor_sum = sum(anchors[s] for s in all_4_scs)

    summary: dict[str, Any] = {}
    best_var = None
    best_cool_pct = 1e9
    for vname in VARIANTS:
        per_sc = {}
        for sc in all_4_scs:
            r = by_var[vname][sc]
            r["pct_vs_recL3"] = round(100.0 * (r["score"] - anchors[sc]) / anchors[sc], 4)
            per_sc[sc] = r
        cool_sum = sum(per_sc[s]["score"] for s in cool_scs)
        all4_sum = sum(per_sc[s]["score"] for s in all_4_scs)
        cool_pct = round(100.0 * (cool_sum - cool_anchor_sum) / cool_anchor_sum, 4)
        all4_w_pct = round(100.0 * (all4_sum - all4_anchor_sum) / all4_anchor_sum, 4)
        all4_u_pct = round(float(np.mean([per_sc[s]["pct_vs_recL3"] for s in all_4_scs])), 4)
        summary[vname] = {
            "per_scenario": per_sc,
            "cool3_weighted_pct": cool_pct,
            "all4_weighted_pct": all4_w_pct,
            "all4_unweighted_pct": all4_u_pct,
        }
        den_pct = per_sc["building_holdout_0704/denver_h2"]["pct_vs_recL3"]
        if cool_pct < best_cool_pct and den_pct <= 0.05:
            best_cool_pct = cool_pct
            best_var = vname

    # Conditional follow-up expansion if best_var <= -0.50% on 3 cooling scenarios & denver_h2 <= +0.05%
    followup: dict[str, Any] | None = None
    if best_var is not None and best_cool_pct <= -0.50:
        print(f"\n=== FOLLOW-UP EXPANSION: {best_var} hit {best_cool_pct:+.3f}% on 3-cooling! Running Minn/Sing1/Phx1 ===", flush=True)
        fu_tasks = [
            (best_var, "building_holdout_0704/minneapolis_h1", VARIANTS[best_var], args.steps, False),
            ("rec_L3_anchor", "building_holdout_0704/singapore_h1", BASE_RECL3, args.steps, False),
            (best_var, "building_holdout_0704/singapore_h1", VARIANTS[best_var], args.steps, False),
            ("rec_L3_anchor", "building_holdout_0705/phoenix_h1", BASE_RECL3, args.steps, False),
            (best_var, "building_holdout_0705/phoenix_h1", VARIANTS[best_var], args.steps, False),
        ]
        followup = {"variant": best_var, "runs": {}}
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = {ex.submit(_run_one, t): (t[0], t[1]) for t in fu_tasks}
            for fut in concurrent.futures.as_completed(futs):
                vn, sc = futs[fut]
                r = fut.result()
                followup["runs"].setdefault(sc, {})[vn] = r
                print(
                    f"  FU   {vn:14s} | {sc:36s}: score={r['score']:.5f} C={r['C']:.5f} OFF%={r['ahu_off_pct']:4.1f}% Fm_ON={r['mean_Fm_ON']:.3f} ({r['wall_s']}s)",
                    flush=True,
                )

    out = {
        "total_wall_s": round(time.perf_counter() - t_all, 1),
        "smoke": {"fairbanks_parity": par, "phoenix_cycling": phx_sm},
        "anchors": anchors,
        "variants": summary,
        "followup": followup,
    }
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(out, indent=2))
    print(f"\nSaved {RESULTS_PATH} in {out['total_wall_s']}s\n", flush=True)

    print("--- PHASE 17 SUMMARY ---")
    for vname, s in summary.items():
        ps = s["per_scenario"]
        print(
            f"  {vname:11s} | Phx2={ps['building_holdout_0710/phoenix_h2']['pct_vs_recL3']:+.3f}% "
            f"Sing2={ps['building_holdout_0710/singapore_h2']['pct_vs_recL3']:+.3f}% "
            f"Atl2={ps['building_holdout_0705/atlanta_h2']['pct_vs_recL3']:+.3f}% "
            f"Den2={ps['building_holdout_0704/denver_h2']['pct_vs_recL3']:+.3f}% | "
            f"Cool3_wtd={s['cool3_weighted_pct']:+.3f}% All4_wtd={s['all4_weighted_pct']:+.3f}% All4_unw={s['all4_unweighted_pct']:+.3f}%"
        )


if __name__ == "__main__":
    main()
