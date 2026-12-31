#!/usr/bin/env python3
"""Phase 23 Step 3: Closed-Loop 7-Day Benchmark (9 runs = 3 waves x 3 workers) + Conditional Wave 4.

Tests on top of rec_L3 (recourse=True, rec_lag=3.0, rec_beta=1.0, rec_blend=0.0):
  Wave 1 (Axis D blocks):    blk_med (Minn, Phx), blk_fine (Minn)
  Wave 2 (Axis C departure): dep_hazard_c (Phx), dep_hazard_a (Phx, Minn)
  Wave 3 (Axis C + confirm): dep_hazard_b (Phx, Minn), blk_fine (Phx) [or hol_we_fix on Denver if blk_med regressed]

Strictly stateless: Memory.enabled=False, MatCache.enabled=False, Budget reset per scenario.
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
import sys
import time
import numpy as np

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
_LAYERS = PROJECT_ROOT / "smart_buildings" / "policies" / "rom_mpc" / "layers"
if str(_LAYERS) not in sys.path:
    sys.path.insert(0, str(_LAYERS))

from smart_buildings import evaluate
from smart_buildings.policies.rom_mpc.layers.guard import Budget, Guarded
from smart_buildings.policies.rom_mpc.layers.memory import Memory, MatCache

N_STEPS = 2016
BASE_CFG = dict(recourse=True, rec_lag=3.0, rec_beta=1.0, rec_blend=0.0)


def _run_one(task: tuple[str, str, dict]) -> dict:
    sc_id, name, overrides = task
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

    cfg = {**BASE_CFG, **overrides}
    g = Guarded(md, env.action_spec(), cfg=cfg)

    rf = env.reward_function
    orig_cr = rf.compute_reward
    last_rr = [None]
    def _wrap_cr(ri, _orig=orig_cr):
        res = _orig(ri)
        last_rr[0] = res
        return res
    rf.compute_reward = _wrap_cr

    C_arr = np.zeros(N_STEPS, dtype=float)
    E_arr = np.zeros(N_STEPS, dtype=float)
    G_arr = np.zeros(N_STEPS, dtype=float)
    hr_arr = np.zeros(N_STEPS, dtype=float)
    pol_ms_list = []
    n_nan = 0
    n_oob = 0

    for k in range(N_STEPS):
        tp0 = time.perf_counter()
        act = g.get_action(obs)
        dt_ms = (time.perf_counter() - tp0) * 1000.0
        if k >= 300 and dt_ms < 500.0:
            pol_ms_list.append(dt_ms)

        ca = np.asarray(act["continuous_action"], dtype=float)
        if not np.isfinite(ca).all():
            n_nan += 1
        if (ca < -1.0001).any() or (ca > 1.0001).any():
            n_oob += 1

        obs, _, term, trunc, _ = env.step(act)
        rr = last_rr[0]
        w_sum = rr.productivity_weight + rr.energy_cost_weight + rr.carbon_emission_weight
        C_arr[k] = abs(rr.normalized_productivity_regret * rr.productivity_weight / w_sum)
        E_arr[k] = abs(rr.normalized_energy_cost * rr.energy_cost_weight / w_sum)
        G_arr[k] = abs(rr.normalized_carbon_emission * rr.carbon_emission_weight / w_sum)
        hr_arr[k] = float(g.main.hour[k]) if g.main is not None and g.main.hour is not None else 0.0
        if term or trunc:
            break

    env.close()
    wall_s = time.perf_counter() - t0_wall
    tot_arr = C_arr + E_arr + G_arr
    m_aft = (hr_arr >= 13.0) & (hr_arr < 19.0)
    aft_tot = float(tot_arr[m_aft].sum() / N_STEPS)
    steady_ms = float(np.mean(pol_ms_list)) if pol_ms_list else 0.0
    # Project 30 episodes (259,200 steps) + 30 * 180s ID/init
    proj_30ep_h = (steady_ms * 259200.0 / 1000.0 + 30.0 * 180.0) / 3600.0
    used_tot = max(sum(Budget.used), 1)
    cap_hit_pct = 100.0 * sum(Budget.used[1:]) / used_tot

    return dict(
        sc_id=sc_id,
        name=name,
        overrides=overrides,
        score=float(tot_arr.mean()),
        C=float(C_arr.mean()),
        E=float(E_arr.mean()),
        G=float(G_arr.mean()),
        aft_13_19=aft_tot,
        steady_ms=steady_ms,
        proj_30ep_h=proj_30ep_h,
        budget_cap_hit_pct=cap_hit_pct,
        fail=int(g.fail),
        nan=int(n_nan),
        oob=int(n_oob),
        wall_s=float(wall_s),
    )


def main():
    p22_path = PROJECT_ROOT / "results" / "phase22_oracle_decomp.json"
    if p22_path.exists():
        p22 = json.loads(p22_path.read_text(encoding="utf-8"))
    else:
        import subprocess
        raw = subprocess.check_output(
            ["git", "show", "exp-oracle-decomp:results/phase22_oracle_decomp.json"],
            cwd=str(PROJECT_ROOT),
        )
        p22 = json.loads(raw.decode("utf-8"))
    anchors = {}
    for sc in ("building_holdout_0704/minneapolis_h1", "building_holdout_0710/phoenix_h2", "building_holdout_0704/denver_h2"):
        r = p22[f"{sc}__rec_L3"]
        anchors[sc] = dict(score=r["score"], C=r["C"], E=r["E"], G=r["G"], aft_13_19=r["buckets"]["13-19"]["tot"])

    results = {}
    t_all = time.perf_counter()

    # Wave 1 — Axis D blocks
    wave1 = [
        ("building_holdout_0704/minneapolis_h1", "blk_med", {"blk_mode": "med"}),
        ("building_holdout_0710/phoenix_h2", "blk_med", {"blk_mode": "med"}),
        ("building_holdout_0704/minneapolis_h1", "blk_fine", {"blk_mode": "fine"}),
    ]
    print("\n>>> Wave 1 (Axis D blocks)...", flush=True)
    with concurrent.futures.ProcessPoolExecutor(max_workers=3) as ex:
        for r in ex.map(_run_one, wave1):
            key = f"{r['sc_id']}__{r['name']}"
            results[key] = r
            a = anchors[r["sc_id"]]
            pct = 100.0 * (r["score"] - a["score"]) / a["score"]
            print(f"  DONE {r['name']:14s} | {r['sc_id']:38s} | {r['score']:.6f} ({pct:+7.3f}%) | "
                  f"C={r['C']:.5f} steady={r['steady_ms']:.1f}ms proj30={r['proj_30ep_h']:.2f}h cap={r['budget_cap_hit_pct']:.1f}% | {r['wall_s']:.1f}s", flush=True)

    # Wave 2 — Axis C afternoon departure
    wave2 = [
        ("building_holdout_0710/phoenix_h2", "dep_hazard_c", {"dep_rec": "hazard_c"}),
        ("building_holdout_0710/phoenix_h2", "dep_hazard_a", {"dep_rec": "hazard_a"}),
        ("building_holdout_0704/minneapolis_h1", "dep_hazard_a", {"dep_rec": "hazard_a"}),
    ]
    print("\n>>> Wave 2 (Axis C departure)...", flush=True)
    with concurrent.futures.ProcessPoolExecutor(max_workers=3) as ex:
        for r in ex.map(_run_one, wave2):
            key = f"{r['sc_id']}__{r['name']}"
            results[key] = r
            a = anchors[r["sc_id"]]
            pct = 100.0 * (r["score"] - a["score"]) / a["score"]
            print(f"  DONE {r['name']:14s} | {r['sc_id']:38s} | {r['score']:.6f} ({pct:+7.3f}%) | "
                  f"C={r['C']:.5f} steady={r['steady_ms']:.1f}ms proj30={r['proj_30ep_h']:.2f}h cap={r['budget_cap_hit_pct']:.1f}% | {r['wall_s']:.1f}s", flush=True)

    # Wave 3 — Axis C hazard_b + blk_fine on Phx (or hol_we_fix on Denver if blk_med regressed on Minn)
    blk_med_minn = results["building_holdout_0704/minneapolis_h1__blk_med"]["score"]
    if blk_med_minn > anchors["building_holdout_0704/minneapolis_h1"]["score"]:
        slot9 = ("building_holdout_0704/denver_h2", "hol_we_fix", {"hol_we_fix": True})
    else:
        slot9 = ("building_holdout_0710/phoenix_h2", "blk_fine", {"blk_mode": "fine"})
    wave3 = [
        ("building_holdout_0710/phoenix_h2", "dep_hazard_b", {"dep_rec": "hazard_b"}),
        ("building_holdout_0704/minneapolis_h1", "dep_hazard_b", {"dep_rec": "hazard_b"}),
        slot9,
    ]
    print("\n>>> Wave 3 (Axis C hazard_b + slot 9)...", flush=True)
    with concurrent.futures.ProcessPoolExecutor(max_workers=3) as ex:
        for r in ex.map(_run_one, wave3):
            key = f"{r['sc_id']}__{r['name']}"
            results[key] = r
            a = anchors[r["sc_id"]]
            pct = 100.0 * (r["score"] - a["score"]) / a["score"]
            print(f"  DONE {r['name']:14s} | {r['sc_id']:38s} | {r['score']:.6f} ({pct:+7.3f}%) | "
                  f"C={r['C']:.5f} steady={r['steady_ms']:.1f}ms proj30={r['proj_30ep_h']:.2f}h cap={r['budget_cap_hit_pct']:.1f}% | {r['wall_s']:.1f}s", flush=True)

    # Print master table
    print("\n" + "=" * 124)
    print("PHASE 23 MASTER TABLE (7 DAYS = 2,016 STEPS, vs Phase 22 rec_L3 full-precision anchors)")
    print("=" * 124)
    print(f"{'Variant':14s} | {'Scenario':38s} | {'Score':>8s} | {'% vs r3':>8s} | {'C':>7s} {'E':>7s} {'G':>7s} | {'13-19 d%':>8s} | {'ms':>5s} | {'30ep':>5s} | {'cap%':>4s} | {'f/n/o':>5s}")
    print("-" * 124)
    for k, r in results.items():
        a = anchors[r["sc_id"]]
        pct = 100.0 * (r["score"] - a["score"]) / a["score"]
        aft_pct = 100.0 * (r["aft_13_19"] - a["aft_13_19"]) / a["score"]
        fno = f"{r['fail']}/{r['nan']}/{r['oob']}"
        print(
            f"{r['name']:14s} | {r['sc_id']:38s} | {r['score']:8.6f} | {pct:+7.3f}% | "
            f"{r['C']:7.5f} {r['E']:7.5f} {r['G']:7.5f} | {aft_pct:+7.3f}% | "
            f"{r['steady_ms']:5.1f} | {r['proj_30ep_h']:4.2f}h | {r['budget_cap_hit_pct']:4.1f} | {fno:>5s}"
        )

    # Check Conditional Wave 4 gate: weighted Minn+Phx <= -0.15% AND proj_30ep_h <= 6.5h
    minn_a = anchors["building_holdout_0704/minneapolis_h1"]["score"]
    phx_a = anchors["building_holdout_0710/phoenix_h2"]["score"]
    wtd_base = minn_a + phx_a
    best_blk = None
    best_blk_pct = 0.0
    for bname in ("blk_med", "blk_fine"):
        km = f"building_holdout_0704/minneapolis_h1__{bname}"
        kp = f"building_holdout_0710/phoenix_h2__{bname}"
        if km in results and kp in results:
            rm, rp = results[km], results[kp]
            wpct = 100.0 * (rm["score"] + rp["score"] - wtd_base) / wtd_base
            if wpct < best_blk_pct and max(rm["proj_30ep_h"], rp["proj_30ep_h"]) <= 6.5:
                best_blk, best_blk_pct = bname, wpct
    best_dep = None
    best_dep_pct = 0.0
    for dname in ("dep_hazard_a", "dep_hazard_b"):
        km = f"building_holdout_0704/minneapolis_h1__{dname}"
        kp = f"building_holdout_0710/phoenix_h2__{dname}"
        if km in results and kp in results:
            rm, rp = results[km], results[kp]
            wpct = 100.0 * (rm["score"] + rp["score"] - wtd_base) / wtd_base
            if wpct < best_dep_pct and max(rm["proj_30ep_h"], rp["proj_30ep_h"]) <= 6.5:
                best_dep, best_dep_pct = dname, wpct

    print(f"\nWeighted Minn+Phx summary: best_blk={best_blk} ({best_blk_pct:+.3f}%), best_dep={best_dep} ({best_dep_pct:+.3f}%)")
    if min(best_blk_pct, best_dep_pct) <= -0.15:
        combo_ov = {}
        if best_blk:
            combo_ov["blk_mode"] = best_blk.replace("blk_", "")
        if best_dep:
            combo_ov["dep_rec"] = best_dep.replace("dep_", "")
        print(f"\n>>> GATE PASSED! Running Conditional Wave 4 guard scenarios with {combo_ov}...", flush=True)
        wave4 = [
            ("building_holdout_0704/denver_h2", "combo_w4", combo_ov),
            ("building_holdout_0710/singapore_h2", "combo_w4", combo_ov),
            ("building_holdout_0701/fairbanks_h1", "combo_w4", combo_ov),
        ]
        with concurrent.futures.ProcessPoolExecutor(max_workers=3) as ex:
            for r in ex.map(_run_one, wave4):
                key = f"{r['sc_id']}__{r['name']}"
                results[key] = r
                print(f"  DONE {r['name']:14s} | {r['sc_id']:38s} | {r['score']:.6f} | "
                      f"C={r['C']:.5f} steady={r['steady_ms']:.1f}ms proj30={r['proj_30ep_h']:.2f}h cap={r['budget_cap_hit_pct']:.1f}% | {r['wall_s']:.1f}s", flush=True)
    else:
        print("\n>>> Conditional Wave 4 SKIPPED (no single lever reached <= -0.15% weighted across Minn+Phx with proj_30ep_h <= 6.5h).")

    out_p = PROJECT_ROOT / "results" / "phase23_blocks_and_departure.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(dict(anchors=anchors, results=results), indent=2), encoding="utf-8")
    print(f"\nSaved {out_p} | Total wall time: {time.perf_counter() - t_all:.1f}s")


if __name__ == "__main__":
    main()
