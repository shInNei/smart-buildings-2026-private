#!/usr/bin/env python3
"""Phase 3A Warm-Station Pre-Cooling Benchmark (2,016 steps x 4 scenarios).

Runs v2_slab65_cool + 3 isolated chiller pre-cooling variants across:
  - building_holdout_0710/phoenix_h2    (hot arid, 10C diurnal OAT swing)
  - building_holdout_0705/phoenix_h1    (hot arid, 13C diurnal OAT swing)
  - building_holdout_0704/singapore_h1  (#1 non-Phoenix cooling, 7.4% of holdout, tropical)
  - building_holdout_0704/denver_h2     (cold/heating control check)

Reports total score, C/E/G, off-peak/mid-peak/on-peak elec shares, mean (T - comfort_lo)
at 12:00 and 15:00, peak P_fan & P_chill (kW), and pol_ms / env_ms, and saves harness-compatible
JSONs to results/warm_<policy>.json for scripts/compare.py.

Usage:
    python scripts/eval_precool.py --policies v2_slab65_cool exp_precool_mid exp_precool_offpeak exp_precool_mpc --workers 3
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

from smart_buildings import evaluate
from smart_buildings.policies.v1_hml import (
    DT_SEC,
    ExpPrecoolMidPolicy,
    ExpPrecoolMpcPolicy,
    ExpPrecoolOffpeakPolicy,
    V2Slab65CoolPolicy,
)

HOLDOUT_DIR = PROJECT_ROOT / "smart_buildings" / "eval_splits" / "holdout_gen"
WARM_SCENARIOS = (
    "building_holdout_0710/phoenix_h2",
    "building_holdout_0705/phoenix_h1",
    "building_holdout_0704/singapore_h1",
    "building_holdout_0704/denver_h2",
)
POLICY_MAP = {
    "v2_slab65_cool": V2Slab65CoolPolicy,
    "exp_precool_mid": ExpPrecoolMidPolicy,
    "exp_precool_offpeak": ExpPrecoolOffpeakPolicy,
    "exp_precool_mpc": ExpPrecoolMpcPolicy,
}


def _init_worker() -> None:
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ[var] = "1"
    os.environ.setdefault("NUMBA_CACHE_DIR", str(_NUMBA_CACHE))


def _tou_bucket(hr: float, is_wd: bool) -> str:
    if not is_wd:
        return "off_peak"
    h = int(hr) % 24
    if h < 6 or h >= 19:
        return "off_peak"
    if h < 12:
        return "mid_peak"
    return "on_peak"


def eval_one(task: tuple[str, str, int]) -> dict[str, Any]:
    sc, pol_name, steps = task
    _init_worker()
    t0 = time.perf_counter()
    cdir = HOLDOUT_DIR / sc
    env = evaluate.load_hybrid_environment(cdir / "config.gin")
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0

    cap: list[Any] = [None, None]
    orig_cr = env.reward_function.compute_reward

    def _spy(ri):
        rr = orig_cr(ri)
        cap[0], cap[1] = ri, rr
        return rr

    env.reward_function.compute_reward = _spy

    obs, _ = env.reset()
    meta = evaluate.create_building_meta_data(env, cdir)
    spec = env.action_spec()
    policy = POLICY_MAP[pol_name](meta, spec)

    w_p = float(env.reward_function.productivity_weight)
    w_e = float(env.reward_function.energy_cost_weight)
    w_c = float(env.reward_function.carbon_emission_weight)
    w_sum = w_p + w_e + w_c

    c_sum = 0.0
    e_sum = 0.0
    g_sum = 0.0
    tou_elec = {"off_peak": 0.0, "mid_peak": 0.0, "on_peak": 0.0}
    t_minus_lo_12: list[float] = []
    t_minus_lo_15: list[float] = []
    peak_p_fan_kw = 0.0
    peak_p_chill_kw = 0.0
    pol_s = 0.0
    env_s = 0.0
    nan_cnt = 0
    oob_cnt = 0

    for _ in range(steps):
        hr, dow = policy._hour_day(obs)
        is_wd = dow < 5
        t_obs = obs[policy.z_temp_obs].astype(np.float64) * policy.zt_std + policy.zt_mean
        if is_wd and abs(hr - 12.0) < 0.05:
            t_minus_lo_12.append(float(np.mean(t_obs - policy.comfort_lo)))
        if is_wd and abs(hr - 15.0) < 0.05:
            t_minus_lo_15.append(float(np.mean(t_obs - policy.comfort_lo)))

        tp0 = time.perf_counter()
        raw_act = policy.get_action(obs)
        pol_s += time.perf_counter() - tp0
        ca = np.asarray(raw_act["continuous_action"], dtype=np.float64)
        if not np.all(np.isfinite(ca)):
            nan_cnt += 1
        if np.any(ca < -1.0001) or np.any(ca > 1.0001):
            oob_cnt += 1
        act = evaluate.validate_action(raw_act, spec)

        te0 = time.perf_counter()
        obs, _, term, trunc, _ = env.step(act)
        env_s += time.perf_counter() - te0
        ri, rr = cap

        c_sum += (w_p * max(-float(rr.normalized_productivity_regret), 0.0)) / w_sum
        e_sum += (w_e * max(float(rr.normalized_energy_cost), 0.0)) / w_sum
        g_sum += (w_c * max(float(rr.normalized_carbon_emission), 0.0)) / w_sum

        p_fan_w = sum(abs(float(a.blower_electrical_energy_rate)) for a in ri.air_handler_reward_infos.values())
        p_chill_w = sum(abs(float(a.air_conditioning_electrical_energy_rate)) for a in ri.air_handler_reward_infos.values())
        p_pump_w = sum(abs(float(b.pump_electrical_energy_rate)) for b in ri.boiler_reward_infos.values())
        peak_p_fan_kw = max(peak_p_fan_kw, p_fan_w / 1000.0)
        peak_p_chill_kw = max(peak_p_chill_kw, p_chill_w / 1000.0)
        tou_elec[_tou_bucket(hr, is_wd)] += (p_fan_w + p_chill_w + p_pump_w) * DT_SEC / 3.6e6

        if term or trunc:
            break

    n = max(steps, 1)
    c_m, e_m, g_m = c_sum / n, e_sum / n, g_sum / n
    tot_elec = max(sum(tou_elec.values()), 1e-9)
    return {
        "scenario": sc,
        "policy": pol_name,
        "steps": steps,
        "score": c_m + e_m + g_m,
        "comfort_loss": c_m,
        "energy_loss": e_m,
        "carbon_loss": g_m,
        "nan_inf_actions": nan_cnt,
        "oob_actions": oob_cnt,
        "policy_ms_per_step": 1000.0 * pol_s / n,
        "env_ms_per_step": 1000.0 * env_s / n,
        "wall_s": time.perf_counter() - t0,
        "tou_elec_kwh": tou_elec,
        "tou_elec_share": {k: v / tot_elec for k, v in tou_elec.items()},
        "mean_t_minus_lo_12h": float(np.mean(t_minus_lo_12)) if t_minus_lo_12 else None,
        "mean_t_minus_lo_15h": float(np.mean(t_minus_lo_15)) if t_minus_lo_15 else None,
        "peak_p_fan_kw": peak_p_fan_kw,
        "peak_p_chill_kw": peak_p_chill_kw,
    }


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--policies", nargs="+", default=["v2_slab65_cool", "exp_precool_mid", "exp_precool_offpeak", "exp_precool_mpc"])
    ap.add_argument("--steps", type=int, default=2016)
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()

    t0 = time.perf_counter()
    for pol in args.policies:
        print(f"\nRunning warm benchmark [{pol}] on {len(WARM_SCENARIOS)} scenarios x {args.steps} steps (workers={args.workers})...", flush=True)
        tasks = [(sc, pol, args.steps) for sc in WARM_SCENARIOS]
        rows: list[dict[str, Any]] = []
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker) as pool:
            futs = {pool.submit(eval_one, t): t for t in tasks}
            for fut in concurrent.futures.as_completed(futs):
                r = fut.result()
                rows.append(r)
                ts = r["tou_elec_share"]
                print(
                    f"  done {r['scenario']:<36} score={r['score']:.5f} [C={r['comfort_loss']:.5f}, E={r['energy_loss']:.5f}, G={r['carbon_loss']:.5f}] "
                    f"| elec off/mid/pk={100*ts['off_peak']:.0f}/{100*ts['mid_peak']:.0f}/{100*ts['on_peak']:.0f}% "
                    f"| T-lo@12/15={r['mean_t_minus_lo_12h']:.2f}/{r['mean_t_minus_lo_15h']:.2f}K "
                    f"| pkFan/Chl={r['peak_p_fan_kw']:.1f}/{r['peak_p_chill_kw']:.1f}kW "
                    f"| pol={r['policy_ms_per_step']:.2f}ms env={r['env_ms_per_step']:.0f}ms",
                    flush=True,
                )
        rows.sort(key=lambda x: WARM_SCENARIOS.index(x["scenario"]))
        out_path = PROJECT_ROOT / "results" / f"warm_{pol}.json"
        out_path.write_text(
            json.dumps({"split": "holdout_gen_warm", "max_steps": args.steps, "results": rows}, indent=2),
            encoding="utf-8",
        )
        mean_s = float(np.mean([r["score"] for r in rows]))
        print(f"  => [{pol}] mean_score={mean_s:.5f} (saved {out_path})", flush=True)

    print(f"\nWarm benchmark complete in {(time.perf_counter()-t0)/60:.2f} min.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
