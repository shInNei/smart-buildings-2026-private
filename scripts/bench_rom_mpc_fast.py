#!/usr/bin/env python3
"""Parallel 7-day benchmark + read-only diagnostics for rom_mpc variants.

Runs scenarios in parallel workers with isolated Budget state per scenario,
saves harness-compatible JSON to results/, and prints per-scenario diagnostics
(core.fail, F.rebuilt, F.rebuilt_at, len(F.idlog), F.err, steady_pol_ms,
max_abs_bias, Budget.used, and offline Filter.nh accuracy).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
_NUMBA_CACHE = ROOT / ".cache" / "numba"
_NUMBA_CACHE.mkdir(parents=True, exist_ok=True)
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_v] = "1"
os.environ["NUMBA_CACHE_DIR"] = str(_NUMBA_CACHE)

import numpy as np

FAST_SCENARIOS = (
    "building_holdout_0701/fairbanks_h1",
    "building_holdout_0704/denver_h2",
    "building_holdout_0704/minneapolis_h1",
    "building_holdout_0710/phoenix_h2",
)
SINGAPORE_SCENARIOS = (
    "building_holdout_0704/singapore_h1",
    "building_holdout_0710/singapore_h2",
)
FAST6_SCENARIOS = FAST_SCENARIOS + SINGAPORE_SCENARIOS
KAGGLE_EPISODE_STEPS = 8641


def _init_worker() -> None:
    os.chdir(ROOT)
    for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ[_v] = "1"
    os.environ["NUMBA_CACHE_DIR"] = str(_NUMBA_CACHE)


def _reset_budget() -> None:
    from smart_buildings.policies.rom_mpc import Budget, Memory

    Budget.start = time.time()
    Budget.steps = 0
    Budget.rung = 0
    Budget.used = [0] * 6
    Budget.last = None
    Budget.planned = 0
    Budget.sums = [[0.0, 0] for _ in range(3)]
    Budget.here = [[0.0, 0] for _ in range(3)]
    assert Memory.enabled is False
    assert len(Memory.book) == 0


def _run_one(scenario: str, policy_name: str, max_steps: int) -> tuple[dict[str, Any], dict[str, Any]]:
    os.chdir(ROOT)
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    if str(ROOT / "scripts") not in sys.path:
        sys.path.insert(0, str(ROOT / "scripts"))

    import harness
    from smart_buildings import evaluate
    from smart_buildings.policies.rom_mpc import Budget, Memory

    _reset_budget()
    pol_key, pol_cls = harness.resolve_policy_class(policy_name)
    config_dir = ROOT / "smart_buildings" / "eval_splits" / "holdout_gen" / scenario
    gin_path = config_dir / "config.gin"

    t_load0 = time.perf_counter()
    env = evaluate.load_hybrid_environment(gin_path)
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0

    captured_rr: list[Any] = [None]
    captured_ri: list[Any] = [None]
    orig_compute_reward = env.reward_function.compute_reward

    def _spy_compute_reward(reward_info):
        captured_ri[0] = reward_info
        rr = orig_compute_reward(reward_info)
        captured_rr[0] = rr
        return rr

    env.reward_function.compute_reward = _spy_compute_reward

    obs, _ = env.reset()
    meta = evaluate.create_building_meta_data(env, config_dir)
    action_spec = env.action_spec()

    c_low = np.asarray(action_spec["continuous_action"].low, dtype=np.float32)
    c_high = np.asarray(action_spec["continuous_action"].high, dtype=np.float32)
    d_low = np.asarray(action_spec["discrete_action"].low, dtype=np.int32)
    d_high = np.asarray(action_spec["discrete_action"].high, dtype=np.int32)

    t_init0 = time.perf_counter()
    policy = pol_cls(meta, action_spec)
    policy_init_ms = (time.perf_counter() - t_init0) * 1000.0
    load_s = time.perf_counter() - t_load0

    ctrl = policy.core.main
    hvac = env.building.simulator._hvac
    vav_to_zones = [list(hvac.get_zones_for_vav(z)) for z in ctrl.zones]

    reward_fn = env.reward_function
    w_p = float(reward_fn.productivity_weight)
    w_e = float(reward_fn.energy_cost_weight)
    w_c = float(reward_fn.carbon_emission_weight)
    w_sum = w_p + w_e + w_c

    total_reward = 0.0
    sum_comfort_term = 0.0
    sum_energy_term = 0.0
    sum_carbon_term = 0.0
    sum_elec_cost = 0.0
    sum_gas_cost = 0.0
    sum_carbon_kg = 0.0
    occupied_steps = 0
    comfort_viol_steps = 0
    nan_inf_actions = 0
    oob_actions = 0
    policy_time_s = 0.0
    steady_pol_s = 0.0
    steady_steps = 0
    env_time_s = 0.0
    f_errs: list[float] = []
    max_abs_bias = 0.0
    ri_nv: list[np.ndarray] = []

    terminated = False
    truncated = False
    n_steps = 0
    t_loop0 = time.perf_counter()

    for step in range(max_steps):
        t0 = time.perf_counter()
        action = policy.get_action(obs)
        dt_pol = time.perf_counter() - t0
        policy_time_s += dt_pol
        if step >= 300:
            steady_pol_s += dt_pol
            steady_steps += 1
        if policy.core.main is not None:
            if len(policy.core.main.F.T) >= 3:
                f_errs.append(float(policy.core.main.F.err))
            bmax = float(np.max(np.abs(policy.core.main.bias)))
            if bmax > max_abs_bias:
                max_abs_bias = bmax

        c_act = np.asarray(action["continuous_action"], dtype=np.float32)
        d_act = np.asarray(action["discrete_action"], dtype=np.int32)
        if not (np.all(np.isfinite(c_act)) and np.all(np.isfinite(d_act))):
            nan_inf_actions += 1
        if (
            np.any(c_act < c_low - 1e-5)
            or np.any(c_act > c_high + 1e-5)
            or np.any(d_act < d_low)
            or np.any(d_act > d_high)
        ):
            oob_actions += 1

        captured_rr[0] = None
        captured_ri[0] = None
        t1 = time.perf_counter()
        obs, reward, terminated, truncated, _ = env.step(action)
        env_time_s += time.perf_counter() - t1

        rr = captured_rr[0]
        ri = captured_ri[0]
        total_reward += float(reward)
        sum_comfort_term += (w_p * float(rr.normalized_productivity_regret)) / w_sum
        sum_energy_term += (-w_e * float(rr.normalized_energy_cost)) / w_sum
        sum_carbon_term += (-w_c * float(rr.normalized_carbon_emission)) / w_sum
        sum_elec_cost += float(rr.electricity_energy_cost)
        sum_gas_cost += float(rr.natural_gas_energy_cost)
        sum_carbon_kg += float(rr.carbon_emitted)
        if float(rr.total_occupancy) > 0.0:
            occupied_steps += 1
        if float(rr.normalized_productivity_regret) < 0.0:
            comfort_viol_steps += 1

        zris = ri.zone_reward_infos
        nv = np.array(
            [sum(float(zris[zn].average_occupancy) for zn in zlist if zn in zris) for zlist in vav_to_zones],
            dtype=float,
        )
        ri_nv.append(nv)

        n_steps += 1
        if terminated or truncated:
            break

    loop_wall_s = time.perf_counter() - t_loop0
    mean_reward = total_reward / max(n_steps, 1)
    score = abs(mean_reward)
    comfort_loss = abs(sum_comfort_term / max(n_steps, 1))
    energy_loss = abs(sum_energy_term / max(n_steps, 1))
    carbon_loss = abs(sum_carbon_term / max(n_steps, 1))
    decomp_err = abs((sum_comfort_term + sum_energy_term + sum_carbon_term) - total_reward)
    est_8641_wall_s = load_s + (loop_wall_s / max(n_steps, 1)) * KAGGLE_EPISODE_STEPS

    ctrl_end = policy.core.main
    nh_arr = np.asarray(ctrl_end.F.nh, dtype=float) if ctrl_end is not None else np.zeros((0, len(vav_to_zones)))
    cnt_arr = np.asarray(ctrl_end.F.cnt, dtype=float) if ctrl_end is not None else np.zeros((0,))
    n_cmp = min(len(nh_arr) - 1, len(ri_nv))
    exact_rate = float("nan")
    occ_exact_rate = float("nan")
    false_empty_rate = float("nan")
    cnt_align_err = float("nan")
    if n_cmp > 0:
        nh_sub = nh_arr[1 : 1 + n_cmp]
        nv_sub = np.asarray(ri_nv[:n_cmp], dtype=float)
        cnt_sub = cnt_arr[1 : 1 + n_cmp]
        cnt_align_err = float(np.max(np.abs(nv_sub.sum(axis=1) - cnt_sub)))
        exact_rate = float(np.mean(np.round(nh_sub) == np.round(nv_sub)))
        occ_steps_mask = nv_sub.sum(axis=1) > 0
        if occ_steps_mask.any():
            occ_exact_rate = float(np.mean(np.round(nh_sub[occ_steps_mask]) == np.round(nv_sub[occ_steps_mask])))
        pos_mask = nv_sub > 0.5
        if pos_mask.any():
            false_empty_rate = float(np.mean(nh_sub[pos_mask] < 0.5))

    harness_row = {
        "scenario": scenario,
        "policy": pol_key,
        "steps": n_steps,
        "terminated": bool(terminated),
        "truncated": bool(truncated),
        "num_ahus": len(meta["ahu_zone_assignments"]),
        "num_zones": len(meta["zone_temp_indices"]),
        "obs_dim": int(obs.shape[0]),
        "discrete_dim": int(meta["n_discrete_action"]),
        "continuous_dim": int(meta["n_continuous_action"]),
        "shuffle_metadata": False,
        "nan_inf_actions": int(nan_inf_actions),
        "oob_actions": int(oob_actions),
        "total_reward": total_reward,
        "mean_reward": mean_reward,
        "score": score,
        "comfort_term": sum_comfort_term / max(n_steps, 1),
        "energy_term": sum_energy_term / max(n_steps, 1),
        "carbon_term": sum_carbon_term / max(n_steps, 1),
        "comfort_loss": comfort_loss,
        "energy_loss": energy_loss,
        "carbon_loss": carbon_loss,
        "decomp_err": decomp_err,
        "elec_cost_usd": sum_elec_cost,
        "gas_cost_usd": sum_gas_cost,
        "carbon_kg": sum_carbon_kg,
        "occupied_steps": occupied_steps,
        "comfort_viol_steps": comfort_viol_steps,
        "policy_init_ms": policy_init_ms,
        "policy_ms_per_step": (policy_time_s / max(n_steps, 1)) * 1000.0,
        "env_ms_per_step": (env_time_s / max(n_steps, 1)) * 1000.0,
        "load_s": load_s,
        "loop_wall_s": loop_wall_s,
        "total_wall_s": load_s + loop_wall_s,
        "est_8641_wall_s": est_8641_wall_s,
    }

    diag_row = {
        "scenario": scenario,
        "core_fail": int(policy.core.fail),
        "core_err": policy.core.err,
        "F_rebuilt": int(ctrl_end.F.rebuilt) if ctrl_end is not None else -1,
        "F_rebuilt_at": list(getattr(ctrl_end.F, "rebuilt_at", [])) if ctrl_end is not None else [],
        "len_idlog": len(ctrl_end.F.idlog) if ctrl_end is not None else -1,
        "final_F_err": float(ctrl_end.F.err) if ctrl_end is not None else float("nan"),
        "mean_F_err": float(np.mean(f_errs)) if f_errs else float("nan"),
        "max_abs_bias": max_abs_bias,
        "L_z_stats": (
            [round(float(x), 2) for x in (np.min(ctrl_end.last_L_lo), np.median(ctrl_end.last_L_lo), np.percentile(ctrl_end.last_L_lo, 90), np.max(ctrl_end.last_L_lo))]
            if (ctrl_end is not None and getattr(ctrl_end, "last_L_lo", None) is not None)
            else None
        ),
        "steady_pol_ms": (steady_pol_s / max(steady_steps, 1)) * 1000.0,
        "Budget_used": list(Budget.used),
        "Memory_enabled": bool(Memory.enabled),
        "Memory_used": int(Memory.used),
        "Memory_book_len": len(Memory.book),
        "occ_cnt_align_max_err": cnt_align_err,
        "occ_exact_all": exact_rate,
        "occ_exact_occupied_steps": occ_exact_rate,
        "occ_false_empty_rate": false_empty_rate,
        "idlog_summary": [(int(n), round(float(e), 6)) for n, e, _ in ctrl_end.F.idlog] if ctrl_end is not None else [],
    }
    print(
        f"[DONE] {pol_key} | {scenario}: score={score:.5f} (C={comfort_loss:.5f} E={energy_loss:.5f} G={carbon_loss:.5f}) "
        f"pol={harness_row['policy_ms_per_step']:.1f}ms steady={diag_row['steady_pol_ms']:.1f}ms "
        f"fail={diag_row['core_fail']} reb={diag_row['F_rebuilt']}{diag_row['F_rebuilt_at']} "
        f"F_err={diag_row['final_F_err']:.5f} bias={max_abs_bias:.4f} wall={harness_row['total_wall_s']:.0f}s",
        flush=True,
    )
    return harness_row, diag_row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", default="rom_mpc_v5_clean")
    ap.add_argument("--preset", choices=("fast", "singapore", "fast6"), default="fast")
    ap.add_argument("--steps", type=int, default=2016)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    scenarios = FAST_SCENARIOS if args.preset == "fast" else SINGAPORE_SCENARIOS if args.preset == "singapore" else FAST6_SCENARIOS
    out_path = Path(args.out) if args.out else (ROOT / "results" / f"{args.preset}_{args.policy}.json")

    t0 = time.perf_counter()
    results = []
    diags = []
    n_workers = min(args.workers, len(scenarios))
    with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_worker) as ex:
        futs = {ex.submit(_run_one, sc, args.policy, args.steps): sc for sc in scenarios}
        for fut in as_completed(futs):
            hrow, drow = fut.result()
            results.append(hrow)
            diags.append(drow)

    results.sort(key=lambda r: r["scenario"])
    diags.sort(key=lambda r: r["scenario"])
    wall = time.perf_counter() - t0

    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "preset": f"{args.preset}_{args.steps}",
        "split": "holdout_gen",
        "scenarios_dir": str(ROOT / "smart_buildings" / "eval_splits" / "holdout_gen"),
        "max_steps": args.steps,
        "shuffle_metadata": False,
        "shard": None,
        "wall_clock_total_s": wall,
        "budget_reset_per_scenario": True,
        "results": results,
        "diagnostics": diags,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved {out_path} in {wall:.1f}s", flush=True)


if __name__ == "__main__":
    main()
