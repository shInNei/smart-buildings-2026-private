#!/usr/bin/env python3
"""Kaggle-faithful local evaluation harness for Smart Buildings 2026.

Mirrors the Kaggle inference gateway loop:
  - Fresh policy instance per scenario: Policy(building_meta_data, action_spec)
  - Loops until terminated or truncated (8,641 steps for a 30-day episode)
  - Captures exact RewardResponse from env.step() with zero duplicate simulator calls
  - Decomposes leaderboard score into:
        comfort_loss = |mean(w_p * p_t / w_sum)|   (0.6 * p_t, p_t <= 0)
        energy_loss  = |mean(-w_e * e_t / w_sum)|  (-0.2 * e_t, e_t >= 0)
        carbon_loss  = |mean(-w_c * c_t / w_sum)|  (-0.2 * c_t, c_t >= 0)
    plus policy latency (ms/step) and simulator wall time.
  - Verifies zero NaN/inf and zero out-of-bounds actions on every step.
  - Sets single-thread BLAS/OMP/Numba env vars inside all worker processes.
  - Supports --shuffle-metadata / --verify-shuffle-invariance.
  - Supports --shard k/N deterministic sharding for parallel runs.
  - Flushes progress logs and writes incremental per-scenario progress so
    nothing is lost on interruption.
"""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
_NUMBA_CACHE = PROJECT_ROOT / ".cache" / "numba"
_NUMBA_CACHE.mkdir(parents=True, exist_ok=True)

# Cap thread pools and enable persistent Numba disk cache BEFORE importing numpy/scipy/numba.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_var, "1")
os.environ.setdefault("NUMBA_CACHE_DIR", str(_NUMBA_CACHE))

import argparse
import concurrent.futures
import copy
import importlib
import json
import random
import sys
import time
from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from smart_buildings import evaluate
from smart_buildings.policies.rom_mpc import (
    RomMpcArrivals0Policy,
    RomMpcFinePrePolicy,
    RomMpcFixAirPolicy,
    RomMpcFixBandPolicy,
    RomMpcFixBiasPolicy,
    RomMpcFixGasPolicy,
    RomMpcFixRebuildPolicy,
    RomMpcHedge025Policy,
    RomMpcHedge050Policy,
    RomMpcRecBlend50Policy,
    RomMpcRecL2B3Policy,
    RomMpcRecL2Policy,
    RomMpcRecL3B3Policy,
    RomMpcRecL3Policy,
    RomMpcRecL4B1Policy,
    RomMpcRecL4B2Policy,
    RomMpcRecL5B1Policy,
    RomMpcTheta4Policy,
    RomMpcUnlockComboPolicy,
    RomMpcUnlockJitterPolicy,
    RomMpcUnlockOccPolicy,
    RomMpcV5CleanPolicy,
    RomMpcV6CleanPolicy,
)
from smart_buildings.policies.v1_hml import (
    ExpAftConfirmV2Policy,
    ExpArxBlendPolicy,
    ExpArxJumpPolicy,
    ExpCoastMarginPolicy,
    ExpCoastOnlyPolicy,
    ExpGeomPolicy,
    ExpOccV2Policy,
    ExpPrecoolMidPolicy,
    ExpPrecoolMpcPolicy,
    ExpPrecoolOffpeakPolicy,
    ExpPrestartAsymPolicy,
    ExpPrestartPolicy,
    ExpPrestartSlab65Policy,
    ExpPulsePolicy,
    ExpTzPolicy,
    ExpWaterIdlePolicy,
    V1AnalyticPolicy,
    V1BasePolicy,
    V1FullPolicy,
    V2ArxBlendPolicy,
    V2ComboPolicy,
    V2CoolFixPolicy,
    V2Slab55Policy,
    V2Slab65AsymPolicy,
    V2Slab65CoolPolicy,
)

KAGGLE_EPISODE_STEPS = 8641
FAST_EPISODE_STEPS = 2016
FAST_SCENARIOS = (
    "building_holdout_0704/minneapolis_h1",
    "building_holdout_0701/fairbanks_h1",
    "building_holdout_0710/phoenix_h2",
    "building_holdout_0704/denver_h2",
)
BASELINE_POLICIES = ("bang_bang", "fixed_setpoint", "pid", "pid_water")

EXTRA_POLICY_MAP: dict[str, type[Any]] = {
    "v1_base": V1BasePolicy,
    "v1_analytic": V1AnalyticPolicy,
    "v1_full": V1FullPolicy,
    "exp_tz": ExpTzPolicy,
    "exp_geom": ExpGeomPolicy,
    "exp_water_idle": ExpWaterIdlePolicy,
    "exp_prestart": ExpPrestartPolicy,
    "exp_coast_margin": ExpCoastMarginPolicy,
    "exp_pulse": ExpPulsePolicy,
    "exp_occ_v2": ExpOccV2Policy,
    "exp_prestart_asym": ExpPrestartAsymPolicy,
    "exp_prestart_slab65": ExpPrestartSlab65Policy,
    "exp_aft_confirm_v2": ExpAftConfirmV2Policy,
    "exp_coast_only": ExpCoastOnlyPolicy,
    "v2_slab55": V2Slab55Policy,
    "v2_slab65_asym": V2Slab65AsymPolicy,
    "v2_slab65_cool": V2Slab65CoolPolicy,
    "exp_arx_jump": ExpArxJumpPolicy,
    "v2_combo": V2ComboPolicy,
    "exp_precool_mid": ExpPrecoolMidPolicy,
    "exp_precool_offpeak": ExpPrecoolOffpeakPolicy,
    "exp_precool_mpc": ExpPrecoolMpcPolicy,
    "v2_cool_fix": V2CoolFixPolicy,
    "exp_arx_blend": ExpArxBlendPolicy,
    "v2_arx_blend": V2ArxBlendPolicy,
    "rom_mpc_v5_clean": RomMpcV5CleanPolicy,
    "rom_mpc_fix_rebuild": RomMpcFixRebuildPolicy,
    "rom_mpc_fix_bias": RomMpcFixBiasPolicy,
    "rom_mpc_fix_air": RomMpcFixAirPolicy,
    "rom_mpc_fix_band": RomMpcFixBandPolicy,
    "rom_mpc_fix_gas": RomMpcFixGasPolicy,
    "rom_mpc_v6_clean": RomMpcV6CleanPolicy,
    "rom_mpc_hedge_050": RomMpcHedge050Policy,
    "rom_mpc_hedge_025": RomMpcHedge025Policy,
    "rom_mpc_theta_4": RomMpcTheta4Policy,
    "rom_mpc_arrivals_0": RomMpcArrivals0Policy,
    "rom_mpc_rec_L2": RomMpcRecL2Policy,
    "rom_mpc_rec_L3": RomMpcRecL3Policy,
    "rom_mpc_rec_L2_b3": RomMpcRecL2B3Policy,
    "rom_mpc_rec_blend50": RomMpcRecBlend50Policy,
    "rom_mpc_rec_L4_b1": RomMpcRecL4B1Policy,
    "rom_mpc_rec_L5_b1": RomMpcRecL5B1Policy,
    "rom_mpc_rec_L3_b3": RomMpcRecL3B3Policy,
    "rom_mpc_rec_L4_b2": RomMpcRecL4B2Policy,
    "rom_mpc_unlock_occ": RomMpcUnlockOccPolicy,
    "rom_mpc_unlock_jitter": RomMpcUnlockJitterPolicy,
    "rom_mpc_fine_pre": RomMpcFinePrePolicy,
    "rom_mpc_unlock_combo": RomMpcUnlockComboPolicy,
}

SPLIT_DIRS: dict[str, Path] = {
    "train30": PROJECT_ROOT / "smart_buildings" / "training_scenarios",
    "holdout_gen": PROJECT_ROOT / "smart_buildings" / "eval_splits" / "holdout_gen",
    "stress_gen": PROJECT_ROOT / "smart_buildings" / "eval_splits" / "stress_gen",
}


def _init_worker() -> None:
    """Enforce single-threaded numeric libs and persistent Numba cache in workers."""
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ[var] = "1"
    os.environ.setdefault("NUMBA_CACHE_DIR", str(_NUMBA_CACHE))


def resolve_policy_class(spec: str) -> tuple[str, type[Any]]:
    """Resolve a built-in POLICY_MAP key, EXTRA_POLICY_MAP key, or 'module:ClassName'."""
    if spec in EXTRA_POLICY_MAP:
        return spec, EXTRA_POLICY_MAP[spec]
    if spec in evaluate.POLICY_MAP:
        return spec, evaluate.POLICY_MAP[spec]
    if ":" in spec:
        mod_name, cls_name = spec.split(":", 1)
        mod = importlib.import_module(mod_name)
        cls = getattr(mod, cls_name)
        key = getattr(cls, "name", cls_name)
        if callable(key):
            key = key()
        return str(key), cls
    valid = sorted(set(evaluate.POLICY_MAP) | set(EXTRA_POLICY_MAP))
    raise ValueError(f"Unknown policy '{spec}'. Expected one of {valid} or 'module.path:ClassName'.")


def parse_shard(shard_str: str) -> tuple[int, int]:
    parts = shard_str.strip().split("/")
    if len(parts) != 2:
        raise ValueError(f"Invalid --shard '{shard_str}'. Expected 'k/N' (e.g. '0/3').")
    k, n = int(parts[0]), int(parts[1])
    if n <= 0 or not (0 <= k < n):
        raise ValueError(f"Invalid --shard '{shard_str}': need 0 <= k < N and N > 0.")
    return k, n


def shuffle_dict_keys_recursive(obj: Any, rng: random.Random) -> Any:
    """Recursively shuffle dictionary insertion order while preserving list order."""
    if isinstance(obj, dict):
        keys = list(obj.keys())
        rng.shuffle(keys)
        return {k: shuffle_dict_keys_recursive(obj[k], rng) for k in keys}
    if isinstance(obj, np.ndarray):
        return obj.copy()
    if isinstance(obj, list):
        return [shuffle_dict_keys_recursive(v, rng) for v in obj]
    if isinstance(obj, tuple):
        return tuple(shuffle_dict_keys_recursive(v, rng) for v in obj)
    return copy.deepcopy(obj)


def describe_value(val: Any) -> str:
    if isinstance(val, np.ndarray):
        return f"ndarray(shape={val.shape}, dtype={val.dtype}, min={val.min():.4g}, max={val.max():.4g})"
    if isinstance(val, dict):
        sample_keys = list(val.keys())[:4]
        suffix = ", ..." if len(val) > 4 else ""
        return f"dict(len={len(val)}, keys=[{', '.join(repr(k) for k in sample_keys)}{suffix}])"
    if isinstance(val, list):
        sample = val[:4]
        suffix = ", ..." if len(val) > 4 else ""
        return f"list(len={len(val)}, sample={sample}{suffix})"
    if isinstance(val, tuple):
        return f"tuple(len={len(val)}, value={val})"
    return f"{type(val).__name__}({val!r})"


def print_schema_report(
    scenario_key: str,
    meta: Mapping[str, Any],
    action_spec: Mapping[str, Any],
    obs: np.ndarray,
) -> None:
    print(f"\n{'=' * 80}", flush=True)
    print(f"SCHEMA INSPECTION: {scenario_key}", flush=True)
    print(f"{'=' * 80}", flush=True)

    print("\n--- building_meta_data keys ---", flush=True)
    for k, v in meta.items():
        print(f"  {k:<36}: {describe_value(v)}", flush=True)

    print("\n--- action_spec ---", flush=True)
    for k, spec in action_spec.items():
        lo = getattr(spec, "low", getattr(spec, "minimum", None))
        hi = getattr(spec, "high", getattr(spec, "maximum", None))
        lo_s = float(np.min(lo)) if lo is not None else None
        hi_s = float(np.max(hi)) if hi is not None else None
        print(
            f"  {k:<20}: type={type(spec).__name__}, shape={spec.shape}, "
            f"dtype={spec.dtype}, min={lo_s}, max={hi_s}",
            flush=True,
        )

    print("\n--- obs ---", flush=True)
    print(
        f"  type={type(obs).__name__}, shape={obs.shape}, dtype={obs.dtype}, "
        f"min={float(obs.min()):.4f}, max={float(obs.max()):.4f}",
        flush=True,
    )
    print(f"{'=' * 80}\n", flush=True)


def run_episode(
    config_dir: Path,
    policy_key: str,
    policy_cls: type[Any],
    max_steps: int = KAGGLE_EPISODE_STEPS,
    shuffle_metadata: bool = False,
    shuffle_seed: int = 42,
    inspect_schema: bool = False,
) -> dict[str, Any]:
    """Run one scenario mimicking the Kaggle inference gateway loop."""
    gin_path = config_dir / "config.gin"
    if not gin_path.exists():
        raise FileNotFoundError(f"Missing config.gin in {config_dir}")

    scenario_key = f"{config_dir.parent.name}/{config_dir.name}"
    t_load0 = time.perf_counter()
    env = evaluate.load_hybrid_environment(gin_path)
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0

    # Spy on reward_function.compute_reward to capture the exact RewardResponse
    # computed inside env.step() with zero duplicate simulator calls.
    captured_rr: list[Any] = [None]
    orig_compute_reward = env.reward_function.compute_reward

    def _spy_compute_reward(reward_info):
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

    if shuffle_metadata:
        rng = random.Random(shuffle_seed)
        meta = shuffle_dict_keys_recursive(meta, rng)

    if inspect_schema:
        print_schema_report(scenario_key, meta, action_spec, obs)

    t_init0 = time.perf_counter()
    policy = evaluate.initialize_policy(policy_cls, meta, action_spec)
    policy_init_ms = (time.perf_counter() - t_init0) * 1000.0
    load_s = time.perf_counter() - t_load0

    reward_fn = env.reward_function
    w_p = float(reward_fn.productivity_weight)
    w_e = float(reward_fn.energy_cost_weight)
    w_c = float(reward_fn.carbon_emission_weight)
    w_sum = w_p + w_e + w_c

    total_reward = 0.0
    sum_comfort_term = 0.0  # signed: w_p * p_t / w_sum (<= 0)
    sum_energy_term = 0.0   # signed: -w_e * e_t / w_sum (<= 0)
    sum_carbon_term = 0.0   # signed: -w_c * c_t / w_sum (<= 0)
    sum_elec_cost = 0.0
    sum_gas_cost = 0.0
    sum_carbon_kg = 0.0
    occupied_steps = 0
    comfort_viol_steps = 0
    nan_inf_actions = 0
    oob_actions = 0

    policy_time_s = 0.0
    env_time_s = 0.0
    n_steps = 0
    terminated = False
    truncated = False

    t_loop0 = time.perf_counter()
    try:
        for _ in range(max_steps):
            tp0 = time.perf_counter()
            raw_action = evaluate.get_policy_action(policy, obs)
            policy_time_s += time.perf_counter() - tp0

            action = evaluate.validate_action(raw_action, action_spec)
            ca = action["continuous_action"]
            da = action["discrete_action"]
            if not (np.all(np.isfinite(ca)) and np.all(np.isfinite(da))):
                nan_inf_actions += 1
            if bool(np.any(ca < c_low - 1e-6) or np.any(ca > c_high + 1e-6) or np.any(da < d_low) or np.any(da > d_high)):
                oob_actions += 1

            te0 = time.perf_counter()
            obs, reward, terminated, truncated, _ = env.step(action)
            env_time_s += time.perf_counter() - te0

            rr = captured_rr[0]
            r_val = float(reward)
            total_reward += r_val

            p_term = (w_p * float(rr.normalized_productivity_regret)) / w_sum
            e_term = (-w_e * float(rr.normalized_energy_cost)) / w_sum
            c_term = (-w_c * float(rr.normalized_carbon_emission)) / w_sum

            sum_comfort_term += p_term
            sum_energy_term += e_term
            sum_carbon_term += c_term
            sum_elec_cost += float(rr.electricity_energy_cost)
            sum_gas_cost += float(rr.natural_gas_energy_cost)
            sum_carbon_kg += float(rr.carbon_emitted)
            if float(rr.total_occupancy) > 0.0:
                occupied_steps += 1
                if float(rr.normalized_productivity_regret) < -1e-9:
                    comfort_viol_steps += 1

            n_steps += 1
            if terminated or truncated:
                break
    finally:
        if hasattr(policy, "close"):
            try:
                policy.close()
            except Exception:
                pass

    loop_wall_s = time.perf_counter() - t_loop0
    mean_reward = total_reward / max(n_steps, 1)
    score = abs(mean_reward)
    comfort_loss = abs(sum_comfort_term / max(n_steps, 1))
    energy_loss = abs(sum_energy_term / max(n_steps, 1))
    carbon_loss = abs(sum_carbon_term / max(n_steps, 1))
    decomp_err = abs((sum_comfort_term + sum_energy_term + sum_carbon_term) - total_reward)
    est_8641_wall_s = load_s + (loop_wall_s / max(n_steps, 1)) * KAGGLE_EPISODE_STEPS

    return {
        "scenario": scenario_key,
        "policy": policy_key,
        "steps": n_steps,
        "terminated": bool(terminated),
        "truncated": bool(truncated),
        "num_ahus": len(meta["ahu_zone_assignments"]),
        "num_zones": len(meta["zone_temp_indices"]),
        "obs_dim": int(obs.shape[0]),
        "discrete_dim": int(meta["n_discrete_action"]),
        "continuous_dim": int(meta["n_continuous_action"]),
        "shuffle_metadata": bool(shuffle_metadata),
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


def _write_json_atomic(
    save_path: Path,
    split: str,
    scenarios_dir: Path,
    max_steps: int,
    shuffle_metadata: bool,
    shard: str | None,
    results: list[dict[str, Any]],
    wall_clock_total_s: float,
    preset: str | None = None,
) -> None:
    save_path.parent.mkdir(parents=True, exist_ok=True)
    baseline_returns: dict[str, dict[str, float]] = defaultdict(dict)
    for r in results:
        baseline_returns[r["scenario"]][r["policy"]] = r["total_reward"]
    payload = {
        "preset": preset,
        "split": split,
        "scenarios_dir": str(scenarios_dir),
        "max_steps": max_steps,
        "shuffle_metadata": shuffle_metadata,
        "shard": shard,
        "wall_clock_total_s": wall_clock_total_s,
        "results": sorted(results, key=lambda r: (r["scenario"], r["policy"])),
        "baseline_returns": dict(baseline_returns),
    }
    tmp_path = save_path.with_suffix(save_path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp_path.replace(save_path)


def print_summary_table(results: list[dict[str, Any]]) -> None:
    by_policy: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in results:
        by_policy[r["policy"]].append(r)

    header = (
        f"{'scenario':<36} {'policy':<12} {'steps':>5} {'score':>8} "
        f"{'comfort':>8} {'energy':>8} {'carbon':>8} "
        f"{'pol_ms':>7} {'env_ms':>7} {'est8641':>8}"
    )
    print("\n" + header, flush=True)
    print("-" * len(header), flush=True)
    for r in sorted(results, key=lambda x: (x["policy"], x["scenario"])):
        print(
            f"{r['scenario']:<36} {r['policy']:<12} {r['steps']:>5} "
            f"{r['score']:>8.5f} {r['comfort_loss']:>8.5f} "
            f"{r['energy_loss']:>8.5f} {r['carbon_loss']:>8.5f} "
            f"{r['policy_ms_per_step']:>7.3f} {r['env_ms_per_step']:>7.2f} "
            f"{r['est_8641_wall_s']:>7.1f}s",
            flush=True,
        )

    print("\n=== AGGREGATE BY POLICY (lower is better) ===", flush=True)
    agg_hdr = (
        f"{'policy':<14} {'n':>3} {'score':>9} {'comfort':>9} {'energy':>9} "
        f"{'carbon':>9} {'pol_ms':>8} {'env_ms':>8} {'est_30ep_h':>10}"
    )
    print(agg_hdr, flush=True)
    print("-" * len(agg_hdr), flush=True)
    for pol, rows in sorted(by_policy.items(), key=lambda kv: np.mean([x["score"] for x in kv[1]])):
        mean_score = float(np.mean([x["score"] for x in rows]))
        mean_c = float(np.mean([x["comfort_loss"] for x in rows]))
        mean_e = float(np.mean([x["energy_loss"] for x in rows]))
        mean_g = float(np.mean([x["carbon_loss"] for x in rows]))
        mean_pms = float(np.mean([x["policy_ms_per_step"] for x in rows]))
        mean_ems = float(np.mean([x["env_ms_per_step"] for x in rows]))
        est_30_h = (float(np.mean([x["est_8641_wall_s"] for x in rows])) * 30.0) / 3600.0
        print(
            f"{pol:<14} {len(rows):>3} {mean_score:>9.5f} {mean_c:>9.5f} "
            f"{mean_e:>9.5f} {mean_g:>9.5f} {mean_pms:>8.3f} {mean_ems:>8.2f} "
            f"{est_30_h:>9.2f}h",
            flush=True,
        )


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--split", choices=sorted(SPLIT_DIRS), default="train30")
    ap.add_argument(
        "--fast",
        action="store_true",
        help="Fast dev preset: 4 high-leverage holdout_gen scenarios x 2,016 steps (7 days), default --workers 4.",
    )
    ap.add_argument("--scenarios-dir", type=Path, default=None)
    ap.add_argument("--buildings", nargs="*", default=None)
    ap.add_argument("--weathers", nargs="*", default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument(
        "--shard",
        type=str,
        default=None,
        help="Deterministic shard 'k/N' (0 <= k < N), e.g. '--shard 0/3'.",
    )
    ap.add_argument(
        "--policies",
        nargs="+",
        default=["pid_water"],
        help="Policy keys (POLICY_MAP / v1_* / exp_*) or 'module:ClassName'.",
    )
    ap.add_argument("--all-baselines", action="store_true")
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--shuffle-metadata", action="store_true")
    ap.add_argument("--verify-shuffle-invariance", action="store_true")
    ap.add_argument("--verify-determinism", action="store_true")
    ap.add_argument("--shuffle-seed", type=int, default=12345)
    ap.add_argument("--inspect-schema", action="store_true")
    ap.add_argument("--save-json", type=Path, default=None)
    ap.add_argument("--workers", type=int, default=None)
    return ap


def _run_job(job: tuple[str, str, int, bool, int, bool, bool]) -> dict[str, Any]:
    _init_worker()
    config_dir_str, policy_spec, max_steps, shuffle_metadata, shuffle_seed, verify_shuffle, verify_det = job
    pol_key, pol_cls = resolve_policy_class(policy_spec)
    cdir = Path(config_dir_str)
    res = run_episode(
        config_dir=cdir,
        policy_key=pol_key,
        policy_cls=pol_cls,
        max_steps=max_steps,
        shuffle_metadata=shuffle_metadata,
        shuffle_seed=shuffle_seed,
        inspect_schema=False,
    )
    if verify_shuffle:
        res_shuf = run_episode(
            config_dir=cdir,
            policy_key=pol_key,
            policy_cls=pol_cls,
            max_steps=max_steps,
            shuffle_metadata=True,
            shuffle_seed=shuffle_seed,
            inspect_schema=False,
        )
        res["shuffle_diff"] = abs(res["total_reward"] - res_shuf["total_reward"])
        res["shuffle_pass"] = res["shuffle_diff"] == 0.0
    if verify_det:
        res_det = run_episode(
            config_dir=cdir,
            policy_key=pol_key,
            policy_cls=pol_cls,
            max_steps=max_steps,
            shuffle_metadata=shuffle_metadata,
            shuffle_seed=shuffle_seed,
            inspect_schema=False,
        )
        res["det_diff"] = abs(res["total_reward"] - res_det["total_reward"])
        res["det_pass"] = res["det_diff"] == 0.0
    return res


def main(argv: Sequence[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    args = build_arg_parser().parse_args(argv)
    preset: str | None = None
    if args.fast:
        preset = "fast_7d_4scen"
        args.split = "holdout_gen"
        if args.steps is None:
            args.steps = FAST_EPISODE_STEPS
        if args.workers is None:
            args.workers = 4
    else:
        if args.steps is None:
            args.steps = KAGGLE_EPISODE_STEPS
        if args.workers is None:
            args.workers = 1

    scenarios_dir = args.scenarios_dir or SPLIT_DIRS[args.split]
    config_dirs = evaluate.resolve_config_dirs(
        scenarios_dir=scenarios_dir,
        buildings=args.buildings,
        weathers=args.weathers,
        generate_scenarios=False,
    )
    if args.fast:
        fast_set = set(FAST_SCENARIOS)
        config_dirs = [c for c in config_dirs if f"{c.parent.name}/{c.name}" in fast_set]
    # Canonical deterministic ordering before sharding/limiting
    config_dirs = sorted(config_dirs, key=lambda p: (p.parent.name, p.name))

    if args.shard is not None:
        shard_k, shard_n = parse_shard(args.shard)
        config_dirs = [c for i, c in enumerate(config_dirs) if i % shard_n == shard_k]

    if args.limit is not None:
        config_dirs = config_dirs[: args.limit]
    if not config_dirs:
        print(f"No scenarios matched under {scenarios_dir}", flush=True)
        return 1

    policy_specs = list(BASELINE_POLICIES) if args.all_baselines else list(args.policies)
    resolved_policies = [resolve_policy_class(s) for s in policy_specs]

    print(
        f"Harness: {len(config_dirs)} scenario(s) from {scenarios_dir}, "
        f"policies={[k for k, _ in resolved_policies]}, max_steps={args.steps}, "
        f"shuffle_metadata={args.shuffle_metadata}, shard={args.shard}, workers={args.workers}",
        flush=True,
    )

    all_results: list[dict[str, Any]] = []
    schema_printed = False
    t_run0 = time.perf_counter()

    def _log_and_checkpoint(res: dict[str, Any]) -> None:
        print(
            f"  done [{len(all_results)}/{len(config_dirs) * len(policy_specs)}] "
            f"{res['scenario']} [{res['policy']}] steps={res['steps']} "
            f"(term={res['terminated']}) score={res['score']:.5f} "
            f"[C={res['comfort_loss']:.5f}, E={res['energy_loss']:.5f}, G={res['carbon_loss']:.5f}] "
            f"pol={res['policy_ms_per_step']:.3f}ms env={res['env_ms_per_step']:.2f}ms "
            f"nan={res['nan_inf_actions']} oob={res['oob_actions']} "
            f"wall={res['total_wall_s']:.1f}s (est8641={res['est_8641_wall_s']:.1f}s)",
            flush=True,
        )
        if "shuffle_diff" in res:
            status = "PASS" if res["shuffle_pass"] else "FAIL"
            print(f"    shuffle-invariance [{status}]: |diff|={res['shuffle_diff']:.2e}", flush=True)
        if "det_diff" in res:
            status = "PASS" if res["det_pass"] else "FAIL"
            print(f"    determinism        [{status}]: |diff|={res['det_diff']:.2e}", flush=True)
        if args.save_json is not None:
            _write_json_atomic(
                args.save_json,
                args.split,
                scenarios_dir,
                args.steps,
                args.shuffle_metadata,
                args.shard,
                all_results,
                time.perf_counter() - t_run0,
                preset=preset,
            )

    if args.workers > 1 and not args.inspect_schema:
        jobs = [
            (
                str(cdir),
                spec,
                args.steps,
                args.shuffle_metadata,
                args.shuffle_seed,
                args.verify_shuffle_invariance,
                args.verify_determinism,
            )
            for cdir in config_dirs
            for spec in policy_specs
        ]
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=args.workers, initializer=_init_worker
        ) as pool:
            futures = [pool.submit(_run_job, j) for j in jobs]
            for fut in concurrent.futures.as_completed(futures):
                res = fut.result()
                all_results.append(res)
                _log_and_checkpoint(res)
    else:
        for cdir in config_dirs:
            for pol_key, pol_cls in resolved_policies:
                res = run_episode(
                    config_dir=cdir,
                    policy_key=pol_key,
                    policy_cls=pol_cls,
                    max_steps=args.steps,
                    shuffle_metadata=args.shuffle_metadata,
                    shuffle_seed=args.shuffle_seed,
                    inspect_schema=args.inspect_schema and not schema_printed,
                )
                schema_printed = schema_printed or args.inspect_schema
                if args.verify_shuffle_invariance:
                    res_shuf = run_episode(
                        config_dir=cdir,
                        policy_key=pol_key,
                        policy_cls=pol_cls,
                        max_steps=args.steps,
                        shuffle_metadata=True,
                        shuffle_seed=args.shuffle_seed,
                        inspect_schema=False,
                    )
                    res["shuffle_diff"] = abs(res["total_reward"] - res_shuf["total_reward"])
                    res["shuffle_pass"] = res["shuffle_diff"] == 0.0
                if args.verify_determinism:
                    res_det = run_episode(
                        config_dir=cdir,
                        policy_key=pol_key,
                        policy_cls=pol_cls,
                        max_steps=args.steps,
                        shuffle_metadata=args.shuffle_metadata,
                        shuffle_seed=args.shuffle_seed,
                        inspect_schema=False,
                    )
                    res["det_diff"] = abs(res["total_reward"] - res_det["total_reward"])
                    res["det_pass"] = res["det_diff"] == 0.0
                all_results.append(res)
                _log_and_checkpoint(res)

    wall_total_s = time.perf_counter() - t_run0
    print_summary_table(all_results)
    print(f"\nTotal wall-clock time: {wall_total_s:.1f}s ({wall_total_s / 60.0:.2f} min)", flush=True)

    if args.save_json is not None:
        _write_json_atomic(
            args.save_json,
            args.split,
            scenarios_dir,
            args.steps,
            args.shuffle_metadata,
            args.shard,
            all_results,
            wall_total_s,
            preset=preset,
        )
        print(f"Saved results to {args.save_json}", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
