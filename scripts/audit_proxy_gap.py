#!/usr/bin/env python3
"""Phase 14 (exp-proxy-audit):
  - Parity check (288-step 0701/fairbanks_h1 with rec_jensen=False, st_mpc=False -> expect 0.008109)
  - Step 1: Read-only Proxy-vs-True Cost & Horizon Audit on 7-day rec_L3 (minneapolis_h1 & phoenix_h2)
  - Step 2: Closed-loop 7-day micro-checks (st_k3_s1_lag_nohol & rec_L3_jensen on minneapolis_h1 & phoenix_h2)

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
RESULTS_PATH = PROJECT_ROOT / "results" / "phase14_proxy_audit.json"

ANCHORS_RECL3 = {
    "building_holdout_0704/minneapolis_h1": 0.037620,
    "building_holdout_0710/phoenix_h2": 0.021536,
}

VARIANTS_STEP2: dict[str, dict[str, Any]] = {
    "st_k3_s1_lag_nohol": {
        "st_mpc": True,
        "st_k": 3,
        "st_shared": 1,
        "st_hol": False,
        "st_keep_lag": True,
        "recourse": True,
        "rec_lag": 3.0,
        "rec_beta": 1.0,
        "rec_blend": 0.0,
    },
    "rec_L3_jensen": {
        "st_mpc": False,
        "recourse": True,
        "rec_lag": 3.0,
        "rec_beta": 1.0,
        "rec_blend": 0.0,
        "rec_jensen": True,
    },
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


def _eval_proxy_step_cost(q_z: np.ndarray, T_z: np.ndarray, toa: float, wE: float, wG: float, f0: float, Z: np.ndarray, na: int) -> tuple[float, float, float, float]:
    """Evaluate planner.py's exact 1-step proxy equipment cost (total, gas, chill, fan) for zone heat vector q_z."""
    from smart_buildings.policies.rom_mpc.layers.planner import COP, FAN, RA, SAT, equip, floor, flow

    o = np.argsort(Z, kind="stable")
    ptr = np.concatenate([[0], np.cumsum(np.bincount(Z, minlength=na))]).astype(np.int64)
    qo = np.ascontiguousarray(q_z[o], dtype=np.float64)
    To = np.ascontiguousarray(T_z[o], dtype=np.float64)
    nz = len(qo)
    Fw = np.empty(nz, dtype=np.float64)
    passive = np.zeros(nz, dtype=np.bool_)
    value = np.zeros(nz, dtype=np.float64)

    gas_cost = chill_cost = fan_cost = 0.0
    for a in range(na):
        p, e = int(ptr[a]), int(ptr[a + 1])
        qa = qo[p:e]
        Ta = To[p:e]
        Tr = float(Ta.mean())
        rec, si = equip(qa, Ta, float(toa), float(wE), float(wG), float(f0), -1, Fw[p:e], Tr, passive[p:e], value[p:e])
        sat = float(SAT[si])
        mix = rec * Tr + (1.0 - rec) * toa
        ts = min(mix, sat)
        Fm = 0.0
        for z in range(len(qa)):
            Fw[p + z] = flow(qa[z], Ta[z], ts)[0]
            if Fw[p + z] > Fm:
                Fm = Fw[p + z]
        least = floor(Fm, f0)
        air = 0.0
        gas_w = 0.0
        for z in range(len(qa)):
            fz = max(Fw[p + z], least)
            air += fz
            if qa[z] >= 0.0 or Ta[z] - ts >= 0.5:
                gas_w += max(qa[z] + fz * RA * (Ta[z] - ts), 0.0)
        P = max(200.0, 500.0 * Fm * Fm)
        fan_cost += wE * air * P / FAN * (2.0 - rec)
        chill_cost += wE * air * RA / COP * max(mix - ts, 0.0)
        gas_cost += wG * gas_w
    return gas_cost + chill_cost + fan_cost, gas_cost, chill_cost, fan_cost


def _eval_dispatch_energy_cost(q_target: np.ndarray, T_z: np.ndarray, toa: float, wat: float, wE: float, wG: float, M: Any) -> float:
    """Evaluate dispatch.py's true 1-step plant energy+carbon cost to deliver q_target (using dispatch() grid search)."""
    from smart_buildings.policies.rom_mpc.layers.dispatch import COP, FAN, RA, dispatch

    nz, na, Z = M.nz, M.na, M.zahu
    c = np.ascontiguousarray
    # Set tight tracking around q_target with ka=1e-4, mu=0, no comfort walls so dispatch chooses cheapest plant setting for q_target
    Tf = T_z.copy()
    lo = np.full(nz, -1e9, dtype=np.float64)
    hi = np.full(nz, 1e9, dtype=np.float64)
    w = np.zeros(nz, dtype=np.float64)
    mu = np.zeros(nz, dtype=np.float64)
    ka = np.full(nz, 1e-6, dtype=np.float64)
    site = (float(toa), float(toa), float(wE), float(wG), float(wat))
    on = np.zeros(na, bool)
    sat = np.full(na, 298.0)
    pr = np.full(na, 200.0)
    rec = np.full(na, 0.7)
    G, R, Q, K = np.zeros((4, nz))
    dispatch((c(Tf), M.own, lo, hi, w, mu, c(q_target), ka), site, c(T_z), M.members, M.ptr, on, sat, pr, rec, G, R, Q, K)

    tot = 0.0
    for h in range(na):
        if not on[h]:
            continue
        zm = Z == h
        air = float(G[zm].sum())
        if air <= 1e-9:
            continue
        Tr = float((G[zm] * T_z[zm]).sum() / air)
        mix = rec[h] * Tr + (1.0 - rec[h]) * toa
        fan_w = (air / RA) * pr[h] / FAN * (2.0 - rec[h])
        chill_w = air * max(mix - sat[h], 0.0) / COP
        tot += wE * (fan_w + chill_w) + wG * float(R[zm].sum())
    return tot


def _run_proxy_audit(task: tuple[str, int]) -> dict[str, Any]:
    sc, steps = task
    _init_worker()
    _reset_state()
    t0 = time.perf_counter()

    from smart_buildings import evaluate
    from smart_buildings.policies.rom_mpc import RomMpcRecL3Policy
    from smart_buildings.policies.rom_mpc.layers.dispatch import FMAX
    from smart_buildings.policies.rom_mpc.layers.estimator import air_side
    from smart_buildings.policies.rom_mpc.layers.guard import Budget

    cdir = HOLDOUT_DIR / sc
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
    policy = RomMpcRecL3Policy(meta, spec)
    c = policy.core.main

    rf = env.reward_function
    w_p, w_e, w_c = float(rf.productivity_weight), float(rf.energy_cost_weight), float(rf.carbon_emission_weight)
    w_sum = w_p + w_e + w_c

    eg_plan_list: list[float] = []
    eg_true_list: list[float] = []
    hr_list: list[float] = []
    toa_list: list[float] = []
    # Physical component sums (score units)
    sum_plan_gas = sum_plan_chill = sum_plan_fan = 0.0
    sum_true_gas = sum_true_chill = sum_true_fan = sum_true_pump = 0.0
    budget_rung_gt0 = 0
    step_records: list[dict[str, Any]] = []
    sign_cand: list[tuple[np.ndarray, np.ndarray, float, float, float, float]] = []

    n_run = 0
    for st in range(steps):
        raw_act = evaluate.get_policy_action(policy, obs)
        act = evaluate.validate_action(raw_act, spec)

        if Budget.rung > 0:
            budget_rung_gt0 += 1

        T_cur = c.F.T[-1].copy() if len(c.F.T) > 0 else np.full(c.nz, 295.0)
        toa = float(c.F.toa[st])
        wat = float(c.F.wat[st])
        wE_k = float(c.wE[st + 1])
        wG_k = float(c.wG[st + 1])
        hr_k = float(c.hour[st])

        # Planner block-0 predicted cost
        if c.plan is not None:
            Q_blk, t_blk, _, _, _ = c.plan
            j_blk = max(0, min(int(np.searchsorted(t_blk, st + 1)) - 1, len(Q_blk) - 1))
            q0 = Q_blk[j_blk].astype(np.float64)
            eg_p, g_p, ch_p, fn_p = _eval_proxy_step_cost(q0, T_cur, toa, wE_k, wG_k, c.cfg["run"], c.Z, c.na)
        else:
            q0 = np.zeros(c.nz, dtype=np.float64)
            eg_p = g_p = ch_p = fn_p = 0.0

        A = c.F.A[-1]
        _, _, rh_z = air_side(T_cur, toa, wat, A, c.Z, c.na, FMAX)

        obs, _, term, trunc, _ = env.step(act)
        ri, rr = cap
        n_run = st + 1

        e_true = (w_e * max(float(rr.normalized_energy_cost), 0.0)) / w_sum
        g_true = (w_c * max(float(rr.normalized_carbon_emission), 0.0)) / w_sum
        eg_t = e_true + g_true

        # Realized physical power breakdown from RewardInfo -> score units via wE_k, wG_k
        gas_w = sum(max(float(b.natural_gas_heating_energy_rate), 0.0) for b in ri.boiler_reward_infos.values())
        pump_w = sum(max(float(b.pump_electrical_energy_rate), 0.0) for b in ri.boiler_reward_infos.values())
        fan_w = sum(max(float(a.blower_electrical_energy_rate), 0.0) for a in ri.air_handler_reward_infos.values())
        chill_w = sum(max(float(a.air_conditioning_electrical_energy_rate), 0.0) for a in ri.air_handler_reward_infos.values())

        sum_plan_gas += g_p
        sum_plan_chill += ch_p
        sum_plan_fan += fn_p
        sum_true_gas += wG_k * gas_w
        sum_true_chill += wE_k * chill_w
        sum_true_fan += wE_k * fan_w
        sum_true_pump += wE_k * pump_w

        eg_plan_list.append(eg_p)
        eg_true_list.append(eg_t)
        hr_list.append(hr_k)
        toa_list.append(toa)

        step_records.append(
            {
                "step": st,
                "hour": round(hr_k, 2),
                "T_out": round(toa, 2),
                "Tw": round(wat, 2),
                "eg_plan": float(eg_p),
                "eg_true": float(eg_t),
                "abs_err": float(abs(eg_p - eg_t)),
                "q0_sum_kW": round(float(q0.sum()) / 1000.0, 2),
                "rh_disp_kW": round(float(rh_z.sum()) / 1000.0, 2),
                "gas_sim_kW": round(gas_w / 1000.0, 2),
                "chill_sim_kW": round(chill_w / 1000.0, 2),
                "ahu_on": int(np.asarray(A["on"]).sum()),
            }
        )

        if st >= 288 and eg_t > 1e-4 and float(np.abs(q0).sum()) > 100.0:
            sign_cand.append((q0.copy(), T_cur.copy(), toa, wat, wE_k, wG_k))

        if term or trunc:
            break

    # Sign agreement on 200 sampled active steps
    sign_agree = sign_total = 0
    if sign_cand:
        idx_s = np.linspace(0, len(sign_cand) - 1, min(200, len(sign_cand))).astype(int)
        for ii in idx_s:
            q0, Tc, toa_s, wat_s, wE_s, wG_s = sign_cand[ii]
            jp_hi = _eval_proxy_step_cost(1.15 * q0, Tc, toa_s, wE_s, wG_s, c.cfg["run"], c.Z, c.na)[0]
            jp_lo = _eval_proxy_step_cost(0.85 * q0, Tc, toa_s, wE_s, wG_s, c.cfg["run"], c.Z, c.na)[0]
            jd_hi = _eval_dispatch_energy_cost(1.15 * q0, Tc, toa_s, wat_s, wE_s, wG_s, c.M)
            jd_lo = _eval_dispatch_energy_cost(0.85 * q0, Tc, toa_s, wat_s, wE_s, wG_s, c.M)
            dp = jp_hi - jp_lo
            dd = jd_hi - jd_lo
            if abs(dp) > 1e-12 and abs(dd) > 1e-12:
                sign_total += 1
                if (dp > 0) == (dd > 0):
                    sign_agree += 1

    ep = np.asarray(eg_plan_list, dtype=np.float64)
    et = np.asarray(eg_true_list, dtype=np.float64)
    hr = np.asarray(hr_list, dtype=np.float64)
    ta = np.asarray(toa_list, dtype=np.float64)
    act_m = et > 1e-4

    corr = float(np.corrcoef(ep, et)[0, 1]) if ep.std() > 0 and et.std() > 0 else 0.0
    mean_ratio = float(ep.sum() / max(et.sum(), 1e-12))
    mape_act = float(100.0 * np.mean(np.abs(ep[act_m] - et[act_m]) / et[act_m])) if act_m.any() else 0.0

    def _bucket_stats(mask: np.ndarray) -> dict[str, Any]:
        if not mask.any():
            return {"n": 0, "mean_true": 0.0, "signed_diff": 0.0, "ratio": None}
        return {
            "n": int(mask.sum()),
            "mean_true": round(float(et[mask].mean()), 5),
            "signed_diff": round(float((ep[mask] - et[mask]).mean()), 5),
            "ratio": round(float(ep[mask].sum() / max(et[mask].sum(), 1e-12)), 3),
        }

    by_hour = {
        "00-06": _bucket_stats((hr >= 0) & (hr < 6)),
        "06-09": _bucket_stats((hr >= 6) & (hr < 9)),
        "09-15": _bucket_stats((hr >= 9) & (hr < 15)),
        "15-19": _bucket_stats((hr >= 15) & (hr < 19)),
        "19-24": _bucket_stats((hr >= 19) & (hr < 24)),
    }
    q33, q67 = (np.percentile(et[act_m], [33.3, 66.7]) if act_m.any() else (0.0, 0.0))
    by_load = {
        "off": _bucket_stats(~act_m),
        "low": _bucket_stats(act_m & (et <= q33)),
        "part": _bucket_stats(act_m & (et > q33) & (et <= q67)),
        "high": _bucket_stats(act_m & (et > q67)),
    }
    by_tout = {
        "<273K": _bucket_stats(ta < 273.0),
        "273-290K": _bucket_stats((ta >= 273.0) & (ta <= 290.0)),
        ">290K": _bucket_stats(ta > 290.0),
    }

    tot_true_comp = sum_true_gas + sum_true_chill + sum_true_fan + sum_true_pump
    top5 = sorted(step_records, key=lambda x: x["abs_err"], reverse=True)[:5]

    return {
        "scenario": sc,
        "steps": n_run,
        "wall_s": round(time.perf_counter() - t0, 1),
        "corr_r": round(corr, 4),
        "mean_ratio_pred_over_true": round(mean_ratio, 4),
        "mape_active_pct": round(mape_act, 2),
        "sign_agreement_pct": round(100.0 * sign_agree / max(sign_total, 1), 2),
        "sign_n": int(sign_total),
        "budget_cap_hit_pct": round(100.0 * budget_rung_gt0 / max(n_run, 1), 2),
        "component_comparison": {
            "gas_plan_vs_true_ratio": round(sum_plan_gas / max(sum_true_gas, 1e-12), 4) if sum_true_gas > 1e-9 else None,
            "chill_plan_vs_true_ratio": round(sum_plan_chill / max(sum_true_chill, 1e-12), 4) if sum_true_chill > 1e-9 else None,
            "fan_plan_vs_true_ratio": round(sum_plan_fan / max(sum_true_fan, 1e-12), 4) if sum_true_fan > 1e-9 else None,
            "true_shares_pct": {
                "gas": round(100.0 * sum_true_gas / max(tot_true_comp, 1e-12), 2),
                "chill": round(100.0 * sum_true_chill / max(tot_true_comp, 1e-12), 2),
                "fan": round(100.0 * sum_true_fan / max(tot_true_comp, 1e-12), 2),
                "pump_unmodeled_in_plan": round(100.0 * sum_true_pump / max(tot_true_comp, 1e-12), 2),
            },
        },
        "by_hour": by_hour,
        "by_load": by_load,
        "by_tout": by_tout,
        "top5_worst": top5,
    }


def _run_step2_variant(task: tuple[str, str, dict[str, Any], int]) -> dict[str, Any]:
    vname, sc, cfg, steps = task
    _init_worker()
    _reset_state()
    t0 = time.perf_counter()

    from smart_buildings import evaluate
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
    # Quick 288-step parity check on fairbanks_h1
    print("=== PARITY CHECK (288-step 0701/fairbanks_h1, st_mpc=False, rec_jensen=False) ===", flush=True)
    par = _run_step2_variant(("v5_clean_parity", "building_holdout_0701/fairbanks_h1", {}, 288))
    print(f"  v5_clean parity: score={par['score']:.6f} (expect 0.008109) fail/nan/oob={par['fail']}/{par['nan']}/{par['oob']} ({par['wall_s']}s)", flush=True)
    assert abs(par["score"] - 0.008109) < 1e-5, f"Parity broken: {par['score']}"

    # Submit all 6 7-day tasks (2 Step-1 proxy audits + 4 Step-2 micro-checks) in parallel on 4 workers!
    print(f"\n=== RUNNING STEP 1 (2 proxy audits) + STEP 2 (4 micro-checks) x {args.steps} steps, workers={args.workers} ===", flush=True)
    scs = ("building_holdout_0704/minneapolis_h1", "building_holdout_0710/phoenix_h2")
    step1_res: dict[str, Any] = {}
    step2_res: dict[str, dict[str, Any]] = {v: {} for v in VARIANTS_STEP2}

    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs: dict[concurrent.futures.Future[Any], tuple[str, str, str]] = {}
        for sc in scs:
            futs[ex.submit(_run_proxy_audit, (sc, args.steps))] = ("step1", "proxy_audit", sc)
        for sc in scs:
            for vname, cfg in VARIANTS_STEP2.items():
                futs[ex.submit(_run_step2_variant, (vname, sc, cfg, args.steps))] = ("step2", vname, sc)

        for fut in concurrent.futures.as_completed(futs):
            kind, name, sc = futs[fut]
            r = fut.result()
            if kind == "step1":
                step1_res[sc] = r
                print(
                    f"  DONE [STEP 1] {sc}: r={r['corr_r']:.4f} ratio={r['mean_ratio_pred_over_true']:.4f} "
                    f"MAPE={r['mape_active_pct']:.2f}% sign={r['sign_agreement_pct']:.1f}% (n={r['sign_n']}) "
                    f"budget_cap={r['budget_cap_hit_pct']:.1f}% ({r['wall_s']}s)",
                    flush=True,
                )
            else:
                step2_res[name][sc] = r
                print(
                    f"  DONE [STEP 2] {name:18s} | {sc}: score={r['score']:.5f} ({r['pct_vs_recL3']:+.3f}% vs recL3) "
                    f"C={r['C']:.5f} E={r['E']:.5f} G={r['G']:.5f} wall={r['wall_s']}s fail/nan/oob={r['fail']}/{r['nan']}/{r['oob']}",
                    flush=True,
                )

    a_sum = sum(ANCHORS_RECL3.values())
    step2_summary: dict[str, Any] = {}
    for vname in VARIANTS_STEP2:
        rm = step2_res[vname]["building_holdout_0704/minneapolis_h1"]
        rp = step2_res[vname]["building_holdout_0710/phoenix_h2"]
        ws = rm["score"] + rp["score"]
        step2_summary[vname] = {
            "minneapolis_h1": rm,
            "phoenix_h2": rp,
            "weighted_sum": float(ws),
            "weighted_pct_vs_recL3": round(100.0 * (ws - a_sum) / a_sum, 4),
        }

    out = {
        "total_wall_s": round(time.perf_counter() - t_all, 1),
        "parity_288_fairbanks": par,
        "anchors_recL3": ANCHORS_RECL3,
        "step1_proxy_audit": step1_res,
        "step2_micro_checks": step2_summary,
    }
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(out, indent=2))
    print(f"\nSaved {RESULTS_PATH} in {out['total_wall_s']}s\n", flush=True)

    print("--- STEP 1 COMPONENT RATIOS ---")
    for sc in scs:
        r = step1_res[sc]
        print(f"  {sc}: {json.dumps(r['component_comparison'])}")
        print(f"    by_hour: {json.dumps(r['by_hour'])}")
        print(f"    by_load: {json.dumps(r['by_load'])}")
        print(f"    by_tout: {json.dumps(r['by_tout'])}")

    print("\n--- STEP 2 SUMMARY ---")
    for vname, s in step2_summary.items():
        rm, rp = s["minneapolis_h1"], s["phoenix_h2"]
        print(
            f"  {vname:18s} | Minn={rm['score']:.5f} ({rm['pct_vs_recL3']:+.3f}%) | "
            f"Phx={rp['score']:.5f} ({rp['pct_vs_recL3']:+.3f}%) | "
            f"Weighted={s['weighted_pct_vs_recL3']:+.3f}% | wall={rm['wall_s']}s/{rp['wall_s']}s"
        )


if __name__ == "__main__":
    main()
