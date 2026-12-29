#!/usr/bin/env python3
"""Phase 7 — Read-only Open-Loop Solver Gap & MINLP Action-Diff Audit.

Captures 6 frozen working-day replan() snapshots on 0704/minneapolis_h1 and
0704/denver_h2 under rec_L3 (Memory.enabled=False, MatCache.enabled=False),
then compares 4 offline solvers (default, deep_1iter, multistart_8, fine_6h)
with zero foresight of future arrivals.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_v] = "1"
os.environ["NUMBA_CACHE_DIR"] = str(ROOT / ".cache" / "numba")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "smart_buildings" / "policies" / "rom_mpc" / "layers") not in sys.path:
    sys.path.insert(0, str(ROOT / "smart_buildings" / "policies" / "rom_mpc" / "layers"))

import numpy as np
import planner as pl
from controller import COLD, HEATUP, TD, reheat_limit
from memory import MatCache, Memory
from smart_buildings import evaluate
from smart_buildings.policies.rom_mpc import Budget, RomMpcRecL3Policy

TARGET_HOURS = [2.0, 4.5, 5.5, 6.0, 7.5, 9.0]  # 02:00, 04:30, 05:30, 06:00, 07:30, 09:00


def reset_budget() -> None:
    Budget.start = time.time()
    Budget.steps = 0
    Budget.rung = 0
    Budget.used = [0] * 6
    Budget.last = None
    Budget.planned = 0
    Budget.sums = [[0.0, 0] for _ in range(3)]
    Budget.here = [[0.0, 0] for _ in range(3)]


def eval_trajectory_detailed(
    Q_in: np.ndarray,
    xr: np.ndarray,
    lb: np.ndarray,
    geo: np.ndarray,
    se: np.ndarray,
    ap: np.ndarray,
    ah: np.ndarray,
    F0: np.ndarray,
    toa: np.ndarray,
    wE: np.ndarray,
    wG: np.ndarray,
    W: np.ndarray,
    W_hi: np.ndarray,
    Wq_lo: np.ndarray,
    Wq_hi: np.ndarray,
    Lo: np.ndarray,
    Hi: np.ndarray,
    Z: np.ndarray,
    na: int,
    b: np.ndarray,
    qcap: np.ndarray,
    f0: np.ndarray,
) -> dict[str, Any]:
    """Evaluate a trajectory Q on the exact planner.py objective and decompose C / E / G / SAT / rec / peak / T."""
    o = np.argsort(Z, kind="stable")
    inv = np.argsort(o, kind="stable")
    ptr = np.concatenate([[0], np.cumsum(np.bincount(Z, minlength=na))]).astype(np.int64)

    Q = np.ascontiguousarray(Q_in[:, o], dtype=np.float32)
    se_o = np.ascontiguousarray(se[o], dtype=np.float32)
    ap_o = np.ascontiguousarray(ap[o], dtype=np.float32)
    ah_o = np.ascontiguousarray(ah[o], dtype=np.float32)
    W_o = W[:, o]
    Wh_o = W_hi[:, o]
    Wql_o = Wq_lo[:, o]
    Wqh_o = Wq_hi[:, o]

    J, nz = Q.shape
    m = len(xr)
    X = np.empty((J, m), np.float32)
    U = np.maximum(Q, np.float32(0.0)) @ ah_o + np.minimum(Q, np.float32(0.0)) @ ap_o
    for j in range(J):
        prev = xr if j == 0 else X[j - 1]
        X[j] = lb[j] * prev + geo[j] * (F0[j] + U[j])
    T = X @ se_o.T
    T0 = se_o @ xr

    rec_arr = np.full((J, na), 0.7)
    sat_arr = np.full((J, na), 310.0)
    peak_arr = np.zeros((J, na))
    ret = np.array([T0[ptr[a] : ptr[a + 1]].mean() for a in range(na)], dtype=np.float64)

    tot_c = tot_e = tot_g = tot_pen = 0.0
    Fw = np.empty(nz)
    passive = np.zeros(nz, np.bool_)
    value = np.zeros(nz)
    gq = np.empty(nz)
    gm = np.empty(nz)
    gr = np.empty(nz)

    for j in range(J):
        bj = float(b[j])
        e1 = (bj + 1.0) / (2.0 * bj)
        old = T[j - 1] if j > 0 else T0
        Tm = (e1 * T[j] + (1.0 - e1) * old).astype(np.float64)
        Tb0 = (e1 * old + (1.0 - e1) * T[j]).astype(np.float64)
        qd = Q[j].astype(np.float64)
        for a in range(na):
            p, e = int(ptr[a]), int(ptr[a + 1])
            # 2 passes so ret converges cleanly
            r_cur = ret[a]
            for _ in range(2):
                r_opt, si_opt = pl.equip(
                    qd[p:e], Tm[p:e], float(toa[j]), float(wE[j]), float(wG[j]), float(f0[j]),
                    -1, Fw[p:e], r_cur, passive[p:e], value[p:e]
                )
                h_cost, fm, r_cur = pl.cost_grad(
                    qd[p:e], Tm[p:e], Tb0[p:e], float(toa[j]), float(wE[j]), float(wG[j]),
                    float(qcap[j]), r_opt, float(pl.SAT[si_opt]), gq[p:e], gm[p:e], gr[p:e],
                    float(f0[j]), Fw[p:e], r_cur
                )
            ret[a] = r_cur
            rec_arr[j, a] = r_opt
            sat_arr[j, a] = float(pl.SAT[si_opt])
            peak_arr[j, a] = fm

            # Exact E vs G decomposition for block j, AHU a
            m_air = r_opt * r_cur + (1.0 - r_opt) * float(toa[j])
            sat_v = float(pl.SAT[si_opt])
            chill = m_air > sat_v + 0.3
            ts = min(m_air, sat_v)
            F_a = np.array([pl.flow(qd[z], Tm[z], ts)[0] for z in range(p, e)])
            Fm = float(F_a.max()) if len(F_a) else 0.0
            least = float(pl.floor(Fm, float(f0[j])))
            f_eff = np.maximum(F_a, least)
            air = float(f_eff.sum())
            P_st = max(200.0, 500.0 * Fm * Fm)
            fan_cost = float(wE[j]) * (2.0 - r_opt) / pl.FAN * air * P_st
            chill_cost = 0.0
            gas_cost = 0.0
            pen_cost = 0.0
            if Fm > 2.0:
                pen_cost += 0.5 * (Fm - 2.0) ** 2
            if air > 20.0:
                pen_cost += 0.05 * (air - 20.0) ** 2
            for idx_z, z in enumerate(range(p, e)):
                idle = F_a[idx_z] < least
                fz = f_eff[idx_z]
                if chill:
                    chill_cost += (float(wE[j]) * pl.RA / pl.COP) * fz * (r_opt * Tm[z] + (1.0 - r_opt) * float(toa[j]) - ts)
                H = qd[z] + fz * pl.RA * (Tm[z] - ts)
                if H > 0.0 and (qd[z] >= 0.0 or idle):
                    gas_cost += float(wG[j]) * H
                if qd[z] > float(qcap[j]):
                    ex = (qd[z] - float(qcap[j])) / 1e4
                    pen_cost += 0.02 * ex * ex
            tot_e += bj * (fan_cost + chill_cost)
            tot_g += bj * gas_cost
            tot_pen += bj * pen_cost

        for z in range(nz):
            for side in (-1.0, 1.0):
                d = float(Lo[j] - T[j, z]) if side < 0 else float(T[j, z] - Hi[j])
                if d > 0.0:
                    wl = float(W_o[j, z] if side < 0 else Wh_o[j, z])
                    wq = float(Wql_o[j, z] if side < 0 else Wqh_o[j, z])
                    if wl > 0.0:
                        tot_c += bj * wl * (d - 0.02 if d > 0.04 else d * d / 0.08)
                    if wq > 0.0:
                        tot_c += bj * 0.5 * wq * d * d

    return {
        "J": float(tot_c + tot_e + tot_g + tot_pen),
        "C": float(tot_c),
        "E": float(tot_e),
        "G": float(tot_g),
        "pen": float(tot_pen),
        "T": T[:, inv].astype(np.float64),
        "SAT": sat_arr,
        "rec": rec_arr,
        "peak": peak_arr,
    }


def capture_snapshots(scenario: str) -> list[dict[str, Any]]:
    reset_budget()
    assert Memory.enabled is False and MatCache.enabled is False
    cfg_dir = ROOT / "smart_buildings" / "eval_splits" / "holdout_gen" / scenario
    env = evaluate.load_hybrid_environment(cfg_dir / "config.gin")
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0
    obs, _ = env.reset()
    meta = evaluate.create_building_meta_data(env, cfg_dir)
    pol = RomMpcRecL3Policy(meta, env.action_spec())
    c = pol.core.main
    c.cfg["background"] = False  # synchronous replan so snapshot k is exact and deterministic

    # Determine target working-day ks after Day-0 ID finishes
    snapshots: list[dict[str, Any]] = []
    target_ks: dict[int, float] = {}

    orig_replan = c.replan

    def hooked_replan(x, toa, wat, k):
        if k in target_ks:
            # Capture exact pre-replan inputs before orig_replan mutates s.plan/s.mom
            old_plan = c.plan
            old_mom = c.mom if old_plan is not None else None
            # Run original replan to get exact default output
            orig_replan(x, toa, wat, k)
            # Reconstruct exact arrays used by orig_replan
            M = c.M
            cfg = c.cfg
            nz, na = c.nz, c.na
            t = [k]
            f32 = lambda a: np.ascontiguousarray(a, dtype=np.float32)
            while t[-1] < k + cfg["horizon"]:
                o = t[-1] - k
                z = 1 if o < 6 else 3 if o < 36 else 6 if o < 84 else 12 if o < 144 else 24
                t.append(((t[-1] + c.first) // z + 1) * z - c.first)
            t = np.array(t)
            ii = np.arange(k + 1, t[-1])
            oc = c.office
            t = np.union1d(t, ii[(oc[ii] & ~oc[ii + 1]) | (oc[ii] & ~oc[ii - 1])])
            n = np.diff(t)
            b = n.astype(float)
            J = len(b)
            step = np.arange(k, t[-1])
            mean = lambda a: (np.add.reduceat(a, t[:-1] - k, 0).T / b).T

            Lo_s, Hi_s, w_lo_s, w_hi_s, wq_lo_s, wq_hi_s = c.band_recourse(step + 1)
            out_s = c.forecast(step)
            heat_s = c.gains(step)
            wE_s = c.wE[step + 1]
            wG_s = c.wG[step + 1]

            Lo = np.maximum.reduceat(Lo_s, t[:-1] - k)
            Hi = np.minimum.reduceat(Hi_s, t[:-1] - k)
            part = ((step + 1 - np.repeat(t[:-1], n)) / np.repeat(b, n))[:, None]
            _agg = lambda w_arr: (lambda Wa: (Wa.__setitem__(slice(None, -1), Wa[:-1] + (mean(w_arr * (1 - part)) * b[:, None])[1:] / b[:-1, None]) or Wa))(mean(w_arr * part))
            W = _agg(w_lo_s)
            W_hi = _agg(w_hi_s)
            Wq_lo = _agg(wq_lo_s)
            Wq_hi = _agg(wq_hi_s)
            out = mean(out_s)
            heat = mean(heat_s)
            wE = mean(wE_s)
            wG = mean(wG_s)
            mid = 0.5 * (t[1:] + t[:-1])
            Q_warm = np.zeros((J, nz))
            mo_warm = np.zeros((J, nz), np.float32)
            ve_warm = np.zeros((J, nz), np.float32)
            go = (cfg["cold"], cfg["lr_cold"], 0.03, 0)
            if old_plan is not None:
                idx = np.clip(np.searchsorted(old_plan[1], mid, side="right") - 1, 0, len(old_plan[0]) - 1)
                Q_warm = old_plan[0][idx].copy()
                mo_warm = old_mom[0][idx].copy()
                ve_warm = old_mom[1][idx].copy()
                go = (cfg["warm"], cfg["lr"], cfg["lr_end"], 100000)
            V, lr_v, se, ap, uq, am = c.red
            l1 = 1.0 / (1.0 + lr_v)
            lb = f32(l1 ** b[:, None])
            geo = f32((1.0 - l1 ** b[:, None]) / np.maximum(lr_v, 1e-9))
            xr = f32(V.T @ x)
            rho = (TD - 0.7 * COLD - 0.3 * toa) / (TD - COLD)
            ah = f32(rho * uq - (rho - 1.0) * ap) if rho > 1.0 else ap
            water = np.minimum(349.0, wat + HEATUP * np.maximum(mid - c.known - 1, 0))
            air = 0.7 * max(float((se @ xr).mean()), 289.0) + 0.3 * out
            qcap = reheat_limit(water, air)
            F0 = f32(np.outer(out, am) + heat @ uq)

            snapshots.append(
                {
                    "scenario": scenario,
                    "k": int(k),
                    "hour": float(target_ks[k]),
                    "first": int(c.first),
                    "known": int(c.known),
                    "toa_scalar": float(toa),
                    "wat": float(wat),
                    "zones": list(c.zones),
                    "Z": M.zahu.copy(),
                    "na": int(na),
                    "area": c.area.copy(),
                    "run_val": float(cfg["run"]),
                    "t": t.copy(),
                    "b": b.copy(),
                    "xr": xr.copy(),
                    "lr_v": lr_v.copy(),
                    "lb": lb.copy(),
                    "geo": geo.copy(),
                    "se": se.copy(),
                    "ap": ap.copy(),
                    "uq": uq.copy(),
                    "ah": ah.copy(),
                    "am": am.copy(),
                    "F0": F0.copy(),
                    "Q_warm": f32(Q_warm),
                    "mo_warm": mo_warm,
                    "ve_warm": ve_warm,
                    "go": go,
                    "out": out.copy(),
                    "wE": wE.copy(),
                    "wG": wG.copy(),
                    "W": W.copy(),
                    "W_hi": W_hi.copy(),
                    "Wq_lo": Wq_lo.copy(),
                    "Wq_hi": Wq_hi.copy(),
                    "Lo": Lo.copy(),
                    "Hi": Hi.copy(),
                    "qcap": qcap.copy(),
                    # Step-level arrays for fine_6h
                    "office_slice": c.office[k : t[-1] + 2].copy(),
                    "Lo_s": Lo_s.copy(),
                    "Hi_s": Hi_s.copy(),
                    "w_lo_s": w_lo_s.copy(),
                    "w_hi_s": w_hi_s.copy(),
                    "wq_lo_s": wq_lo_s.copy(),
                    "wq_hi_s": wq_hi_s.copy(),
                    "out_s": out_s.copy(),
                    "heat_s": heat_s.copy(),
                    "wE_s": wE_s.copy(),
                    "wG_s": wG_s.copy(),
                    "hour_slice": c.hour[k : t[-1] + 2].copy(),
                }
            )
            print(f"  [CAPTURED] {scenario} k={k} (hr={target_ks[k]:05.2f}, J_blocks={J}, F.err={c.F.err:.5f})", flush=True)
            return
        orig_replan(x, toa, wat, k)

    c.replan = hooked_replan

    # Step 0 initializes c.calendar(); then locate the first full working day after step 200
    a0 = pol.get_action(obs)
    # Find first working day starting at 00:00 with k >= 200
    cand_days = [k for k in range(200, 700) if abs(c.hour[k] - 2.0) < 1e-4 and c.work[k]]
    k_0200 = cand_days[0]
    for h in TARGET_HOURS:
        tk = k_0200 + int(round((h - 2.0) * 12))
        target_ks[tk] = h
    max_k = max(target_ks) + 2
    print(f"Scenario {scenario}: capturing working-day snapshots at ks={sorted(target_ks.keys())} (hours={TARGET_HOURS})", flush=True)

    obs, rew, term, trunc, _ = env.step(a0)
    for step in range(1, max_k):
        a = pol.get_action(obs)
        obs, rew, term, trunc, _ = env.step(a)
        if term or trunc:
            break

    assert len(snapshots) == len(TARGET_HOURS), f"Expected {len(TARGET_HOURS)} snapshots, got {len(snapshots)}"
    return snapshots


def build_fine_6h_problem(snap: dict[str, Any]) -> dict[str, Any]:
    k = snap["k"]
    first = snap["first"]
    t_end = int(snap["t"][-1])
    # 1-step (5-min) blocks for first 6 hours (72 steps), then original coarse blocks
    t_fine = list(range(k, min(k + 72, t_end) + 1))
    while t_fine[-1] < t_end:
        o = t_fine[-1] - k
        z = 6 if o < 84 else 12 if o < 144 else 24
        nxt = ((t_fine[-1] + first) // z + 1) * z - first
        t_fine.append(min(nxt, t_end))
    t_arr = np.array(t_fine, dtype=int)
    oc = snap["office_slice"]
    ii = np.arange(1, t_end - k)
    trans = k + ii[(oc[ii] & ~oc[ii + 1]) | (oc[ii] & ~oc[ii - 1])]
    t_arr = np.union1d(t_arr, trans)
    t_arr = t_arr[(t_arr >= k) & (t_arr <= t_end)]
    n = np.diff(t_arr)
    b = n.astype(float)
    J = len(b)
    mean = lambda a: (np.add.reduceat(a, t_arr[:-1] - k, 0).T / b).T

    Lo = np.maximum.reduceat(snap["Lo_s"], t_arr[:-1] - k)
    Hi = np.minimum.reduceat(snap["Hi_s"], t_arr[:-1] - k)
    step = np.arange(k, t_end)
    part = ((step + 1 - np.repeat(t_arr[:-1], n)) / np.repeat(b, n))[:, None]

    def _agg(w_arr):
        Wa = mean(w_arr * part)
        Wa[:-1] += (mean(w_arr * (1 - part)) * b[:, None])[1:] / b[:-1, None]
        return Wa

    W = _agg(snap["w_lo_s"])
    W_hi = _agg(snap["w_hi_s"])
    Wq_lo = _agg(snap["wq_lo_s"])
    Wq_hi = _agg(snap["wq_hi_s"])
    out = mean(snap["out_s"])
    heat = mean(snap["heat_s"])
    wE = mean(snap["wE_s"])
    wG = mean(snap["wG_s"])
    mid = 0.5 * (t_arr[1:] + t_arr[:-1])
    f32 = lambda a: np.ascontiguousarray(a, dtype=np.float32)
    l1 = 1.0 / (1.0 + snap["lr_v"])
    lb = f32(l1 ** b[:, None])
    geo = f32((1.0 - l1 ** b[:, None]) / np.maximum(snap["lr_v"], 1e-9))
    water = np.minimum(349.0, snap["wat"] + HEATUP * np.maximum(mid - snap["known"] - 1, 0))
    air = 0.7 * max(float((snap["se"] @ snap["xr"]).mean()), 289.0) + 0.3 * out
    qcap = reheat_limit(water, air)
    F0 = f32(np.outer(out, snap["am"]) + heat @ snap["uq"])
    return {
        "t": t_arr,
        "b": b,
        "mid": mid,
        "lb": lb,
        "geo": geo,
        "F0": F0,
        "out": out,
        "wE": wE,
        "wG": wG,
        "W": W,
        "W_hi": W_hi,
        "Wq_lo": Wq_lo,
        "Wq_hi": Wq_hi,
        "Lo": Lo,
        "Hi": Hi,
        "qcap": qcap,
    }


def solve_snapshot(snap: dict[str, Any]) -> dict[str, Any]:
    f32 = lambda a: np.ascontiguousarray(a, dtype=np.float32)
    J, nz = snap["Q_warm"].shape
    na = snap["na"]
    Z = snap["Z"]
    sc = snap["area"] * 60.0
    f0 = np.full(J, snap["run_val"])
    iters_def, lr_def, end_def, n0_def = snap["go"]

    # 1. default (200 iters, every=4, warm start)
    Q_def, _, _, _, _, _, _ = pl.optimise(
        snap["xr"], snap["lb"], snap["geo"], snap["se"], snap["ap"], snap["ah"], snap["F0"],
        snap["Q_warm"].copy(), snap["out"], snap["wE"], snap["wG"], snap["W"], snap["Lo"], snap["Hi"],
        Z, na, snap["b"], iters_def, snap["qcap"], lr_def, sc, snap["mo_warm"].copy(), snap["ve_warm"].copy(),
        n0_def, f0, 4, end_def, W_hi=snap["W_hi"], Wq_lo=snap["Wq_lo"], Wq_hi=snap["Wq_hi"],
    )
    ev_def = eval_trajectory_detailed(
        Q_def, snap["xr"], snap["lb"], snap["geo"], snap["se"], snap["ap"], snap["ah"], snap["F0"],
        snap["out"], snap["wE"], snap["wG"], snap["W"], snap["W_hi"], snap["Wq_lo"], snap["Wq_hi"],
        snap["Lo"], snap["Hi"], Z, na, snap["b"], snap["qcap"], f0,
    )

    # 2. deep_1iter (2000 iters, every=1, warm start)
    Q_deep, _, _, _, _, _, _ = pl.optimise(
        snap["xr"], snap["lb"], snap["geo"], snap["se"], snap["ap"], snap["ah"], snap["F0"],
        snap["Q_warm"].copy(), snap["out"], snap["wE"], snap["wG"], snap["W"], snap["Lo"], snap["Hi"],
        Z, na, snap["b"], 2000, snap["qcap"], lr_def, sc, snap["mo_warm"].copy(), snap["ve_warm"].copy(),
        n0_def, f0, 1, 0.01, W_hi=snap["W_hi"], Wq_lo=snap["Wq_lo"], Wq_hi=snap["Wq_hi"],
    )
    ev_deep = eval_trajectory_detailed(
        Q_deep, snap["xr"], snap["lb"], snap["geo"], snap["se"], snap["ap"], snap["ah"], snap["F0"],
        snap["out"], snap["wE"], snap["wG"], snap["W"], snap["W_hi"], snap["Wq_lo"], snap["Wq_hi"],
        snap["Lo"], snap["Hi"], Z, na, snap["b"], snap["qcap"], f0,
    )

    # 3. multistart_8 (8 diverse seeds x 1000 iters, every=1)
    k0 = snap["k"]
    t_mid_hr = ((snap["first"] + 0.5 * (snap["t"][:-1] + snap["t"][1:])) % 288) / 12.0
    is_cold = float(snap["out"].mean()) < 285.0
    rng1 = np.random.default_rng(101 + k0)
    rng2 = np.random.default_rng(202 + k0)
    q_agg = np.where((t_mid_hr < 9.0)[:, None], 2500.0 if is_cold else -1500.0, snap["Q_warm"])
    q_del = np.where((t_mid_hr < 5.5)[:, None], 0.0, snap["Q_warm"])
    seeds = [
        ("warm", snap["Q_warm"].copy(), snap["mo_warm"].copy(), snap["ve_warm"].copy(), n0_def, lr_def),
        ("zero", np.zeros((J, nz), np.float32), np.zeros((J, nz), np.float32), np.zeros((J, nz), np.float32), 0, 0.08),
        ("agg_early", f32(q_agg), np.zeros((J, nz), np.float32), np.zeros((J, nz), np.float32), 0, 0.08),
        ("delayed_530", f32(q_del), np.zeros((J, nz), np.float32), np.zeros((J, nz), np.float32), 0, 0.08),
        ("recirc_heat", f32(np.maximum(snap["Q_warm"] * 1.35 + 400.0, 0.0)), np.zeros((J, nz), np.float32), np.zeros((J, nz), np.float32), 0, 0.06),
        ("econ_cool", f32(snap["Q_warm"] * 0.65 - 400.0), np.zeros((J, nz), np.float32), np.zeros((J, nz), np.float32), 0, 0.06),
        ("rand_add", f32(snap["Q_warm"] + rng1.normal(0.0, 600.0, (J, nz))), np.zeros((J, nz), np.float32), np.zeros((J, nz), np.float32), 0, 0.06),
        ("rand_scale", f32(snap["Q_warm"] * rng2.uniform(0.5, 1.5, (J, nz))), np.zeros((J, nz), np.float32), np.zeros((J, nz), np.float32), 0, 0.06),
    ]
    best_ms_ev = None
    best_ms_Q = None
    best_seed_idx = -1
    best_seed_name = ""
    for s_idx, (s_name, q0, m0, v0, n0_s, lr_s) in enumerate(seeds):
        Qs, _, _, _, _, _, _ = pl.optimise(
            snap["xr"], snap["lb"], snap["geo"], snap["se"], snap["ap"], snap["ah"], snap["F0"],
            q0, snap["out"], snap["wE"], snap["wG"], snap["W"], snap["Lo"], snap["Hi"],
            Z, na, snap["b"], 1000, snap["qcap"], lr_s, sc, m0, v0,
            n0_s, f0, 1, 0.01, W_hi=snap["W_hi"], Wq_lo=snap["Wq_lo"], Wq_hi=snap["Wq_hi"],
        )
        evs = eval_trajectory_detailed(
            Qs, snap["xr"], snap["lb"], snap["geo"], snap["se"], snap["ap"], snap["ah"], snap["F0"],
            snap["out"], snap["wE"], snap["wG"], snap["W"], snap["W_hi"], snap["Wq_lo"], snap["Wq_hi"],
            snap["Lo"], snap["Hi"], Z, na, snap["b"], snap["qcap"], f0,
        )
        if best_ms_ev is None or evs["J"] < best_ms_ev["J"]:
            best_ms_ev = evs
            best_ms_Q = Qs
            best_seed_idx = s_idx
            best_seed_name = s_name

    # 4. fine_6h (5-min blocks for first 6h = 72 steps, solved with deep_1iter, apples-to-apples vs Q_def projected)
    fp = build_fine_6h_problem(snap)
    Jf = len(fp["b"])
    f0_f = np.full(Jf, snap["run_val"])
    idx_proj = np.clip(np.searchsorted(snap["t"], fp["mid"], side="right") - 1, 0, J - 1)
    Q_def_proj = f32(Q_def[idx_proj])
    ev_def_fine = eval_trajectory_detailed(
        Q_def_proj, snap["xr"], fp["lb"], fp["geo"], snap["se"], snap["ap"], snap["ah"], fp["F0"],
        fp["out"], fp["wE"], fp["wG"], fp["W"], fp["W_hi"], fp["Wq_lo"], fp["Wq_hi"],
        fp["Lo"], fp["Hi"], Z, na, fp["b"], fp["qcap"], f0_f,
    )
    Q_fine, _, _, _, _, _, _ = pl.optimise(
        snap["xr"], fp["lb"], fp["geo"], snap["se"], snap["ap"], snap["ah"], fp["F0"],
        Q_def_proj.copy(), fp["out"], fp["wE"], fp["wG"], fp["W"], fp["Lo"], fp["Hi"],
        Z, na, fp["b"], 2000, fp["qcap"], 0.04, sc, np.zeros((Jf, nz), np.float32), np.zeros((Jf, nz), np.float32),
        0, f0_f, 1, 0.01, W_hi=fp["W_hi"], Wq_lo=fp["Wq_lo"], Wq_hi=fp["Wq_hi"],
    )
    ev_fine = eval_trajectory_detailed(
        Q_fine, snap["xr"], fp["lb"], fp["geo"], snap["se"], snap["ap"], snap["ah"], fp["F0"],
        fp["out"], fp["wE"], fp["wG"], fp["W"], fp["W_hi"], fp["Wq_lo"], fp["Wq_hi"],
        fp["Lo"], fp["Hi"], Z, na, fp["b"], fp["qcap"], f0_f,
    )

    gap_deep = (ev_deep["J"] - ev_def["J"]) / max(ev_def["J"], 1e-12) * 100.0
    gap_ms = (best_ms_ev["J"] - ev_def["J"]) / max(ev_def["J"], 1e-12) * 100.0
    gap_fine = (ev_fine["J"] - ev_def_fine["J"]) / max(ev_def_fine["J"], 1e-12) * 100.0

    # Pick best offline on fine_6h vs coarse for action-diff analysis
    # Compute action-diff on fine_6h grid (comparing Q_def_proj vs Q_fine) AND on coarse grid (Q_def vs best(deep, ms))
    best_coarse_ev, best_coarse_Q, best_coarse_tag = (
        (best_ms_ev, best_ms_Q, f"multistart_8(seed={best_seed_idx}:{best_seed_name})")
        if best_ms_ev["J"] < ev_deep["J"]
        else (ev_deep, Q_deep, "deep_1iter")
    )

    def _action_diff(t_grid, evA, QA, evB, QB):
        # AHU first-on time (first block with max peak > 0.02 m3/s)
        onA = np.where(evA["peak"].max(axis=1) > 0.02)[0]
        onB = np.where(evB["peak"].max(axis=1) > 0.02)[0]
        t_on_A = int(t_grid[onA[0]]) if len(onA) else -1
        t_on_B = int(t_grid[onB[0]]) if len(onB) else -1
        first_on_diff_min = (t_on_B - t_on_A) * 5 if (t_on_A >= 0 and t_on_B >= 0) else 0
        # [05:00, 09:00] window (first occurrence from k)
        hrs = ((snap["first"] + 0.5 * (t_grid[:-1] + t_grid[1:])) % 288) / 12.0
        # restrict to first 12h so we don't mix next day's 05:00-09:00
        win = (hrs >= 5.0) & (hrs <= 9.0) & ((t_grid[:-1] - k0) < 144)
        if win.any():
            sat_diff = np.abs(evB["SAT"][win] - evA["SAT"][win])
            rec_diff = np.abs(evB["rec"][win] - evA["rec"][win])
            qs_diff = np.abs(QB[win].sum(axis=1) - QA[win].sum(axis=1))
            w_stats = {
                "sat_mean_abs_K": round(float(sat_diff.mean()), 3),
                "sat_max_abs_K": round(float(sat_diff.max()), 3),
                "rec_mean_abs": round(float(rec_diff.mean()), 4),
                "rec_max_abs": round(float(rec_diff.max()), 4),
                "tot_qs_mean_abs_kW": round(float(qs_diff.mean()) / 1e3, 2),
                "tot_qs_max_abs_kW": round(float(qs_diff.max()) / 1e3, 2),
            }
        else:
            w_stats = {"note": "no [05:00,09:00] blocks in first 12h"}

        # Outlier zone check during active comfort blocks (Lo > 200)
        act_m = (fp["Lo"] > 200.0) if len(t_grid) == len(fp["t"]) else (snap["Lo"] > 200.0)
        outliers = []
        if act_m.any():
            Lo_v = (fp["Lo"] if len(t_grid) == len(fp["t"]) else snap["Lo"])[act_m, None]
            Hi_v = (fp["Hi"] if len(t_grid) == len(fp["t"]) else snap["Hi"])[act_m, None]
            defA = np.maximum(0.0, np.maximum(Lo_v - evA["T"][act_m], evA["T"][act_m] - Hi_v))
            defB = np.maximum(0.0, np.maximum(Lo_v - evB["T"][act_m], evB["T"][act_m] - Hi_v))
            extra_def = (defB - defA).max(axis=0)
            for z_idx in np.where(extra_def > 0.5)[0]:
                outliers.append({"zone": snap["zones"][int(z_idx)], "extra_deficit_K": round(float(extra_def[z_idx]), 3), "max_def_B_K": round(float(defB[:, z_idx].max()), 3)})

        return {
            "first_on_A_step": t_on_A,
            "first_on_B_step": t_on_B,
            "first_on_diff_min": first_on_diff_min,
            "win_05_09": w_stats,
            "dC": float(evB["C"] - evA["C"]),
            "dE": float(evB["E"] - evA["E"]),
            "dG": float(evB["G"] - evA["G"]),
            "dJ": float(evB["J"] - evA["J"]),
            "outliers_gt_05K": outliers,
        }

    # Pick whichever offline solver gave the biggest % improvement for action diff
    best_overall_gap = min(gap_deep, gap_ms, gap_fine)
    if best_overall_gap == gap_fine:
        best_tag = "fine_6h"
        adiff = _action_diff(fp["t"], ev_def_fine, Q_def_proj, ev_fine, Q_fine)
    else:
        best_tag = best_coarse_tag
        adiff = _action_diff(snap["t"], ev_def, Q_def, best_coarse_ev, best_coarse_Q)

    return {
        "scenario": snap["scenario"],
        "k": snap["k"],
        "hour": snap["hour"],
        "J_def": ev_def["J"],
        "J_deep": ev_deep["J"],
        "J_ms8": best_ms_ev["J"],
        "J_def_fine": ev_def_fine["J"],
        "J_fine6h": ev_fine["J"],
        "gap_deep_pct": round(gap_deep, 3),
        "gap_ms8_pct": round(gap_ms, 3),
        "gap_fine6h_pct": round(gap_fine, 3),
        "ms8_best_seed_idx": best_seed_idx,
        "ms8_best_seed_name": best_seed_name,
        "best_tag": best_tag,
        "best_gap_pct": round(best_overall_gap, 3),
        "action_diff": adiff,
    }


def main() -> None:
    t0 = time.perf_counter()
    all_rows = []
    for sc in ("building_holdout_0704/minneapolis_h1", "building_holdout_0704/denver_h2"):
        print(f"\n=== Capturing snapshots: {sc} ===", flush=True)
        snaps = capture_snapshots(sc)
        print(f"=== Solving 6 snapshots offline: {sc} ===", flush=True)
        for snap in snaps:
            ts = time.perf_counter()
            row = solve_snapshot(snap)
            all_rows.append(row)
            print(
                f"  {sc} hr={row['hour']:05.2f}: J_def={row['J_def']:.4f} | "
                f"deep={row['gap_deep_pct']:+.2f}% | ms8={row['gap_ms8_pct']:+.2f}% (seed={row['ms8_best_seed_idx']}:{row['ms8_best_seed_name']}) | "
                f"fine6h={row['gap_fine6h_pct']:+.2f}% ({time.perf_counter()-ts:.1f}s)",
                flush=True,
            )

    # Summary per scenario
    print("\n" + "=" * 100)
    print("PHASE 7 SUMMARY TABLE")
    print("=" * 100)
    print(f"{'scenario':<34} {'hr':>5} {'J_def':>8} {'deep%':>8} {'ms8%':>8} {'ms8_seed':<15} {'fine6h%':>8}")
    for r in all_rows:
        print(
            f"{r['scenario']:<34} {r['hour']:5.2f} {r['J_def']:8.4f} {r['gap_deep_pct']:+7.2f}% "
            f"{r['gap_ms8_pct']:+7.2f}% {str(r['ms8_best_seed_idx'])+':'+r['ms8_best_seed_name']:<15} {r['gap_fine6h_pct']:+7.2f}%"
        )

    for sc in ("building_holdout_0704/minneapolis_h1", "building_holdout_0704/denver_h2"):
        sub = [r for r in all_rows if r["scenario"] == sc]
        print(
            f"\n{sc} STATS: "
            f"deep mean={np.mean([r['gap_deep_pct'] for r in sub]):+.2f}% (max={min(r['gap_deep_pct'] for r in sub):+.2f}%) | "
            f"ms8 mean={np.mean([r['gap_ms8_pct'] for r in sub]):+.2f}% (max={min(r['gap_ms8_pct'] for r in sub):+.2f}%) | "
            f"fine6h mean={np.mean([r['gap_fine6h_pct'] for r in sub]):+.2f}% (max={min(r['gap_fine6h_pct'] for r in sub):+.2f}%)"
        )

    # Top 2 snapshots with largest % gap (most negative)
    top2 = sorted(all_rows, key=lambda r: r["best_gap_pct"])[:2]
    print("\n" + "=" * 100)
    print("TOP 2 SNAPSHOTS — PHYSICAL ACTION DIFF")
    print("=" * 100)
    for r in top2:
        ad = r["action_diff"]
        print(f"\n>> {r['scenario']} @ hr={r['hour']:05.2f} (k={r['k']}) | best={r['best_tag']} ({r['best_gap_pct']:+.2f}%)")
        print(f"   AHU first-on diff : {ad['first_on_diff_min']:+d} min (default step={ad['first_on_A_step']} vs best step={ad['first_on_B_step']})")
        print(f"   [05:00-09:00] diff: {ad['win_05_09']}")
        print(f"   Objective split   : dJ={ad['dJ']:+.5f} (dC={ad['dC']:+.5f}, dE={ad['dE']:+.5f}, dG={ad['dG']:+.5f})")
        print(f"   Outliers (>0.5 K) : {ad['outliers_gt_05K'] if ad['outliers_gt_05K'] else 'None'}")

    out_path = ROOT / "results" / "phase7_solver_gap.json"
    out_path.write_text(json.dumps({"wall_s": round(time.perf_counter() - t0, 1), "rows": all_rows, "top2": top2}, indent=2), encoding="utf-8")
    print(f"\nSaved {out_path} in {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
