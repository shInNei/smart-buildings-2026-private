#!/usr/bin/env python3
"""Offline Tier 2A feasibility probe: 2D-FD spatial lag residual predictability.

Runs v2_base (ExpTzPolicy) for 3 days (864 steps) on cold scenarios and logs
per-zone thermal residuals from DigitalTwinJumpTracker alongside ground-truth
per-zone occupancy (STRICTLY offline diagnostic — NEVER inside any policy) and
causal lagged HVAC/thermal features.

Evaluates BOTH:
  1. Level residual:  r_level = (Q_err - median_z(Q_err)) - 70 * (n_v - median_z(n_v))
     (with per-zone bias removed on training set, matching a level-based estimator)
  2. 1-step jump residual (what the jump tracker actually thresholds against 70 W):
     r_jump_raw  = clean_dQ(Q_now, Q_prev) - 70 * dn_v
     r_jump_wlin = clean_dQ_det(Q_now, Q_prev) - 70 * dn_v  (current v2_base baseline)

Fits a strictly causal Ridge ARX model (time-split within building AND
cross-building minneapolis -> fairbanks) with zero future leakage and zero n_v
features, and reports MAE, std, p95(|r|), and taint-recovery fractions.

Usage:
    python scripts/probe_2d_lag.py --steps 864 --workers 2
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
from smart_buildings.policies.v1_hml import ExpTzPolicy

HOLDOUT_DIR = PROJECT_ROOT / "smart_buildings" / "eval_splits" / "holdout_gen"
DEFAULT_SCENARIOS = (
    "building_holdout_0704/minneapolis_h1",
    "building_holdout_0701/fairbanks_h1",
)


def _init_worker() -> None:
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ[var] = "1"
    os.environ.setdefault("NUMBA_CACHE_DIR", str(_NUMBA_CACHE))


def collect_trace(scenario_key: str, steps: int = 864) -> dict[str, Any]:
    _init_worker()
    t0 = time.perf_counter()
    cdir = HOLDOUT_DIR / scenario_key
    env = evaluate.load_hybrid_environment(cdir / "config.gin")
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0

    captured: list[Any] = [None]
    orig_compute_reward = env.reward_function.compute_reward

    def _spy(reward_info):
        rr = orig_compute_reward(reward_info)
        captured[0] = reward_info
        return rr

    env.reward_function.compute_reward = _spy

    obs, _ = env.reset()
    meta = evaluate.create_building_meta_data(env, cdir)
    spec = env.action_spec()
    policy = ExpTzPolicy(meta, spec)
    jt = policy.jump_tracker
    assert jt is not None

    V = policy.V
    room_ids = list(policy.room_ids)

    # Spy on jt._step_streaming & _clean_dQ / _clean_dQ_det to record exact tracker internals
    step_rec: dict[str, Any] = {}
    orig_step_stream = jt._step_streaming
    orig_clean_dq = jt._clean_dQ
    orig_clean_dq_det = jt._clean_dQ_det

    def _spy_stream(Ta0, Ta1, oat, G, Tsup, Qrh, cm):
        q = orig_step_stream(Ta0, Ta1, oat, G, Tsup, Qrh, cm)
        step_rec["Q_now"] = q.copy()
        step_rec["Ta0"] = Ta0.copy()
        step_rec["Ta1"] = Ta1.copy()
        step_rec["oat"] = oat.copy()
        step_rec["G"] = G.copy()
        step_rec["Tsup"] = Tsup.copy()
        step_rec["Qrh"] = Qrh.copy()
        step_rec["cm"] = float(cm)
        return q

    def _spy_clean_dq(Q_now, Q_prev, cm_now, cm_prev):
        d = orig_clean_dq(Q_now, Q_prev, cm_now, cm_prev)
        step_rec["dQ_raw"] = d.copy()
        return d

    def _spy_clean_dq_det(Q_now, Q_prev, cm_now, cm_prev, dT_now, dT_jump, dQrh_jump, d_nbr):
        d = orig_clean_dq_det(Q_now, Q_prev, cm_now, cm_prev, dT_now, dT_jump, dQrh_jump, d_nbr)
        step_rec["dQ_wlin"] = d.copy()
        return d

    jt._step_streaming = _spy_stream
    jt._clean_dQ = _spy_clean_dq
    jt._clean_dQ_det = _spy_clean_dq_det

    # Arrays over steps: aligned so index t corresponds to transition obs_t -> obs_{t+1}
    Q_list: list[np.ndarray] = []
    dQ_raw_list: list[np.ndarray] = []
    dQ_wlin_list: list[np.ndarray] = []
    Qrh_list: list[np.ndarray] = []
    G_list: list[np.ndarray] = []
    Tsup_list: list[np.ndarray] = []
    Ta_list: list[np.ndarray] = []
    oat_list: list[np.ndarray] = []
    cm_list: list[float] = []
    n_true_list: list[np.ndarray] = []
    hour_list: list[float] = []
    day_list: list[int] = []
    fit1_list: list[bool] = []
    fit2_list: list[bool] = []

    prev_ri = None
    prev_Q_now: np.ndarray | None = None
    prev_cm = 0.0
    prev_dT = np.zeros(V, dtype=np.float64)
    prev_Qrh = np.zeros(V, dtype=np.float64)
    prev_Ta: np.ndarray | None = None
    prev_nbr_diff = np.zeros(V, dtype=np.float64)

    for step in range(steps):
        hr, dy = policy._hour_day(obs)
        step_rec.clear()
        raw_act = policy.get_action(obs)
        act = evaluate.validate_action(raw_act, spec)

        # At this moment, jt.observe just ran for obs (the result of the previous env.step, which had prev_ri).
        if prev_ri is not None and "Q_now" in step_rec:
            n_v = np.array(
                [float(prev_ri.zone_reward_infos[rid].average_occupancy) for rid in room_ids],
                dtype=np.float64,
            )
            Q_now = step_rec["Q_now"]
            Ta1 = step_rec["Ta1"]
            Ta0 = step_rec["Ta0"]
            Qrh = step_rec["Qrh"]
            G = step_rec["G"]
            Tsup = step_rec["Tsup"]
            oat = step_rec["oat"]
            cm = step_rec["cm"]

            dT_now = Ta1 - Ta0
            dT_jump = dT_now - prev_dT
            dQrh_jump = Qrh - prev_Qrh
            nbr_diff = Ta1 - (jt.adj_A @ Ta1)
            d_nbr = nbr_diff - prev_nbr_diff if prev_Ta is not None else np.zeros(V, dtype=np.float64)

            if prev_Q_now is not None:
                dQ_raw = orig_clean_dq(Q_now, prev_Q_now, cm, prev_cm)
                dQ_wlin = orig_clean_dq_det(Q_now, prev_Q_now, cm, prev_cm, dT_now, dT_jump, dQrh_jump, d_nbr)
            else:
                dQ_raw = np.zeros(V, dtype=np.float64)
                dQ_wlin = np.zeros(V, dtype=np.float64)

            Q_list.append(Q_now)
            dQ_raw_list.append(dQ_raw)
            dQ_wlin_list.append(dQ_wlin)
            Qrh_list.append(Qrh)
            G_list.append(G)
            Tsup_list.append(Tsup)
            Ta_list.append(Ta1)
            oat_list.append(oat)
            cm_list.append(cm)
            n_true_list.append(n_v)
            hour_list.append(hr)
            day_list.append(dy)
            fit1_list.append(bool(jt.fit1_done))
            fit2_list.append(bool(jt.fit2_done))

            prev_Q_now = Q_now
            prev_cm = cm
            prev_dT = dT_now
            prev_Qrh = Qrh
            prev_Ta = Ta1
            prev_nbr_diff = nbr_diff

        obs, _, term, trunc, _ = env.step(act)
        prev_ri = captured[0]
        if term or trunc:
            break

    return {
        "scenario": scenario_key,
        "V": V,
        "wall_s": time.perf_counter() - t0,
        "area_m2": jt.area_m2,
        "ext_m": jt.ext_m,
        "int_m": jt.int_m,
        "dead_m": jt.dead_m,
        "adj_A": jt.adj_A,
        "Q": np.asarray(Q_list, dtype=np.float64),
        "dQ_raw": np.asarray(dQ_raw_list, dtype=np.float64),
        "dQ_wlin": np.asarray(dQ_wlin_list, dtype=np.float64),
        "Qrh": np.asarray(Qrh_list, dtype=np.float64),
        "G": np.asarray(G_list, dtype=np.float64),
        "Tsup": np.asarray(Tsup_list, dtype=np.float64),
        "Ta": np.asarray(Ta_list, dtype=np.float64),
        "oat": np.asarray(oat_list, dtype=np.float64),
        "cm": np.asarray(cm_list, dtype=np.float64),
        "n_true": np.asarray(n_true_list, dtype=np.float64),
        "hour": np.asarray(hour_list, dtype=np.float64),
        "day": np.asarray(day_list, dtype=np.int32),
        "fit1": np.asarray(fit1_list, dtype=bool),
        "fit2": np.asarray(fit2_list, dtype=bool),
    }


def build_features_and_targets(tr: dict[str, Any]) -> dict[str, Any]:
    """Build strictly causal lagged HVAC/thermal features per (t, v) without any n_v."""
    Q = tr["Q"]
    dQ_raw = tr["dQ_raw"]
    dQ_wlin = tr["dQ_wlin"]
    Qrh = tr["Qrh"]
    G = tr["G"]
    Tsup = tr["Tsup"]
    Ta = tr["Ta"]
    oat = tr["oat"]
    cm = tr["cm"]
    n_true = tr["n_true"]
    adj_A = tr["adj_A"]
    area = tr["area_m2"]
    ext_m = tr["ext_m"]
    int_m = tr["int_m"]
    dead_m = tr["dead_m"]

    T_len, V = Q.shape

    # Check exact alignment between dQ_raw and dn_true at lags -3..+3 (should peak near +65..70 W!)
    dn0 = np.vstack([np.zeros((1, V)), np.diff(n_true, axis=0)])
    align_info: dict[int, float] = {}
    for lag in range(-3, 4):
        if lag < 0:
            a, b = dQ_raw[-lag:], dn0[:lag]
        elif lag > 0:
            a, b = dQ_raw[:-lag], dn0[lag:]
        else:
            a, b = dQ_raw, dn0
        nz = np.abs(b) > 0.5
        align_info[lag] = round(float(np.median(a[nz] / b[nz])), 2) if np.any(nz) else 0.0
    best_lag = max(align_info, key=lambda k: align_info[k])
    # Shift n_true by best_lag so n_aligned[t] matches Q[t] exactly (e.g. lag=-2 -> n_aligned[t] = n_true[t-2])
    n_aligned = np.zeros_like(n_true)
    if best_lag < 0:
        k = -best_lag
        n_aligned[k:] = n_true[:-k]
        n_aligned[:k] = n_true[:1]
    elif best_lag > 0:
        k = best_lag
        n_aligned[:-k] = n_true[k:]
        n_aligned[-k:] = n_true[-1:]
    else:
        n_aligned[:] = n_true

    dn = np.vstack([np.zeros((1, V)), np.diff(n_aligned, axis=0)])
    dQrh = np.vstack([np.zeros((1, V)), np.diff(Qrh, axis=0)])
    dG = np.vstack([np.zeros((1, V)), np.diff(G, axis=0)])
    dTa = np.vstack([np.zeros((1, V)), np.diff(Ta, axis=0)])
    dT_jump = np.vstack([np.zeros((1, V)), np.diff(dTa, axis=0)])
    Qrh_nbr = Qrh @ adj_A.T
    dQrh_nbr = dQrh @ adj_A.T
    nbr_diff = Ta - (Ta @ adj_A.T)
    d_nbr = np.vstack([np.zeros((1, V)), np.diff(nbr_diff, axis=0)])
    tsup_minus_ta = Tsup - Ta
    q_air = G * tsup_minus_ta
    dq_air = np.vstack([np.zeros((1, V)), np.diff(q_air, axis=0)])
    oat_minus_ta = oat - Ta
    dcm = np.concatenate([[0.0], np.diff(cm)])

    def lag_arr(arr: np.ndarray, k: int) -> np.ndarray:
        if k == 0:
            return arr
        out = np.zeros_like(arr)
        out[k:] = arr[:-k]
        return out

    # Assemble compact, physically grounded causal ARX features [T, V, F]
    area_b = np.broadcast_to(area[None, :], (T_len, V))
    ext_b = np.broadcast_to(ext_m[None, :], (T_len, V))
    int_b = np.broadcast_to(int_m[None, :], (T_len, V))

    # Jump ARX features (~31 features: superset of w_lin + lagged dQrh/Qrh/G/dT/nbr lags)
    feats_jump: list[np.ndarray] = []
    # Current w_lin 5 features
    feats_jump.append(dT_jump * area_b / 100.0)
    feats_jump.append(dQrh / 1000.0)
    feats_jump.append(dTa * ext_b / 10.0)
    feats_jump.append(d_nbr * int_b / 10.0)
    feats_jump.append(dTa * area_b / 100.0)
    # Lagged dQ_rh(t-1 .. t-4) and Q_rh(t .. t-4)
    for k in range(1, 5):
        feats_jump.append(lag_arr(dQrh, k) / 1000.0)
    for k in range(5):
        feats_jump.append(lag_arr(Qrh, k) / 1000.0)
    # Lagged G(t .. t-3) and dG(t .. t-2)
    for k in range(4):
        feats_jump.append(lag_arr(G, k) / 1000.0)
    for k in range(3):
        feats_jump.append(lag_arr(dG, k) / 1000.0)
    # T_sup - T_room, dQ_air(t .. t-2)
    feats_jump.append(tsup_minus_ta / 10.0)
    for k in range(3):
        feats_jump.append(lag_arr(dq_air, k) / 1000.0)
    # Lagged dT_room(t-1 .. t-3) and dT_jump(t-1 .. t-2)
    for k in range(1, 4):
        feats_jump.append(lag_arr(dTa, k))
    for k in range(1, 3):
        feats_jump.append(lag_arr(dT_jump, k))
    # T_oat - T_room and neighbor dQ_rh(t .. t-2)
    feats_jump.append(oat_minus_ta / 20.0)
    for k in range(3):
        feats_jump.append(lag_arr(dQrh_nbr, k) / 1000.0)

    X_j = np.stack(feats_jump, axis=-1)
    X_step_c = X_j - np.median(X_j, axis=1, keepdims=True)

    # Level features add Q_rh(t-5, t-6), Q_air, Qrh_nbr, geometry
    feats_lvl = list(feats_jump) + [
        lag_arr(Qrh, 5) / 1000.0,
        lag_arr(Qrh, 6) / 1000.0,
        q_air / 1000.0,
        Qrh_nbr / 1000.0,
        (oat_minus_ta * ext_b) / 200.0,
        area_b / 100.0,
        ext_b / 10.0,
        int_b / 10.0,
    ]
    X_l = np.stack(feats_lvl, axis=-1)
    X_full = X_l - np.median(X_l, axis=1, keepdims=True)

    # Pure thermal residuals (ground truth occupancy removed at exact lag)
    r_level_raw = Q - 70.0 * n_aligned
    r_level = r_level_raw - np.median(r_level_raw, axis=1, keepdims=True)
    r_jump_raw = dQ_raw - 70.0 * dn
    r_jump_wlin = dQ_wlin - 70.0 * dn

    # Valid mask: after lag warm-up (t >= 10), no comfort_mode transition
    valid = (np.arange(T_len) >= 10)[:, None] & (np.abs(dcm) < 0.5)[:, None]
    valid = np.broadcast_to(valid, (T_len, V)).copy()

    return {
        "align_info": align_info,
        "best_lag": best_lag,
        "X_level": X_full,
        "X_jump": X_step_c,  # step-centered features match step-centered dQ
        "r_level": r_level,
        "r_jump_raw": r_jump_raw,
        "r_jump_wlin": r_jump_wlin,
        "dQrh": dQrh,
        "n_aligned": n_aligned,
        "dn": dn,
        "valid": valid,
        "hour": tr["hour"],
        "day": tr["day"],
    }


def fit_ridge_predict(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    alphas: tuple[float, ...] = (1.0, 10.0, 100.0, 1000.0, 1e4, 1e5),
) -> tuple[np.ndarray, float]:
    """Standardized Ridge regression with simple inner chronological validation for alpha."""
    mu = np.mean(X_tr, axis=0)
    sd = np.std(X_tr, axis=0)
    sd = np.where(sd < 1e-8, 1.0, sd)
    Xs = (X_tr - mu) / sd
    Xte_s = (X_te - mu) / sd
    y_mu = float(np.mean(y_tr))
    yc = y_tr - y_mu

    # Pick alpha using last 25% of training data (strictly causal validation)
    n = len(Xs)
    split = max(int(0.75 * n), 1)
    X1, y1 = Xs[:split], yc[:split]
    X2, y2 = Xs[split:], yc[split:]
    F = Xs.shape[1]
    eye = np.eye(F, dtype=np.float64)

    best_a = alphas[0]
    best_mae = float("inf")
    if len(X2) >= 20:
        xtx1 = X1.T @ X1
        xty1 = X1.T @ y1
        for a in alphas:
            w = np.linalg.solve(xtx1 + a * eye, xty1)
            mae = float(np.mean(np.abs(y2 - X2 @ w)))
            if mae < best_mae:
                best_mae = mae
                best_a = a
    else:
        best_a = 10.0

    w_full = np.linalg.solve((Xs.T @ Xs) + best_a * eye, Xs.T @ yc)
    y_hat = y_mu + Xte_s @ w_full
    return y_hat, best_a


def metrics(res: np.ndarray, orig: np.ndarray | None = None) -> dict[str, float]:
    a = np.abs(res)
    out = {
        "n": int(len(res)),
        "mae": float(np.mean(a)) if len(res) else 0.0,
        "std": float(np.std(res)) if len(res) else 0.0,
        "p95": float(np.percentile(a, 95)) if len(res) else 0.0,
    }
    if orig is not None:
        tainted = np.abs(orig) > 26.0
        nt = int(np.sum(tainted))
        out["n_tainted_gt26"] = nt
        out["frac_tainted_drop_lt20"] = float(np.mean(a[tainted] < 20.0)) if nt > 0 else 0.0
        out["frac_tainted_drop_lt26"] = float(np.mean(a[tainted] < 26.0)) if nt > 0 else 0.0
    return out


def eval_split(
    name: str,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    y_te: np.ndarray,
    high_swing_mask_te: np.ndarray,
    baseline_te: np.ndarray | None = None,
) -> dict[str, Any]:
    y_hat, alpha = fit_ridge_predict(X_tr, y_tr, X_te)
    after = y_te - y_hat
    base = y_te if baseline_te is None else baseline_te

    m_base_all = metrics(base)
    m_after_all = metrics(after, orig=base)

    hs = high_swing_mask_te
    m_base_hs = metrics(base[hs])
    m_after_hs = metrics(after[hs], orig=base[hs])
    return {
        "name": name,
        "alpha": alpha,
        "all_aft": {"base": m_base_all, "ridge": m_after_all},
        "high_swing_aft": {"base": m_base_hs, "ridge": m_after_hs},
    }


def _fmt_row(label: str, d: dict[str, Any]) -> str:
    b, r = d["base"], d["ridge"]
    mae_chg = 100.0 * (r["mae"] - b["mae"]) / max(b["mae"], 1e-9)
    p95_chg = 100.0 * (r["p95"] - b["p95"]) / max(b["p95"], 1e-9)
    return (
        f"  {label:<24} (n={b['n']:>5}, tainted>26W={r['n_tainted_gt26']:>4}): "
        f"MAE {b['mae']:5.1f}->{r['mae']:5.1f}W ({mae_chg:+5.1f}%) | "
        f"std {b['std']:5.1f}->{r['std']:5.1f}W | "
        f"p95 {b['p95']:5.1f}->{r['p95']:5.1f}W ({p95_chg:+5.1f}%) | "
        f"tainted->(<20W:{100*r['frac_tainted_drop_lt20']:4.1f}%, <26W:{100*r['frac_tainted_drop_lt26']:4.1f}%)"
    )


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scenarios", nargs="+", default=list(DEFAULT_SCENARIOS))
    ap.add_argument("--steps", type=int, default=864)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--save-json", type=Path, default=PROJECT_ROOT / "results" / "probe_2d_lag.json")
    args = ap.parse_args()

    t0 = time.perf_counter()
    print(f"Collecting {args.steps}-step traces for {args.scenarios} (workers={args.workers})...", flush=True)
    traces: dict[str, dict[str, Any]] = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker) as pool:
        futs = {pool.submit(collect_trace, sc, args.steps): sc for sc in args.scenarios}
        for fut in concurrent.futures.as_completed(futs):
            tr = fut.result()
            traces[tr["scenario"]] = tr
            print(f"  collected {tr['scenario']} (T={len(tr['Q'])}, V={tr['V']}) in {tr['wall_s']:.1f}s", flush=True)

    datasets = {sc: build_features_and_targets(traces[sc]) for sc in args.scenarios}
    summary: dict[str, Any] = {"steps": args.steps, "within_building": {}, "cross_building": {}}

    for sc in args.scenarios:
        ds = datasets[sc]
        hrs = ds["hour"]
        dys = ds["day"]
        valid = ds["valid"]
        occ_tot = np.sum(ds["n_aligned"], axis=1)

        # Find occupied weekdays present in trace
        occ_days = sorted({int(d) for d in dys[occ_tot > 0.5]})
        # Assign monotonic day index (0, 1, 2, ...) based on day transitions
        day_idx = np.zeros(len(dys), dtype=np.int32)
        for i in range(1, len(dys)):
            day_idx[i] = day_idx[i - 1] + (1 if dys[i] != dys[i - 1] else 0)
        occ_day_idxs = sorted({int(day_idx[i]) for i in range(len(dys)) if occ_tot[i] > 0.5 and hrs[i] >= 13.0})
        test_didx = occ_day_idxs[-1]
        train_didxs = [d for d in sorted(set(day_idx.tolist())) if d < test_didx]

        print(f"\n{'=' * 96}", flush=True)
        print(
            f"SCENARIO: {sc}  |  align(lag->med dQ/dn)={ds['align_info']} (used lag={ds['best_lag']})",
            flush=True,
        )
        print(
            f"  Occupied weekday day_idxs={occ_day_idxs} (weekdays={occ_days}) -> "
            f"TRAIN day_idxs={train_didxs}, TEST day_idx={test_didx} (13:00-19:00)",
            flush=True,
        )

        m_tr = valid & np.isin(day_idx, train_didxs)[:, None]
        m_te_aft = valid & (day_idx == test_didx)[:, None] & ((hrs >= 13.0) & (hrs < 19.0))[:, None]
        hs_mask_full = np.abs(ds["dQrh"]) > 250.0
        hs_te = hs_mask_full[m_te_aft]

        # 1) Level residual r_level = centered(Q_err - 70*n_v)
        res_level = eval_split(
            "level_r_true",
            ds["X_level"][m_tr],
            ds["r_level"][m_tr],
            ds["X_level"][m_te_aft],
            ds["r_level"][m_te_aft],
            hs_te,
        )
        # 2) Jump residual r_jump vs current w_lin baseline (predicting r_jump_raw from causal lagged ARX)
        res_jump_vs_raw = eval_split(
            "jump_vs_raw",
            ds["X_jump"][m_tr],
            ds["r_jump_raw"][m_tr],
            ds["X_jump"][m_te_aft],
            ds["r_jump_raw"][m_te_aft],
            hs_te,
        )
        res_jump_vs_wlin = eval_split(
            "jump_vs_wlin",
            ds["X_jump"][m_tr],
            ds["r_jump_raw"][m_tr],
            ds["X_jump"][m_te_aft],
            ds["r_jump_raw"][m_te_aft],
            hs_te,
            baseline_te=ds["r_jump_wlin"][m_te_aft],
        )
        # 3) Strictly ONLINE-feasible training (dN == 0 steps only, zero n_v needed during training!)
        dN_tot = np.concatenate([[0.0], np.diff(occ_tot)])
        m_tr_dn0 = m_tr & (np.abs(dN_tot) < 0.5)[:, None]
        res_jump_online = eval_split(
            "jump_online_dN0_vs_wlin",
            ds["X_jump"][m_tr_dn0],
            ds["r_jump_raw"][m_tr_dn0],
            ds["X_jump"][m_te_aft],
            ds["r_jump_raw"][m_te_aft],
            hs_te,
            baseline_te=ds["r_jump_wlin"][m_te_aft],
        )

        print("  [A] Level residual r_true = centered(Q_err - 70*n_v) [causal time-split]:", flush=True)
        print(_fmt_row("All afternoon (13-19)", res_level["all_aft"]), flush=True)
        print(_fmt_row("High-swing |dQrh|>250W", res_level["high_swing_aft"]), flush=True)

        print("  [B] 1-step jump residual vs raw dQ_clean [causal time-split]:", flush=True)
        print(_fmt_row("All afternoon (13-19)", res_jump_vs_raw["all_aft"]), flush=True)
        print(_fmt_row("High-swing |dQrh|>250W", res_jump_vs_raw["high_swing_aft"]), flush=True)

        print("  [C] 1-step jump residual vs CURRENT w_lin baseline [causal time-split]:", flush=True)
        print(_fmt_row("All afternoon (13-19)", res_jump_vs_wlin["all_aft"]), flush=True)
        print(_fmt_row("High-swing |dQrh|>250W", res_jump_vs_wlin["high_swing_aft"]), flush=True)

        print("  [D] ONLINE-feasible (trained ONLY on dN==0 steps, 0 labels) vs CURRENT w_lin:", flush=True)
        print(_fmt_row("All afternoon (13-19)", res_jump_online["all_aft"]), flush=True)
        print(_fmt_row("High-swing |dQrh|>250W", res_jump_online["high_swing_aft"]), flush=True)

        summary["within_building"][sc] = {
            "align_info": ds["align_info"],
            "best_lag": ds["best_lag"],
            "train_day_idxs": train_didxs,
            "test_day_idx": test_didx,
            "level": res_level,
            "jump_vs_raw": res_jump_vs_raw,
            "jump_vs_wlin": res_jump_vs_wlin,
            "jump_online_dN0_vs_wlin": res_jump_online,
        }

    # Cross-building transfer: minneapolis -> fairbanks
    if len(args.scenarios) >= 2:
        sc_src, sc_dst = args.scenarios[0], args.scenarios[1]
        ds_s, ds_d = datasets[sc_src], datasets[sc_dst]
        m_src = ds_s["valid"]
        occ_dst = np.sum(ds_d["n_aligned"], axis=1)
        m_dst_aft = ds_d["valid"] & ((ds_d["hour"] >= 13.0) & (ds_d["hour"] < 19.0))[:, None] & (occ_dst > 0.5)[:, None]
        hs_dst = (np.abs(ds_d["dQrh"]) > 250.0)[m_dst_aft]

        xb_level = eval_split(
            "cross_level",
            ds_s["X_level"][m_src],
            ds_s["r_level"][m_src],
            ds_d["X_level"][m_dst_aft],
            ds_d["r_level"][m_dst_aft],
            hs_dst,
        )
        xb_jump_wlin = eval_split(
            "cross_jump_vs_wlin",
            ds_s["X_jump"][m_src],
            ds_s["r_jump_raw"][m_src],
            ds_d["X_jump"][m_dst_aft],
            ds_d["r_jump_raw"][m_dst_aft],
            hs_dst,
            baseline_te=ds_d["r_jump_wlin"][m_dst_aft],
        )
        print(f"\n{'=' * 96}", flush=True)
        print(f"CROSS-BUILDING TRANSFER: {sc_src} -> {sc_dst} (all occupied afternoons)", flush=True)
        print("  [A] Level residual r_true:", flush=True)
        print(_fmt_row("All occupied aft", xb_level["all_aft"]), flush=True)
        print(_fmt_row("High-swing |dQrh|>250W", xb_level["high_swing_aft"]), flush=True)
        print("  [C] 1-step jump residual vs CURRENT w_lin baseline:", flush=True)
        print(_fmt_row("All occupied aft", xb_jump_wlin["all_aft"]), flush=True)
        print(_fmt_row("High-swing |dQrh|>250W", xb_jump_wlin["high_swing_aft"]), flush=True)
        summary["cross_building"][f"{sc_src}->{sc_dst}"] = {
            "level": xb_level,
            "jump_vs_wlin": xb_jump_wlin,
        }

    summary["wall_s"] = time.perf_counter() - t0
    args.save_json.parent.mkdir(parents=True, exist_ok=True)
    args.save_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nProbe completed in {summary['wall_s']:.1f}s. Saved to {args.save_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
