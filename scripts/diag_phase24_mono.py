#!/usr/bin/env python3
"""Phase 24 Diagnostic: Separate actuation/ROM bugs, formulation bugs, and HiGHS solver stalls.

Zero edits to src/mono_mpc/ or rom_mpc_v5_clean.
Hard wall-time budget <= 5 minutes.
Saves raw diagnostic data to results/phase24_mono_diag.json.
"""
from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import contextlib
import json
import re
import sys
import tempfile
import time
import numpy as np
import scipy.sparse as sp
from scipy.optimize import Bounds, LinearConstraint, milp

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from smart_buildings import evaluate
from src.mono_mpc.thermal import StandaloneThermalROM
from src.mono_mpc.adapter import ActionAdapter
from src.mono_mpc.milp_solver import (
    MonolithicMILPSolver, DEFAULT_BLOCKS,
    RA, TD, COP, FAN_EFF, LEAST_FLOW, FMAX_VAV, FMAX_AHU, UMAX,
    C_TANK, TANK_LOSS_UA, TANK_AMB, Q_BURNER_EX, COLD, HOT, COMFORT_SLOPE,
)
from scripts.bench_phase24_mono import extract_oracle_series


@contextlib.contextmanager
def capture_c_stdout():
    """Capture C-level stdout (HiGHS disp=True output) into a string buffer."""
    sys.stdout.flush()
    old_fd = os.dup(1)
    tmp = tempfile.NamedTemporaryFile(mode="w+b", delete=False)
    tmp_path = tmp.name
    tmp.close()
    out_holder = {"text": ""}
    try:
        with open(tmp_path, "wb") as f_out:
            os.dup2(f_out.fileno(), 1)
            try:
                yield out_holder
            finally:
                sys.stdout.flush()
                os.dup2(old_fd, 1)
        out_holder["text"] = Path(tmp_path).read_text(encoding="utf-8", errors="ignore")
    finally:
        os.close(old_fd)
        try:
            os.unlink(tmp_path)
        except OSError:
            pass


def parse_highs_log(log_txt: str) -> dict:
    """Extract compact presolve / LP / MIP summary stats from HiGHS disp=True output."""
    presolve_s = 0.0
    lp_s = 0.0
    mip_s = 0.0
    presolve_str = ""
    # Typical HiGHS lines:
    # "Presolve : 1234 (-567); 2345 (-678); 34567 (-8901)"
    # "Timing ... " or "Solving LP ..." or "Run status : ..."
    # "Total time : 1.23" or "Time: 1.23"
    m_pre = re.search(r"Presolve\s*:\s*([^\r\n]+)", log_txt)
    if m_pre:
        presolve_str = m_pre.group(1).strip()
    # Extract HiGHS timing lines if present
    # Look for "Presolve ... (X.XXs)" or table timestamps at end of MIP lines
    # In HiGHS MIP log, lines end with "  <time>s"
    times_in_log = re.findall(r"\b(\d+\.\d+)s\b", log_txt)
    m_tot = re.search(r"Timing\s+([0-9.]+)", log_txt)
    # Presolve time from first timestamped line after Presolve (e.g., "0.2s" on root LP or presolve line)
    m_pre_t = re.search(r"Presolve.*?(\d+\.\d+)s", log_txt)
    if m_pre_t:
        presolve_s = float(m_pre_t.group(1))
    # Root LP / Simplex time
    m_lp_t = re.search(r"(?:Simplex|IPM|Solving LP|LP).*?(\d+\.\d+)s", log_txt)
    if m_lp_t:
        lp_s = float(m_lp_t.group(1))
    # MIP search time from last node line
    node_times = re.findall(r"^\s*[A-Za-z]?\s*\d+\s+\d+\s+.*?(\d+\.\d+)s\s*$", log_txt, re.MULTILINE)
    if node_times:
        mip_s = float(node_times[-1])
        if lp_s == 0.0 and len(node_times) >= 1:
            lp_s = float(node_times[0])
    # Also grab last 3 meaningful summary lines
    summary_lines = [
        ln.strip() for ln in log_txt.splitlines()
        if any(k in ln for k in ("Presolve", "Solving report", "Status", "Primal bound", "Dual bound", "Gap", "Timing", "Nodes"))
    ]
    return dict(
        presolve_s=presolve_s,
        lp_s=lp_s,
        mip_s=mip_s,
        presolve_str=presolve_str,
        summary=" | ".join(summary_lines[-4:])[:240],
    )


def build_and_solve_milp_ablation(
    slv: MonolithicMILPSolver,
    x0: np.ndarray,
    Tw0: float,
    T_out_steps: np.ndarray,
    N_occ_steps: np.ndarray,
    office_steps: np.ndarray,
    wE_steps: np.ndarray,
    wG_steps: np.ndarray,
    bias_z: np.ndarray,
    dres_mode: str = "full",   # "full", "diag", "zero"
    solve_mode: str = "MILP",  # "LP", "MILP"
    time_limit: float = 30.0,
    force_ahu0_on: bool = False,
) -> dict:
    """In-memory ablation of MonolithicMILPSolver.solve() with nnz breakdown & HiGHS timing."""
    t0 = time.perf_counter()
    B, nz, na, nm, K = slv.B, slv.nz, slv.na, slv.nm, slv.K
    blks = np.asarray(slv.blocks, dtype=np.int64)
    starts = np.concatenate([[0], np.cumsum(blks[:-1])])
    ends = np.cumsum(blks)
    bias = np.asarray(bias_z, dtype=np.float64)

    T_out_b = np.array([T_out_steps[s:e].mean() for s, e in zip(starts, ends)])
    wE_b = np.array([wE_steps[s:e].mean() for s, e in zip(starts, ends)])
    wG_b = np.array([wG_steps[s:e].mean() for s, e in zip(starts, ends)])
    q_int_b = np.zeros((B, nz), dtype=np.float64)
    w_comf_b = np.zeros((B, nz), dtype=np.float64)
    for bi, (s, e) in enumerate(zip(starts, ends)):
        occ_slice = N_occ_steps[s:e]
        off_slice = office_steps[s:e]
        q_int_b[bi] = (
            10.0 * slv.rom.zone_areas * np.where(off_slice, 1.0, 0.2).mean()
            + 70.0 * occ_slice.mean(axis=0)
        )
        ntot = occ_slice.sum(axis=1)
        occ_m = ntot > 0
        if occ_m.any():
            w_comf_b[bi] = COMFORT_SLOPE * (occ_slice[occ_m] / ntot[occ_m, None]).sum(axis=0)

    T0_z = slv.rom.C_z @ x0 + bias
    T_ref = np.tile(np.clip(T0_z, 290.0, 300.0), (B, 1))
    Tw_ref = np.full(B, max(Tw0, 325.0))
    use_hws = (slv.mode_regime == "heat")

    # Select D_q / D_o according to dres_mode
    if dres_mode == "full":
        D_q = slv.D_q.copy()
        D_o = slv.D_o.copy()
    elif dres_mode == "diag":
        D_q = np.diag(np.diag(slv.D_q))
        D_o = slv.D_o.copy()
    elif dres_mode == "zero":
        D_q = np.zeros_like(slv.D_q)
        D_o = np.zeros_like(slv.D_o)
    else:
        raise ValueError(dres_mode)

    off = 0
    def _alloc(shape):
        nonlocal off
        sz = int(np.prod(shape))
        sl = slice(off, off + sz)
        off += sz
        return sl

    sl_zm = _alloc((B, nm))
    sl_Tz = _alloc((B, nz))
    sl_qh = _alloc((B, nz))
    sl_s = _alloc((B, na, K))
    sl_m = _alloc((B, nz, K))
    sl_Fm = _alloc((B, na))
    sl_pf = _alloc((B, na))
    sl_rh = _alloc((B, nz)) if use_hws else None
    sl_dlo = _alloc((B, nz))
    sl_dhi = _alloc((B, nz))
    sl_dlo2 = _alloc((B, nz))
    sl_dhi2 = _alloc((B, nz))
    sl_Tw = _alloc((B,)) if use_hws else None
    sl_Qb = _alloc((B,)) if use_hws else None
    sl_pp = _alloc((B,)) if use_hws else None
    n_vars = off

    lb = np.zeros(n_vars, dtype=np.float64)
    ub = np.full(n_vars, np.inf, dtype=np.float64)
    integrality = np.zeros(n_vars, dtype=np.int8)
    c_obj = np.zeros(n_vars, dtype=np.float64)

    lb[sl_zm] = -1e7; ub[sl_zm] = 1e7
    lb[sl_Tz] = 240.0; ub[sl_Tz] = 340.0
    lb[sl_qh] = -2e5; ub[sl_qh] = 2e5
    ub[sl_s] = 1.0
    if solve_mode == "MILP":
        integrality[sl_s] = 1
    ub[sl_m] = FMAX_VAV; ub[sl_Fm] = FMAX_VAV
    ub[sl_dlo] = 5.0; ub[sl_dhi] = 5.0
    if use_hws:
        lb[sl_Tw] = 310.0; ub[sl_Tw] = 350.0

    T_sup_bhk = np.zeros((B, na, K), dtype=np.float64)
    chill_w_bhk = np.zeros((B, na, K), dtype=np.float64)
    rec_bhk = np.zeros((B, na, K), dtype=np.float64)
    for b in range(B):
        for h in range(na):
            T_ret_h = float(T_ref[b, slv.ahu_zones[h]].mean())
            for k in range(K):
                r = slv.rec_grid[k]
                if slv.mode_regime != "heat" and k == K - 1 and T_out_b[b] < T_ret_h - 0.5:
                    r = 0.0
                rec_bhk[b, h, k] = r
                T_mix = r * T_ret_h + (1.0 - r) * T_out_b[b]
                T_sup = min(T_mix, slv.sat_grid[k])
                T_sup_bhk[b, h, k] = T_sup
                chill_w_bhk[b, h, k] = RA * max(T_mix - T_sup, 0.0) / COP

    c_obj[sl_pf] = np.repeat(blks * wE_b, na)
    chill_z = chill_w_bhk[:, slv.z_to_ahu, :]
    c_obj[sl_m] = (blks[:, None, None] * wE_b[:, None, None] * chill_z).ravel()
    c_obj[sl_dlo] = w_comf_b.ravel()
    c_obj[sl_dhi] = w_comf_b.ravel()
    c_obj[sl_dlo2] = (3.0 * w_comf_b).ravel()
    c_obj[sl_dhi2] = (3.0 * w_comf_b).ravel()
    if use_hws:
        c_obj[sl_Qb] = blks * wG_b
        c_obj[sl_pp] = blks * wE_b

    # Optionally force AHU 0 ON during occupied blocks (sanity check)
    if force_ahu0_on:
        for b in range(B):
            if w_comf_b[b, slv.ahu_zones[0]].sum() > 0.0:
                lb[sl_s.start + (b * na + 0) * K + 0] = 1.0

    R_chunks, C_chunks, V_chunks = [], [], []
    LB_chunks, UB_chunks = [], []
    row_cur = 0
    nnz_by_block = {}

    def _add_block(tag, r_arr, c_arr, v_arr, lo_arr, hi_arr, n_rows):
        nonlocal row_cur
        R_chunks.append(r_arr + row_cur)
        C_chunks.append(c_arr)
        V_chunks.append(v_arr)
        LB_chunks.append(lo_arr)
        UB_chunks.append(hi_arr)
        row_cur += n_rows
        nnz_by_block[tag] = nnz_by_block.get(tag, 0) + len(v_arr)

    z0_m = slv.P_inv_k @ x0
    n_bz = B * nz
    n_bzk = B * nz * K
    ar_bz = np.arange(n_bz, dtype=np.int64)
    r_m = np.repeat(ar_bz, K)
    c_m = sl_m.start + np.arange(n_bzk, dtype=np.int64)

    # 0. q_hvac def
    air_gain = RA * (T_sup_bhk[:, slv.z_to_ahu, :] - T_ref[:, :, None])
    rr_q = [ar_bz, r_m]
    cc_q = [sl_qh.start + ar_bz, c_m]
    vv_q = [np.ones(n_bz), -air_gain.ravel()]
    if use_hws:
        rr_q.append(ar_bz); cc_q.append(sl_rh.start + ar_bz); vv_q.append(-np.ones(n_bz))
    _add_block("q_hvac_def", np.concatenate(rr_q), np.concatenate(cc_q), np.concatenate(vv_q), np.zeros(n_bz), np.zeros(n_bz), n_bz)

    # 1. Modal dynamics
    nnz_A = 0
    nnz_B = 0
    for b in range(B):
        L = int(blks[b])
        lam_L, Bq_L, Bo_L = slv._modal_blk[L]
        rhs = Bo_L * T_out_b[b] + Bq_L @ q_int_b[b]
        if b == 0:
            rhs = rhs + lam_L * z0_m
        rr = [np.arange(nm, dtype=np.int64)]
        cc = [sl_zm.start + b * nm + np.arange(nm, dtype=np.int64)]
        vv = [np.ones(nm)]
        nnz_A += nm
        if b > 0:
            rr.append(np.arange(nm, dtype=np.int64))
            cc.append(sl_zm.start + (b - 1) * nm + np.arange(nm, dtype=np.int64))
            vv.append(-lam_L)
            nnz_A += nm
        thr = 2e-3 * np.maximum(np.abs(Bq_L).max(axis=1, keepdims=True), 1e-12)
        ri, zi = np.nonzero(np.abs(Bq_L) >= thr)
        if len(ri):
            rr.append(ri); cc.append(sl_qh.start + b * nz + zi); vv.append(-Bq_L[ri, zi])
            nnz_B += len(ri)
        _add_block("modal_dyn", np.concatenate(rr), np.concatenate(cc), np.concatenate(vv), rhs, rhs, nm)
    nnz_by_block["modal_A"] = nnz_A
    nnz_by_block["modal_B"] = nnz_B

    # 2. Zone temp output
    thr_c = 2e-3 * np.maximum(np.abs(slv.C_m).max(axis=1, keepdims=True), 1e-12)
    ri_c, mi_c = np.nonzero(np.abs(slv.C_m) >= thr_c)
    thr_d = 5e-3 * np.maximum(np.abs(D_q).max(axis=1, keepdims=True), 1e-12)
    ri_d, zi_d = np.nonzero(np.abs(D_q) >= thr_d) if dres_mode != "zero" else (np.array([], dtype=int), np.array([], dtype=int))
    nnz_C = 0
    nnz_D = 0
    for b in range(B):
        rhs = bias + D_o * T_out_b[b] + D_q @ q_int_b[b]
        rr = [np.arange(nz, dtype=np.int64), ri_c]
        cc = [sl_Tz.start + b * nz + np.arange(nz, dtype=np.int64), sl_zm.start + b * nm + mi_c]
        vv = [np.ones(nz), -slv.C_m[ri_c, mi_c]]
        nnz_C += nz + len(ri_c)
        if len(ri_d):
            rr.append(ri_d); cc.append(sl_qh.start + b * nz + zi_d); vv.append(-D_q[ri_d, zi_d])
            nnz_D += len(ri_d)
        _add_block("Tz_out", np.concatenate(rr), np.concatenate(cc), np.concatenate(vv), rhs, rhs, nz)
    nnz_by_block["Tz_C"] = nnz_C
    nnz_by_block["Tz_Dres"] = nnz_D

    # 3. Comfort
    bz_occ = np.flatnonzero(w_comf_b.ravel() > 0.0)
    if len(bz_occ):
        n_c = len(bz_occ)
        ar = np.arange(n_c, dtype=np.int64)
        _add_block("comfort", np.concatenate([ar, ar, ar]),
                   np.concatenate([sl_Tz.start + bz_occ, sl_dlo.start + bz_occ, sl_dlo2.start + bz_occ]),
                   np.ones(3 * n_c), np.full(n_c, COLD), np.full(n_c, np.inf), n_c)
        _add_block("comfort", np.concatenate([ar, ar, ar]),
                   np.concatenate([sl_Tz.start + bz_occ, sl_dhi.start + bz_occ, sl_dhi2.start + bz_occ]),
                   np.concatenate([np.ones(n_c), -np.ones(2 * n_c)]), np.full(n_c, -np.inf), np.full(n_c, HOT), n_c)

    # 4. AHU & VAV
    if K > 1:
        n_bh = B * na
        _add_block("ahu_vav", np.repeat(np.arange(n_bh, dtype=np.int64), K),
                   sl_s.start + np.arange(n_bh * K, dtype=np.int64),
                   np.ones(n_bh * K), np.zeros(n_bh), np.ones(n_bh), n_bh)

    ar = np.arange(n_bzk, dtype=np.int64)
    b_idx = np.repeat(np.arange(B, dtype=np.int64), nz * K)
    z_idx = np.tile(np.repeat(np.arange(nz, dtype=np.int64), K), B)
    k_idx = np.tile(np.arange(K, dtype=np.int64), B * nz)
    h_idx = slv.z_to_ahu[z_idx]
    m_col = sl_m.start + ar
    s_col = sl_s.start + (b_idx * na + h_idx) * K + k_idx
    _add_block("ahu_vav", np.concatenate([ar, ar]), np.concatenate([m_col, s_col]),
               np.concatenate([np.ones(n_bzk), np.full(n_bzk, -LEAST_FLOW)]), np.zeros(n_bzk), np.full(n_bzk, np.inf), n_bzk)
    _add_block("ahu_vav", np.concatenate([ar, ar]), np.concatenate([m_col, s_col]),
               np.concatenate([np.ones(n_bzk), np.full(n_bzk, -FMAX_VAV)]), np.full(n_bzk, -np.inf), np.zeros(n_bzk), n_bzk)

    b_bz = np.repeat(np.arange(B, dtype=np.int64), nz)
    h_bz = slv.z_to_ahu[np.tile(np.arange(nz, dtype=np.int64), B)]
    fm_col = sl_Fm.start + b_bz * na + h_bz
    _add_block("ahu_vav", np.concatenate([ar_bz, r_m]), np.concatenate([fm_col, c_m]),
               np.concatenate([np.ones(n_bz), -np.ones(n_bzk)]), np.zeros(n_bz), np.full(n_bz, np.inf), n_bz)
    _add_block("ahu_vav", np.concatenate([r_m, ar_bz]), np.concatenate([c_m, fm_col]),
               np.concatenate([np.ones(n_bzk), np.full(n_bz, -0.1)]), np.zeros(n_bz), np.full(n_bz, np.inf), n_bz)

    n_bh = B * na
    ar_bh = np.arange(n_bh, dtype=np.int64)
    bh_of_bzk = b_idx * na + h_idx
    bh_of_bhk = np.repeat(ar_bh, K)
    _add_block("ahu_vav", np.concatenate([bh_of_bzk, bh_of_bhk]),
               np.concatenate([m_col, sl_s.start + np.arange(n_bh * K, dtype=np.int64)]),
               np.concatenate([np.ones(n_bzk), np.full(n_bh * K, -FMAX_AHU)]), np.full(n_bh, -np.inf), np.zeros(n_bh), n_bh)

    fan_c0 = 200.0 * (2.0 - rec_bhk[b_idx, h_idx, k_idx]) / FAN_EFF
    _add_block("fan", np.concatenate([ar_bh, bh_of_bzk]), np.concatenate([sl_pf.start + ar_bh, m_col]),
               np.concatenate([np.ones(n_bh), -fan_c0]), np.zeros(n_bh), np.full(n_bh, np.inf), n_bh)

    nz_per_h = np.array([len(zs) for zs in slv.ahu_zones], dtype=np.float64)
    r_nom_bh = rec_bhk[:, :, 0].ravel()
    k_fan_bh = (2.0 - r_nom_bh) / FAN_EFF
    nz_bh = np.tile(nz_per_h, B)
    for fm0 in (0.90, 1.35, 1.80):
        m0 = 0.45 * nz_bh * fm0
        p0 = k_fan_bh * m0 * 500.0 * fm0 * fm0
        dp_dm = k_fan_bh * 500.0 * fm0 * fm0
        dp_dfm = k_fan_bh * m0 * 1000.0 * fm0
        rhs_f = p0 - dp_dm * m0 - dp_dfm * fm0
        _add_block("fan", np.concatenate([ar_bh, ar_bh, bh_of_bzk]),
                   np.concatenate([sl_pf.start + ar_bh, sl_Fm.start + ar_bh, m_col]),
                   np.concatenate([np.ones(n_bh), -dp_dfm, -dp_dm[bh_of_bzk]]),
                   rhs_f, np.full(n_bh, np.inf), n_bh)

    # 5. HWS
    if use_hws:
        cap_air = RA * np.maximum(TD - T_sup_bhk[b_idx, h_idx, k_idx], 0.0)
        _add_block("hws", np.concatenate([ar_bz, r_m]), np.concatenate([sl_rh.start + ar_bz, c_m]),
                   np.concatenate([np.ones(n_bz), -cap_air]), np.full(n_bz, -np.inf), np.zeros(n_bz), n_bz)
        ub[sl_rh] = (UMAX * np.maximum(Tw_ref[:, None] - T_sup_bhk[:, slv.z_to_ahu, 0], 1.0)).ravel()

        ar_b = np.arange(B, dtype=np.int64)
        c_dt = C_TANK / (blks * 300.0)
        rhs_tw = np.full(B, TANK_LOSS_UA * TANK_AMB)
        rhs_tw[0] += c_dt[0] * Tw0
        rr_tw = [ar_b, ar_b, b_bz]
        cc_tw = [sl_Tw.start + ar_b, sl_Qb.start + ar_b, sl_rh.start + ar_bz]
        vv_tw = [c_dt + TANK_LOSS_UA, -np.ones(B), np.ones(n_bz)]
        if B > 1:
            rr_tw.append(ar_b[1:]); cc_tw.append(sl_Tw.start + ar_b[:-1]); vv_tw.append(-c_dt[1:])
        _add_block("hws", np.concatenate(rr_tw), np.concatenate(cc_tw), np.concatenate(vv_tw), rhs_tw, rhs_tw, B)
        _add_block("hws", np.concatenate([ar_b, ar_b, b_bz]),
                   np.concatenate([sl_Qb.start + ar_b, sl_Tw.start + ar_b, sl_rh.start + ar_bz]),
                   np.concatenate([np.ones(B), np.full(B, -TANK_LOSS_UA), -np.ones(n_bz)]),
                   np.full(B, -np.inf), np.full(B, Q_BURNER_EX - TANK_LOSS_UA * TANK_AMB), B)
        _add_block("hws", np.concatenate([ar_b, b_bz]),
                   np.concatenate([sl_pp.start + ar_b, sl_rh.start + ar_bz]),
                   np.concatenate([np.ones(B), np.full(n_bz, -0.002)]), np.zeros(B), np.full(B, np.inf), B)

    A_csc = sp.csc_matrix(
        (np.concatenate(V_chunks), (np.concatenate(R_chunks), np.concatenate(C_chunks))),
        shape=(row_cur, n_vars),
    )
    with capture_c_stdout() as cap:
        res = milp(
            c=c_obj,
            integrality=integrality,
            bounds=Bounds(lb, ub),
            constraints=LinearConstraint(A_csc, np.concatenate(LB_chunks), np.concatenate(UB_chunks)),
            options={"mip_rel_gap": 0.005, "time_limit": time_limit, "disp": True},
        )
    wall_ms = (time.perf_counter() - t0) * 1000.0
    hinfo = parse_highs_log(cap["text"])

    on_pct = 0.0
    on_k0 = 0.0
    comf_obj = 0.0
    ener_obj = 0.0
    if res.x is not None:
        sol = res.x
        s_sol = sol[sl_s].reshape(B, na, K)
        y_blk = s_sol.sum(axis=2)
        on_pct = float(100.0 * (y_blk >= 0.5).mean()) if solve_mode == "MILP" else float(100.0 * y_blk.mean())
        on_k0 = float((y_blk[0] >= 0.5).mean()) if solve_mode == "MILP" else float(y_blk[0].mean())
        comf_obj = float(
            np.dot(c_obj[sl_dlo], sol[sl_dlo]) + np.dot(c_obj[sl_dhi], sol[sl_dhi])
            + np.dot(c_obj[sl_dlo2], sol[sl_dlo2]) + np.dot(c_obj[sl_dhi2], sol[sl_dhi2])
        )
        ener_obj = float(res.fun - comf_obj)

    # Objective coefficient ranges for sanity check
    c_comf_nz = c_obj[sl_dlo][c_obj[sl_dlo] > 0]
    c_pf = c_obj[sl_pf]
    c_m_nz = c_obj[sl_m][c_obj[sl_m] > 0]
    c_ranges = dict(
        comf=(float(c_comf_nz.min()), float(c_comf_nz.max())) if len(c_comf_nz) else (0.0, 0.0),
        fan=(float(c_pf.min()), float(c_pf.max())),
        chill=(float(c_m_nz.min()), float(c_m_nz.max())) if len(c_m_nz) else (0.0, 0.0),
        boiler=(float(c_obj[sl_Qb].min()), float(c_obj[sl_Qb].max())) if use_hws else (0.0, 0.0),
    )

    return dict(
        dres_mode=dres_mode,
        solve_mode=solve_mode,
        n_vars=n_vars,
        n_bin=int(integrality.sum()),
        n_con=row_cur,
        nnz=int(A_csc.nnz),
        nnz_by_block=nnz_by_block,
        wall_ms=wall_ms,
        status=int(res.status),
        fun=float(res.fun) if res.fun is not None else float("nan"),
        mip_gap=float(getattr(res, "mip_gap", 0.0)) if hasattr(res, "mip_gap") and res.mip_gap is not None else float("nan"),
        on_pct=on_pct,
        on_k0=on_k0,
        comf_obj=comf_obj,
        ener_obj=ener_obj,
        presolve_s=hinfo["presolve_s"],
        lp_s=hinfo["lp_s"],
        mip_s=hinfo["mip_s"],
        highs_summary=hinfo["summary"],
        c_ranges=c_ranges,
        sol_y=res.x[sl_s].reshape(B, na, K).sum(2).tolist() if res.x is not None else None,
        sol_m=res.x[sl_m].reshape(B, nz, K).sum(2).tolist() if res.x is not None else None,
        sol_rh=res.x[sl_rh].reshape(B, nz).tolist() if (res.x is not None and use_hws) else None,
        sol_Tw=res.x[sl_Tw].tolist() if (res.x is not None and use_hws) else None,
    )


def main():
    t_start = time.perf_counter()
    print("=" * 100)
    print("CHECK 0 — AUDIT results/phase24_mono_milp_gate.json")
    print("=" * 100)
    p24 = json.loads((PROJECT_ROOT / "results" / "phase24_mono_milp_gate.json").read_text(encoding="utf-8"))
    print("  Per-solve logs were NOT saved in phase24_mono_milp_gate.json (aggregate episode stats only).")
    for sc in ("building_holdout_0704/minneapolis_h1", "building_holdout_0710/phoenix_h2"):
        tb = p24["test_b"][sc]
        print(f"  {sc}: TL%={tb['tl_hit_pct']:.2f}%, mean_mip_gap={tb['mean_mip_gap']}, ON%={tb['ahu_on_pct']:.1f}%, med_ms={tb['med_solve_ms']:.1f}")

    diag_out = {"check1": {}, "check2": {}, "check3": {}}

    for sc_id, regime in (("building_holdout_0704/minneapolis_h1", "heat"), ("building_holdout_0710/phoenix_h2", "cool")):
        print("\n" + "=" * 100)
        print(f"SCENARIO: {sc_id} (regime={regime})")
        print("=" * 100)
        sc_dir = PROJECT_ROOT / "smart_buildings" / "eval_splits" / "holdout_gen" / sc_id
        env = evaluate.load_hybrid_environment(sc_dir / "config.gin")
        env.metrics_path = None
        env._occupancy_normalization_constant = 125.0
        obs, _ = env.reset()
        md = evaluate.create_building_meta_data(env, sc_dir)

        ad = ActionAdapter(md)
        rom = StandaloneThermalROM.from_sbsim(env, md, n_wall_modes=12)
        toa_t, N_occ, off_l, wE, wG = extract_oracle_series(env, ad.zones, ad.na, 600, pad=320)
        slv = MonolithicMILPSolver(rom, ad.ahu_zones, regime, DEFAULT_BLOCKS, 0.005, 30.0, max_modes=24)

        # ---- CHECK 1: Forced 6h (72-step) open-loop step response ----
        print("\n--- CHECK 1: Forced 6h (72-step) Open-Loop Step Response ---")
        rf = env.reward_function
        orig_cr = rf.compute_reward
        last_ri = [None]
        def _wrap_cr(ri, _orig=orig_cr):
            last_ri[0] = ri
            return _orig(ri)
        rf.compute_reward = _wrap_cr

        rom_full = StandaloneThermalROM(rom.A_d, rom.B_q, rom.B_o, rom.C_z, rom.zone_names, rom.zone_areas, rom.V_air, rom.n_basis)
        rom_full.x = rom.x.copy()
        z_trunc = slv.P_inv_k @ rom.x

        T_sbsim_hist = []
        T_full_hist = []
        T_trunc_hist = []
        q_rom_list = []
        q_sim_coil_list = []

        for k in range(72):
            T_obs, toa_obs, Tw_obs, _ = ad.parse_obs(obs)
            T_sbsim_hist.append(T_obs)
            if regime == "heat":
                act, dbg = ad.encode(
                    y_ahu=np.ones(ad.na), sat_ahu=np.full(ad.na, 305.0), rec_ahu=np.full(ad.na, 0.7),
                    m_zone=np.full(ad.nz, 0.8), q_rh_zone=np.full(ad.nz, 12000.0), tws=345.0,
                    T_obs=T_obs, T_out=toa_obs, Tw_obs=Tw_obs,
                )
            else:
                act, dbg = ad.encode(
                    y_ahu=np.ones(ad.na), sat_ahu=np.full(ad.na, 285.0), rec_ahu=np.full(ad.na, 0.7),
                    m_zone=np.full(ad.nz, 0.8), q_rh_zone=np.zeros(ad.nz), tws=310.0,
                    T_obs=T_obs, T_out=toa_obs, Tw_obs=Tw_obs,
                )
            q_int = 10.0 * rom.zone_areas * (1.0 if off_l[k] else 0.2) + 70.0 * N_occ[k]
            q_tot = q_int + dbg["q_net"]
            T_f = rom_full.step(q_tot, toa_obs)
            z_trunc = slv.lam * z_trunc + slv.Bq_m @ q_tot + slv.Bo_m * toa_obs
            T_tr = slv.C_m @ z_trunc + slv.D_q @ q_tot + slv.D_o * toa_obs
            T_full_hist.append(T_f)
            T_trunc_hist.append(T_tr)
            q_rom_list.append(float(dbg["q_net"].sum() / 1e3))

            obs, _, _, _, _ = env.step(act)
            ri = last_ri[0]
            if regime == "heat":
                sim_th_kw = sum(v.natural_gas_heating_energy_rate for v in ri.boiler_reward_infos.values()) / 1e3
            else:
                sim_th_kw = -sum(v.air_conditioning_electrical_energy_rate for v in ri.air_handler_reward_infos.values()) * COP / 1e3
            q_sim_coil_list.append(sim_th_kw)

        T_last, _, _, _ = ad.parse_obs(obs)
        T_sbsim_hist.append(T_last)
        T_s = np.array(T_sbsim_hist)
        T_f = np.array(T_full_hist)
        T_tr = np.array(T_trunc_hist)

        # Account for 1-step sensor lag: T_f[k] predicts T_s[k+2]
        err_full = np.abs(T_f[:-1] - T_s[2:])
        err_trunc = np.abs(T_tr[:-1] - T_s[2:])
        dT_sim = float(T_s[-1].mean() - T_s[0].mean())
        dT_full = float(T_f[-2].mean() - T_s[0].mean())
        dT_trunc = float(T_tr[-2].mean() - T_s[0].mean())
        c1 = dict(
            dT_sbsim=dT_sim, dT_rom_full=dT_full, dT_rom_trunc=dT_trunc,
            step1_mae_full=float(err_full[0].mean()),
            roll6h_mae_full=float(err_full.mean()), max_err_full=float(err_full.max()),
            roll6h_mae_trunc=float(err_trunc.mean()), max_err_trunc=float(err_trunc.max()),
            mean_q_rom_kW=float(np.mean(q_rom_list)), mean_q_sim_coil_kW=float(np.mean(q_sim_coil_list)),
        )
        diag_out["check1"][sc_id] = c1
        print(f"  dT (6h mean): sbsim={dT_sim:+.3f}K | rom_full={dT_full:+.3f}K | rom_trunc={dT_trunc:+.3f}K")
        print(f"  rom_full : 1-step MAE={c1['step1_mae_full']:.4f}K | 6h MAE={c1['roll6h_mae_full']:.4f}K | max={c1['max_err_full']:.4f}K")
        print(f"  rom_trunc: 6h MAE={c1['roll6h_mae_trunc']:.4f}K | max={c1['max_err_trunc']:.4f}K")
        print(f"  Power (mean kW): ROM q_net={c1['mean_q_rom_kW']:+.1f} kW | sbsim coil/boiler={c1['mean_q_sim_coil_kW']:+.1f} kW")

        # ---- CHECK 2: Single Occupied-Midday Solve Ablation (2 x 3) ----
        print("\n--- CHECK 2: Single Occupied-Midday Solve Ablation (Day 2 ~10:00 after free-float) ---")
        # Reset env and free-float to k = 336 (Day 2, 10:00 local)
        obs, _ = env.reset()
        rom.reset(294.0)
        a_off = {"continuous_action": np.zeros(ad.nc, np.float32), "discrete_action": np.zeros(ad.nd, np.int32)}
        T_pred_hist = []
        k_target = 336
        for k in range(k_target):
            T_obs, toa_obs, Tw_obs, _ = ad.parse_obs(obs)
            if k >= 2 and len(T_pred_hist) >= 2:
                err_lag = T_obs - T_pred_hist[-2]
                rom.bias = 0.85 * rom.bias + 0.15 * np.clip(err_lag, -0.5, 0.5)
                C_a = rom.C_z[:, : rom.n_basis]
                rom.x[: rom.n_basis] += 0.35 * np.linalg.lstsq(C_a, err_lag, rcond=None)[0]
            q_int = 10.0 * rom.zone_areas * (1.0 if off_l[k] else 0.2) + 70.0 * N_occ[k]
            T_pred_hist.append(rom.step(q_int, toa_obs))
            obs, _, _, _, _ = env.step(a_off)
        T_obs, toa_obs, Tw_obs, cnt_obs = ad.parse_obs(obs)
        print(f"  Snapshot k={k_target}: T_obs mean={T_obs.mean():.2f}K [min={T_obs.min():.2f}, max={T_obs.max():.2f}], "
              f"toa={toa_obs:.2f}K, Tw={Tw_obs:.2f}K, N_occ={N_occ[k_target].sum():.0f}")

        H_len = sum(DEFAULT_BLOCKS)
        runs_c2 = []
        print(f"  {'dres':6s} | {'mode':4s} | {'n_var':>5s} | {'n_bin':>5s} | {'n_con':>5s} | {'nnz':>7s} | {'ms':>7s} | {'st':>2s} | {'fun':>9s} | {'gap':>6s} | {'ON%':>5s} | {'ON0':>4s} | {'comf':>8s} | {'ener':>8s} | {'pre/lp/mip s':>14s}")
        print("  " + "-" * 130)
        printed_nnz = False
        any_zero_on = False
        for dres in ("full", "diag", "zero"):
            for smode in ("LP", "MILP"):
                r2 = build_and_solve_milp_ablation(
                    slv, rom.x, Tw_obs,
                    toa_t[k_target : k_target + H_len],
                    N_occ[k_target : k_target + H_len],
                    off_l[k_target : k_target + H_len],
                    wE[k_target : k_target + H_len],
                    wG[k_target : k_target + H_len],
                    rom.bias,
                    dres_mode=dres, solve_mode=smode, time_limit=30.0,
                )
                runs_c2.append({k: v for k, v in r2.items() if not k.startswith("sol_")})
                if r2["on_pct"] == 0.0:
                    any_zero_on = True
                print(
                    f"  {dres:6s} | {smode:4s} | {r2['n_vars']:5d} | {r2['n_bin']:5d} | {r2['n_con']:5d} | {r2['nnz']:7d} | "
                    f"{r2['wall_ms']:7.1f} | {r2['status']:2d} | {r2['fun']:9.4f} | {r2['mip_gap']:6.3f} | "
                    f"{r2['on_pct']:5.1f} | {r2['on_k0']:4.2f} | {r2['comf_obj']:8.4f} | {r2['ener_obj']:8.4f} | "
                    f"{r2['presolve_s']:.2f}/{r2['lp_s']:.2f}/{r2['mip_s']:.2f}"
                )
                if smode == "MILP":
                    print(f"    HiGHS[{dres}]: {r2['highs_summary']}")
                if not printed_nnz and dres == "full" and smode == "LP":
                    printed_nnz = True
                    nb = r2["nnz_by_block"]
                    print(f"    NNZ breakdown (full): A={nb.get('modal_A',0)}, B={nb.get('modal_B',0)}, C={nb.get('Tz_C',0)}, "
                          f"D_res={nb.get('Tz_Dres',0)}, q_def={nb.get('q_hvac_def',0)}, ahu_vav={nb.get('ahu_vav',0)}, "
                          f"fan={nb.get('fan',0)}, comf={nb.get('comfort',0)}, hws={nb.get('hws',0)}")

        sanity = None
        if any_zero_on:
            r_on = build_and_solve_milp_ablation(
                slv, rom.x, Tw_obs,
                toa_t[k_target : k_target + H_len], N_occ[k_target : k_target + H_len],
                off_l[k_target : k_target + H_len], wE[k_target : k_target + H_len],
                wG[k_target : k_target + H_len], rom.bias,
                dres_mode="zero", solve_mode="LP", time_limit=10.0, force_ahu0_on=True,
            )
            sanity = dict(
                forced_ahu0_lp_status=r_on["status"],
                forced_ahu0_lp_fun=r_on["fun"],
                forced_ahu0_comf=r_on["comf_obj"],
                forced_ahu0_ener=r_on["ener_obj"],
                c_ranges=r_on["c_ranges"],
            )
            print(f"  SANITY DUMP (zero_ON triggered): forced_AHU0 LP st={r_on['status']}, fun={r_on['fun']:.4f} "
                  f"(comf={r_on['comf_obj']:.4f}, ener={r_on['ener_obj']:.4f}) | c_ranges={r_on['c_ranges']}")

        diag_out["check2"][sc_id] = dict(runs=runs_c2, sanity=sanity)
        env.close()

    # ---- CHECK 3: Gated Cheap Day-2 Check ----
    print("\n" + "=" * 100)
    print("CHECK 3 — GATED CHEAP DAY-2 CHECK (replan_every=12, time_limit=5.0s)")
    print("=" * 100)
    passed_any = False
    for sc_id, regime in (("building_holdout_0704/minneapolis_h1", "heat"), ("building_holdout_0710/phoenix_h2", "cool")):
        c1 = diag_out["check1"][sc_id]
        sign_ok = (c1["dT_sbsim"] * c1["dT_rom_full"] > 0) and (abs(c1["dT_rom_full"]) > 0.1)
        mae_ok = c1["roll6h_mae_full"] < 0.5
        c2_milps = [r for r in diag_out["check2"][sc_id]["runs"] if r["solve_mode"] == "MILP" and r["on_pct"] > 0.0 and r["wall_ms"] <= 3000.0]
        if not (sign_ok and mae_ok and c2_milps):
            print(f"  {sc_id}: Check 3 SKIPPED (sign_ok={sign_ok}, mae_ok={mae_ok} [{c1['roll6h_mae_full']:.3f}K], qualifying_MILPs={len(c2_milps)})")
            diag_out["check3"][sc_id] = {"skipped": True, "sign_ok": sign_ok, "mae_ok": mae_ok, "n_qual": len(c2_milps)}
            continue

        passed_any = True
        best_r = min(c2_milps, key=lambda x: x["fun"])
        best_dres = best_r["dres_mode"]
        print(f"  {sc_id}: GATE PASSED! Running Day-2 check with dres='{best_dres}' (Check 2 fun={best_r['fun']:.4f}, ms={best_r['wall_ms']:.0f})...")

        sc_dir = PROJECT_ROOT / "smart_buildings" / "eval_splits" / "holdout_gen" / sc_id
        env = evaluate.load_hybrid_environment(sc_dir / "config.gin")
        env.metrics_path = None
        env._occupancy_normalization_constant = 125.0
        obs, _ = env.reset()
        md = evaluate.create_building_meta_data(env, sc_dir)
        ad = ActionAdapter(md)
        rom = StandaloneThermalROM.from_sbsim(env, md, n_wall_modes=12)
        toa_t, N_occ, off_l, wE, wG = extract_oracle_series(env, ad.zones, ad.na, 600, pad=320)
        slv = MonolithicMILPSolver(rom, ad.ahu_zones, regime, DEFAULT_BLOCKS, 0.005, 5.0, max_modes=24)

        rf = env.reward_function
        orig_cr = rf.compute_reward
        last_rr = [None]
        def _wrap_cr(ri, _orig=orig_cr):
            last_rr[0] = _orig(ri)
            return last_rr[0]
        rf.compute_reward = _wrap_cr

        # 1-day free-float warmup (steps 0..287)
        a_off = {"continuous_action": np.zeros(ad.nc, np.float32), "discrete_action": np.zeros(ad.nd, np.int32)}
        T_pred_hist = []
        for k in range(288):
            T_obs, toa_obs, Tw_obs, _ = ad.parse_obs(obs)
            if k >= 2 and len(T_pred_hist) >= 2:
                err_lag = T_obs - T_pred_hist[-2]
                rom.bias = 0.85 * rom.bias + 0.15 * np.clip(err_lag, -0.5, 0.5)
                C_a = rom.C_z[:, : rom.n_basis]
                rom.x[: rom.n_basis] += 0.35 * np.linalg.lstsq(C_a, err_lag, rcond=None)[0]
            q_int = 10.0 * rom.zone_areas * (1.0 if off_l[k] else 0.2) + 70.0 * N_occ[k]
            T_pred_hist.append(rom.step(q_int, toa_obs))
            obs, _, _, _, _ = env.step(a_off)

        # Day 2 (steps 288..575), replan_every=12
        C_d2, E_d2, G_d2 = np.zeros(288), np.zeros(288), np.zeros(288)
        solve_ms_l = []
        tl_cnt = 0
        on_cnt = 0
        tot_ahu = 0
        last_sol = None
        plan_k = -999
        H_len = sum(DEFAULT_BLOCKS)
        blk_starts = np.concatenate([[0], np.cumsum(DEFAULT_BLOCKS[:-1])])

        for j in range(288):
            k = 288 + j
            T_obs, toa_obs, Tw_obs, _ = ad.parse_obs(obs)
            if len(T_pred_hist) >= 2:
                err_lag = T_obs - T_pred_hist[-2]
                rom.bias = 0.85 * rom.bias + 0.15 * np.clip(err_lag, -0.5, 0.5)
                C_a = rom.C_z[:, : rom.n_basis]
                rom.x[: rom.n_basis] += 0.35 * np.linalg.lstsq(C_a, err_lag, rcond=None)[0]
            if (j - plan_k) >= 12 or last_sol is None:
                r_s = build_and_solve_milp_ablation(
                    slv, rom.x, Tw_obs,
                    toa_t[k : k + H_len], N_occ[k : k + H_len],
                    off_l[k : k + H_len], wE[k : k + H_len], wG[k : k + H_len],
                    rom.bias, dres_mode=best_dres, solve_mode="MILP", time_limit=5.0,
                )
                solve_ms_l.append(r_s["wall_ms"])
                if r_s["status"] == 1:
                    tl_cnt += 1
                if r_s["sol_y"] is not None:
                    last_sol = r_s
                    plan_k = j
            dt_off = j - plan_k
            bi = int(np.searchsorted(blk_starts, dt_off, side="right") - 1)
            bi = min(max(bi, 0), len(DEFAULT_BLOCKS) - 1)
            if last_sol is not None:
                y_b = np.array(last_sol["sol_y"][bi])
                m_b = np.array(last_sol["sol_m"][bi])
                rh_b = np.array(last_sol["sol_rh"][bi]) if last_sol["sol_rh"] is not None else np.zeros(ad.nz)
                tw_b = float(last_sol["sol_Tw"][bi]) if last_sol["sol_Tw"] is not None else 310.0
                sat_b = np.full(ad.na, 305.0 if regime == "heat" else 285.0)
                rec_b = np.full(ad.na, 0.7)
                act, dbg = ad.encode(y_b, sat_b, rec_b, m_b, rh_b, tw_b, T_obs, toa_obs, Tw_obs)
            else:
                act, dbg = ad.encode(np.zeros(ad.na), np.full(ad.na, 305.0), np.full(ad.na, 0.7),
                                     np.zeros(ad.nz), np.zeros(ad.nz), 310.0, T_obs, toa_obs, Tw_obs)
            on_cnt += int(dbg["on"].sum())
            tot_ahu += ad.na
            q_int = 10.0 * rom.zone_areas * (1.0 if off_l[k] else 0.2) + 70.0 * N_occ[k]
            T_pred_hist.append(rom.step(q_int + dbg["q_net"], toa_obs))
            obs, _, _, _, _ = env.step(act)
            rr = last_rr[0]
            ws = rr.productivity_weight + rr.energy_cost_weight + rr.carbon_emission_weight
            C_d2[j] = abs(rr.normalized_productivity_regret * rr.productivity_weight / ws)
            E_d2[j] = abs(rr.normalized_energy_cost * rr.energy_cost_weight / ws)
            G_d2[j] = abs(rr.normalized_carbon_emission * rr.carbon_emission_weight / ws)

        env.close()
        tot_d2 = float((C_d2 + E_d2 + G_d2).mean())
        anc_d2 = p24["anchors"][sc_id]["oracle_occ_wx"]["d2_tot"]
        c3 = dict(
            skipped=False, dres=best_dres, cost=tot_d2, v5_ora_d2=anc_d2,
            pct_vs_ora=100.0 * (tot_d2 - anc_d2) / anc_d2,
            C=float(C_d2.mean()), EG=float((E_d2 + G_d2).mean()),
            on_pct=100.0 * on_cnt / max(tot_ahu, 1),
            tl_pct=100.0 * tl_cnt / max(len(solve_ms_l), 1),
            solve_med_ms=float(np.median(solve_ms_l)),
        )
        diag_out["check3"][sc_id] = c3
        print(f"  RESULT {sc_id}: Day2={tot_d2:.6f} vs v5_ora={anc_d2:.6f} ({c3['pct_vs_ora']:+.2f}%) | "
              f"C={c3['C']:.5f} E+G={c3['EG']:.5f} | ON={c3['on_pct']:.1f}% TL={c3['tl_pct']:.1f}% med={c3['solve_med_ms']:.0f}ms")

    out_p = PROJECT_ROOT / "results" / "phase24_mono_diag.json"
    out_p.write_text(json.dumps(diag_out, indent=2), encoding="utf-8")
    print(f"\nSaved {out_p} | Total wall time: {time.perf_counter() - t_start:.1f}s")


if __name__ == "__main__":
    main()
