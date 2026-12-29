"""Modular port of the public 0.00894 INT3405E2_HML notebook (v1 baseline).

Preserves exact mathematical and logical parity with
``0-00894-thanks-to-prof-viet-cuong-ta-ml-course.ipynb`` while exposing three
clean variants via explicit toggle flags:

  - ``V1BasePolicy``     (``v1_base``):     SmartBasePolicy only
                                            (use_jump_tracker=False, use_twin=False)
  - ``V1AnalyticPolicy`` (``v1_analytic``): SmartBasePolicy + DigitalTwinJumpTracker
                                            (use_jump_tracker=True,  use_twin=False)
  - ``V1FullPolicy``     (``v1_full``):     TwinPolicy wrapper (both enabled),
                                            with configurable ``fit_workers``.

Do NOT change the control math in this file; Phase 2B improvements belong in
separate modules/versions so ``v1_*`` remains an exact reference baseline.
"""

from __future__ import annotations

import atexit
import math
import os
import pickle
import queue
import re
import subprocess
import sys
import tempfile
import threading
import time
from collections import deque
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

# ---------------------------------------------------------------------------
# 2.1 Physical constants and tariffs
# ---------------------------------------------------------------------------
RHO_CP_AIR = 1.2 * 1006.0
RHO_CP_WATER = 1000.0 * 4180.0
MAX_AIR_FLOW_VAV = 2.0
MAX_AIR_FLOW_AHU = 20.0
DESIGN_STATIC_PA = 2000.0
MIN_STATIC_PA = 200.0
MIN_DAMPER = 0.10
MAX_RECIRC = 0.70
FAN_EFF = 0.90
CHILLER_COP = 3.5
MAX_DISCHARGE_K = 308.15
KV_VALVE = 0.108
MAX_PUMP_DP_BAR = 20.0
PUMP_EFF = 0.98
DT_SEC = 300.0
C_TANK_J_PER_K = 4186.0 * 1000.0 * 1.5
C_AIR_PER_M2 = 1.2 * 1005.0 * 3.0

_UTC_PRICE = np.array(
    [16, 16, 16, 16, 16, 16, 18, 18, 18, 18, 18, 18, 20, 20, 20, 20, 20, 20, 20, 16, 16, 16, 16, 16],
    dtype=np.float64,
)
_UTC_CARBON = np.array(
    [
        88.2,
        87.8,
        87.9,
        87.8,
        88.0,
        88.2,
        89.7,
        94.0,
        98.9,
        100.8,
        101.4,
        101.8,
        102.6,
        103.4,
        104.1,
        104.7,
        102.1,
        97.0,
        93.6,
        92.5,
        91.7,
        90.7,
        89.8,
        89.0,
    ],
    dtype=np.float64,
)
_TZ_UTC_OFF = {
    "US/Pacific": 7.5,
    "America/Los_Angeles": 7.5,
    "US/Mountain": 6.5,
    "America/Denver": 6.5,
    "US/Central": 5.5,
    "America/Chicago": 5.5,
    "US/Eastern": 4.5,
    "America/New_York": 4.5,
    "US/Alaska": 8.5,
    "America/Anchorage": 8.5,
    "Asia/Singapore": -8.0,
    "UTC": 0.0,
}


# ---------------------------------------------------------------------------
# 2.2 Floor-plan geometry
# ---------------------------------------------------------------------------
def _numeric_suffix(name: str) -> int:
    m = re.search(r"(\d+)", name)
    return int(m.group(1)) if m else 0


def _label_4conn(binary: np.ndarray) -> np.ndarray:
    """4-connected component labeling matching building_utils (row-major 1..N)."""
    from scipy import ndimage

    struct = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.int8)
    labeled, _ = ndimage.label(binary, structure=struct)
    return labeled


def _dilate4(mask: np.ndarray) -> np.ndarray:
    out = mask.copy()
    out[1:, :] |= mask[:-1, :]
    out[:-1, :] |= mask[1:, :]
    out[:, 1:] |= mask[:, :-1]
    out[:, :-1] |= mask[:, 1:]
    return out


def _zone_geometry_from_map(zone_map: np.ndarray, room_ids: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Return exact (area_m2, ext_edge_m) per room from zone_map (20cm x 20cm CVs)."""
    n = len(room_ids)
    areas = np.full(n, 80.0, dtype=np.float64)
    ext_m = np.full(n, 16.0, dtype=np.float64)
    zm = np.asarray(zone_map)
    cv_area = 0.04
    cv_edge = 0.20

    interior = zm == 0
    labeled = _label_4conn(interior)
    ext_space = zm == 2
    ext_wall = _dilate4(ext_space) & ~ext_space
    near_ext = _dilate4(ext_wall) & interior
    for i, rid in enumerate(room_ids):
        num = _numeric_suffix(rid)
        mask = labeled == num
        cnt = int(mask.sum())
        if cnt <= 0:
            continue
        areas[i] = cnt * cv_area
        ext_cnt = int((mask & near_ext).sum())
        ext_m[i] = max(ext_cnt * cv_edge, 0.2)
    return areas, ext_m


def _zone_wall_graph(
    zone_map: np.ndarray, room_ids: list[str], ahu_zones: list[np.ndarray]
) -> tuple[np.ndarray, np.ndarray]:
    """Return row-normalized shared-wall adjacency A (V, V) and interior wall length (V,) in meters."""
    n = len(room_ids)
    W = np.zeros((n, n), dtype=np.float64)
    zm = np.asarray(zone_map)
    labeled = _label_4conn(zm == 0)
    max_id = int(labeled.max())
    lut = np.full(max_id + 1, -1, dtype=np.int32)
    for i, rid in enumerate(room_ids):
        num = _numeric_suffix(rid)
        if 0 <= num <= max_id:
            lut[num] = i
    idx_map = lut[labeled]
    for gap in (1, 2):
        a = idx_map[: -gap - 1, :]
        b = idx_map[gap + 1 :, :]
        wall = (zm[1:-gap, :] == 1) if gap == 1 else ((zm[1:-2, :] == 1) & (zm[2:-1, :] == 1))
        m = wall & (a >= 0) & (b >= 0) & (a != b)
        if np.any(m):
            u, v = a[m], b[m]
            np.add.at(W, (u, v), 0.20)
            np.add.at(W, (v, u), 0.20)
        a = idx_map[:, : -gap - 1]
        b = idx_map[:, gap + 1 :]
        wall = (zm[:, 1:-gap] == 1) if gap == 1 else ((zm[:, 1:-2] == 1) & (zm[:, 2:-1] == 1))
        m = wall & (a >= 0) & (b >= 0) & (a != b)
        if np.any(m):
            u, v = a[m], b[m]
            np.add.at(W, (u, v), 0.20)
            np.add.at(W, (v, u), 0.20)

    tot_w = np.sum(W, axis=1)
    A = np.zeros((n, n), dtype=np.float64)
    has_nbr = tot_w > 1e-6
    A[has_nbr] = W[has_nbr] / tot_w[has_nbr, None]
    for zpos in ahu_zones:
        if len(zpos) == 0:
            continue
        for i in zpos:
            if not has_nbr[i]:
                A[i, zpos] = 1.0 / len(zpos)
    return A, tot_w


def _exact_zone_faces(
    zone_map: np.ndarray, room_ids: list[str], *, expand_ext_wall_2cv: bool = False
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract exact 4-connected CV face lengths (m) from zone_map for the Digital Twin."""
    n = len(room_ids)
    area_m2 = np.full(n, 80.0, dtype=np.float64)
    ext_face_m = np.full(n, 16.0, dtype=np.float64)
    int_face_m = np.zeros(n, dtype=np.float64)
    dead_wall_m = np.zeros(n, dtype=np.float64)
    adj_A = np.zeros((n, n), dtype=np.float64)
    zm = np.asarray(zone_map)

    interior = zm == 0
    labeled = _label_4conn(interior)
    max_id = int(labeled.max())
    lut = np.full(max_id + 1, -1, dtype=np.int32)
    for i, rid in enumerate(room_ids):
        num = _numeric_suffix(rid)
        if 0 <= num <= max_id:
            lut[num] = i
    idx_map = lut[labeled]

    for i in range(n):
        area_m2[i] = max(int((idx_map == i).sum()), 1) * 0.04

    ext_space = zm == 2
    ext_wall = (zm == 1) & _dilate4(ext_space)
    ext_wall[0, :] |= zm[0, :] == 1
    ext_wall[-1, :] |= zm[-1, :] == 1
    ext_wall[:, 0] |= zm[:, 0] == 1
    ext_wall[:, -1] |= zm[:, -1] == 1
    if expand_ext_wall_2cv:
        from scipy import ndimage

        ext_wall = (zm == 1) & (np.round(ndimage.distance_transform_edt(~ext_wall), 2) <= 2.0)
    int_wall = (zm == 1) & (~ext_wall)

    ext_face_m = np.zeros(n, dtype=np.float64)
    all_int_wall_face_m = np.zeros(n, dtype=np.float64)
    for a_sl, b_sl in (
        ((slice(None, -1), slice(None)), (slice(1, None), slice(None))),
        ((slice(1, None), slice(None)), (slice(None, -1), slice(None))),
        ((slice(None), slice(None, -1)), (slice(None), slice(1, None))),
        ((slice(None), slice(1, None)), (slice(None), slice(None, -1))),
    ):
        rm = idx_map[a_sl]
        m_ext = (rm >= 0) & ext_wall[b_sl]
        if np.any(m_ext):
            np.add.at(ext_face_m, rm[m_ext], 0.20)
        m_int = (rm >= 0) & int_wall[b_sl]
        if np.any(m_int):
            np.add.at(all_int_wall_face_m, rm[m_int], 0.20)

    W = np.zeros((n, n), dtype=np.float64)
    for gap in (1, 2):
        a = idx_map[: -gap - 1, :]
        b = idx_map[gap + 1 :, :]
        wall = int_wall[1:-gap, :] if gap == 1 else (int_wall[1:-2, :] & int_wall[2:-1, :])
        m = wall & (a >= 0) & (b >= 0) & (a != b)
        if np.any(m):
            np.add.at(W, (a[m], b[m]), 0.20)
            np.add.at(W, (b[m], a[m]), 0.20)
        a = idx_map[:, : -gap - 1]
        b = idx_map[:, gap + 1 :]
        wall = int_wall[:, 1:-gap] if gap == 1 else (int_wall[:, 1:-2] & int_wall[:, 2:-1])
        m = wall & (a >= 0) & (b >= 0) & (a != b)
        if np.any(m):
            np.add.at(W, (a[m], b[m]), 0.20)
            np.add.at(W, (b[m], a[m]), 0.20)

    int_face_m = np.sum(W, axis=1)
    dead_wall_m = np.maximum(0.0, all_int_wall_face_m - int_face_m)
    has_nbr = int_face_m > 1e-6
    adj_A[has_nbr] = W[has_nbr] / int_face_m[has_nbr, None]
    return area_m2, ext_face_m, int_face_m, dead_wall_m, adj_A


# ---------------------------------------------------------------------------
# 2.3 Analytical occupant tracker (DigitalTwinJumpTracker)
# ---------------------------------------------------------------------------
def _iir1_axis0(x: np.ndarray, a: float, b: float, init: np.ndarray) -> np.ndarray:
    """Exact 1st-order backward-Euler IIR filter y[t] = a*y[t-1] + b*x[t], y[-1]=init."""
    from scipy.signal import lfilter

    y, _ = lfilter([b], [1.0, -a], x, axis=0, zi=a * init[None, :])
    return y


def _assign_jump_exact(
    scores: np.ndarray, k: int, cap: np.ndarray, q_person: float = 70.0
) -> tuple[np.ndarray, float, float, list[tuple[float, int, int]]]:
    """Exact global optimum of min_{c in Z>=0, c<=cap, sum c = k} sum_v (scores[v] - 70*c_v)^2."""
    v_n = len(scores)
    items: list[tuple[float, int, int]] = []
    for v in range(v_n):
        cmax = int(cap[v])
        sv = float(scores[v])
        for slot in range(cmax):
            items.append((sv - q_person * (slot + 0.5), v, slot))
    items.sort(key=lambda x: x[0], reverse=True)
    counts = np.zeros(v_n, dtype=np.int32)
    if k <= 0 or len(items) < k:
        return counts, -1e9, 1e9, []
    for i in range(k):
        counts[items[i][1]] += 1
    min_sel = items[k - 1][0]
    max_unsel = items[k][0] if len(items) > k else -1e9
    return counts, min_sel, max_unsel, items[k : min(len(items), k + 6)]


class DigitalTwinJumpTracker:
    """Analytical occupant tracker inside the controller."""

    def __init__(
        self,
        V: int,
        K: int,
        zone_to_ahu: np.ndarray,
        ahu_zones: list[np.ndarray],
        area_m2: np.ndarray,
        ext_face_m: np.ndarray,
        int_face_m: np.ndarray,
        dead_wall_m: np.ndarray,
        adj_A: np.ndarray,
        *,
        use_occ_v2: bool = False,
        use_aft_confirm_v2: bool = False,
        use_arx_jump: bool = False,
        use_arx_blend: bool = False,
        require_calibrated_fit: bool = False,
        dqrh_taint_thr: float = 250.0,
    ) -> None:
        self.V = V
        self.K = K
        self.zone_to_ahu = zone_to_ahu
        self.ahu_zones = ahu_zones
        self.area_m2 = area_m2
        self.ext_m = ext_face_m
        self.int_m = int_face_m
        self.dead_m = dead_wall_m
        self.adj_A = adj_A
        self.use_occ_v2 = bool(use_occ_v2)
        self.use_aft_confirm_v2 = bool(use_aft_confirm_v2 or use_occ_v2)
        self.use_arx_jump = bool(use_arx_jump)
        self.use_arx_blend = bool(use_arx_blend)
        self.require_calibrated_fit = bool(require_calibrated_fit)
        self.dqrh_taint_thr = float(1200.0 if (use_occ_v2 and dqrh_taint_thr == 250.0) else dqrh_taint_thr)
        self.Ca_dt = (C_AIR_PER_M2 * area_m2) / DT_SEC
        self.reset()

    def reset(self) -> None:
        self.params = np.array([5.0, 65000.0, 2.7, 2.2, 160000.0, 4.8, 65000.0, 10.0], dtype=np.float64)
        self.fit1_done = False
        self.fit2_done = False
        self.fit1_step = -1
        self.saw_occ_ever = False
        self.vav_max_air = np.full(self.V, MAX_AIR_FLOW_VAV, dtype=np.float64)

        self._u_q1: tuple[Any, ...] | None = None
        self._u_q2: tuple[Any, ...] | None = None
        self._prev_t_obs: np.ndarray | None = None
        self._prev_dT: np.ndarray = np.zeros(self.V, dtype=np.float64)
        self._prev_Qrh: np.ndarray = np.zeros(self.V, dtype=np.float64)
        self._prev_dQrh1: np.ndarray = np.zeros(self.V, dtype=np.float64)
        self._prev_dQrh2: np.ndarray = np.zeros(self.V, dtype=np.float64)
        self._prev_G: np.ndarray = np.zeros(self.V, dtype=np.float64)
        self._prev_dG1: np.ndarray = np.zeros(self.V, dtype=np.float64)
        self._prev_Qair: np.ndarray = np.zeros(self.V, dtype=np.float64)
        self._prev_cm_step: float = 0.0
        self._prev_N: int = 0

        # Online compact 12-feature Jump-ARX sufficient statistics (active only after fit2_done & >=250 dN==0 steps)
        self._arx_dim: int = 12
        self._arx_XtX: np.ndarray = np.zeros((12, 12), dtype=np.float64)
        self._arx_Xty: np.ndarray = np.zeros(12, dtype=np.float64)
        self._arx_sum_x: np.ndarray = np.zeros(12, dtype=np.float64)
        self._arx_n_steps: int = 0
        self._arx_n_rows: int = 0
        self._arx_last_solve_steps: int = 0
        self._arx_w: np.ndarray = np.zeros(12, dtype=np.float64)
        self._arx_active: bool = False

        self._buf_T: list[np.ndarray] = []
        self._buf_oat: list[np.ndarray] = []
        self._buf_G: list[np.ndarray] = []
        self._buf_Tsup: list[np.ndarray] = []
        self._buf_Qrh: list[np.ndarray] = []
        self._buf_cm: list[float] = []
        self._buf_occ: list[int] = []
        self._buf_hr: list[float] = []
        self._buf_dy: list[int] = []

        self.Ts: np.ndarray | None = None
        self.Tf: np.ndarray | None = None
        self.Tw: np.ndarray | None = None
        self.Td: np.ndarray | None = None
        self.Q_prev: np.ndarray = np.zeros(self.V, dtype=np.float64)
        self._Q_m2: np.ndarray = np.zeros(self.V, dtype=np.float64)
        self._prev_nbr_diff: np.ndarray = np.zeros(self.V, dtype=np.float64)
        self.w_lin: np.ndarray = np.zeros(5, dtype=np.float64)
        self._aft_confirm: tuple[Any, ...] | None = None
        # Multi-zone confirmation queue for use_occ_v2 (survives next-step departures in other zones)
        self._aft_confirm_v2: list[dict[str, Any]] = []
        self._Q_det_prev: np.ndarray = np.zeros(self.V, dtype=np.float64)
        self._Q_det_m2: np.ndarray = np.zeros(self.V, dtype=np.float64)

        self.n_est = np.zeros(self.V, dtype=np.int32)
        self.taint_morn = np.zeros(self.V, dtype=bool)
        self.taint_aft = np.zeros(self.V, dtype=bool)
        self.pending_dN: int = 0
        self.pending_hr: float = 0.0
        self.cap_est: int = 2
        self.n_peak_today: int = 0
        self.max_peak_seen: int = 0
        self.aft_arr_seen: bool = False
        self.last_day: int = -1
        self.noon_cleared_today: bool = False
        self.step_idx: int = 0

    def _detrend_features_step(
        self, dT_now: np.ndarray, dT_jump: np.ndarray, dQrh_jump: np.ndarray, d_nbr: np.ndarray
    ) -> np.ndarray:
        return np.stack(
            [dT_jump * self.area_m2, dQrh_jump, dT_now * self.ext_m, d_nbr * self.int_m, dT_now * self.area_m2],
            axis=1,
        )

    def _arx_features_step(
        self,
        dT_now: np.ndarray,
        dT_prev: np.ndarray,
        dT_jump: np.ndarray,
        dQrh_0: np.ndarray,
        dQrh_1: np.ndarray,
        dQrh_2: np.ndarray,
        dG_0: np.ndarray,
        dG_1: np.ndarray,
        dQair_0: np.ndarray,
        d_nbr: np.ndarray,
    ) -> np.ndarray:
        """Compact 12-feature strictly causal ARX vector (step-centered across zones)."""
        dQrh_nbr = self.adj_A @ dQrh_0
        X = np.stack(
            [
                dT_jump * self.area_m2 / 100.0,
                dQrh_0 / 1000.0,
                dT_now * self.ext_m / 10.0,
                d_nbr * self.int_m / 10.0,
                dT_now * self.area_m2 / 100.0,
                dQrh_1 / 1000.0,
                dQrh_2 / 1000.0,
                dG_0 / 1000.0,
                dG_1 / 1000.0,
                dQair_0 / 1000.0,
                dT_prev * self.area_m2 / 100.0,
                dQrh_nbr / 1000.0,
            ],
            axis=1,
        )
        return X - np.median(X, axis=0, keepdims=True)

    def _arx_update(self, X_step: np.ndarray, dq_raw: np.ndarray) -> None:
        """Incrementally accumulate (X^T X, X^T y) on verified dN==0 steps."""
        if not (np.all(np.isfinite(X_step)) and np.all(np.isfinite(dq_raw))):
            return
        if float(np.max(np.abs(dq_raw))) > 800.0:
            return
        self._arx_XtX += X_step.T @ X_step
        self._arx_Xty += X_step.T @ dq_raw
        self._arx_sum_x += np.sum(X_step, axis=0)
        self._arx_n_steps += 1
        self._arx_n_rows += int(X_step.shape[0])

    def _arx_maybe_solve(self, force: bool = False) -> None:
        """Solve compact 12x12 Ridge ARX only once fit2_done and >=250 dN==0 steps accumulated."""
        if (not self.fit2_done) or (self._arx_n_steps < 250) or (self._arx_n_rows < 500):
            self._arx_active = False
            return
        if (not force) and self._arx_active and (self._arx_n_steps - self._arx_last_solve_steps < 12):
            return
        n_r = float(self._arx_n_rows)
        mu = self._arx_sum_x / n_r
        var = np.maximum(np.diag(self._arx_XtX) / n_r - mu * mu, 1e-6)
        sd = np.maximum(np.sqrt(var), 1e-3)
        # Standardized Ridge normal equations with strong L2 shrinkage (prevents Day-1/2 overfit)
        inv_sd = 1.0 / sd
        G_s = (self._arx_XtX * inv_sd[:, None]) * inv_sd[None, :]
        b_s = self._arx_Xty * inv_sd
        lam = max(600.0, 0.06 * n_r) if self.use_arx_blend else max(250.0, 0.025 * n_r)
        try:
            w_s = np.linalg.solve(G_s + lam * np.eye(self._arx_dim, dtype=np.float64), b_s)
            w = w_s * inv_sd
            if np.all(np.isfinite(w)):
                self._arx_w = w
                self._arx_active = True
                self._arx_last_solve_steps = self._arx_n_steps
        except Exception:
            pass

    def _reconstruct_hvac(
        self, T_start: np.ndarray, u_entry: tuple[Any, ...]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
        oat_ahu, tw_start, cm_val, ahu_on, sat_sp, p_stat, recirc, damp, valve, dp_bar, hws_on = u_entry
        p_eff = np.where(ahu_on > 0.5, np.maximum(p_stat, MIN_STATIC_PA), 0.0)
        rec_eff = np.clip(recirc, 0.0, MAX_RECIRC)
        d_eff = np.maximum(np.clip(damp, 0.0, 1.0), MIN_DAMPER)
        v_eff = np.clip(valve, 0.0, 1.0)
        p_z = p_eff[self.zone_to_ahu]
        unrest_flow = np.maximum(d_eff * self.vav_max_air * np.sqrt(np.maximum(p_z, 0.0) / DESIGN_STATIC_PA), 1e-5)

        flow_actual = np.zeros(self.V, dtype=np.float64)
        T_sup_z = np.zeros(self.V, dtype=np.float64)
        for k in range(self.K):
            zpos = self.ahu_zones[k]
            if len(zpos) == 0:
                continue
            uf = unrest_flow[zpos]
            tot_uf = float(np.sum(uf))
            t_ret = float(np.dot(uf, T_start[zpos]) / tot_uf) if tot_uf > 0.0 else float(np.mean(T_start[zpos]))
            t_mix = rec_eff[k] * t_ret + (1.0 - rec_eff[k]) * oat_ahu[k]
            T_sup_z[zpos] = sat_sp[k] if (ahu_on[k] > 0.5 and t_mix > sat_sp[k]) else t_mix
            ratio = min(1.0, MAX_AIR_FLOW_AHU / tot_uf) if tot_uf > 0.0 else 1.0
            flow_actual[zpos] = uf * ratio

        G = RHO_CP_AIR * flow_actual
        if hws_on > 0.5 and dp_bar > 0.0:
            kv_v = v_eff * KV_VALVE
            if float(np.sum(kv_v)) > 0.0:
                qw_v = kv_v * math.sqrt(dp_bar) / 3600.0
                c_w = RHO_CP_WATER * qw_v
                eff = np.where(G > 0.0, np.minimum(1.0, c_w / np.maximum(G, 1e-9)), 0.0)
                gap = tw_start - T_sup_z
                headroom = MAX_DISCHARGE_K - T_sup_z
                eff_cap = np.where(
                    gap > 0.0,
                    np.where(headroom > 0.0, np.minimum(eff, headroom / np.maximum(gap, 1e-9)), 0.0),
                    eff,
                )
                Q_rh = eff_cap * G * gap
            else:
                Q_rh = np.zeros(self.V, dtype=np.float64)
        else:
            Q_rh = np.zeros(self.V, dtype=np.float64)

        return G, T_sup_z, Q_rh, oat_ahu[self.zone_to_ahu], float(cm_val)

    def _eval_batch(
        self,
        params: np.ndarray,
        T_h: np.ndarray,
        oat_h: np.ndarray,
        G_h: np.ndarray,
        Tsup_h: np.ndarray,
        Qrh_h: np.ndarray,
        cm_h: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        u_s, c_s, u_fi, u_fo, c_f, u_w, c_w, q_int = params
        Ta0 = T_h[:-1]
        Ta1 = T_h[1:]
        oat1 = oat_h[1:]
        nbr1 = Ta1 @ self.adj_A.T

        cs_dt = c_s / DT_SEC
        den_s = cs_dt + u_s
        Ts = _iir1_axis0(Ta1, cs_dt / den_s, u_s / den_s, T_h[0])

        cf_dt = c_f / DT_SEC
        den_f = cf_dt + u_fi + u_fo
        drv_f = (u_fi / den_f) * Ta1 + (u_fo / den_f) * oat1
        Tf = _iir1_axis0(drv_f, cf_dt / den_f, 1.0, T_h[0])

        cw_dt = (0.5 * c_w) / DT_SEC
        den_w = cw_dt + u_w
        Tw = _iir1_axis0(0.5 * (Ta1 + nbr1), cw_dt / den_w, u_w / den_w, T_h[0])
        Td = _iir1_axis0(Ta1, cw_dt / den_w, u_w / den_w, T_h[0])

        Ks = u_s * self.area_m2
        Kfi = u_fi * (3.0 * self.ext_m)
        Kw = u_w * (3.0 * self.int_m)
        Kd = u_w * (3.0 * self.dead_m)

        q_slab = Ks[None, :] * (Ts - Ta1)
        q_fac = Kfi[None, :] * (Tf - Ta1)
        q_wall = Kw[None, :] * (Tw - Ta1) + Kd[None, :] * (Td - Ta1)
        q_air = G_h[1:] * (Tsup_h[1:] - Ta1)
        cm_fac = np.where(cm_h[1:] > 0.5, 1.0, 0.2)[:, None]
        q_int_t = (q_int * self.area_m2)[None, :] * cm_fac

        Q_err = np.zeros_like(T_h)
        Q_err[1:] = self.Ca_dt[None, :] * (Ta1 - Ta0) - (q_slab + q_fac + q_wall + q_air + Qrh_h[1:] + q_int_t)
        return Q_err, Ts[-1].copy(), Tf[-1].copy(), Tw[-1].copy(), Td[-1].copy()

    def _fit_from_buffer(self) -> np.ndarray | None:
        n_b = len(self._buf_T)
        if n_b < 40:
            return None
        T_h = np.asarray(self._buf_T, dtype=np.float64)
        oat_h = np.asarray(self._buf_oat, dtype=np.float64)
        G_h = np.asarray(self._buf_G, dtype=np.float64)
        Tsup_h = np.asarray(self._buf_Tsup, dtype=np.float64)
        Qrh_h = np.asarray(self._buf_Qrh, dtype=np.float64)
        cm_h = np.asarray(self._buf_cm, dtype=np.float64)
        occ_h = np.asarray(self._buf_occ, dtype=np.int32)

        zero_idx = np.array([t for t in range(3, n_b) if occ_h[t - 1] == 0 and occ_h[t - 2] == 0], dtype=np.int64)
        dn0_idx = np.array(
            [
                t
                for t in range(4, n_b)
                if occ_h[t - 1] == occ_h[t - 2] and occ_h[t] == occ_h[t - 1] and abs(cm_h[t] - cm_h[t - 1]) < 0.5
            ],
            dtype=np.int64,
        )
        dn0_h6 = np.array(
            [
                t
                for t in range(8, n_b, 2)
                if int(np.max(occ_h[t - 7 : t])) == int(np.min(occ_h[t - 7 : t]))
                and float(np.max(cm_h[t - 6 : t + 1]) - np.min(cm_h[t - 6 : t + 1])) < 0.5
            ],
            dtype=np.int64,
        )
        dn0_h12 = np.array(
            [
                t
                for t in range(14, n_b, 3)
                if int(np.max(occ_h[t - 13 : t])) == int(np.min(occ_h[t - 13 : t]))
                and float(np.max(cm_h[t - 12 : t + 1]) - np.min(cm_h[t - 12 : t + 1])) < 0.5
            ],
            dtype=np.int64,
        )
        cm_flip_all = np.array([t for t in range(4, n_b) if abs(cm_h[t] - cm_h[t - 1]) > 0.5], dtype=np.int64)
        if len(dn0_idx) < 20:
            return None

        dT_abs = np.abs(T_h[dn0_idx] - T_h[dn0_idx - 1])
        w_dn0 = 1.0 + 15.0 * np.minimum(dT_abs / 0.15, 3.0)
        w_dn0 /= float(np.mean(w_dn0))

        p0 = np.array([5.0, 65000.0, 2.7, 2.2, 160000.0, 4.8, 65000.0, 10.0], dtype=np.float64)
        log_p0 = np.log(p0)
        bounds = [
            (math.log(3.0), math.log(8.0)),
            (math.log(25000.0), math.log(150000.0)),
            (math.log(1.0), math.log(8.0)),
            (math.log(0.8), math.log(8.0)),
            (math.log(40000.0), math.log(400000.0)),
            (math.log(1.5), math.log(10.0)),
            (math.log(15000.0), math.log(180000.0)),
            (math.log(6.0), math.log(16.0)),
        ]

        try:
            from scipy.optimize import minimize

            def loss_fn(log_p: np.ndarray) -> float:
                pr = np.exp(log_p)
                qe, _, _, _, _ = self._eval_batch(pr, T_h, oat_h, G_h, Tsup_h, Qrh_h, cm_h)
                dq = qe[dn0_idx] - qe[dn0_idx - 1]
                l_dif = float(np.mean(w_dn0 * (dq * dq)))
                l_h6 = float(np.mean((qe[dn0_h6] - qe[dn0_h6 - 6]) ** 2)) if len(dn0_h6) > 5 else 0.0
                l_h12 = float(np.mean((qe[dn0_h12] - qe[dn0_h12 - 12]) ** 2)) if len(dn0_h12) > 5 else 0.0
                l_lvl = float(np.mean(qe[zero_idx] ** 2)) if len(zero_idx) > 10 else 0.0
                l_cm = 0.0
                if len(cm_flip_all) > 0:
                    dq_cm = qe[cm_flip_all] - qe[cm_flip_all - 1]
                    med_err = np.median(dq_cm / self.area_m2[None, :], axis=1) * float(np.mean(self.area_m2))
                    l_cm = float(np.mean(med_err * med_err))
                reg = 25.0 * float(np.sum((log_p - log_p0) ** 2))
                return l_dif + 0.12 * l_h6 + 0.06 * l_h12 + 0.015 * l_lvl + 0.8 * l_cm + reg

            res = minimize(loss_fn, log_p0, method="L-BFGS-B", bounds=bounds, options={"maxiter": 65})
            if np.all(np.isfinite(res.x)):
                self.params = np.exp(res.x)
        except Exception:
            pass

        Q_all, self.Ts, self.Tf, self.Tw, self.Td = self._eval_batch(
            self.params, T_h, oat_h, G_h, Tsup_h, Qrh_h, cm_h
        )
        self.Q_prev = Q_all[-1].copy()
        if len(Q_all) >= 2:
            self._Q_m2 = Q_all[-2].copy()

        try:
            dT_all = np.diff(T_h, axis=0, prepend=T_h[0:1])
            ddT_all = np.diff(dT_all, axis=0, prepend=0.0)
            dQrh_all = np.diff(Qrh_h, axis=0, prepend=0.0)
            nbr_diff_all = T_h - (T_h @ self.adj_A.T)
            d_nbr_all = np.diff(nbr_diff_all, axis=0, prepend=0.0)

            X_list = []
            y_list = []
            for t in dn0_idx:
                dq_t = Q_all[t] - Q_all[t - 1]
                dq_t = dq_t - float(np.median(dq_t))
                X_list.append(self._detrend_features_step(dT_all[t], ddT_all[t], dQrh_all[t], d_nbr_all[t]))
                y_list.append(dq_t)
            if len(X_list) >= 20:
                X_m = np.concatenate(X_list, axis=0)
                y_m = np.concatenate(y_list, axis=0)
                scales = np.maximum(np.std(X_m, axis=0), 1e-3)
                Xs = X_m / scales[None, :]
                w_s = np.linalg.solve(Xs.T @ Xs + 20.0 * np.eye(5, dtype=np.float64), Xs.T @ y_m)
                w = w_s / scales
                if np.all(np.isfinite(w)):
                    self.w_lin = w
        except Exception:
            self.w_lin = np.zeros(5, dtype=np.float64)

        if self.use_arx_jump and self.fit1_done:
            # Seed online ARX sufficient statistics from buffer on fit2 (exact post-fit2 self.params)
            self._arx_XtX.fill(0.0)
            self._arx_Xty.fill(0.0)
            self._arx_sum_x.fill(0.0)
            self._arx_n_steps = 0
            self._arx_n_rows = 0
            self._arx_last_solve_steps = 0
            self._arx_active = False
            try:
                dT_all = np.diff(T_h, axis=0, prepend=T_h[0:1])
                ddT_all = np.diff(dT_all, axis=0, prepend=0.0)
                dQrh_all = np.diff(Qrh_h, axis=0, prepend=0.0)
                dG_all = np.diff(G_h, axis=0, prepend=0.0)
                Qair_all = G_h * (Tsup_h - T_h)
                dQair_all = np.diff(Qair_all, axis=0, prepend=0.0)
                nbr_diff_all = T_h - (T_h @ self.adj_A.T)
                d_nbr_all = np.diff(nbr_diff_all, axis=0, prepend=0.0)
                for t in dn0_idx:
                    if t < 3:
                        continue
                    dq_t = Q_all[t] - Q_all[t - 1]
                    dq_t = dq_t - float(np.median(dq_t))
                    X_t = self._arx_features_step(
                        dT_all[t],
                        dT_all[t - 1],
                        ddT_all[t],
                        dQrh_all[t],
                        dQrh_all[t - 1],
                        dQrh_all[t - 2],
                        dG_all[t],
                        dG_all[t - 1],
                        dQair_all[t],
                        d_nbr_all[t],
                    )
                    self._arx_update(X_t, dq_t)
            except Exception:
                pass

        return Q_all

    def _step_streaming(
        self,
        Ta0: np.ndarray,
        Ta1: np.ndarray,
        oat: np.ndarray,
        G: np.ndarray,
        Tsup: np.ndarray,
        Qrh: np.ndarray,
        cm: float,
    ) -> np.ndarray:
        u_s, c_s, u_fi, u_fo, c_f, u_w, c_w, q_int = self.params
        if self.Ts is None:
            self.Ts = Ta0.copy()
            self.Tf = Ta0.copy()
            self.Tw = Ta0.copy()
            self.Td = Ta0.copy()
        nbr1 = self.adj_A @ Ta1

        cs_dt = c_s / DT_SEC
        den_s = cs_dt + u_s
        self.Ts = (cs_dt * self.Ts + u_s * Ta1) / den_s

        cf_dt = c_f / DT_SEC
        den_f = cf_dt + u_fi + u_fo
        self.Tf = (cf_dt * self.Tf + u_fi * Ta1 + u_fo * oat) / den_f

        cw_dt = (0.5 * c_w) / DT_SEC
        den_w = cw_dt + u_w
        self.Tw = (cw_dt * self.Tw + u_w * 0.5 * (Ta1 + nbr1)) / den_w
        self.Td = (cw_dt * self.Td + u_w * Ta1) / den_w

        q_slab = (u_s * self.area_m2) * (self.Ts - Ta1)
        q_fac = (u_fi * 3.0 * self.ext_m) * (self.Tf - Ta1)
        q_wall = (u_w * 3.0 * self.int_m) * (self.Tw - Ta1) + (u_w * 3.0 * self.dead_m) * (self.Td - Ta1)
        q_air = G * (Tsup - Ta1)
        q_int_t = (q_int * self.area_m2) * (1.0 if cm > 0.5 else 0.2)
        return self.Ca_dt * (Ta1 - Ta0) - (q_slab + q_fac + q_wall + q_air + Qrh + q_int_t)

    def _clean_dQ(self, Q_now: np.ndarray, Q_prev: np.ndarray, cm_now: float, cm_prev: float) -> np.ndarray:
        dQ = Q_now - Q_prev
        if abs(cm_now - cm_prev) > 0.5:
            dQ = dQ - float(np.median(dQ / self.area_m2)) * self.area_m2
        else:
            dQ = dQ - float(np.median(dQ))
        return dQ

    def _clean_dQ_det(
        self,
        Q_now: np.ndarray,
        Q_prev: np.ndarray,
        cm_now: float,
        cm_prev: float,
        dT_now: np.ndarray,
        dT_jump: np.ndarray,
        dQrh_jump: np.ndarray,
        d_nbr: np.ndarray,
        X_arx: np.ndarray | None = None,
    ) -> np.ndarray:
        dQ = self._clean_dQ(Q_now, Q_prev, cm_now, cm_prev)
        if self.use_arx_jump and self._arx_active and X_arx is not None:
            if self.use_arx_blend:
                alpha = float(np.clip((self._arx_n_steps - 250) / 350.0, 0.0, 1.0))
                X_w = self._detrend_features_step(dT_now, dT_jump, dQrh_jump, d_nbr)
                corr_w = np.clip(X_w @ self.w_lin, -80.0, 80.0)
                corr_a = np.clip(X_arx @ self._arx_w, -120.0, 120.0)
                corr = (1.0 - alpha) * corr_w + alpha * corr_a
            else:
                corr = np.clip(X_arx @ self._arx_w, -180.0, 180.0)
        else:
            X = self._detrend_features_step(dT_now, dT_jump, dQrh_jump, d_nbr)
            corr = np.clip(X @ self.w_lin, -80.0, 80.0)
        dQ = dQ - corr
        return dQ - float(np.median(dQ))

    def _process_jump(
        self, dQ: np.ndarray, dN: int, hr_event: float, N_prev: int, dT_jump: np.ndarray, dQrh_jump: np.ndarray
    ) -> None:
        m_morn = 24.0
        m_aft = 22.0
        s_min_aft = 38.0
        if dN > 0:
            if hr_event >= 13.25:
                self.aft_arr_seen = True
            cap_cur = max(self.cap_est, int(math.ceil(max(N_prev, 1) / max(self.V, 1))))
            cap = np.maximum(0, cap_cur - self.n_est)
            if int(np.sum(cap)) < dN:
                cap = np.full(self.V, dN, dtype=np.int32)
            cnt, min_sel, max_unsel, runners = _assign_jump_exact(dQ, dN, cap)
            margin = min_sel - max_unsel
            self.n_est += cnt

            unsel_mask = (cnt == 0) & (cap > 0)
            if int(np.sum(unsel_mask)) >= 5:
                u_vals = dQ[unsel_mask]
                sig_step = 1.4826 * float(np.median(np.abs(u_vals - np.median(u_vals))))
            else:
                sig_step = 5.0

            is_early_ramp = hr_event <= 6.42
            is_catastrophic = (sig_step > 18.0) or ((min_sel + 35.0) < 28.0)
            is_noisy = (margin < m_morn) or ((max_unsel + 35.0) > 24.0) or ((min_sel + 35.0) < 38.0)

            if is_catastrophic:
                self.taint_morn |= self.n_est < cap_cur
            elif is_noisy or is_early_ramp:
                for m_r, v_r, _ in runners:
                    if ((m_r + 35.0) > 20.0) or (min_sel - m_r < 24.0):
                        self.taint_morn[v_r] = True
                if is_noisy:
                    susp = (dQ > 20.0) | (np.abs(dQrh_jump) > self.dqrh_taint_thr)
                    self.taint_morn |= susp & (cnt == 0) & (self.n_est < cap_cur)

            if not is_catastrophic:
                self.taint_morn[self.n_est >= cap_cur] = False
        else:
            k_dep = -dN
            elig = (self.n_est > 0) | self.taint_morn
            cap = np.where(elig, np.maximum(self.n_est, 1), 0).astype(np.int32)
            if int(np.sum(cap)) < k_dep:
                cap = np.maximum(cap, 1)
            cnt, min_sel, max_unsel, _ = _assign_jump_exact(-dQ, k_dep, cap)
            margin = min_sel - max_unsel
            sel_zones = np.flatnonzero(cnt > 0)
            if (margin < m_aft) or ((min_sel + 35.0) < s_min_aft) or ((max_unsel + 35.0) > 28.0):
                self.taint_aft[sel_zones] = True
            else:
                for vz in sel_zones:
                    if abs(float(-dQ[vz]) - 70.0 * float(cnt[vz])) > 34.0:
                        self.taint_aft[vz] = True
            self.n_est = np.maximum(0, self.n_est - cnt)

    def _replay_day1_morning(self, Q_all: np.ndarray) -> None:
        n_b = len(self._buf_T)
        cur_dy = self._buf_dy[-1]
        start_i = n_b - 1
        while start_i > 1 and self._buf_dy[start_i - 1] == cur_dy:
            start_i -= 1

        self.cap_est = max(1, int(math.ceil(max(self.n_peak_today, 1) / max(self.V, 1))))
        self.n_est[:] = 0
        self.taint_morn[:] = False
        self.taint_aft[:] = False
        self.aft_arr_seen = False
        pend_dN = 0
        pend_hr = 0.0

        for i in range(max(2, start_i), n_b):
            N_i = self._buf_occ[i]
            N_prev = self._buf_occ[i - 1]
            if pend_dN != 0:
                dT_i = self._buf_T[i] - self._buf_T[i - 1]
                dT_jump_i = dT_i - (self._buf_T[i - 1] - self._buf_T[i - 2])
                dQrh_i = self._buf_Qrh[i] - self._buf_Qrh[i - 1]
                nd_i = self._buf_T[i] - (self.adj_A @ self._buf_T[i])
                nd_p = self._buf_T[i - 1] - (self.adj_A @ self._buf_T[i - 1])
                dQ = self._clean_dQ_det(
                    Q_all[i], Q_all[i - 1], self._buf_cm[i], self._buf_cm[i - 1], dT_i, dT_jump_i, dQrh_i, nd_i - nd_p
                )
                self._process_jump(dQ, pend_dN, pend_hr, N_prev, dT_jump_i, dQrh_i)
                pend_dN = 0
            dN_i = N_i - N_prev
            if dN_i != 0:
                pend_dN = dN_i
                pend_hr = self._buf_hr[i]

        self.pending_dN = pend_dN
        self.pending_hr = pend_hr
        self.taint_morn[self.n_est >= self.cap_est] = False
        if self._buf_occ[-1] == self.cap_est * self.V and np.all(self.n_est <= self.cap_est):
            self.n_est[:] = self.cap_est
            self.taint_morn[:] = False
        self.noon_cleared_today = True

    def observe(
        self, t_obs: np.ndarray, oat_ahu: np.ndarray, raw_occ: float, hour: float, day: int, comfort_now: bool
    ) -> np.ndarray:
        N_now = int(round(max(raw_occ, 0.0)))
        if N_now > 0:
            self.saw_occ_ever = True

        if day != self.last_day:
            self.last_day = day
            self.n_est[:] = 0
            self.taint_morn[:] = False
            self.taint_aft[:] = False
            self.pending_dN = 0
            self.pending_hr = 0.0
            self.n_peak_today = 0
            self.aft_arr_seen = False
            self.noon_cleared_today = False
            self._aft_confirm = None
            self._aft_confirm_v2 = []

        if N_now > self.n_peak_today:
            self.n_peak_today = N_now
        if N_now > self.max_peak_seen:
            self.max_peak_seen = N_now
            self.cap_est = max(1, int(math.ceil(self.max_peak_seen / max(self.V, 1))))

        if self.step_idx >= 2 and self._prev_t_obs is not None and self._u_q2 is not None:
            G, Tsup, Qrh, oat_z, cm_step = self._reconstruct_hvac(self._prev_t_obs, self._u_q2)
        else:
            G = np.zeros(self.V, dtype=np.float64)
            Tsup = np.full(self.V, 294.0, dtype=np.float64)
            Qrh = np.zeros(self.V, dtype=np.float64)
            oat_z = oat_ahu[self.zone_to_ahu].copy()
            cm_step = 0.0

        dT_now = (t_obs - self._prev_t_obs) if self._prev_t_obs is not None else np.zeros(self.V, dtype=np.float64)
        dT_jump = dT_now - self._prev_dT
        dQrh_jump = Qrh - self._prev_Qrh
        dG_now = G - self._prev_G
        Qair_now = G * (Tsup - t_obs)
        dQair_now = Qair_now - self._prev_Qair
        nbr_diff_now = t_obs - (self.adj_A @ t_obs)
        d_nbr = (
            (nbr_diff_now - self._prev_nbr_diff) if self._prev_t_obs is not None else np.zeros(self.V, dtype=np.float64)
        )
        X_arx_now = (
            self._arx_features_step(
                dT_now,
                self._prev_dT,
                dT_jump,
                dQrh_jump,
                self._prev_dQrh1,
                self._prev_dQrh2,
                dG_now,
                self._prev_dG1,
                dQair_now,
                d_nbr,
            )
            if self.use_arx_jump
            else None
        )

        if not self.fit2_done:
            self._buf_T.append(t_obs.copy())
            self._buf_oat.append(oat_z.copy())
            self._buf_G.append(G.copy())
            self._buf_Tsup.append(Tsup.copy())
            self._buf_Qrh.append(Qrh.copy())
            self._buf_cm.append(cm_step)
            self._buf_occ.append(N_now)
            self._buf_hr.append(hour)
            self._buf_dy.append(day)
            if len(self._buf_T) > 900:
                self._buf_T.pop(0)
                self._buf_oat.pop(0)
                self._buf_G.pop(0)
                self._buf_Tsup.pop(0)
                self._buf_Qrh.pop(0)
                self._buf_cm.pop(0)
                self._buf_occ.pop(0)
                self._buf_hr.pop(0)
                self._buf_dy.pop(0)

        did_fit1_now = False
        if (not self.fit1_done) and self.saw_occ_ever and (hour >= 12.85) and (len(self._buf_T) >= 60):
            Q_all = self._fit_from_buffer()
            if Q_all is not None:
                self.fit1_done = True
                self.fit1_step = self.step_idx
                self._replay_day1_morning(Q_all)
                did_fit1_now = True

        did_fit2_now = False
        if (
            self.fit1_done
            and (not self.fit2_done)
            and (self.step_idx >= self.fit1_step + 80)
            and (hour < 0.25)
            and (N_now == 0)
        ):
            Q_all = self._fit_from_buffer()
            if Q_all is not None:
                self.fit2_done = True
                did_fit2_now = True
                if self.use_arx_jump:
                    self._arx_maybe_solve(force=True)
                self._buf_T.clear()
                self._buf_oat.clear()
                self._buf_G.clear()
                self._buf_Tsup.clear()
                self._buf_Qrh.clear()
                self._buf_cm.clear()
                self._buf_occ.clear()
                self._buf_hr.clear()
                self._buf_dy.clear()

        if self.fit1_done and (not did_fit1_now) and (not did_fit2_now) and self._prev_t_obs is not None:
            Q_now = self._step_streaming(self._prev_t_obs, t_obs, oat_z, G, Tsup, Qrh, cm_step)

            if (
                self.use_arx_jump
                and self.fit2_done
                and X_arx_now is not None
                and self.pending_dN == 0
                and N_now == self._prev_N
                and abs(cm_step - self._prev_cm_step) < 0.5
            ):
                dq_raw_step = self._clean_dQ(Q_now, self.Q_prev, cm_step, self._prev_cm_step)
                self._arx_update(X_arx_now, dq_raw_step)
                self._arx_maybe_solve(force=False)

            if self.use_aft_confirm_v2:
                # Detrended cumulative Q signal (removes w_lin FD transient on Q_rh/dT steps)
                dQ_step_det = self._clean_dQ_det(
                    Q_now, self.Q_prev, cm_step, self._prev_cm_step, dT_now, dT_jump, dQrh_jump, d_nbr, X_arx_now
                )
                Q_det_now = self._Q_det_prev + dQ_step_det
                Q_det_now = Q_det_now - float(np.median(Q_det_now))

                # Identify any zones departing on the current step so they don't falsely mask other zones' confirmations
                curr_dep_mask = np.zeros(self.V, dtype=bool)
                if self.pending_dN < 0 and abs(cm_step - self._prev_cm_step) < 0.5:
                    k_dep_c = -self.pending_dN
                    elig_c = (self.n_est > 0) | self.taint_morn
                    cap_c = np.where(elig_c, np.maximum(self.n_est, 1), 0).astype(np.int32)
                    if int(np.sum(cap_c)) < k_dep_c:
                        cap_c = np.maximum(cap_c, 1)
                    cnt_c, _, _, _ = _assign_jump_exact(-dQ_step_det, k_dep_c, cap_c)
                    curr_dep_mask = cnt_c > 0

                # Evaluate pending per-zone confirmations (survives departures in OTHER zones, with margin guard)
                if self._aft_confirm_v2:
                    still_pending: list[dict[str, Any]] = []
                    for item in self._aft_confirm_v2:
                        if abs(cm_step - self._prev_cm_step) > 0.5:
                            continue
                        item["age"] += 1
                        vz = int(item["vz"])
                        cnt_v = int(item["cnt"])
                        if curr_dep_mask[vz]:
                            continue
                        # 2-step detrended drop across all zones so we can verify vz stands out cleanly
                        drops_all = 0.5 * (item["q_b1_all"] + item["q_b2_all"]) - 0.5 * (item["q_a1_all"] + Q_det_now)
                        drops_all = drops_all - float(np.median(drops_all))
                        drop_v = float(drops_all[vz])
                        other_mask = np.ones(self.V, dtype=bool)
                        other_mask[item["sel_z"]] = False
                        other_mask[curr_dep_mask] = False
                        max_other = float(np.max(drops_all[other_mask])) if np.any(other_mask) else -1e9
                        margin_v = drop_v - max_other
                        if (
                            drop_v >= 44.0 * cnt_v
                            and abs(drop_v - 70.0 * cnt_v) <= 28.0
                            and margin_v >= 18.0
                            and max_other <= 26.0
                        ):
                            self.taint_aft[vz] = False
                        elif item["age"] < 2:
                            item["q_a1_all"] = Q_det_now.copy()
                            still_pending.append(item)
                    self._aft_confirm_v2 = still_pending

                if self.pending_dN != 0:
                    dQ = dQ_step_det
                    if self.pending_dN < 0 and abs(cm_step - self._prev_cm_step) < 0.5:
                        k_dep = -self.pending_dN
                        elig = (self.n_est > 0) | self.taint_morn
                        cap_b = np.where(elig, np.maximum(self.n_est, 1), 0).astype(np.int32)
                        if int(np.sum(cap_b)) < k_dep:
                            cap_b = np.maximum(cap_b, 1)
                        ta_before = self.taint_aft.copy()
                        self._process_jump(dQ, self.pending_dN, self.pending_hr, self._prev_N, dT_jump, dQrh_jump)
                        newly_tainted = self.taint_aft & (~ta_before)
                        if np.any(newly_tainted):
                            cnt1, _, _, _ = _assign_jump_exact(-dQ, k_dep, cap_b)
                            sel_z = np.flatnonzero(cnt1 > 0)
                            for vz in sel_z:
                                if newly_tainted[vz]:
                                    self._aft_confirm_v2.append(
                                        {
                                            "vz": int(vz),
                                            "cnt": int(cnt1[vz]),
                                            "sel_z": sel_z.copy(),
                                            "age": 0,
                                            "q_b1_all": self._Q_det_prev.copy(),
                                            "q_b2_all": self._Q_det_m2.copy(),
                                            "q_a1_all": Q_det_now.copy(),
                                        }
                                    )
                    else:
                        self._process_jump(dQ, self.pending_dN, self.pending_hr, self._prev_N, dT_jump, dQrh_jump)
                    self.pending_dN = 0

                self._Q_det_m2 = self._Q_det_prev.copy()
                self._Q_det_prev = Q_det_now
            else:
                if self._aft_confirm is not None:
                    if self.pending_dN == 0 and abs(cm_step - self._prev_cm_step) < 0.5:
                        k_dep, cap_b, cnt1, sel_z, q_b1, q_b2, q_a1 = self._aft_confirm
                        dQ2 = 0.5 * (q_a1 + Q_now) - 0.5 * (q_b1 + q_b2)
                        dQ2 = dQ2 - float(np.median(dQ2))
                        cnt2, ms2, mu2, _ = _assign_jump_exact(-dQ2, k_dep, cap_b)
                        m2 = ms2 - mu2
                        if (
                            np.array_equal(cnt2, cnt1)
                            and m2 >= 22.0
                            and (ms2 + 35.0) >= 40.0
                            and (mu2 + 35.0) <= 24.0
                            and all(abs(float(-dQ2[vz]) - 70.0 * float(cnt2[vz])) <= 30.0 for vz in sel_z)
                        ):
                            self.taint_aft[sel_z] = False
                    self._aft_confirm = None

                if self.pending_dN != 0:
                    dQ = self._clean_dQ_det(
                        Q_now, self.Q_prev, cm_step, self._prev_cm_step, dT_now, dT_jump, dQrh_jump, d_nbr, X_arx_now
                    )
                    if self.pending_dN < 0 and abs(cm_step - self._prev_cm_step) < 0.5:
                        k_dep = -self.pending_dN
                        elig = (self.n_est > 0) | self.taint_morn
                        cap_b = np.where(elig, np.maximum(self.n_est, 1), 0).astype(np.int32)
                        if int(np.sum(cap_b)) < k_dep:
                            cap_b = np.maximum(cap_b, 1)
                        ta_before = self.taint_aft.copy()
                        self._process_jump(dQ, self.pending_dN, self.pending_hr, self._prev_N, dT_jump, dQrh_jump)
                        newly_tainted = self.taint_aft & (~ta_before)
                        if np.any(newly_tainted):
                            cnt1, _, _, _ = _assign_jump_exact(-dQ, k_dep, cap_b)
                            sel_z = np.flatnonzero(cnt1 > 0)
                            if len(sel_z) > 0 and np.all(newly_tainted[sel_z]):
                                self._aft_confirm = (
                                    k_dep,
                                    cap_b,
                                    cnt1,
                                    sel_z,
                                    self.Q_prev.copy(),
                                    self._Q_m2.copy(),
                                    Q_now.copy(),
                                )
                    else:
                        self._process_jump(dQ, self.pending_dN, self.pending_hr, self._prev_N, dT_jump, dQrh_jump)
                    self.pending_dN = 0

            self._Q_m2 = self.Q_prev.copy()
            self.Q_prev = Q_now

            dN_now = N_now - self._prev_N
            if dN_now != 0:
                self.pending_dN = dN_now
                self.pending_hr = hour

        if self.fit1_done and (not self.noon_cleared_today) and (hour >= 12.85) and (self.n_peak_today > 0):
            cap_today = max(1, int(math.ceil(self.n_peak_today / max(self.V, 1))))
            self.cap_est = max(self.cap_est, cap_today)
            self.taint_morn[self.n_est >= cap_today] = False
            self.noon_cleared_today = True

        if N_now == self.cap_est * self.V and hour < 13.5 and np.all(self.n_est <= self.cap_est):
            self.n_est[:] = self.cap_est
            self.taint_morn[:] = False
            self.taint_aft[:] = False
        if N_now == 0:
            self.n_est[:] = 0
            self.taint_morn[:] = False
            self.taint_aft[:] = False

        self._prev_t_obs = t_obs.copy()
        self._prev_dT = dT_now
        self._prev_dQrh2 = self._prev_dQrh1
        self._prev_dQrh1 = dQrh_jump
        self._prev_Qrh = Qrh.copy()
        self._prev_dG1 = dG_now
        self._prev_G = G.copy()
        self._prev_Qair = Qair_now
        self._prev_nbr_diff = nbr_diff_now
        self._prev_cm_step = cm_step
        self._prev_N = N_now
        self.step_idx += 1

        if comfort_now and (hour >= 13.0):
            if N_now == 0 and self.n_peak_today > 0:
                return np.ones(self.V, dtype=bool)
            fit_calibrated = (not self.require_calibrated_fit) or self.fit2_done or (self.fit1_step >= 180)
            if fit_calibrated and self.fit1_done and (not self.aft_arr_seen) and (self.pending_dN <= 0):
                return (self.n_est == 0) & (~self.taint_morn) & (~self.taint_aft)
        return np.zeros(self.V, dtype=bool)

    def push_action(
        self,
        oat_ahu: np.ndarray,
        tw_obs: float,
        comfort_now: bool,
        ahu_on: np.ndarray,
        sat_sp: np.ndarray,
        p_stat: np.ndarray,
        recirc: np.ndarray,
        damp: np.ndarray,
        valve: np.ndarray,
        dp_bar: float,
        hws_on: float,
    ) -> None:
        self._u_q2 = self._u_q1
        self._u_q1 = (
            oat_ahu.copy(),
            float(tw_obs),
            1.0 if comfort_now else 0.0,
            ahu_on.copy(),
            sat_sp.copy(),
            p_stat.copy(),
            recirc.copy(),
            damp.copy(),
            valve.copy(),
            float(dp_bar),
            float(hws_on),
        )


# ---------------------------------------------------------------------------
# 2.4 Controller (SmartBasePolicy)
# ---------------------------------------------------------------------------
class SmartBasePolicy:
    """Analytical one-step MPC controller (exact v1 parity with notebook v8.3)."""

    name = "smart_base"

    COMFORT_MARGIN_K = 0.065
    STABLE_MARGIN_K = 0.032
    STANDBY_LO_K = 200.0
    STANDBY_HI_K = 350.0
    EMPTY_CONFIRM_STEPS = 6
    RLS_FORGET = 0.997
    DISTURB_RATE = 0.35
    ERR_EMA_RATE = 0.06
    MED_EMA_RATE = 0.20
    SLOW_EMA_RATE = 1.0 / 48.0
    WATER_MIN_K = 310.0
    WATER_MAX_K = 350.0
    WATER_ACTIVE_FLOOR_K = 314.0
    WATER_PREHEAT_K = 332.0
    PRECOOL_CREDIT = 0.18
    PRECOOL_SP_CAP = 300.0
    CW_ALPHA = 3.2
    GAS_COST_RATIO = 0.495

    def __init__(
        self,
        building_meta_data: Mapping[str, Any],
        action_spec: Any,
        *,
        use_jump_tracker: bool = True,
        fix_tz_and_flow_norm: bool = False,
        expand_ext_wall_2cv: bool = False,
        water_idle_min: bool = False,
        use_prestart_v2: bool = False,
        prestart_relax_ahu_lock: bool = False,
        prestart_slab_weight: float = 0.85,
        use_cool_prestart_v2: bool = False,
        precool_mode: str = "none",
        use_coast_margin_v2: bool = False,
        use_coast_only: bool = False,
        use_cold_pulse: bool = False,
        use_occ_v2: bool = False,
        use_aft_confirm_v2: bool = False,
        use_arx_jump: bool = False,
        use_arx_blend: bool = False,
        require_calibrated_fit: bool = False,
        dqrh_taint_thr: float = 250.0,
    ) -> None:
        self.meta = building_meta_data
        self.action_spec = action_spec
        self.use_jump_tracker = bool(use_jump_tracker)
        self.fix_tz_and_flow_norm = bool(fix_tz_and_flow_norm)
        self.expand_ext_wall_2cv = bool(expand_ext_wall_2cv)
        self.water_idle_min = bool(water_idle_min)
        self.use_prestart_v2 = bool(use_prestart_v2)
        self.prestart_relax_ahu_lock = bool(prestart_relax_ahu_lock)
        self.prestart_slab_weight = float(prestart_slab_weight)
        self.use_cool_prestart_v2 = bool(use_cool_prestart_v2)
        self.precool_mode = str(precool_mode)
        self.use_coast_margin_v2 = bool(use_coast_margin_v2)
        self.use_coast_only = bool(use_coast_only)
        self.use_cold_pulse = bool(use_cold_pulse)
        self.use_occ_v2 = bool(use_occ_v2)
        self.use_aft_confirm_v2 = bool(use_aft_confirm_v2)
        self.use_arx_jump = bool(use_arx_jump)
        self.use_arx_blend = bool(use_arx_blend)
        self.require_calibrated_fit = bool(require_calibrated_fit)
        self.dqrh_taint_thr = float(dqrh_taint_thr)
        self.n_disc = int(building_meta_data["n_discrete_action"])
        self.n_cont = int(building_meta_data["n_continuous_action"])

        names = list(building_meta_data["observation_field_names"])
        self._f2i = {n: i for i, n in enumerate(names)}

        obs_norm = building_meta_data["observation_normalization_metadata"]
        z_norm = obs_norm["zone_air_temperature_sensor"]
        self.zt_mean = float(z_norm["sample_mean"])
        self.zt_std = float(z_norm["sample_std"])

        self.comfort_lo, self.comfort_hi = [float(x) for x in building_meta_data["comfort_temp_window"]]
        self.eco_lo, self.eco_hi = [float(x) for x in building_meta_data["eco_temp_window"]]
        self.morning_start = int(building_meta_data["morning_start_hour"])
        self.evening_start = int(building_meta_data["evening_start_hour"])

        act_norm = building_meta_data.get("action_normalization_metadata", {})

        def _bounds(key: str, lo: float, hi: float) -> tuple[float, float]:
            info = act_norm.get(key)
            if not info:
                return lo, hi
            return float(info["min_native_value"]), float(info["max_native_value"])

        self.sat_lo, self.sat_hi = _bounds("ahu_1_supply_air_temperature_setpoint", 285.0, 305.0)
        self.sp_lo, self.sp_hi = _bounds("ahu_1_supply_air_static_pressure_setpoint", 0.0, 2000.0)
        self.wt_lo, self.wt_hi = _bounds("supply_water_temperature_setpoint", 310.0, 350.0)
        self.dp_lo, self.dp_hi = _bounds("differential_pressure_setpoint", 0.0, 20.0)

        self.hod_sin_idx = self._f2i.get("hod_sin_000")
        self.hod_cos_idx = self._f2i.get("hod_cos_000")
        self.dow_sin_idx = self._f2i.get("dow_sin_000")
        self.dow_cos_idx = self._f2i.get("dow_cos_000")
        self.comfort_now_idx = self._f2i.get("comfort_mode_now")
        self.comfort_soon_idx = self._f2i.get("comfort_mode_soon")
        self.num_occ_idx = self._f2i.get("num_occupants")
        self.hws_temp_idx = self._f2i.get("hws_supply_water_temperature_sensor")

        ahu_map: Mapping[str, list[str]] = building_meta_data["ahu_zone_assignments"]
        temp_indices = list(building_meta_data["temp_indices"])
        pres_indices = list(building_meta_data["pressure_indices"])
        recirc_indices = list(building_meta_data["recirculation_indices"])
        water_indices = list(building_meta_data["water_indices"])
        zone_act_map = building_meta_data["zone_action_indices"]

        ahu_ids = sorted(ahu_map.keys(), key=_numeric_suffix)
        self.K = min(len(temp_indices), len(ahu_ids))
        ahu_ids = ahu_ids[: self.K]

        self.room_ids: list[str] = []
        self.vav_ids: list[str] = []
        self.zone_to_ahu: list[int] = []
        self.ahu_zones: list[np.ndarray] = []

        self.a_temp_act = np.array(temp_indices[: self.K], dtype=np.int64)
        self.a_pres_act = np.array(pres_indices[: self.K], dtype=np.int64)
        self.a_recirc_act = np.array(recirc_indices[: self.K], dtype=np.int64)
        self.a_oat_idx: list[int | None] = []

        z_temp_obs: list[int] = []
        z_lo_obs: list[int | None] = []
        z_hi_obs: list[int | None] = []
        z_damp_act: list[int] = []
        z_rh_act: list[int] = []

        for k, aid in enumerate(ahu_ids):
            self.a_oat_idx.append(self._f2i.get(f"ahs_{aid}_outside_air_temperature_sensor"))
            zpos: list[int] = []
            for room in sorted(ahu_map[aid], key=_numeric_suffix):
                vid = room.replace("room_", "VAV_")
                t_i = self._f2i.get(f"{vid}_zone_air_temperature_sensor")
                if t_i is None:
                    continue
                act_m = zone_act_map.get(vid, {})
                zpos.append(len(self.room_ids))
                self.room_ids.append(room)
                self.vav_ids.append(vid)
                self.zone_to_ahu.append(k)
                z_temp_obs.append(t_i)
                z_lo_obs.append(self._f2i.get(f"{vid}_zone_air_heating_temperature_setpoint_sensor"))
                z_hi_obs.append(self._f2i.get(f"{vid}_zone_air_cooling_temperature_setpoint_sensor"))
                z_damp_act.append(act_m["supply_air_damper_percentage_command"])
                z_rh_act.append(act_m["reheat_valve_percentage_command"])
            self.ahu_zones.append(np.asarray(zpos, dtype=np.int64))

        self.V = len(self.room_ids)
        self.zone_to_ahu_arr = np.asarray(self.zone_to_ahu, dtype=np.int64)
        self.z_temp_obs = np.asarray(z_temp_obs, dtype=np.int64)
        self.z_lo_obs = z_lo_obs
        self.z_hi_obs = z_hi_obs
        self.z_damp_act = np.asarray(z_damp_act, dtype=np.int64)
        self.z_rh_act = np.asarray(z_rh_act, dtype=np.int64)

        self.water_temp_act = int(water_indices[0])
        self.water_dp_act = int(pres_indices[self.K])
        self.water_disc_act = self.K

        self.area_m2, self.ext_edge_m = _zone_geometry_from_map(building_meta_data.get("zone_map"), self.room_ids)
        self.adj_A, self.int_wall_m = _zone_wall_graph(
            building_meta_data.get("zone_map"), self.room_ids, self.ahu_zones
        )
        eff_cap = 5200.0 * self.area_m2 + 12000.0 * np.sqrt(self.area_m2)
        self.g_prior = np.clip(DT_SEC / eff_cap, 0.05e-3, 3.0e-3)
        self.g_lo = 0.50 * self.g_prior
        self.g_hi = 1.45 * self.g_prior

        self.theta1_prior = np.clip(20.0 * self.g_prior * 4.5 * self.ext_edge_m, 0.0, 0.8)
        self.theta1_hi = np.where(
            self.ext_edge_m <= 0.5, 0.04, np.clip(20.0 * self.g_hi * 9.0 * self.ext_edge_m, 0.12, 1.5)
        )
        self.theta4_prior = np.zeros(self.V, dtype=np.float64)
        self.theta5_prior = np.clip(self.g_prior * 8.0 * self.area_m2, 0.02, 0.35)

        self.sat_grid = np.linspace(self.sat_lo, self.sat_hi, 21, dtype=np.float64)
        self.w_exact_zone = 53900.0 * (float(self.K) / max(float(self.V), 1.0))
        if self.fix_tz_and_flow_norm:
            self.tz_off = 0.0
        else:
            self.tz_off = _TZ_UTC_OFF.get(str(building_meta_data.get("time_zone", "US/Pacific")), 7.5)

        self._obs_norm = obs_norm
        self.z_flow_sp_obs = [self._f2i.get(f"{vid}_supply_air_flowrate_setpoint") for vid in self.vav_ids]
        if self.use_jump_tracker:
            t_area, t_ext, t_int, t_dead, t_adj = _exact_zone_faces(
                building_meta_data.get("zone_map"),
                self.room_ids,
                expand_ext_wall_2cv=self.expand_ext_wall_2cv,
            )
            self.jump_tracker: DigitalTwinJumpTracker | None = DigitalTwinJumpTracker(
                self.V,
                self.K,
                self.zone_to_ahu_arr,
                self.ahu_zones,
                t_area,
                t_ext,
                t_int,
                t_dead,
                t_adj,
                use_occ_v2=self.use_occ_v2,
                use_aft_confirm_v2=self.use_aft_confirm_v2,
                use_arx_jump=self.use_arx_jump,
                use_arx_blend=self.use_arx_blend,
                require_calibrated_fit=self.require_calibrated_fit,
                dqrh_taint_thr=self.dqrh_taint_thr,
            )
        else:
            self.jump_tracker = None
        self.px_empty: np.ndarray | None = None
        self.reset()

    def reset(self) -> None:
        self.theta_prior = np.zeros((self.V, 8), dtype=np.float64)
        self.theta_prior[:, 1] = self.theta1_prior
        self.theta_prior[:, 2] = 1.40
        self.theta_prior[:, 3] = 0.25
        self.theta_prior[:, 4] = self.theta4_prior
        self.theta_prior[:, 5] = self.theta5_prior
        self.theta_prior[:, 6] = 0.03
        self.theta_prior[:, 7] = self.g_prior * 1000.0
        self.theta = self.theta_prior.copy()

        self.P = np.broadcast_to(np.eye(8, dtype=np.float64) * 0.5, (self.V, 8, 8)).copy()
        self.residual = np.zeros(self.V, dtype=np.float64)
        self.model_err = np.full(self.V, 0.06, dtype=np.float64)
        self.t_med: np.ndarray | None = None
        self.t_slow: np.ndarray | None = None

        self.step_count = 0
        self.last_obs_t: np.ndarray | None = None
        self.pending_u1: tuple[Any, ...] | None = None
        self.pending_u2: tuple[Any, ...] | None = None

        self._occ_is_normalized = False
        self.last_is_active = False
        self.comfort_steps_today = 0
        self.saw_occ_today = False
        self.last_day = -1
        self.oat_ema: float | None = None
        self.oat_hist: deque[float] = deque(maxlen=288)
        self.oat_by_hr = np.zeros(24, dtype=np.float64)
        self.oat_by_hr_seen = np.zeros(24, dtype=bool)
        self._mpc_cache_step: int = -999
        self._mpc_start_hr: float = 12.0
        self._mpc_depth_k: float = 0.0
        self.steps_since_heat = 999999

        self.is_ashp = False
        self._ashp_hits = 0
        self._prev_wt_sp: float | None = None
        self._prev_wt_obs: float | None = None
        if self.jump_tracker is not None:
            self.jump_tracker.reset()

    @staticmethod
    def _encode(val: float, lo: float, hi: float) -> float:
        if hi <= lo:
            return 0.0
        return float(np.clip(2.0 * (val - lo) / (hi - lo) - 1.0, -1.0, 1.0))

    def _hour_day(self, obs: np.ndarray) -> tuple[float, int]:
        hs = float(obs[self.hod_sin_idx]) if self.hod_sin_idx is not None else 0.0
        hc = float(obs[self.hod_cos_idx]) if self.hod_cos_idx is not None else 1.0
        ha = math.atan2(hs, hc)
        if ha < 0.0:
            ha += 2.0 * math.pi
        hour = 24.0 * ha / (2.0 * math.pi)

        ds = float(obs[self.dow_sin_idx]) if self.dow_sin_idx is not None else 0.0
        dc = float(obs[self.dow_cos_idx]) if self.dow_cos_idx is not None else 1.0
        da = math.atan2(ds, dc)
        if da < 0.0:
            da += 2.0 * math.pi
        day = int(round(7.0 * da / (2.0 * math.pi))) % 7
        return hour, day

    def _decode_raw_occ(self, obs: np.ndarray) -> float:
        """Auto-detect raw vs 125-normalized num_occupants."""
        if self.num_occ_idx is None:
            return 0.0
        v = float(obs[self.num_occ_idx])
        if not math.isfinite(v):
            return 0.0
        if v < -0.05:
            self._occ_is_normalized = True
        if self._occ_is_normalized:
            return max(0.0, v * 126.0 + 125.0)
        return max(0.0, v)

    def _build_phi(
        self,
        t_ref: np.ndarray,
        oat_zone: np.ndarray,
        t_med_ref: np.ndarray,
        t_slow_ref: np.ndarray,
        comfort_mode: float,
        occ_norm: float,
    ) -> np.ndarray:
        nbr = self.adj_A @ t_ref
        return np.stack(
            [
                np.ones(self.V, dtype=np.float64),
                (oat_zone - t_ref) / 20.0,
                (t_med_ref - t_ref) / 5.0,
                (t_slow_ref - t_ref) / 5.0,
                (nbr - t_ref) / 5.0,
                np.full(self.V, comfort_mode, dtype=np.float64),
                np.full(self.V, occ_norm, dtype=np.float64),
            ],
            axis=1,
        )

    def _predict_next(
        self,
        t_start: np.ndarray,
        drift: np.ndarray,
        g: np.ndarray,
        G: np.ndarray,
        T_sup: np.ndarray | float,
        H: np.ndarray,
    ) -> np.ndarray:
        return (t_start + drift + g * (G * T_sup + H)) / (1.0 + g * G)

    def _update_rls(self, t_prev: np.ndarray, t_next_obs: np.ndarray, action_info: tuple[Any, ...]) -> None:
        G, T_sup, H, oat_z, cmode, occ_n, t_med_s, t_slow_s = action_info
        phi = self._build_phi(t_prev, oat_z, t_med_s, t_slow_s, cmode, occ_n)
        g = self.theta[:, 7] / 1000.0
        drift_pre = np.einsum("vi,vi->v", phi, self.theta[:, :7]) + self.residual
        t_pred_pre = self._predict_next(t_prev, drift_pre, g, G, T_sup, H)

        err = np.abs(t_next_obs - t_pred_pre)
        self.model_err = (1.0 - self.ERR_EMA_RATE) * self.model_err + self.ERR_EMA_RATE * np.minimum(err, 2.0)

        y = t_next_obs - t_prev
        q_net_kw = (G * (T_sup - t_next_obs) + H) / 1000.0
        X = np.concatenate([phi, q_net_kw[:, None]], axis=1)

        pred_raw = np.einsum("vi,vi->v", X, self.theta)
        innov = np.clip(y - pred_raw, -2.5, 2.5)

        PX = np.einsum("vij,vj->vi", self.P, X)
        xPx = np.maximum(np.einsum("vi,vi->v", X, PX), 0.0)
        denom = self.RLS_FORGET + xPx
        K_gain = PX / np.maximum(denom[:, None], 1e-6)
        self.theta += K_gain * innov[:, None]
        self.theta = 0.9995 * self.theta + 0.0005 * self.theta_prior

        self.theta[:, 0] = np.clip(self.theta[:, 0], -0.45, 0.45)
        self.theta[:, 1] = np.clip(self.theta[:, 1], 0.0, self.theta1_hi)
        self.theta[:, 2] = np.clip(self.theta[:, 2], 0.0, 2.8)
        self.theta[:, 3] = np.clip(self.theta[:, 3], 0.0, 1.2)
        self.theta[:, 4] = np.clip(self.theta[:, 4], 0.0, 1.5)
        self.theta[:, 5] = np.clip(self.theta[:, 5], -0.1, 0.50)
        self.theta[:, 6] = np.clip(self.theta[:, 6], 0.0, 0.35)
        self.theta[:, 7] = np.clip(self.theta[:, 7], self.g_lo * 1000.0, self.g_hi * 1000.0)

        eye8 = np.eye(8, dtype=np.float64)[None, :, :]
        I_KX = eye8 - K_gain[:, :, None] * X[:, None, :]
        P_post = (I_KX @ self.P) @ np.swapaxes(I_KX, 1, 2) + self.RLS_FORGET * (K_gain[:, :, None] * K_gain[:, None, :])
        P_new = 0.5 * (P_post + np.swapaxes(P_post, 1, 2)) / self.RLS_FORGET
        P_new += 1e-5 * eye8
        diag = np.diagonal(P_new, axis1=1, axis2=2)
        too_big = np.max(diag, axis=1) > 4.0
        if np.any(too_big):
            scale = np.minimum(1.0, 4.0 / np.maximum(np.max(diag[too_big], axis=1), 1e-6))
            P_new[too_big] *= scale[:, None, None]
        if np.all(np.isfinite(P_new)):
            self.P = P_new
        else:
            self.P = np.broadcast_to(np.eye(8, dtype=np.float64) * 0.5, (self.V, 8, 8)).copy()

        pred_post = np.einsum("vi,vi->v", X, self.theta)
        self.residual = (1.0 - self.DISTURB_RATE) * self.residual + self.DISTURB_RATE * np.clip(
            y - pred_post, -1.0, 1.0
        )

        stuck = (self.model_err > 0.55) & (np.abs(self.residual) > 0.85)
        if np.any(stuck):
            self.theta[stuck] = 0.85 * self.theta[stuck] + 0.15 * self.theta_prior[stuck]
            self.P[stuck] = np.eye(8, dtype=np.float64) * 0.5

    def _solve_ahu(
        self,
        zpos: np.ndarray,
        t_cur: np.ndarray,
        drift: np.ndarray,
        g: np.ndarray,
        lo: np.ndarray,
        hi: np.ndarray,
        oat: float,
        t_water: float,
        elec_mult: float,
        comfort_weight: float | np.ndarray,
        gas_ratio: float | None = None,
        off_lo: np.ndarray | None = None,
        off_hi: np.ndarray | None = None,
        free_precool_hi: np.ndarray | None = None,
        lo_real: np.ndarray | None = None,
        hi_real: np.ndarray | None = None,
        pulse_credit_lo: np.ndarray | None = None,
    ) -> tuple[int, float, float, float, np.ndarray, np.ndarray, np.ndarray, float, np.ndarray]:
        gas_r = self.GAS_COST_RATIO if gas_ratio is None else float(gas_ratio)
        n_z = len(zpos)
        t_z = t_cur[zpos]
        d_z = drift[zpos]
        g_z = g[zpos]
        lo_z = lo[zpos]
        hi_z = hi[zpos]
        lr_z = lo_z if lo_real is None else lo_real[zpos]
        hr_z = hi_z if hi_real is None else hi_real[zpos]
        cw_z = comfort_weight[zpos] if isinstance(comfort_weight, np.ndarray) else comfort_weight
        t_free = t_z + d_z

        def _comf_pen_vec(t_next_mat: np.ndarray, lb: np.ndarray, hb: np.ndarray) -> np.ndarray:
            viol = np.maximum(0.0, lb - t_next_mat) + np.maximum(0.0, t_next_mat - hb)
            sf = np.where(viol <= 5.0, viol + 0.15 * viol * viol, 5.0 + ((viol - 5.0) ** 2) / 5.0 + 3.75)
            return np.sum(cw_z * sf, axis=-1)

        olo = lo_z if off_lo is None else off_lo[zpos]
        ohi = hi_z if off_hi is None else off_hi[zpos]

        best_cost = float(_comf_pen_vec(t_free, olo, ohi))
        best = (
            0,
            self.sat_hi,
            MIN_STATIC_PA,
            MAX_RECIRC,
            np.full(n_z, MIN_DAMPER, dtype=np.float64),
            np.zeros(n_z, dtype=np.float64),
            np.zeros(n_z, dtype=np.float64),
            float(np.mean(t_z)),
            np.zeros(n_z, dtype=np.float64),
        )
        t_ret_est = float(np.mean(t_z))
        precool_active = (free_precool_hi is not None) and (oat < t_ret_est - 1.5)
        if best_cost <= 1e-6 and not precool_active:
            return best

        max_w_cap_rate = RHO_CP_WATER * (KV_VALVE * math.sqrt(MAX_PUMP_DP_BAR) / 3600.0)
        hi_flow = np.minimum(hi_z, free_precool_hi[zpos]) if precool_active else hi_z
        need_heat = t_free < lo_z
        has_heat = bool(np.any(need_heat))
        idx_h = np.where(need_heat)[0] if has_heat else None
        t_dis_max = min(MAX_DISCHARGE_K, t_water)
        max_zone_lift = np.maximum(t_dis_max - lo_z[idx_h], 0.5) if has_heat else None
        q_net_need_h = (lo_z[idx_h] - t_free[idx_h]) / g_z[idx_h] if has_heat else None

        t_mix_max_rec = MAX_RECIRC * t_ret_est + (1.0 - MAX_RECIRC) * oat
        if t_mix_max_rec <= self.sat_lo + 0.05 and (not precool_active) and (not bool(np.any(t_free > hi_z))):
            sat_list: list[float] = [self.sat_hi]
            rec_list: list[float] = [MAX_RECIRC]
        else:
            sat_list = [float(s) for s in self.sat_grid if s < t_mix_max_rec - 0.05]
            sat_list.append(self.sat_hi)
            rec_list = [MAX_RECIRC] * len(sat_list)
            dyn_sat = float(np.clip(np.min(hi_z) - 1.5, self.sat_lo, self.sat_hi))
            if dyn_sat < t_mix_max_rec - 0.05:
                sat_list.append(dyn_sat)
                rec_list.append(MAX_RECIRC)
            if oat < t_ret_est - 0.3 and (precool_active or bool(np.any(t_free > hi_z))):
                for r_econ in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6):
                    sat_list.append(self.sat_hi)
                    rec_list.append(r_econ)
                    if r_econ in (0.0, 0.2, 0.4, 0.6):
                        t_mix_e = r_econ * t_ret_est + (1.0 - r_econ) * oat
                        if t_mix_e > self.sat_lo + 0.05:
                            sat_list.append(float(np.clip(t_mix_e, self.sat_lo, self.sat_hi)))
                            rec_list.append(r_econ)
                if oat > self.sat_lo + 0.2:
                    for s in self.sat_grid:
                        if s < oat - 0.1:
                            sat_list.append(float(s))
                            rec_list.append(0.0)

        p_cap_list = (DESIGN_STATIC_PA, 500.0, MIN_STATIC_PA)
        sat_base = np.asarray(sat_list, dtype=np.float64)
        rec_base = np.asarray(rec_list, dtype=np.float64)
        n_base = sat_base.shape[0]
        sat_arr = np.tile(sat_base, len(p_cap_list))
        rec_arr = np.tile(rec_base, len(p_cap_list))
        p_cap_base = np.repeat(np.asarray(p_cap_list, dtype=np.float64), n_base)

        t_mix = rec_arr * t_ret_est + (1.0 - rec_arr) * oat
        t_sup = np.minimum(t_mix, sat_arr)
        is_free_econ = precool_active & (sat_arr >= self.sat_hi - 0.1) & (t_mix <= sat_arr)

        hi_mat = np.where(is_free_econ[:, None], hi_flow[None, :], hi_z[None, :])
        nc_mat = t_free[None, :] > hi_mat
        p_cap_vec = np.where(
            is_free_econ & (best_cost <= 1e-6), np.minimum(p_cap_base, self.PRECOOL_SP_CAP), p_cap_base
        )

        def _compute_flows_batch(t_sup_vec: np.ndarray, hi_m: np.ndarray, nc_m: np.ndarray, p_caps: np.ndarray):
            m_b = t_sup_vec.shape[0]
            flow_req = np.zeros((m_b, n_z), dtype=np.float64)
            gap_c = hi_m - t_sup_vec[:, None]
            can_cool = nc_m & (gap_c > 0.10)
            if np.any(can_cool):
                safe_gap = np.where(can_cool, gap_c, 1.0)
                G_req = (t_free[None, :] - hi_m) / (g_z[None, :] * safe_gap)
                flow_req = np.where(can_cool, np.clip(G_req / RHO_CP_AIR, 0.0, MAX_AIR_FLOW_VAV), flow_req)
            if has_heat:
                f_h = np.broadcast_to((q_net_need_h / (RHO_CP_AIR * max_zone_lift))[None, :], (m_b, len(idx_h))).copy()
                lo_h = lo_z[idx_h]
                t_free_h = t_free[idx_h]
                g_h = g_z[idx_h]
                max_lo_h = float(lo_h.max())
                min_lo_h = float(lo_h.min())
                warm_mask = t_sup_vec > max_lo_h + 0.15
                if np.any(warm_mask):
                    ts_w = t_sup_vec[warm_mask, None]
                    f_free = (lo_h[None, :] - t_free_h[None, :]) / (
                        g_h[None, :] * RHO_CP_AIR * (ts_w - lo_h[None, :])
                    )
                    f_h[warm_mask] = np.minimum(f_h[warm_mask], f_free)
                cold_mask = t_sup_vec < min_lo_h
                if np.any(cold_mask):
                    ts_c = t_sup_vec[cold_mask]
                    h_w_cap = max_w_cap_rate * np.maximum(t_water - ts_c, 0.0)
                    f_w_opt = h_w_cap / (RHO_CP_AIR * np.maximum(t_dis_max - ts_c, 0.5))
                    f_h[cold_mask] = np.minimum(f_h[cold_mask], f_w_opt[:, None])
                flow_req[:, idx_h] = np.clip(f_h, 0.0, MAX_AIR_FLOW_VAV)

            max_frac = np.max(flow_req, axis=1) / MAX_AIR_FLOW_VAV
            p_static = np.clip(DESIGN_STATIC_PA * (max_frac * max_frac), MIN_STATIC_PA, p_caps)
            flow_scale = np.sqrt(p_static / DESIGN_STATIC_PA)
            dampers = np.clip(flow_req / (MAX_AIR_FLOW_VAV * flow_scale[:, None]), MIN_DAMPER, 1.0)
            flows = dampers * (MAX_AIR_FLOW_VAV * flow_scale[:, None])
            tot_flow = np.sum(flows, axis=1)
            over = tot_flow > MAX_AIR_FLOW_AHU
            if np.any(over):
                flows[over] *= (MAX_AIR_FLOW_AHU / tot_flow[over])[:, None]
                tot_flow[over] = MAX_AIR_FLOW_AHU
            return p_static, dampers, flows, tot_flow

        p_static, dampers, flows, tot_flow = _compute_flows_batch(t_sup, hi_mat, nc_mat, p_cap_vec)
        t_ret_actual = (flows @ t_z) / np.maximum(tot_flow, 1e-6)
        t_mix_actual = rec_arr * t_ret_actual + (1.0 - rec_arr) * oat
        t_sup_actual = np.minimum(t_mix_actual, sat_arr)

        ref = np.abs(t_sup_actual - t_sup) > 0.15
        if np.any(ref):
            ps_r, dm_r, fl_r, tf_r = _compute_flows_batch(t_sup_actual[ref], hi_mat[ref], nc_mat[ref], p_cap_vec[ref])
            p_static[ref] = ps_r
            dampers[ref] = dm_r
            flows[ref] = fl_r
            tot_flow[ref] = tf_r
            t_ret_r = (fl_r @ t_z) / np.maximum(tf_r, 1e-6)
            t_mix_r = rec_arr[ref] * t_ret_r + (1.0 - rec_arr[ref]) * oat
            t_mix_actual[ref] = t_mix_r
            t_sup_actual[ref] = np.minimum(t_mix_r, sat_arr[ref])

        G_arr = RHO_CP_AIR * flows
        H_need = ((1.0 + g_z[None, :] * G_arr) * lo_z[None, :] - t_free[None, :]) / g_z[None, :] - G_arr * t_sup_actual[
            :, None
        ]
        hot_guard = t_z > hi_z - 0.5
        H_need = np.where(hot_guard[None, :], 0.0, np.maximum(0.0, H_need))
        water_gap = np.maximum(t_water - t_sup_actual, 0.0)
        air_headroom = np.maximum(MAX_DISCHARGE_K - t_sup_actual, 0.0)
        H_air_cap = G_arr * np.minimum(water_gap, air_headroom)[:, None]
        H_water_cap = (max_w_cap_rate * water_gap)[:, None]
        q_rh = np.minimum(H_need, np.minimum(H_air_cap, H_water_cap))

        t_next = (t_z[None, :] + d_z[None, :] + g_z[None, :] * (G_arr * t_sup_actual[:, None] + q_rh)) / (
            1.0 + g_z[None, :] * G_arr
        )

        p_fan = tot_flow * p_static * (2.0 - rec_arr) / FAN_EFF
        p_chill = tot_flow * RHO_CP_AIR * np.maximum(0.0, t_mix_actual - t_sup_actual) / CHILLER_COP
        q_gas = np.sum(q_rh, axis=1)
        comf_pen = _comf_pen_vec(t_next, lr_z[None, :], hr_z[None, :])
        costs = elec_mult * (p_fan + p_chill) + gas_r * q_gas + comf_pen

        if pulse_credit_lo is not None:
            # Credit stored thermal mass energy (95% 1-step retention) so pulsing never causes false OFF comfort hits
            base_lo_z = pulse_credit_lo[zpos]
            H_base = ((1.0 + g_z[None, :] * G_arr) * base_lo_z[None, :] - t_free[None, :]) / g_z[None, :] - G_arr * t_sup_actual[:, None]
            H_base = np.where(hot_guard[None, :], 0.0, np.maximum(0.0, H_base))
            q_rh_base = np.minimum(H_base, np.minimum(H_air_cap, H_water_cap))
            q_extra = np.sum(np.maximum(0.0, q_rh - q_rh_base), axis=1)
            costs -= 0.95 * gas_r * q_extra

        if precool_active:
            econ_ok = is_free_econ & (p_chill < 1.0) & (q_gas < 1.0)
            if np.any(econ_ok):
                lo_floor = np.maximum(lo_z, self.comfort_lo) + 0.20
                q_stored = np.sum(
                    np.where(
                        t_next[econ_ok] >= lo_floor[None, :],
                        np.maximum(0.0, G_arr[econ_ok] * (t_next[econ_ok] - t_sup_actual[econ_ok, None])),
                        0.0,
                    ),
                    axis=1,
                )
                costs[econ_ok] -= self.PRECOOL_CREDIT * q_stored

        best_i = int(np.argmin(costs))
        if float(costs[best_i]) < best_cost:
            best = (
                1,
                float(sat_arr[best_i]),
                float(p_static[best_i]),
                float(rec_arr[best_i]),
                dampers[best_i],
                q_rh[best_i],
                flows[best_i],
                float(t_sup_actual[best_i]),
                H_need[best_i],
            )

        return best

    def _solve_precool_mpc(
        self,
        hour: float,
        t_cur: np.ndarray,
        t_med_cur: np.ndarray,
        t_slow_cur: np.ndarray,
        g: np.ndarray,
        mean_oat: float,
    ) -> tuple[float, float]:
        """Fast causal vectorized rolling-horizon chiller TOU + diurnal-OA pre-cooling optimizer."""
        if (self.step_count - self._mpc_cache_step < 6) and (hour >= self._mpc_start_hr or self._mpc_depth_k == 0.0):
            return self._mpc_start_hr, self._mpc_depth_k

        # Require causal diurnal history (>= 16 distinct hours observed) before committing to deep pre-cooling
        if int(np.sum(self.oat_by_hr_seen)) < 16:
            self._mpc_cache_step = self.step_count
            self._mpc_start_hr = 12.0
            self._mpc_depth_k = 0.0
            return 12.0, 0.0

        oat_prof = np.where(self.oat_by_hr_seen, self.oat_by_hr, mean_oat)
        # Anchor diurnal curve to today's current weather level (additive offset)
        cur_bin = int(math.floor(hour)) % 24
        oat_prof = oat_prof + (mean_oat - float(oat_prof[cur_bin]))

        # Building-mean causal RLS thermal parameters
        a_ext = float(np.clip(np.mean(self.theta[:, 1]), 0.01, 1.2))
        a_med = float(np.clip(np.mean(self.theta[:, 2]), 0.05, 3.0))
        a_slow = float(np.clip(np.mean(self.theta[:, 3]), 0.01, 1.5))
        a_cm = float(np.clip(np.mean(self.theta[:, 5]), 0.0, 0.5))
        a_occ = float(np.clip(np.mean(self.theta[:, 6]), 0.0, 0.3))
        g_m = float(np.clip(np.mean(g), 0.05e-3, 3.0e-3))

        # 9 candidate schedules: (start_hr, depth_K below comfort_hi - 0.06)
        cand_starts = np.array([12.0, 9.0, 9.0, 8.0, 6.0, 6.0, 6.0, 5.0, 5.0], dtype=np.float64)
        cand_depths = np.array([0.0, 1.0, 1.8, 2.4, 1.2, 2.0, 2.6, 1.8, 2.6], dtype=np.float64)
        n_c = len(cand_starts)

        n_steps = max(int(math.ceil((float(self.evening_start) - hour) * 12.0)), 1)
        n_steps = min(n_steps, 168)

        T = np.full(n_c, float(np.mean(t_cur)), dtype=np.float64)
        Tm = np.full(n_c, float(np.mean(t_med_cur)), dtype=np.float64)
        Ts = np.full(n_c, float(np.mean(t_slow_cur)), dtype=np.float64)
        J = np.zeros(n_c, dtype=np.float64)

        hi_base = self.comfort_hi - 0.06
        lo_floor = self.comfort_lo + 0.30
        t_sup_c = self.sat_lo
        f_min_vav = MIN_DAMPER * MAX_AIR_FLOW_VAV * math.sqrt(MIN_STATIC_PA / DESIGN_STATIC_PA)

        for s in range(n_steps):
            h_s = hour + s / 12.0
            hb = int(math.floor(h_s)) % 24
            oat_s = float(oat_prof[hb])
            cm_s = 1.0 if h_s >= float(self.morning_start) else 0.0
            occ_s = 0.7 if (7.0 <= h_s < 16.0) else (0.3 if (6.0 <= h_s < 19.0) else 0.0)

            dT = a_ext * (oat_s - T) / 20.0 + a_med * (Tm - T) + a_slow * (Ts - T) + a_cm * cm_s + a_occ * occ_s
            T_free = T + np.clip(dT, -1.5, 1.5)

            # Compute candidate target ceilings at hour h_s
            T_cap = np.full(n_c, hi_base if h_s >= float(self.morning_start) else self.eco_hi, dtype=np.float64)
            if h_s < 12.0:
                active = (cand_depths > 0.01) & (h_s >= cand_starts)
                if np.any(active):
                    goals = np.maximum(lo_floor, hi_base - cand_depths)
                    is_op = cand_starts <= 5.05
                    fracs = np.where(
                        is_op,
                        np.clip((h_s - 5.0) / 1.0, 0.0, 1.0),
                        np.clip((h_s - cand_starts) / np.maximum(12.0 - cand_starts, 1.0), 0.0, 1.0) ** 1.15,
                    )
                    cap_a = hi_base - fracs * np.maximum(hi_base - goals, 0.0)
                    cap_a = np.maximum(goals, np.maximum(cap_a, T - 0.20))
                    T_cap = np.where(active, np.minimum(T_cap, cap_a), T_cap)

            need_cool = T_free > T_cap
            # Required cooling airflow per zone
            denom = RHO_CP_AIR * np.maximum(T_cap - t_sup_c, 2.0)
            f_req = np.where(need_cool, (T_free - T_cap) / (g_m * denom), 0.0)
            f_req = np.clip(f_req, 0.0, MAX_AIR_FLOW_VAV)
            f_act = np.where(need_cool, np.maximum(f_req, f_min_vav), 0.0)
            frac_f = f_act / MAX_AIR_FLOW_VAV
            p_stat = np.where(need_cool, np.clip(DESIGN_STATIC_PA * frac_f * frac_f, MIN_STATIC_PA, 2000.0), 0.0)
            t_mix = MAX_RECIRC * T + (1.0 - MAX_RECIRC) * oat_s
            p_fan = float(self.V) * f_act * p_stat * (2.0 - MAX_RECIRC) / FAN_EFF
            p_chill = float(self.V) * f_act * RHO_CP_AIR * np.maximum(t_mix - t_sup_c, 0.0) / CHILLER_COP

            p_e = float(_UTC_PRICE[hb])
            c_e = float(_UTC_CARBON[hb])
            em = 0.81 * (p_e / 18.0) + 0.19 * (c_e / 95.0)
            J += em * (p_fan + p_chill)

            G_z = RHO_CP_AIR * f_act
            T_next = np.where(need_cool, (T_free + g_m * G_z * t_sup_c) / (1.0 + g_m * G_z), T_free)
            T = T_next
            Tm = (1.0 - self.MED_EMA_RATE) * Tm + self.MED_EMA_RATE * T
            Ts = (1.0 - self.SLOW_EMA_RATE) * Ts + self.SLOW_EMA_RATE * T

        best_j = int(np.argmin(J))
        if best_j > 0 and float(J[best_j]) < 0.992 * float(J[0]):
            self._mpc_start_hr = float(cand_starts[best_j])
            self._mpc_depth_k = float(cand_depths[best_j])
        else:
            self._mpc_start_hr = 12.0
            self._mpc_depth_k = 0.0
        self._mpc_cache_step = self.step_count
        return self._mpc_start_hr, self._mpc_depth_k

    def _optimal_water_temp(
        self,
        q_rh_all: np.ndarray,
        H_need_all: np.ndarray,
        T_sup_all: np.ndarray,
        t_water: float,
        mean_oat: float,
        elec_mult: float,
        gas_r: float,
        hours_to_end: float,
        in_comfort_action: bool,
        need_preheat_tank: bool,
        t_cur: np.ndarray,
    ) -> float:
        max_w_cap = RHO_CP_WATER * (KV_VALVE * math.sqrt(MAX_PUMP_DP_BAR) / 3600.0)
        req_wt = float(np.max(T_sup_all + H_need_all / (0.95 * max_w_cap))) + 2.0

        if self.is_ashp:
            return float(np.clip(self.WATER_MAX_K, self.wt_lo, self.wt_hi))

        tot_rh = float(np.sum(q_rh_all))
        t_dis_h = float(
            np.clip(C_TANK_J_PER_K * max(t_water - 310.0, 0.0) / (max(tot_rh, 1000.0) * 3600.0), 0.50, 4.00)
        )
        if in_comfort_action and hours_to_end <= t_dis_h:
            return float(np.clip(max(self.WATER_MIN_K, req_wt), self.wt_lo, self.wt_hi))

        if need_preheat_tank and (mean_oat < 262.0 or float(np.min(t_cur)) < 284.0):
            return float(np.clip(max(self.WATER_PREHEAT_K, req_wt), self.wt_lo, self.wt_hi))

        pos = q_rh_all > 1.0
        q_pos = q_rh_all[pos]
        ts_pos = T_sup_all[pos]
        lo_cand = max(self.WATER_ACTIVE_FLOOR_K, req_wt)
        hi_cand = min(self.WATER_MAX_K - 0.5, self.wt_hi)
        if in_comfort_action and hours_to_end <= 6.0:
            hi_cand = min(hi_cand, max(t_water, lo_cand))
        if lo_cand >= hi_cand - 0.1 or len(q_pos) == 0:
            return float(np.clip(lo_cand, self.wt_lo, self.wt_hi))

        cands = np.linspace(lo_cand, hi_cand, 7)
        best_tw = lo_cand
        best_obj = float("inf")
        for tw in cands:
            gap = np.maximum(tw - ts_pos, 1.0)
            wf = q_pos / (RHO_CP_WATER * gap)
            vsd = wf * 3600.0 / KV_VALVE
            dp_b = float(np.clip((float(np.max(vsd)) ** 2) * 1.002, 0.01, MAX_PUMP_DP_BAR))
            p_pump = float(np.sum(wf)) * (dp_b * 100000.0) / PUMP_EFF
            q_loss = 6.25 * max(tw - mean_oat, 0.0)
            chg_pen = 25.0 * max(tw - t_water, 0.0)
            obj = elec_mult * p_pump + gas_r * q_loss + chg_pen
            if obj < best_obj:
                best_obj = obj
                best_tw = float(tw)
        return float(np.clip(best_tw, self.wt_lo, self.wt_hi))

    def get_action(self, obs: np.ndarray) -> dict[str, np.ndarray]:
        hour, day = self._hour_day(obs)
        is_weekday = day < 5
        comfort_now = (
            float(obs[self.comfort_now_idx]) > 0.5
            if self.comfort_now_idx is not None
            else (is_weekday and self.morning_start <= hour < self.evening_start)
        )
        comfort_soon = float(obs[self.comfort_soon_idx]) > 0.5 if self.comfort_soon_idx is not None else False
        raw_occ = self._decode_raw_occ(obs)
        occ_norm = float(np.clip(raw_occ / max(2.0 * self.V, 1.0), 0.0, 2.0))

        if day != self.last_day:
            self.last_day = day
            self.comfort_steps_today = 0
            self.saw_occ_today = False
        if comfort_now:
            self.comfort_steps_today += 1
            if raw_occ > 0.5:
                self.saw_occ_today = True
        else:
            self.comfort_steps_today = 0

        empty_confirm_thr = self.EMPTY_CONFIRM_STEPS
        if self.use_coast_margin_v2 and self.jump_tracker is not None and self.jump_tracker.max_peak_seen >= 60:
            empty_confirm_thr = 4
        is_empty_day = (
            comfort_now and (not self.saw_occ_today) and (self.comfort_steps_today >= empty_confirm_thr)
        )
        is_eve_empty = comfort_now and self.saw_occ_today and (hour >= 15.0) and (raw_occ < 0.5)

        t_obs = obs[self.z_temp_obs].astype(np.float64) * self.zt_std + self.zt_mean
        if self.t_slow is None:
            self.t_med = t_obs.copy()
            self.t_slow = t_obs.copy()

        oat_ahu = np.full(self.K, 293.15, dtype=np.float64)
        for k in range(self.K):
            idx = self.a_oat_idx[k]
            if idx is not None and math.isfinite(float(obs[idx])):
                v = float(obs[idx])
                oat_ahu[k] = v if v > 100.0 else v * 10.0 + 295.0
        oat_zone = oat_ahu[self.zone_to_ahu_arr]
        mean_oat = float(np.mean(oat_ahu))
        self.oat_ema = mean_oat if self.oat_ema is None else (0.98 * self.oat_ema + 0.02 * mean_oat)
        self.oat_hist.append(mean_oat)
        hr_bin = int(math.floor(hour)) % 24
        if not self.oat_by_hr_seen[hr_bin]:
            self.oat_by_hr[hr_bin] = mean_oat
            self.oat_by_hr_seen[hr_bin] = True
        else:
            self.oat_by_hr[hr_bin] = 0.90 * self.oat_by_hr[hr_bin] + 0.10 * mean_oat
        max_oat_24h = max(self.oat_hist) if self.oat_hist else mean_oat
        min_oat_24h = min(self.oat_hist) if self.oat_hist else mean_oat

        if self.step_count >= 2 and self.last_obs_t is not None and self.pending_u2 is not None:
            self._update_rls(self.last_obs_t, t_obs, self.pending_u2)

        self.t_med = (1.0 - self.MED_EMA_RATE) * self.t_med + self.MED_EMA_RATE * t_obs
        self.t_slow = (1.0 - self.SLOW_EMA_RATE) * self.t_slow + self.SLOW_EMA_RATE * t_obs

        g = self.theta[:, 7] / 1000.0
        if self.step_count >= 1 and self.pending_u1 is not None:
            G1, Tsup1, H1, oat1, cm1, occ1, t_med1, t_slow1 = self.pending_u1
            phi1 = self._build_phi(t_obs, oat1, t_med1, t_slow1, cm1, occ1)
            drift1 = np.einsum("vi,vi->v", phi1, self.theta[:, :7]) + self.residual
            t_cur = self._predict_next(t_obs, drift1, g, G1, Tsup1, H1)
            t_cur = np.clip(t_cur, t_obs - 4.0, t_obs + 4.0)
        else:
            t_cur = t_obs.copy()

        t_med_cur = (1.0 - self.MED_EMA_RATE) * self.t_med + self.MED_EMA_RATE * t_cur
        t_slow_cur = (1.0 - self.SLOW_EMA_RATE) * self.t_slow + self.SLOW_EMA_RATE * t_cur

        t_water = 335.0
        if self.hws_temp_idx is not None and math.isfinite(float(obs[self.hws_temp_idx])):
            v = float(obs[self.hws_temp_idx])
            t_water = v if v > 100.0 else v * 20.0 + 330.0

        if self.jump_tracker is not None:
            if self.step_count == 0:
                flow_norm = None if self.fix_tz_and_flow_norm else self._obs_norm.get("supply_air_flowrate_setpoint")
                for v_i, idx in enumerate(self.z_flow_sp_obs):
                    if idx is not None and math.isfinite(float(obs[idx])):
                        fv = float(obs[idx])
                        if flow_norm is not None and "sample_std" in flow_norm and "sample_mean" in flow_norm:
                            fv = fv * float(flow_norm["sample_std"]) + float(flow_norm["sample_mean"])
                        if 0.1 < fv < 20.0:
                            self.jump_tracker.vav_max_air[v_i] = fv
            released = self.jump_tracker.observe(t_obs, oat_ahu, raw_occ, hour, day, comfort_now)
        else:
            released = np.zeros(self.V, dtype=bool)

        px_empty = getattr(self, "px_empty", None)
        if px_empty is not None and comfort_now and hour >= 13.0:
            released = released | px_empty

        if self._prev_wt_sp is not None and self._prev_wt_obs is not None:
            if abs(self._prev_wt_sp - self._prev_wt_obs) > 3.0 and abs(t_water - self._prev_wt_sp) < 0.05:
                self._ashp_hits += 1
                if self._ashp_hits >= 2:
                    self.is_ashp = True
            elif abs(t_water - self._prev_wt_sp) > 0.5:
                self.is_ashp = False

        hours_to_start = self.morning_start - hour
        hours_to_end = self.evening_start - hour
        is_hot_morning = float(np.max(t_cur)) > self.comfort_hi - 0.5
        first_comfort_lead = (4.0 / 12.0 + 0.015) if is_hot_morning else (1.0 / 12.0 + 0.015)
        at_final_step_before_evening = comfort_now and (0.0 < hours_to_end <= 1.0 / 12.0 + 0.01)
        at_first_comfort_action = (not comfort_now) and comfort_soon and (0.0 < hours_to_start <= first_comfort_lead)
        in_comfort_action = (comfort_now and not at_final_step_before_evening) or at_first_comfort_action

        lo_s = np.full(self.V, self.comfort_lo if in_comfort_action else self.eco_lo, dtype=np.float64)
        hi_s = np.full(self.V, self.comfort_hi if in_comfort_action else self.eco_hi, dtype=np.float64)
        for v in range(self.V):
            li, hi_ = self.z_lo_obs[v], self.z_hi_obs[v]
            if li is not None and hi_ is not None:
                lv, hv = float(obs[li]), float(obs[hi_])
                if math.isfinite(lv) and math.isfinite(hv) and hv > lv > 200.0:
                    lo_s[v], hi_s[v] = lv, hv
        if in_comfort_action:
            lo_s = np.maximum(lo_s, self.comfort_lo)
            hi_s = np.minimum(hi_s, self.comfort_hi)

        if self.use_coast_margin_v2:
            margin = np.where(self.model_err <= 0.02, 0.020, 0.045)
        else:
            margin = np.where(self.model_err <= 0.02, self.STABLE_MARGIN_K, self.COMFORT_MARGIN_K)
        err_reserve = np.clip(0.5 * (self.model_err - 0.04), 0.0, 0.25)
        m_tot = margin + err_reserve
        c_lo = self.comfort_lo + m_tot
        c_hi = self.comfort_hi - m_tot

        in_prestart_window = is_weekday and (first_comfort_lead < hours_to_start <= 6.00)
        is_holiday_pre = (not comfort_soon) and (hours_to_start <= 0.95)
        self.last_is_active = bool(
            (in_comfort_action or ((comfort_soon or in_prestart_window) and not is_holiday_pre))
            and (not is_empty_day)
            and (not is_eve_empty)
            and (not at_final_step_before_evening)
        )

        cont = np.full(self.n_cont, -1.0, dtype=np.float32)
        disc = np.zeros(self.n_disc, dtype=np.int32)
        q_rh_all = np.zeros(self.V, dtype=np.float64)
        H_need_all = np.zeros(self.V, dtype=np.float64)
        G_all = np.zeros(self.V, dtype=np.float64)
        T_sup_all = np.full(self.V, 294.0, dtype=np.float64)
        cmode_cur = float(comfort_now)

        if not self.last_is_active:
            self.steps_since_heat += 1
            if (not self.water_idle_min) and (not self.is_ashp) and self.steps_since_heat < 72 * 12 and mean_oat < 285.0:
                wt_sp = float(np.clip(t_water - 0.08, self.WATER_MIN_K, 342.0))
            else:
                wt_sp = self.WATER_MIN_K
            cont[self.water_temp_act] = self._encode(wt_sp, self.wt_lo, self.wt_hi)
            self._prev_wt_sp = wt_sp
            self._prev_wt_obs = t_water
            if self.jump_tracker is not None:
                self.jump_tracker.push_action(
                    oat_ahu,
                    t_water,
                    comfort_now,
                    np.zeros(self.K, dtype=np.float64),
                    np.full(self.K, self.sat_lo, dtype=np.float64),
                    np.full(self.K, self.sp_lo, dtype=np.float64),
                    np.zeros(self.K, dtype=np.float64),
                    np.zeros(self.V, dtype=np.float64),
                    np.zeros(self.V, dtype=np.float64),
                    self.dp_lo,
                    0.0,
                )
            self.pending_u2 = self.pending_u1
            self.pending_u1 = (
                G_all,
                T_sup_all,
                q_rh_all,
                oat_zone.copy(),
                cmode_cur,
                occ_norm,
                t_med_cur.copy(),
                t_slow_cur.copy(),
            )
            self.last_obs_t = t_obs
            self.step_count += 1
            return {"continuous_action": cont, "discrete_action": disc}

        in_morning_guard = in_comfort_action and (hour < self.morning_start + 1.25 or at_first_comfort_action)
        if self.use_coast_margin_v2:
            guard_lo = (
                (0.07 if (mean_oat < 286.0 and (hour < self.morning_start + 0.50 or at_first_comfort_action)) else 0.025)
                if in_morning_guard
                else 0.0
            )
            guard_hi = (
                (0.08 if (hour < self.morning_start + 0.50 or at_first_comfort_action) else 0.025)
                if in_morning_guard
                else 0.0
            )
        else:
            guard_lo = (
                (0.12 if (mean_oat < 286.0 and (hour < self.morning_start + 0.50 or at_first_comfort_action)) else 0.045)
                if in_morning_guard
                else 0.0
            )
            guard_hi = (
                (0.14 if (hour < self.morning_start + 0.50 or at_first_comfort_action) else 0.045)
                if in_morning_guard
                else 0.0
            )
        m_lo = m_tot + guard_lo
        m_hi = m_tot + guard_hi
        c_lo = self.comfort_lo + m_lo
        c_hi = self.comfort_hi - m_hi

        off_lo = None
        off_hi = None
        free_precool_hi = None
        lo_real = lo_s.copy()
        hi_real = hi_s.copy()
        cw_eff: float | np.ndarray
        pulse_base_lo: np.ndarray | None = None
        if in_comfort_action:
            target_lo = lo_s + m_lo
            target_hi = hi_s - m_hi
            off_lo = lo_s + np.clip(0.50 * m_lo, 0.010, 0.12)
            off_hi = hi_s - np.clip(0.50 * m_hi, 0.010, 0.12)
            cw_alpha_eff = 2.4 if self.use_coast_margin_v2 else self.CW_ALPHA
            cw = cw_alpha_eff * self.w_exact_zone
            cw_eff = cw

            # Multi-step free-drift evening coasting (up to 1h before 19:00)
            if (self.use_coast_margin_v2 or self.use_coast_only) and comfort_now and (0.0 < hours_to_end <= 1.0):
                n_rem = min(max(int(math.ceil(hours_to_end * 12.0)), 1), 12)
                t_sim = t_cur.copy()
                tm_sim = t_med_cur.copy()
                ts_sim = t_slow_cur.copy()
                t_min_c = t_sim.copy()
                t_max_c = t_sim.copy()
                for _step_c in range(n_rem):
                    phi_c = self._build_phi(t_sim, oat_zone, tm_sim, ts_sim, cmode_cur, occ_norm)
                    d_c = np.einsum("vi,vi->v", phi_c, self.theta[:, :7]) + self.residual
                    t_sim = t_sim + np.clip(d_c, -2.5, 2.5)
                    tm_sim = (1.0 - self.MED_EMA_RATE) * tm_sim + self.MED_EMA_RATE * t_sim
                    ts_sim = (1.0 - self.SLOW_EMA_RATE) * ts_sim + self.SLOW_EMA_RATE * t_sim
                    t_min_c = np.minimum(t_min_c, t_sim)
                    t_max_c = np.maximum(t_max_c, t_sim)
                if self.use_coast_only:
                    coast_pad = 0.15 + 0.35 * self.model_err * math.sqrt(float(n_rem))
                else:
                    coast_pad = 0.06 + 0.35 * self.model_err * math.sqrt(float(n_rem))
                can_coast = (t_min_c >= lo_s + coast_pad) & (t_max_c <= hi_s - coast_pad)
                if np.any(can_coast):
                    target_lo = np.where(can_coast, self.STANDBY_LO_K, target_lo)
                    target_hi = np.where(can_coast, self.STANDBY_HI_K, target_hi)
                    lo_real = np.where(can_coast, self.STANDBY_LO_K, lo_real)
                    hi_real = np.where(can_coast, self.STANDBY_HI_K, hi_real)
                    off_lo = np.where(can_coast, self.STANDBY_LO_K, off_lo)
                    off_hi = np.where(can_coast, self.STANDBY_HI_K, off_hi)

            # Variant 4 (exp_occ_v2): morning occupancy-aware fast-recovery setback + exact N_t weighting
            if self.use_occ_v2 and self.jump_tracker is not None:
                jt_v2 = self.jump_tracker
                n_now_f = max(raw_occ, 0.0)
                if comfort_now and (hour < 13.0) and jt_v2.fit1_done and (n_now_f >= 0.40 * self.V):
                    cw_vec = np.full(self.V, cw * min(float(self.V) / max(n_now_f, 0.40 * self.V), 2.5), dtype=np.float64)
                    clean_morn_empty = (jt_v2.n_est == 0) & (~jt_v2.taint_morn)
                    if np.any(clean_morn_empty):
                        # Fast 1-step recovery setback for cleanly tracked un-arrived morning zones
                        p_arr = 1.0 - (35.0 / 36.0) ** max(int(jt_v2.cap_est), 1)
                        target_lo = np.where(clean_morn_empty, lo_s - 0.15, target_lo)
                        target_hi = np.where(clean_morn_empty, hi_s + 0.15, target_hi)
                        off_lo = np.where(clean_morn_empty, lo_s - 0.22, off_lo)
                        off_hi = np.where(clean_morn_empty, hi_s + 0.22, off_hi)
                        lo_real = np.where(clean_morn_empty, lo_s - 0.15, lo_real)
                        hi_real = np.where(clean_morn_empty, hi_s + 0.15, hi_real)
                        cw_vec = np.where(clean_morn_empty, cw_vec * max(p_arr * 4.0, 0.30), cw_vec)
                    cw_eff = cw_vec
                elif comfort_now and (hour >= 13.0) and jt_v2.fit1_done and (n_now_f >= 0.5):
                    # Exact denominator-N_t per-zone occupancy weighting in afternoon
                    occ_w = np.where(
                        jt_v2.n_est > 0,
                        jt_v2.n_est.astype(np.float64),
                        np.where(jt_v2.taint_morn | jt_v2.taint_aft, 0.85, 0.0),
                    )
                    occ_w = np.where(released, 0.0, occ_w)
                    scale_nt = min(float(self.V) / max(n_now_f, 1.0), 3.5)
                    cw_eff = cw * np.clip(occ_w * scale_nt, 0.0, 4.0)

            if np.any(released):
                target_lo = np.where(released, self.STANDBY_LO_K, target_lo)
                target_hi = np.where(released, self.STANDBY_HI_K, target_hi)
                lo_real = np.where(released, self.STANDBY_LO_K, lo_real)
                hi_real = np.where(released, self.STANDBY_HI_K, hi_real)
                off_lo = np.where(released, self.STANDBY_LO_K, off_lo)
                off_hi = np.where(released, self.STANDBY_HI_K, off_hi)
                if not isinstance(cw_eff, np.ndarray):
                    n_occ_z = max(int(np.sum(~released)), 1)
                    cw_eff = cw * min(float(self.V) / float(n_occ_z), 3.5)
                else:
                    cw_eff = np.where(released, 0.0, cw_eff)
            if is_weekday and (hour < 12.5) and (max_oat_24h > 298.0) and (mean_oat < 294.5):
                free_precool_hi = np.full(self.V, self.comfort_lo + 0.35, dtype=np.float64)
        else:
            rem_h_heat = max(hours_to_start - (1.0 / 12.0), 0.0)
            rem_h_cool = max(hours_to_start - (4.0 / 12.0), 0.0)
            deficit_h = np.maximum(0.0, c_lo - t_cur)
            slab_def_h = np.maximum(0.0, c_lo - t_slow_cur)
            deficit_c = np.maximum(0.0, t_cur - c_hi)
            slab_def_c = np.maximum(0.0, t_slow_cur - c_hi)

            G_ref = RHO_CP_AIR * 0.9
            step_h_k = g * G_ref * max(min(MAX_DISCHARGE_K, t_water) - self.comfort_lo, 5.0) / (1.0 + g * G_ref)
            step_c_k = g * G_ref * max(self.comfort_hi - self.sat_lo, 5.0) / (1.0 + g * G_ref)

            if self.use_prestart_v2:
                # Just-In-Time pre-start: lower slab inflation, faster rate, no forced AHU-wide lock, steeper late ramp
                eff_def_h = np.maximum(deficit_h, 0.35 * slab_def_h)
                eff_def_c = np.maximum(deficit_c, 0.35 * slab_def_c)
                slab_factor_h = np.where(eff_def_h > 14.0, 0.34, 0.50)
                rate_h = np.clip(slab_factor_h * 12.0 * step_h_k, 3.5, 32.0)
                rate_c = np.clip(0.34 * 12.0 * step_c_k, 4.5, 32.0)
                needed_h = np.clip(0.10 + eff_def_h / rate_h, 0.10, 4.00)
                needed_c = np.clip(0.25 + eff_def_c / rate_c, 0.25, 2.20)
                prog_h = np.clip(1.0 - rem_h_heat / needed_h, 0.0, 1.0)
                prog_c = np.clip(1.0 - rem_h_cool / needed_c, 0.0, 1.0)
                sh = np.where(eff_def_h > 14.0, prog_h**1.35, prog_h**1.85)
                sc = prog_c**1.20
            else:
                eff_def_h = np.maximum(deficit_h, self.prestart_slab_weight * slab_def_h)
                if self.use_cool_prestart_v2:
                    eff_def_c = np.maximum(deficit_c, 0.35 * slab_def_c)
                    rate_c = np.clip(0.34 * 12.0 * step_c_k, 4.5, 32.0)
                    needed_c = np.clip(0.25 + eff_def_c / rate_c, 0.25, 2.20)
                else:
                    eff_def_c = np.maximum(deficit_c, 0.75 * slab_def_c)
                    rate_c = np.clip(0.28 * 12.0 * step_c_k, 4.0, 28.0)
                    needed_c = np.clip(0.30 + eff_def_c / rate_c, 0.30, 2.50)
                slab_factor_h = np.where(eff_def_h > 14.0, 0.24, 0.36)
                rate_h = np.clip(slab_factor_h * 12.0 * step_h_k, 2.5, 28.0)
                needed_h = np.clip(0.14 + eff_def_h / rate_h, 0.14, 5.80)
                if not self.prestart_relax_ahu_lock:
                    _gm = np.zeros(self.K, dtype=np.float64)
                    for _k in range(self.K):
                        if len(self.ahu_zones[_k]):
                            _gm[_k] = float(np.max(needed_h[self.ahu_zones[_k]]))
                    needed_h = _gm[self.zone_to_ahu_arr]
                prog_h = np.clip(1.0 - rem_h_heat / needed_h, 0.0, 1.0)
                prog_c = np.clip(1.0 - rem_h_cool / needed_c, 0.0, 1.0)
                sh = np.where(eff_def_h > 14.0, prog_h, prog_h**1.35)
                sc = prog_c**1.20 if self.use_cool_prestart_v2 else prog_c**1.05

            start_lo = np.minimum(t_cur, self.eco_lo)
            start_hi = np.maximum(t_cur, self.eco_hi)
            target_lo = np.where(prog_h > 0.0, start_lo + sh * (c_lo - start_lo), self.STANDBY_LO_K)
            target_hi = np.where(prog_c > 0.0, start_hi + sc * (c_hi - start_hi), self.STANDBY_HI_K)
            lo_real = target_lo.copy()
            hi_real = target_hi.copy()
            cw_eff = self.CW_ALPHA * self.w_exact_zone * 2.5

            if (max_oat_24h > 295.0) and (mean_oat < 303.0) and (min(self.oat_hist) > 282.0):
                free_precool_hi = np.full(self.V, self.comfort_lo + 0.35, dtype=np.float64)

        # Phase 3A: Chiller TOU + Diurnal-OA Pre-Cooling (strictly cooling weekdays, zero heating/weekend/holiday impact)
        if self.precool_mode != "none":
            cooling_regime_ok = (
                is_weekday
                and (not is_empty_day)
                and (not is_eve_empty)
                and (max_oat_24h > self.comfort_hi + 0.5)
                and (min_oat_24h > 286.0)
                and (self.steps_since_heat >= 24)
                and (float(np.min(t_cur)) > self.comfort_lo + 0.25)
            )
            if cooling_regime_ok:
                pc_hi: np.ndarray | None = None
                if self.precool_mode == "mid":
                    if in_comfort_action and (6.0 <= hour < 12.0):
                        frac = float(np.clip((hour - 6.0) / 6.0, 0.0, 1.0)) ** 1.25
                        pc_floor = np.maximum(lo_s, self.comfort_lo) + 0.30
                        pc_raw = target_hi - frac * np.maximum(target_hi - pc_floor, 0.0)
                        pc_hi = np.maximum(pc_floor, np.maximum(pc_raw, t_cur - 0.16))
                elif self.precool_mode == "offpeak":
                    if comfort_soon and (5.0 <= hour < 6.0):
                        frac = float(np.clip((hour - 5.0) / 1.0, 0.0, 1.0))
                        pc_floor = np.full(self.V, self.comfort_lo + 0.35, dtype=np.float64)
                        start_ref = np.minimum(np.maximum(t_cur, pc_floor), c_hi)
                        pc_raw = start_ref - frac * np.maximum(start_ref - pc_floor, 0.0)
                        pc_hi = np.maximum(pc_floor, np.maximum(pc_raw, t_cur - 0.25))
                    elif in_comfort_action and (6.0 <= hour < 12.0):
                        pc_floor = np.maximum(lo_s, self.comfort_lo) + 0.35
                        pc_hi = np.maximum(pc_floor, t_cur - 0.16)
                elif self.precool_mode == "mpc":
                    in_mpc_win = (comfort_soon and (5.0 <= hour < 6.0)) or (in_comfort_action and (6.0 <= hour < 12.0))
                    if in_mpc_win:
                        start_h, depth_k = self._solve_precool_mpc(hour, t_cur, t_med_cur, t_slow_cur, g, mean_oat)
                        if depth_k > 0.05 and hour >= start_h:
                            pc_floor = np.maximum(lo_s, self.comfort_lo) + 0.30
                            pc_goal = np.maximum(pc_floor, (self.comfort_hi - m_hi) - depth_k)
                            if start_h <= 5.05:
                                if hour < 6.0:
                                    frac = float(np.clip((hour - 5.0) / 1.0, 0.0, 1.0))
                                    start_ref = np.minimum(np.maximum(t_cur, pc_goal), c_hi)
                                    pc_raw = start_ref - frac * np.maximum(start_ref - pc_goal, 0.0)
                                    pc_hi = np.maximum(pc_goal, np.maximum(pc_raw, t_cur - 0.25))
                                else:
                                    pc_hi = np.maximum(pc_goal, t_cur - 0.16)
                            else:
                                span = max(12.0 - start_h, 1.0)
                                frac = float(np.clip((hour - start_h) / span, 0.0, 1.0)) ** 1.15
                                base_ref = np.minimum(target_hi, c_hi)
                                pc_raw = base_ref - frac * np.maximum(base_ref - pc_goal, 0.0)
                                pc_hi = np.maximum(pc_goal, np.maximum(pc_raw, t_cur - 0.16))

                if pc_hi is not None:
                    active_pc = ~released
                    target_hi = np.where(active_pc, np.minimum(target_hi, pc_hi), target_hi)
                    hi_real = np.where(active_pc, np.minimum(hi_real, pc_hi), hi_real)
                    if off_hi is not None:
                        off_hi = np.where(active_pc, np.minimum(off_hi, pc_hi), off_hi)

        utc_hr = int(math.floor((hour + self.tz_off) % 24.0))
        p_e = float(_UTC_PRICE[utc_hr]) if is_weekday else 16.0
        c_e = float(_UTC_CARBON[utc_hr])
        elec_mult = 0.81 * (p_e / 18.0) + 0.19 * (c_e / 95.0)

        if self.is_ashp:
            cop_est = float(np.clip(3.2 + (mean_oat - 280.15) * 0.05, 1.0, 5.0))
            base_heat_ratio = elec_mult / cop_est
        else:
            base_heat_ratio = self.GAS_COST_RATIO

        phi_cur = self._build_phi(t_cur, oat_zone, t_med_cur, t_slow_cur, cmode_cur, occ_norm)
        drift = np.einsum("vi,vi->v", phi_cur, self.theta[:, :7]) + self.residual

        # Variant 3 (exp_pulse): cold-weather anti-MIN_DAMPER AHU pulse heating (pressure-safe)
        target_lo_solve = target_lo
        if self.use_cold_pulse and in_comfort_action and (hours_to_end > 0.5) and (hour >= self.morning_start + 0.5):
            t_free_all = t_cur + drift
            t_lo_pulsed = target_lo.copy()
            any_pulsed = False
            # Max airflow a VAV can move at MIN_STATIC_PA=200Pa (damper=1.0) without raising static pressure
            f_min_pstat_max = MAX_AIR_FLOW_VAV * math.sqrt(MIN_STATIC_PA / DESIGN_STATIC_PA)
            t_dis_cap = min(MAX_DISCHARGE_K, t_water)
            for k in range(self.K):
                zpos = self.ahu_zones[k]
                if len(zpos) == 0:
                    continue
                oat_k = float(oat_ahu[k])
                if oat_k >= self.comfort_lo - 8.0:
                    continue
                olo_k = off_lo[zpos] if off_lo is not None else target_lo[zpos]
                ohi_k = off_hi[zpos] if off_hi is not None else target_hi[zpos]
                active_z = target_lo[zpos] > self.STANDBY_LO_K + 10.0
                if (not np.any(active_z)) or bool(np.any(t_free_all[zpos] > ohi_k - 0.3)):
                    continue
                if bool(np.any(active_z & (t_free_all[zpos] < olo_k))):
                    # Bounded pulse (+0.40 to +0.65 K), capped by what fits inside MIN_STATIC_PA so fan pressure never jumps
                    cold_frac = float(np.clip((self.comfort_lo - 8.0 - oat_k) / 25.0, 0.0, 1.0))
                    boost_k = 0.40 + 0.25 * cold_frac
                    near_lo = active_z & (t_free_all[zpos] < target_lo[zpos] + 0.45)
                    if np.any(near_lo):
                        idx_p = zpos[near_lo]
                        # Max 1-step ΔT achievable at MIN_STATIC_PA without increasing fan pressure
                        max_q_minp = RHO_CP_AIR * f_min_pstat_max * max(t_dis_cap - self.comfort_lo - 0.5, 2.0)
                        max_t_minp = t_free_all[idx_p] + g[idx_p] * max_q_minp / (1.0 + g[idx_p] * RHO_CP_AIR * f_min_pstat_max)
                        cap_hi = np.minimum(np.minimum(target_hi[idx_p] - 0.80, self.comfort_hi - 0.80), max_t_minp)
                        t_lo_pulsed[idx_p] = np.maximum(target_lo[idx_p], np.minimum(target_lo[idx_p] + boost_k, cap_hi))
                        any_pulsed = True
            if any_pulsed:
                pulse_base_lo = target_lo
                target_lo_solve = t_lo_pulsed

        for k in range(self.K):
            zpos = self.ahu_zones[k]
            if len(zpos) == 0:
                continue
            run, sat_sp, p_static, recirc, dampers, q_rh, flows, t_sup_act, h_need = self._solve_ahu(
                zpos,
                t_cur,
                drift,
                g,
                target_lo_solve,
                target_hi,
                float(oat_ahu[k]),
                t_water,
                elec_mult,
                cw_eff,
                base_heat_ratio,
                off_lo=off_lo,
                off_hi=off_hi,
                free_precool_hi=free_precool_hi,
                lo_real=lo_real,
                hi_real=hi_real,
                pulse_credit_lo=pulse_base_lo,
            )
            disc[k] = run
            cont[self.a_temp_act[k]] = self._encode(sat_sp, self.sat_lo, self.sat_hi)
            cont[self.a_pres_act[k]] = self._encode(p_static, self.sp_lo, self.sp_hi)
            cont[self.a_recirc_act[k]] = float(np.clip(2.0 * recirc - 1.0, -1.0, 1.0))

            if run == 1:
                cont[self.z_damp_act[zpos]] = np.clip(2.0 * dampers - 1.0, -1.0, 1.0).astype(np.float32)
                q_rh_all[zpos] = q_rh
                H_need_all[zpos] = h_need
                G_all[zpos] = RHO_CP_AIR * flows
                T_sup_all[zpos] = t_sup_act
            else:
                cont[self.z_damp_act[zpos]] = -1.0

        tot_rh = float(np.sum(q_rh_all))
        preheat_win = (
            (1.50 if mean_oat < 268.0 else 0.75)
            if self.use_prestart_v2
            else (2.50 if mean_oat < 268.0 else 1.25)
        )
        need_preheat_tank = (
            (not self.is_ashp)
            and (not in_comfort_action)
            and (0.0 < hours_to_start <= preheat_win)
            and (float(np.min(t_cur)) < self.comfort_lo - 0.5 or mean_oat < 282.0)
        )
        if tot_rh > 10.0:
            self.steps_since_heat = 0
            gap_w = np.maximum(t_water - T_sup_all, 1.0)
            w_flow_req = q_rh_all / (RHO_CP_WATER * gap_w)
            valve_sqrt_dp = w_flow_req * 3600.0 / KV_VALVE
            max_vsd = float(np.max(valve_sqrt_dp))
            dp_bar = float(np.clip((max_vsd**2) * 1.002, 0.01, MAX_PUMP_DP_BAR))
            valves = np.clip(valve_sqrt_dp / math.sqrt(dp_bar), 0.0, 1.0)

            wt_opt = self._optimal_water_temp(
                q_rh_all,
                H_need_all,
                T_sup_all,
                t_water,
                mean_oat,
                elec_mult,
                base_heat_ratio,
                hours_to_end,
                in_comfort_action,
                need_preheat_tank,
                t_cur,
            )
            wt_sp = float(np.clip(wt_opt, self.wt_lo, self.wt_hi))

            disc[self.water_disc_act] = 1
            cont[self.water_temp_act] = self._encode(wt_sp, self.wt_lo, self.wt_hi)
            cont[self.water_dp_act] = self._encode(dp_bar, self.dp_lo, self.dp_hi)
            cont[self.z_rh_act] = np.clip(2.0 * valves - 1.0, -1.0, 1.0).astype(np.float32)
        else:
            self.steps_since_heat += 1
            disc[self.water_disc_act] = 0
            cont[self.water_dp_act] = -1.0
            cont[self.z_rh_act] = -1.0
            if need_preheat_tank and mean_oat < 280.0:
                wt_sp = self.WATER_PREHEAT_K if (mean_oat < 262.0 or float(np.min(t_cur)) < 284.0) else 326.0
                wt_sp = float(np.clip(wt_sp, self.wt_lo, self.wt_hi))
            elif (not self.water_idle_min) and (not self.is_ashp) and self.steps_since_heat < 72 * 12 and mean_oat < 285.0:
                wt_sp = float(np.clip(t_water - 0.08, self.WATER_MIN_K, 342.0))
            else:
                wt_sp = self.WATER_MIN_K
            cont[self.water_temp_act] = self._encode(wt_sp, self.wt_lo, self.wt_hi)

        self._prev_wt_sp = wt_sp
        self._prev_wt_obs = t_water
        if self.jump_tracker is not None:
            ahu_on_n = disc[: self.K].astype(np.float64)
            sat_n = 0.5 * (cont[self.a_temp_act].astype(np.float64) + 1.0) * (self.sat_hi - self.sat_lo) + self.sat_lo
            ps_n = 0.5 * (cont[self.a_pres_act].astype(np.float64) + 1.0) * (self.sp_hi - self.sp_lo) + self.sp_lo
            rec_n = np.clip(0.5 * (cont[self.a_recirc_act].astype(np.float64) + 1.0), 0.0, 1.0)
            damp_n = np.clip(0.5 * (cont[self.z_damp_act].astype(np.float64) + 1.0), 0.0, 1.0)
            valve_n = np.clip(0.5 * (cont[self.z_rh_act].astype(np.float64) + 1.0), 0.0, 1.0)
            dp_n = 0.5 * (float(cont[self.water_dp_act]) + 1.0) * (self.dp_hi - self.dp_lo) + self.dp_lo
            hws_on_n = float(disc[self.water_disc_act])
            self.jump_tracker.push_action(
                oat_ahu, t_water, comfort_now, ahu_on_n, sat_n, ps_n, rec_n, damp_n, valve_n, dp_n, hws_on_n
            )

        self.pending_u2 = self.pending_u1
        self.pending_u1 = (
            G_all,
            T_sup_all,
            q_rh_all,
            oat_zone.copy(),
            cmode_cur,
            occ_norm,
            t_med_cur.copy(),
            t_slow_cur.copy(),
        )
        self.last_obs_t = t_obs
        self.step_count += 1

        return {"continuous_action": cont, "discrete_action": disc}


# ---------------------------------------------------------------------------
# 3. Simulator Twin (worker, client, calibration, JumpTracker, TwinPolicy)
# ---------------------------------------------------------------------------
WORKER_SOURCE = r'''"""Twin worker process: owns one copy of the simulator and answers requests over pipes."""

import os
import pickle
import sys
import tempfile


def _setup(root):
    scratch = os.path.join(tempfile.gettempdir(), "smart_buildings_cache")
    for var, sub in (("NUMBA_CACHE_DIR", "numba"), ("MPLCONFIGDIR", "matplotlib")):
        os.makedirs(os.path.join(scratch, sub), exist_ok=True)
        os.environ.setdefault(var, os.path.join(scratch, sub))
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ.setdefault(var, "1")
    if root not in sys.path:
        sys.path.insert(0, root)
    os.chdir(root)
    import matplotlib

    matplotlib.use("Agg")


class ObservedWeather:
    def __init__(self, convection_coefficient, temp=290.0):
        self.convection_coefficient = convection_coefficient
        self.temp = temp

    def get_current_temp(self, timestamp):
        return self.temp

    def get_air_convection_coefficient(self, timestamp):
        return self.convection_coefficient

    def get_current_humidity(self, timestamp):
        return 50.0


class FedOccupancy:
    def __init__(self):
        self.by_room = {}

    def average_zone_occupancy(self, zone_id, start, end):
        return self.by_room.get(zone_id, 0.0)


class Twin:
    def __init__(self, meta, materials, h, start):
        import numpy as np
        from smart_buildings import evaluate as ev
        from smart_buildings.smart_control.utils import scenario_generator as sg

        self.np = np
        self.start = start
        workdir = tempfile.mkdtemp(prefix="twin_")
        fpp = os.path.join(workdir, "floor_plan.npy").replace("\\", "/")
        zmp = os.path.join(workdir, "zone_map.npy").replace("\\", "/")
        np.save(fpp, meta["floor_plan"])
        np.save(zmp, meta["zone_map"])
        assign = meta["ahu_zone_assignments"]
        ahu_assignments = [list(assign[k]) for k in sorted(assign, key=lambda s: int(s.split("_")[1]))]
        cfg = sg.ScenarioConfig(name="twin", output_base_dir=workdir, write_metrics_dir=False)
        cfg.materials = sg.MaterialsConfig(**materials)
        cfg.ahu.num_ahus = len(ahu_assignments)
        cfg.weather = sg.WeatherConfig(convection_coefficient=h, weather_csv="csv/atlanta.csv", start_timestamp=start)
        cfg.simulation.start_timestamp = start
        cfg.simulation.occupants_per_zone = 1
        s = cfg.setpoint_schedule
        s.morning_start_hour, s.evening_start_hour = meta["morning_start_hour"], meta["evening_start_hour"]
        s.heating_setpoint_day, s.cooling_setpoint_day = meta["comfort_temp_window"]
        s.heating_setpoint_night, s.cooling_setpoint_night = meta["eco_temp_window"]
        s.time_zone = str(meta["time_zone"])
        path = os.path.join(workdir, "config.gin")
        gin_txt = sg._generate_gin_config(fpp, zmp, ahu_assignments, cfg)
        gin_txt = "\n".join(
            line.replace("\\", "/") if any(k in line for k in ("filepath", "csv_path", "metrics_path", ".npy", ".csv")) else line
            for line in gin_txt.splitlines()
        )
        with open(path, "w") as handle:
            handle.write(gin_txt)
        env = ev.load_hybrid_environment(path)
        env.metrics_path = None
        sim = env.building.simulator
        self.weather = ObservedWeather(h)
        sim._weather_controller = self.weather
        for ahu in sim._hvac.air_handler.ahus:
            ahu._sim_weather_controller = self.weather
        self.occupancy = FedOccupancy()
        sim._occupancy = self.occupancy
        self.env, self.sim = env, sim
        names = meta["observation_field_names"]
        self.rooms = [names[i].split("_zone_air")[0].replace("VAV_", "room_") for i in meta["zone_temp_indices"]]
        self.idx = [tuple(np.transpose(sim.building.room_dict[r])) for r in self.rooms]
        self.reset()

    def rematerial(self, materials, h):
        from smart_buildings.smart_control.simulator import building as building_py
        from smart_buildings.smart_control.simulator import finite_difference_solver as fd_solver
        from smart_buildings.smart_control.utils import scenario_generator as sg

        m = sg.MaterialsConfig(**materials)
        building, sim = self.sim.building, self.sim
        for name in ("conductivity", "heat_capacity", "density"):
            setattr(
                building,
                "_" + name,
                building_py._assign_interior_and_exterior_values(
                    exterior_walls=building._exterior_walls,
                    interior_walls=building._interior_walls,
                    interior_wall_value=getattr(m, f"interior_wall_cv_{name}"),
                    exterior_wall_value=getattr(m, f"exterior_cv_{name}"),
                    interior_and_exterior_space_value=getattr(m, f"interior_cv_{name}"),
                ),
            )
        if building._interior_mass is not None:
            mass = building_py.MaterialProperties(
                conductivity=m.interior_mass_cv_conductivity,
                heat_capacity=m.interior_mass_cv_heat_capacity,
                density=m.interior_mass_cv_density,
            )
            building._interior_mass = building_py.InteriorMass(mass, building._interior_mass.mask)
        sim._solver = fd_solver.FiniteDifferenceSolver(building, sim._time_step_sec)
        sim._couple_air_side()
        self.weather.convection_coefficient = h
        self.reset()

    def reset(self):
        self.env.reset()

    def zone_temps(self):
        temp = self.sim.building.temp
        return self.np.array([temp[ix].mean() for ix in self.idx])

    def advance(self, cont, disc, oat, occ=None):
        env = self.env
        self.weather.temp = float(oat)
        self.occupancy.by_room = {} if occ is None else {room: float(v) for room, v in zip(self.rooms, occ)}
        action = env._format_action({"continuous_action": cont, "discrete_action": disc}, env._action_names)
        env.building.request_action(env._create_action_request(action))
        env.building.wait_time()

    def replay(self, temps, cont, disc, oat, stride):
        np = self.np
        self.reset()
        out = []
        for k in range(len(cont)):
            if k % stride == 0:
                out.append(self.zone_temps() - temps[k])
            self.advance(cont[k], disc[k], oat[k])
        return np.array(out)

    def innovate(self, temp_row):
        s = temp_row - self.zone_temps()
        temp = self.sim.building.temp
        for j, ix in enumerate(self.idx):
            temp[ix] += s[j]
        return s

    def sensitivity(self, cont, disc, oat):
        out = []
        for occupants in (0.0, 1.0):
            self.reset()
            for k in range(len(cont) - 1):
                self.advance(cont[k], disc[k], oat[k])
            self.advance(cont[-1], disc[-1], oat[-1], [occupants] * len(self.rooms))
            out.append(self.zone_temps())
        return out[1] - out[0]


def main():
    root = sys.argv[1]
    _setup(root)
    inp, out = sys.stdin.buffer, sys.stdout.buffer
    sys.stdout = sys.stderr
    twin = None
    while True:
        try:
            request = pickle.load(inp)
        except EOFError:
            break
        try:
            kind = request[0]
            if kind == "quit":
                break
            if kind == "rebuild":
                try:
                    if twin is None or twin.start != request[4]:
                        raise LookupError("no twin of this building yet")
                    twin.rematerial(request[2], request[3])
                except Exception:
                    twin = None
                    twin = Twin(*request[1:])
                reply = ("ok", None)
            elif kind == "props":
                from smart_buildings.smart_control.utils.materials import PROPERTIES

                reply = ("ok", {k: tuple(v) for k, v in PROPERTIES.items()})
            elif kind == "replay":
                reply = ("ok", twin.replay(*request[1:]))
            elif kind == "innovate":
                reply = ("ok", twin.innovate(*request[1:]))
            elif kind == "advance":
                twin.advance(*request[1:])
                reply = ("ok", None)
            elif kind == "sensitivity":
                reply = ("ok", twin.sensitivity(*request[1:]))
            else:
                reply = ("error", f"unknown request {kind!r}")
        except Exception as error:
            import traceback

            reply = ("error", f"{type(error).__name__}: {error}\n{traceback.format_exc()[-1500:]}")
        pickle.dump(reply, out, protocol=pickle.HIGHEST_PROTOCOL)
        out.flush()


if __name__ == "__main__":
    main()
'''

FIT_KEYS = ("exterior_cv_conductivity", "exterior_cv_density", "interior_mass_cv_density", "interior_wall_cv_density")
H_GUESS = 19.1
TWIN_START = "2023-06-04 06:00"
META_KEYS = (
    "floor_plan",
    "zone_map",
    "ahu_zone_assignments",
    "morning_start_hour",
    "evening_start_hour",
    "comfort_temp_window",
    "eco_temp_window",
    "observation_field_names",
    "zone_temp_indices",
)

_WORKER_PATH: str | None = None
_PROCESS_START = time.time()
_LIVE: list[Any] = []


def _get_worker_path() -> str:
    global _WORKER_PATH
    if _WORKER_PATH is None or not os.path.exists(_WORKER_PATH):
        twin_dir = tempfile.mkdtemp(prefix="twin_code_")
        _WORKER_PATH = os.path.join(twin_dir, "worker.py")
        with open(_WORKER_PATH, "w", encoding="utf-8") as handle:
            handle.write(WORKER_SOURCE)
    return _WORKER_PATH


def _default_sim_root() -> str:
    kaggle_root = "/kaggle/input/competitions/neurips-2026-smart-buildings"
    if os.path.exists(kaggle_root):
        return kaggle_root
    return str(Path(__file__).resolve().parents[2])


@atexit.register
def _close_live() -> None:
    for policy in _LIVE:
        policy.close()


class TwinClient:
    """One worker process. Replies are read by a thread, so a caller can give up after a timeout."""

    def __init__(self, root: str) -> None:
        self.proc = subprocess.Popen(
            [sys.executable, _get_worker_path(), root],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
        self.replies: queue.Queue[Any] = queue.Queue()
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self) -> None:
        try:
            while True:
                self.replies.put(pickle.load(self.proc.stdout))
        except Exception as error:
            self.replies.put(("error", f"twin worker stopped: {type(error).__name__}"))

    def send(self, *request: Any) -> None:
        pickle.dump(request, self.proc.stdin, protocol=pickle.HIGHEST_PROTOCOL)
        self.proc.stdin.flush()

    def recv(self, timeout: float | None = None) -> Any:
        try:
            kind, value = self.replies.get(timeout=timeout)
        except queue.Empty:
            raise TimeoutError(f"twin worker did not answer within {timeout} s") from None
        if kind != "ok":
            raise RuntimeError(value)
        return value

    def call(self, *request: Any, timeout: float | None = None) -> Any:
        self.send(*request)
        return self.recv(timeout)

    def close(self) -> None:
        try:
            self.send("quit")
        except Exception:
            pass
        try:
            self.proc.kill()
            self.proc.wait(timeout=5)
        except Exception:
            pass


def midrange(properties: Mapping[str, tuple[float, float, str]]) -> dict[str, float]:
    return {k: (math.sqrt(lo * hi) if scale == "log" else 0.5 * (lo + hi)) for k, (lo, hi, scale) in properties.items()}


class FitBudget:
    CHANGE_S = 2.5

    def __init__(self, limit_s: float, rounds: int, must: int | None = None) -> None:
        self.limit_s = float(limit_s)
        self.soft = must is not None
        self.must_left = min(int(must), int(rounds)) if self.soft else int(rounds)
        self.each: float | None = None
        self.t0 = time.time()

    def round_done(self, replay_seconds: float) -> None:
        self.must_left = max(self.must_left - 1, 0)
        elapsed = time.time() - self.t0
        self.each = replay_seconds + self.CHANGE_S
        if elapsed + self.must_left * self.each > self.limit_s:
            raise TimeoutError(
                f"fit would take {elapsed + self.must_left * self.each:.0f} s "
                f"({self.must_left} rounds of {self.each:.0f} s left after {elapsed:.0f} s), limit {self.limit_s:.0f} s"
            )

    def room(self, rounds: int) -> bool:
        return not self.soft or self.each is None or time.time() - self.t0 + rounds * self.each <= self.limit_s


def fit_fast(
    clients: list[TwinClient],
    meta: Mapping[str, Any],
    temps: np.ndarray,
    cont: np.ndarray,
    disc: np.ndarray,
    oat: np.ndarray,
    iterations: tuple[int, int] = (2, 2),
    stride: int = 6,
    budget_s: float | None = None,
    must_rounds: int | None = None,
    h_step: float = 1.0,
    stop_after: int = 0,
    stop_ratio: float = 0.7,
    stop_rms: float = 0.0,
) -> tuple[dict[str, float], float]:
    properties = clients[0].call("props")
    mid = midrange(properties)
    n_mat = len(FIT_KEYS)
    lo = np.array([math.log(properties[k][0] * 0.8) for k in FIT_KEYS] + [math.log(5.0)])
    hi = np.array([math.log(properties[k][1] * 1.25) for k in FIT_KEYS] + [math.log(40.0)])
    plan = [n_mat] * int(iterations[0]) + [n_mat + 1] * int(iterations[1])
    budget = FitBudget(budget_s, 1 + len(plan), must=must_rounds) if budget_s else None
    shift = 0.08

    def unpack(theta: np.ndarray) -> tuple[dict[str, float], float]:
        m = dict(mid)
        for key, value in zip(FIT_KEYS, theta):
            m[key] = float(math.exp(value))
        return m, float(math.exp(theta[n_mat]))

    def residuals(thetas: list[np.ndarray]) -> list[np.ndarray]:
        out: list[np.ndarray] = []
        for begin in range(0, len(thetas), len(clients)):
            batch = thetas[begin : begin + len(clients)]
            for client, theta in zip(clients, batch):
                m, h = unpack(theta)
                client.send("rebuild", meta, m, h, TWIN_START)
            for client, _ in zip(clients, batch):
                client.recv()
            t0 = time.time()
            for client, _ in zip(clients, batch):
                client.send("replay", temps, cont, disc, oat, stride)
            out += [client.recv()[1:].ravel() for client, _ in zip(clients, batch)]
            if budget is not None:
                budget.round_done(time.time() - t0)
        return out

    def neighbours(theta: np.ndarray, columns: Any) -> list[np.ndarray]:
        points = []
        for j in columns:
            point = theta.copy()
            point[j] = theta[j] + shift if theta[j] + shift <= hi[j] else theta[j] - shift
            points.append(np.clip(point, lo, hi))
        return points

    def jacobian(theta: np.ndarray, r: np.ndarray, points: list[np.ndarray], replayed: list[np.ndarray]) -> np.ndarray:
        columns = []
        for point, c in zip(points, replayed):
            moved = float((point - theta).sum())
            columns.append((c - r) / moved if moved else np.zeros_like(r))
        return np.stack(columns, axis=1)

    sse = lambda x: float((x**2).sum())
    rms = lambda x: float(np.sqrt((x**2).mean()))
    theta = np.clip(np.array([math.log(mid[k]) for k in FIT_KEYS] + [math.log(H_GUESS)]), lo, hi)
    first = neighbours(theta, range(plan[0])) if plan else []
    replayed = residuals([theta] + first)
    r = replayed[0]
    J = jacobian(theta, r, first, replayed[1:]) if plan else None
    lam, stage2 = 1e-3, False
    history, capped, rejected = [rms(r)], False, 0
    for k, n in enumerate(plan):
        if budget is not None and not budget.room(1):
            break
        if stop_rms and k >= 2 and history[-1] <= stop_rms:
            break
        if (
            stop_after
            and k >= stop_after
            and (rejected >= 2 or (rejected == 0 and not capped and history[-1] >= stop_ratio * history[-2]))
        ):
            break
        if n > n_mat and not stage2:
            stage2, lam = True, 1e-3
        if J.shape[1] < n:
            if budget is not None:
                budget.must_left += 1
            extra = neighbours(theta, range(J.shape[1], n))
            J = np.concatenate([J, jacobian(theta, r, extra, residuals(extra))], axis=1)
        Jn = J[:, :n]
        A = Jn.T @ Jn
        damped = A + lam * np.diag(np.diag(A)) + 1e-9 * max(float(np.trace(A)), 1e-30) * np.eye(n)
        step = np.zeros(len(theta))
        step[:n] = np.clip(np.linalg.solve(damped, -Jn.T @ r), -1.0, 1.0)
        step[n_mat] = min(max(step[n_mat], -h_step), h_step)
        trial = np.clip(theta + step, lo, hi)
        promised = rms(r + Jn @ (trial - theta)[:n])
        at_cap = n > n_mat and abs(step[n_mat]) >= h_step - 1e-9
        last = (stop_rms and k + 1 >= 2 and promised <= stop_rms) or (
            stop_after and k + 1 >= stop_after and not at_cap and promised >= stop_ratio * history[-1]
        )
        ahead = neighbours(trial, range(plan[k + 1])) if k + 1 < len(plan) and not last else []
        replayed = residuals([trial] + ahead)
        if sse(replayed[0]) < sse(r):
            theta, r = trial, replayed[0]
            capped, rejected = at_cap, 0
            J = jacobian(theta, r, ahead, replayed[1:]) if ahead else np.zeros((len(r), 0))
        else:
            lam *= 30
            capped, rejected = False, rejected + 1
        history.append(rms(r))
    materials, h = unpack(theta)
    return materials, h


class JumpTracker:
    """Occupants per zone from the jumps of the twin's one-step error."""

    HI, LO = 0.6, 0.4
    GATE = 1.0 - 0.8
    CAP = 4
    HOLD = 1

    def __init__(self, alpha: np.ndarray) -> None:
        self.alpha = np.maximum(np.asarray(alpha, dtype=float), 1e-5)
        self.V = len(self.alpha)
        self.cap = self.CAP
        self.n = np.zeros(self.V, dtype=int)
        self.assumed = np.zeros(self.V)
        self.y = np.zeros(self.V)
        self.run = np.zeros(self.V, dtype=int)
        self.empty = np.zeros(self.V, dtype=bool)
        self.trusted = False
        self.prev: np.ndarray | None = None
        self.doubt = np.zeros(self.V, dtype=bool)
        self.unlocated = 0
        self.phantom = 0
        self.choices: list[float] = []
        self.sizes: list[list[float]] = [[] for _ in range(self.V)]
        self.scale = np.ones(self.V)
        self.noise = 1.0

    def _place(self, n: np.ndarray, move: np.ndarray, people: int, coming: bool) -> bool:
        if not coming and not self.unlocated:
            move = np.where((n > 0) | self.doubt, move, 0.0)
        shown = np.where(move > self.LO)[0]
        if len(shown) == people and (not coming or (n[shown] < self.cap).all()) and (move[shown] > self.HI).all():
            chosen, left, clear = list(shown), np.zeros(self.V), True
            for z in shown:
                self.sizes[z] = (self.sizes[z] + [float(move[z])])[-9:]
                self.scale[z] = float(np.clip(np.median(self.sizes[z]), 0.5, 3.0))
        else:
            left, chosen, clear = move / self.scale, [], True
            for _ in range(people):
                z = int(np.argmax(np.where(n < self.cap, left, -np.inf) if coming else left))
                if left[z] < self.LO:
                    clear = False
                    if coming:
                        self.unlocated += 1
                    else:
                        self.phantom += 1
                    continue
                clear = clear and left[z] > self.HI
                chosen.append(z)
                left[z] -= 1.0
            clear = clear and left.max() < self.LO
        for z in chosen:
            if coming:
                n[z] += 1
            elif n[z] > 0:
                n[z] -= 1
            elif self.unlocated > 0:
                self.unlocated -= 1
            else:
                self.phantom += 1
                clear = False
        if not clear:
            self.doubt |= left > self.LO
            self.doubt[chosen] = True
        self.choices = (self.choices + [1.0 if clear else 0.0] * people)[-40:]
        self.noise = 1.0 - float(np.mean(self.choices)) if len(self.choices) >= 8 else 1.0
        return clear

    def update(self, s: np.ndarray, count: float, hour: float, weekday: int) -> np.ndarray:
        raw = np.asarray(s, dtype=float) / self.alpha + self.assumed
        count_i = int(round(count))
        work = weekday < 5 and 6.0 <= hour < 19.0
        n = self.n.copy()
        if count_i == 0:
            n[:] = 0
            self.doubt[:] = False
            self.unlocated = self.phantom = 0
        elif self.prev is None:
            self.unlocated = count_i
        else:
            jump = raw - self.prev
            jump = jump - np.median(jump)
            change = count_i - (int(n.sum()) + self.unlocated - self.phantom)
            if change != 0:
                self._place(n, jump if change > 0 else -jump, abs(change), change > 0)
            elif hour < 13.0:
                self.doubt |= jump / self.scale > self.HI
        self.prev = raw
        self.n = n
        self.y = raw
        self.trusted = bool(self.noise < self.GATE)
        self.empty = np.zeros(self.V, dtype=bool)
        if work and hour >= 13.0:
            clean = (self.n == 0) & ~self.doubt & (self.unlocated == 0)
            self.run = np.where(clean, self.run + 1, 0)
            if self.trusted or count_i == 0:
                self.empty = self.run >= self.HOLD
        else:
            self.run[:] = 0
        return self.empty

    def feed(self, count: float) -> np.ndarray:
        n = self.n.astype(float)
        c = float(min(max(count, 0.0), self.cap * self.V))
        diff = c - n.sum()
        if diff < -1e-9 and n.sum() > 0:
            n = n * (c / n.sum())
        elif diff > 1e-9:
            room = self.cap - n
            n = n + diff * (room / room.sum() if room.sum() > 0 else 1.0 / self.V)
        self.assumed = n
        return n


class TwinPolicy:
    """Controller plus optional simulator twin empty-zone release (configurable FIT_WORKERS)."""

    name = "v1_full"

    N_FIT = 144
    FIT_WORKERS = int(os.environ.get("V1_FIT_WORKERS", "2"))
    BLOCK_S = 40.0
    MAX_WAIT_S = 400.0
    START_BEFORE_S = 25200.0
    STEP_TIMEOUT_S = 20.0

    def __init__(
        self,
        building_meta_data: Mapping[str, Any],
        action_spec: Any,
        *,
        use_jump_tracker: bool = True,
        use_twin: bool = True,
        fit_workers: int | None = None,
        sim_root: str | None = None,
    ) -> None:
        meta = building_meta_data
        self.use_twin = bool(use_twin)
        self.fit_workers = int(fit_workers) if fit_workers is not None else int(self.FIT_WORKERS)
        self.sim_root = sim_root or _default_sim_root()
        self.ctrl = SmartBasePolicy(meta, action_spec, use_jump_tracker=use_jump_tracker)
        self.c_low = np.asarray(action_spec["continuous_action"].low, dtype=np.float32)
        self.c_high = np.asarray(action_spec["continuous_action"].high, dtype=np.float32)
        self.d_low = np.asarray(action_spec["discrete_action"].low, dtype=np.int32)
        self.d_high = np.asarray(action_spec["discrete_action"].high, dtype=np.int32)

        names = list(meta["observation_field_names"])
        self.zi = np.asarray(meta["zone_temp_indices"], dtype=int)
        norm = meta["observation_normalization_metadata"]["zone_air_temperature_sensor"]
        self.t_std, self.t_mean = float(norm["sample_std"]), float(norm["sample_mean"])
        self.oat_i = [i for i, n in enumerate(names) if n.endswith("outside_air_temperature_sensor")][0]
        number = lambda text: int(re.findall(r"\d+", text)[-1])
        obs_zone = [number(names[i].split("_zone_air")[0]) for i in self.zi]
        self.to_ctrl = np.array([obs_zone.index(number(room)) for room in self.ctrl.room_ids])
        self.meta = {k: meta[k] for k in META_KEYS}
        self.meta["time_zone"] = str(meta["time_zone"])

        self.temps: list[np.ndarray] = []
        self.cont: list[np.ndarray] = []
        self.disc: list[np.ndarray] = []
        self.oat: list[float] = []
        self.counts: list[float] = []
        self.times: list[tuple[float, int]] = []
        self.j = 0
        self.client: TwinClient | None = None
        self.est: JumpTracker | None = None
        self.advancing = False
        self.failed = not self.use_twin
        self.thread: threading.Thread | None = None
        self.ready = threading.Event()
        self.prepared: Any = None
        self.fit_clients: list[TwinClient] = []
        self.tracked = 0
        self.waited_s = 0.0
        if self.use_twin:
            for previous in _LIVE:
                previous.close()
            _LIVE[:] = [self]

    def close(self) -> None:
        for client in self.fit_clients:
            client.close()
        self.fit_clients = []
        if self.client is not None:
            self.client.close()
            self.client = None

    def __del__(self) -> None:
        self.close()

    def _fail(self, error: Exception) -> None:
        self.failed = True
        self.ctrl.px_empty = None
        self.close()

    def _prepare(self, temps: np.ndarray, cont: np.ndarray, disc: np.ndarray, oat: np.ndarray) -> None:
        try:
            self.fit_clients = [TwinClient(self.sim_root) for _ in range(max(1, self.fit_workers))]
            clients = self.fit_clients
            materials, h = fit_fast(
                clients,
                self.meta,
                temps,
                cont,
                disc,
                oat,
                iterations=(0, 7),
                budget_s=330.0,
                must_rounds=3,
                h_step=0.35,
                stop_after=3,
                stop_ratio=0.75,
                stop_rms=0.005,
            )
            for extra in clients[1:]:
                extra.close()
            client = clients[0]
            self.fit_clients = [client]
            client.call("rebuild", self.meta, materials, h, TWIN_START)
            alpha = client.call("sensitivity", cont[:6], disc[:6], oat[:6])
            client.call("rebuild", self.meta, materials, h, TWIN_START)
            self.prepared = ("ok", client, alpha)
        except Exception as error:
            self.prepared = ("error", error)
        finally:
            self.ready.set()

    def _launch(self) -> None:
        hour0, weekday0 = self.times[0]
        if weekday0 != 6 or abs(hour0 - 6.0) > 0.2:
            raise RuntimeError(f"scenario does not start on a Sunday 06:00 (hour {hour0:.2f}, weekday {weekday0})")
        elapsed = time.time() - _PROCESS_START
        if elapsed > float(self.START_BEFORE_S):
            raise TimeoutError(
                f"no twin for this scenario: the process has run {elapsed / 3600.0:.2f} h, "
                f"twins start only in the first {float(self.START_BEFORE_S) / 3600.0:.2f} h"
            )
        n = int(self.N_FIT)
        args = (np.array(self.temps[:n]), np.array(self.cont[:n]), np.array(self.disc[:n]), np.array(self.oat[:n]))
        self.thread = threading.Thread(target=self._prepare, args=args, daemon=True)
        self.thread.start()

    def _track(self, j: int) -> np.ndarray | None:
        if self.advancing:
            self.client.recv(self.STEP_TIMEOUT_S)
            self.advancing = False
        s = self.client.call("innovate", self.temps[j - 1], timeout=self.STEP_TIMEOUT_S)
        empty = None
        if j >= 2:
            hour, weekday = self.times[j - 1]
            empty = self.est.update(s, self.counts[j - 1], hour, weekday)
        self.client.send("advance", self.cont[j - 1], self.disc[j - 1], self.oat[j - 1], self.est.feed(self.counts[j]))
        self.advancing = True
        return empty

    def _twin(self, obs: np.ndarray) -> None:
        deadline = time.monotonic() + float(self.BLOCK_S)
        hour, weekday = self.ctrl._hour_day(obs)
        self.times.append((float(hour), int(weekday)))
        self.counts.append(float(self.ctrl._decode_raw_occ(obs)))
        self.oat.append(float(obs[self.oat_i]))
        if self.j >= 1:
            self.temps.append(obs[self.zi].astype(np.float64) * self.t_std + self.t_mean)
        if self.j == int(self.N_FIT):
            self._launch()
        if self.thread is not None:
            t0 = time.monotonic()
            self.ready.wait(max(deadline - t0, 0.0))
            self.waited_s += time.monotonic() - t0
            if not self.ready.is_set() and self.waited_s > float(self.MAX_WAIT_S):
                raise TimeoutError(f"twin not ready after waiting {self.waited_s:.0f} s")
            if self.ready.is_set():
                self.thread = None
                if self.prepared[0] == "error":
                    raise self.prepared[1]
                _, self.client, alpha = self.prepared
                self.fit_clients = []
                self.est = JumpTracker(alpha)
        empty = None
        if self.est is not None:
            while self.tracked < self.j:
                empty = self._track(self.tracked + 1)
                self.tracked += 1
                if self.tracked < self.j and time.monotonic() > deadline:
                    break
            if self.tracked < self.j:
                empty = None
        self.ctrl.px_empty = empty[self.to_ctrl] if empty is not None and empty.any() else None

    def get_action(self, obs: np.ndarray) -> dict[str, np.ndarray]:
        obs = np.asarray(obs)
        if self.use_twin and not self.failed:
            try:
                self._twin(obs)
            except Exception as error:
                self._fail(error)
        act = self.ctrl.get_action(obs)
        cont = np.clip(act["continuous_action"], self.c_low, self.c_high).astype(np.float32)
        disc = np.clip(act["discrete_action"], self.d_low, self.d_high).astype(np.int32)
        if self.use_twin:
            self.cont.append(cont.copy())
            self.disc.append(disc.copy())
        self.j += 1
        return {"continuous_action": cont, "discrete_action": disc}


# ---------------------------------------------------------------------------
# Explicit registered variants (exact v1 parity)
# ---------------------------------------------------------------------------
class V1BasePolicy(SmartBasePolicy):
    """v1_base: SmartBasePolicy only (use_jump_tracker=False, use_twin=False)."""

    name = "v1_base"

    def __init__(self, building_meta_data: Mapping[str, Any], action_spec: Any) -> None:
        super().__init__(building_meta_data, action_spec, use_jump_tracker=False)


class V1AnalyticPolicy(SmartBasePolicy):
    """v1_analytic: SmartBasePolicy + DigitalTwinJumpTracker (use_jump_tracker=True, use_twin=False)."""

    name = "v1_analytic"

    def __init__(self, building_meta_data: Mapping[str, Any], action_spec: Any) -> None:
        super().__init__(building_meta_data, action_spec, use_jump_tracker=True)


class ExpTzPolicy(SmartBasePolicy):
    """exp_tz: v1_analytic with tz_off=0.0 and latent flow_norm denormalization removed."""

    name = "exp_tz"

    def __init__(self, building_meta_data: Mapping[str, Any], action_spec: Any) -> None:
        super().__init__(
            building_meta_data,
            action_spec,
            use_jump_tracker=True,
            fix_tz_and_flow_norm=True,
        )


class ExpGeomPolicy(SmartBasePolicy):
    """exp_geom: v1_analytic with 2-CV exterior wall dilation matching building.py."""

    name = "exp_geom"

    def __init__(self, building_meta_data: Mapping[str, Any], action_spec: Any) -> None:
        super().__init__(
            building_meta_data,
            action_spec,
            use_jump_tracker=True,
            expand_ext_wall_2cv=True,
        )


class ExpWaterIdlePolicy(SmartBasePolicy):
    """exp_water_idle: v1_analytic commanding wt_sp=WATER_MIN_K (310 K) when idle."""

    name = "exp_water_idle"

    def __init__(self, building_meta_data: Mapping[str, Any], action_spec: Any) -> None:
        super().__init__(
            building_meta_data,
            action_spec,
            use_jump_tracker=True,
            water_idle_min=True,
        )


class ExpPrestartPolicy(SmartBasePolicy):
    """exp_prestart: v2_base (exp_tz) + just-in-time pre-start ramp."""

    name = "exp_prestart"

    def __init__(self, building_meta_data: Mapping[str, Any], action_spec: Any) -> None:
        super().__init__(
            building_meta_data,
            action_spec,
            use_jump_tracker=True,
            fix_tz_and_flow_norm=True,
            use_prestart_v2=True,
        )


class ExpCoastMarginPolicy(SmartBasePolicy):
    """exp_coast_margin: v2_base (exp_tz) + multi-step evening coasting + leaner margins."""

    name = "exp_coast_margin"

    def __init__(self, building_meta_data: Mapping[str, Any], action_spec: Any) -> None:
        super().__init__(
            building_meta_data,
            action_spec,
            use_jump_tracker=True,
            fix_tz_and_flow_norm=True,
            use_coast_margin_v2=True,
        )


class ExpPulsePolicy(SmartBasePolicy):
    """exp_pulse: v2_base (exp_tz) + cold-weather anti-MIN_DAMPER AHU pulse heating."""

    name = "exp_pulse"

    def __init__(self, building_meta_data: Mapping[str, Any], action_spec: Any) -> None:
        super().__init__(
            building_meta_data,
            action_spec,
            use_jump_tracker=True,
            fix_tz_and_flow_norm=True,
            use_cold_pulse=True,
        )


class ExpOccV2Policy(SmartBasePolicy):
    """exp_occ_v2: v2_base (exp_tz) + fixed cold tracker + N_t weighting + morning setback."""

    name = "exp_occ_v2"

    def __init__(self, building_meta_data: Mapping[str, Any], action_spec: Any) -> None:
        super().__init__(
            building_meta_data,
            action_spec,
            use_jump_tracker=True,
            fix_tz_and_flow_norm=True,
            use_occ_v2=True,
        )


class ExpPrestartAsymPolicy(SmartBasePolicy):
    """exp_prestart_asym: v2_base (exp_tz) with AHU-wide needed_h lock relaxed (slab_def_h=0.85 unchanged)."""

    name = "exp_prestart_asym"

    def __init__(self, building_meta_data: Mapping[str, Any], action_spec: Any) -> None:
        super().__init__(
            building_meta_data,
            action_spec,
            use_jump_tracker=True,
            fix_tz_and_flow_norm=True,
            prestart_relax_ahu_lock=True,
        )


class ExpPrestartSlab65Policy(SmartBasePolicy):
    """exp_prestart_slab65: v2_base (exp_tz) with slab_def_h softened 0.85->0.65 (AHU lock unchanged)."""

    name = "exp_prestart_slab65"

    def __init__(self, building_meta_data: Mapping[str, Any], action_spec: Any) -> None:
        super().__init__(
            building_meta_data,
            action_spec,
            use_jump_tracker=True,
            fix_tz_and_flow_norm=True,
            prestart_slab_weight=0.65,
        )


class V2Slab55Policy(SmartBasePolicy):
    """v2_slab55: v2_base (exp_tz) with slab_def_h softened 0.85->0.55 (AHU lock unchanged)."""

    name = "v2_slab55"

    def __init__(self, building_meta_data: Mapping[str, Any], action_spec: Any) -> None:
        super().__init__(
            building_meta_data,
            action_spec,
            use_jump_tracker=True,
            fix_tz_and_flow_norm=True,
            prestart_slab_weight=0.55,
        )


class V2Slab65AsymPolicy(SmartBasePolicy):
    """v2_slab65_asym: v2_base (exp_tz) with slab_def_h=0.65 + AHU-wide needed_h lock relaxed."""

    name = "v2_slab65_asym"

    def __init__(self, building_meta_data: Mapping[str, Any], action_spec: Any) -> None:
        super().__init__(
            building_meta_data,
            action_spec,
            use_jump_tracker=True,
            fix_tz_and_flow_norm=True,
            prestart_slab_weight=0.65,
            prestart_relax_ahu_lock=True,
        )


class V2Slab65CoolPolicy(SmartBasePolicy):
    """v2_slab65_cool: exp_prestart_slab65 + Part 2's 4 cooling pre-start parameters."""

    name = "v2_slab65_cool"

    def __init__(self, building_meta_data: Mapping[str, Any], action_spec: Any) -> None:
        super().__init__(
            building_meta_data,
            action_spec,
            use_jump_tracker=True,
            fix_tz_and_flow_norm=True,
            prestart_slab_weight=0.65,
            use_cool_prestart_v2=True,
        )


class ExpArxJumpPolicy(SmartBasePolicy):
    """exp_arx_jump: exp_prestart_slab65 + compact online dN==0 12-feature Jump-ARX detrending."""

    name = "exp_arx_jump"

    def __init__(self, building_meta_data: Mapping[str, Any], action_spec: Any) -> None:
        super().__init__(
            building_meta_data,
            action_spec,
            use_jump_tracker=True,
            fix_tz_and_flow_norm=True,
            prestart_slab_weight=0.65,
            use_arx_jump=True,
        )


class V2ComboPolicy(SmartBasePolicy):
    """v2_combo: v2_slab65_cool + compact online dN==0 12-feature Jump-ARX detrending."""

    name = "v2_combo"

    def __init__(self, building_meta_data: Mapping[str, Any], action_spec: Any) -> None:
        super().__init__(
            building_meta_data,
            action_spec,
            use_jump_tracker=True,
            fix_tz_and_flow_norm=True,
            prestart_slab_weight=0.65,
            use_cool_prestart_v2=True,
            use_arx_jump=True,
        )


class ExpPrecoolMidPolicy(SmartBasePolicy):
    """exp_precool_mid: v2_slab65_cool + smooth 06-12h mid-peak chiller pre-cooling."""

    name = "exp_precool_mid"

    def __init__(self, building_meta_data: Mapping[str, Any], action_spec: Any) -> None:
        super().__init__(
            building_meta_data,
            action_spec,
            use_jump_tracker=True,
            fix_tz_and_flow_norm=True,
            prestart_slab_weight=0.65,
            use_cool_prestart_v2=True,
            precool_mode="mid",
        )


class ExpPrecoolOffpeakPolicy(SmartBasePolicy):
    """exp_precool_offpeak: v2_slab65_cool + 05-06h off-peak + 06-12h mid-peak chiller pre-cooling."""

    name = "exp_precool_offpeak"

    def __init__(self, building_meta_data: Mapping[str, Any], action_spec: Any) -> None:
        super().__init__(
            building_meta_data,
            action_spec,
            use_jump_tracker=True,
            fix_tz_and_flow_norm=True,
            prestart_slab_weight=0.65,
            use_cool_prestart_v2=True,
            precool_mode="offpeak",
        )


class ExpPrecoolMpcPolicy(SmartBasePolicy):
    """exp_precool_mpc: v2_slab65_cool + lightweight causal rolling-horizon chiller TOU MPC."""

    name = "exp_precool_mpc"

    def __init__(self, building_meta_data: Mapping[str, Any], action_spec: Any) -> None:
        super().__init__(
            building_meta_data,
            action_spec,
            use_jump_tracker=True,
            fix_tz_and_flow_norm=True,
            prestart_slab_weight=0.65,
            use_cool_prestart_v2=True,
            precool_mode="mpc",
        )


class V2CoolFixPolicy(SmartBasePolicy):
    """v2_cool_fix: v2_slab65_cool + require overnight calibration (fit2 or fit1_step>=180) before individual-zone release."""

    name = "v2_cool_fix"

    def __init__(self, building_meta_data: Mapping[str, Any], action_spec: Any) -> None:
        super().__init__(
            building_meta_data,
            action_spec,
            use_jump_tracker=True,
            fix_tz_and_flow_norm=True,
            prestart_slab_weight=0.65,
            use_cool_prestart_v2=True,
            require_calibrated_fit=True,
        )


class ExpArxBlendPolicy(SmartBasePolicy):
    """exp_arx_blend: v2_cool_fix + smooth w_lin->ARX warm-up blend (alpha=clip((n-250)/350,0,1)) & stronger L2."""

    name = "exp_arx_blend"

    def __init__(self, building_meta_data: Mapping[str, Any], action_spec: Any) -> None:
        super().__init__(
            building_meta_data,
            action_spec,
            use_jump_tracker=True,
            fix_tz_and_flow_norm=True,
            prestart_slab_weight=0.65,
            use_cool_prestart_v2=True,
            require_calibrated_fit=True,
            use_arx_jump=True,
            use_arx_blend=True,
        )


class V2ArxBlendPolicy(SmartBasePolicy):
    """v2_arx_blend: v2_slab65_cool + smooth w_lin->ARX warm-up blend (without blunt Day-1 ban)."""

    name = "v2_arx_blend"

    def __init__(self, building_meta_data: Mapping[str, Any], action_spec: Any) -> None:
        super().__init__(
            building_meta_data,
            action_spec,
            use_jump_tracker=True,
            fix_tz_and_flow_norm=True,
            prestart_slab_weight=0.65,
            use_cool_prestart_v2=True,
            use_arx_jump=True,
            use_arx_blend=True,
        )


class ExpAftConfirmV2Policy(SmartBasePolicy):
    """exp_aft_confirm_v2: v2_base (exp_tz) with isolated detrended multi-zone _aft_confirm + dQrh_thr=500."""

    name = "exp_aft_confirm_v2"

    def __init__(self, building_meta_data: Mapping[str, Any], action_spec: Any) -> None:
        super().__init__(
            building_meta_data,
            action_spec,
            use_jump_tracker=True,
            fix_tz_and_flow_norm=True,
            use_aft_confirm_v2=True,
            dqrh_taint_thr=500.0,
        )


class ExpCoastOnlyPolicy(SmartBasePolicy):
    """exp_coast_only: v2_base (exp_tz) with conservative >=0.15K multi-step evening coasting ONLY."""

    name = "exp_coast_only"

    def __init__(self, building_meta_data: Mapping[str, Any], action_spec: Any) -> None:
        super().__init__(
            building_meta_data,
            action_spec,
            use_jump_tracker=True,
            fix_tz_and_flow_norm=True,
            use_coast_only=True,
        )


class V1FullPolicy(TwinPolicy):
    """v1_full: TwinPolicy wrapper (SmartBasePolicy + DigitalTwinJumpTracker + Simulator Twin)."""

    name = "v1_full"

    def __init__(
        self,
        building_meta_data: Mapping[str, Any],
        action_spec: Any,
        *,
        fit_workers: int | None = None,
        sim_root: str | None = None,
    ) -> None:
        super().__init__(
            building_meta_data,
            action_spec,
            use_jump_tracker=True,
            use_twin=True,
            fit_workers=fit_workers,
            sim_root=sim_root,
        )
