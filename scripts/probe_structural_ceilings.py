#!/usr/bin/env python3
"""Read-only Oracle Ceiling Audit for 4 Structural Ideas (NO policy edits).

Evaluates v2_slab65_cool across 4 representative holdout_gen scenarios (7 days = 2,016 steps):
  - building_holdout_0704/minneapolis_h1  (cold heating)
  - building_holdout_0701/fairbanks_h1    (arctic heating)
  - building_holdout_0710/phoenix_h2      (hot arid cooling)
  - building_holdout_0704/singapore_h1    (tropical cooling)

Strictly offline diagnostic (reads ground-truth n_v and metadata only to quantify
theoretical upper bounds). Never modifies any policy.

Usage:
    python scripts/probe_structural_ceilings.py --steps 2016 --workers 4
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
from collections import defaultdict
from typing import Any

import numpy as np

HOLDOUT_DIR = PROJECT_ROOT / "smart_buildings" / "eval_splits" / "holdout_gen"
DEFAULT_SCENARIOS = (
    "building_holdout_0704/minneapolis_h1",
    "building_holdout_0701/fairbanks_h1",
    "building_holdout_0710/phoenix_h2",
    "building_holdout_0704/singapore_h1",
)


def _init_worker() -> None:
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ[var] = "1"
    os.environ.setdefault("NUMBA_CACHE_DIR", str(_NUMBA_CACHE))
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))


def probe_one(task: tuple[str, int]) -> dict[str, Any]:
    sc, steps = task
    _init_worker()
    t0 = time.perf_counter()

    from smart_buildings import evaluate
    from smart_buildings.policies.v1_hml import (
        CHILLER_COP,
        DT_SEC,
        MIN_DAMPER,
        RHO_CP_AIR,
        V2Slab65CoolPolicy,
        _exact_zone_faces,
        _zone_geometry_from_map,
    )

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
    policy = V2Slab65CoolPolicy(meta, spec)
    jt = policy.jump_tracker
    assert jt is not None

    # Floor-plan metadata inspection (Idea #2)
    zmap = meta.get("zone_map")
    fplan = meta.get("floor_plan")
    area_m2, ext_edge = _zone_geometry_from_map(zmap, policy.room_ids)
    t_area, t_ext, t_int, t_dead, _ = _exact_zone_faces(zmap, policy.room_ids)
    meta_geom = {
        "zone_map_shape": list(np.asarray(zmap).shape) if zmap is not None else None,
        "zone_map_dtype": str(np.asarray(zmap).dtype) if zmap is not None else None,
        "zone_map_unique": [int(x) for x in np.unique(np.asarray(zmap))] if zmap is not None else None,
        "floor_plan_shape": list(np.asarray(fplan).shape) if fplan is not None else None,
        "deterministic_cells_and_faces_ok": bool(zmap is not None and np.all(t_area > 0) and len(t_area) == policy.V),
        "mean_zone_area_m2": round(float(np.mean(t_area)), 1),
        "total_ext_face_m": round(float(np.sum(t_ext)), 1),
        "total_int_face_m": round(float(np.sum(t_int)), 1),
    }

    # Spy on jt.observe to capture exact released mask
    last_rel: list[np.ndarray] = [np.zeros(policy.V, dtype=bool)]
    orig_obs = jt.observe

    def _spy_obs(*a, **kw):
        r = orig_obs(*a, **kw)
        last_rel[0] = r.copy()
        return r

    jt.observe = _spy_obs

    rf = env.reward_function
    w_p = float(rf.productivity_weight)
    w_e = float(rf.energy_cost_weight)
    w_c = float(rf.carbon_emission_weight)
    w_sum = w_p + w_e + w_c
    ec = rf._electricity_energy_cost
    gc = rf._natural_gas_energy_cost

    sim = env.building.simulator
    ahus = sim._hvac.air_handler._ahus
    vavs = [sim._hvac._vavs[vid] for vid in policy.vav_ids]
    room_ids = list(policy.room_ids)
    V = policy.V
    K = policy.K

    # Per-step traces for exact post-episode day/lag calculations
    hrs = np.zeros(steps, dtype=np.float64)
    dows = np.zeros(steps, dtype=np.int32)
    day_idxs = np.zeros(steps, dtype=np.int32)
    cm_now = np.zeros(steps, dtype=bool)
    obs_occ = np.zeros(steps, dtype=np.float64)
    ri_occ_tot = np.zeros(steps, dtype=np.float64)
    ri_occ_z = np.zeros((steps, V), dtype=np.float64)
    rel_z = np.zeros((steps, V), dtype=bool)
    t_obs_arr = np.zeros((steps, V), dtype=np.float64)
    t_ri_arr = np.zeros((steps, V), dtype=np.float64)
    q_cmd_z = np.zeros((steps, V), dtype=np.float64)

    s_tot = np.zeros(steps, dtype=np.float64)
    s_gas = np.zeros(steps, dtype=np.float64)
    s_chill = np.zeros(steps, dtype=np.float64)
    s_fan = np.zeros(steps, dtype=np.float64)
    s_comf = np.zeros(steps, dtype=np.float64)
    gas_kwh_arr = np.zeros(steps, dtype=np.float64)
    chill_kwh_arr = np.zeros(steps, dtype=np.float64)

    # Idea #2: energy attributed to unreleased empty zones (morning vs afternoon)
    score_unrel_empty_morn = 0.0
    score_unrel_empty_aft = 0.0
    morn_occ_zsteps = 0
    morn_unrel_empty_zsteps = 0
    morn_empty_zsteps = 0
    aft_occ_zsteps = 0
    aft_unrel_empty_zsteps = 0
    aft_empty_zsteps = 0

    # Idea #3: AHU OFF duty cycling & night purge
    tot_ahu_flow_on = 0.0
    idle_ahu_flow_on = 0.0
    oa_leak_gas_kwh = 0.0
    oa_leak_chill_kwh = 0.0
    oa_leak_score = 0.0
    ahu_on_cnt = 0
    ahu_le20_active_cnt = 0
    ahu_le20_damp_cnt = 0

    night_off_ahu_steps = 0
    night_purge_ok_steps = 0
    night_purge_dt_sum = 0.0
    night_purge_cool_pot_kwh = 0.0

    # Idea #4: Deadband hugging (heating vs cooling held zones)
    heat_margin_all: list[float] = []
    heat_margin_last30: list[float] = []
    cool_margin_all: list[float] = []
    cool_margin_last30: list[float] = []

    day_idx = 0
    prev_dow: int | None = None
    n_run = 0

    for st in range(steps):
        hr, dow = policy._hour_day(obs)
        if prev_dow is not None and dow != prev_dow:
            day_idx += 1
        prev_dow = dow

        hrs[st] = hr
        dows[st] = dow
        day_idxs[st] = day_idx
        cm = float(obs[policy.comfort_now_idx]) > 0.5 if policy.comfort_now_idx is not None else False
        cm_now[st] = cm
        obs_occ[st] = policy._decode_raw_occ(obs)

        t_obs = obs[policy.z_temp_obs].astype(np.float64) * policy.zt_std + policy.zt_mean
        t_obs_arr[st] = t_obs
        oat_ahu = np.full(K, 293.15, dtype=np.float64)
        for k in range(K):
            idx = policy.a_oat_idx[k]
            if idx is not None and math.isfinite(float(obs[idx])) if "math" in globals() else (idx is not None and np.isfinite(float(obs[idx]))):
                v = float(obs[idx])
                oat_ahu[k] = v if v > 100.0 else v * 10.0 + 295.0

        ts_start = env.building.current_timestamp
        raw_act = policy.get_action(obs)
        act = evaluate.validate_action(raw_act, spec)
        rel = last_rel[0].copy()
        rel_z[st] = rel

        # Record commanded net thermal power (for Idea #4 lag verification)
        if policy.pending_u1 is not None:
            G1, Tsup1, Qrh1, _, _, _, _, _ = policy.pending_u1
            q_cmd_z[st] = G1 * (Tsup1 - t_obs) + Qrh1

        obs, _, term, trunc, _ = env.step(act)
        ts_end = env.building.current_timestamp
        ri, rr = cap
        n_run = st + 1

        n_v = np.array([float(ri.zone_reward_infos[rid].average_occupancy) for rid in room_ids], dtype=np.float64)
        t_ri = np.array([float(ri.zone_reward_infos[rid].zone_air_temperature) for rid in room_ids], dtype=np.float64)
        ri_occ_z[st] = n_v
        ri_occ_tot[st] = float(np.sum(n_v))
        t_ri_arr[st] = t_ri

        c_step = (w_p * max(-float(rr.normalized_productivity_regret), 0.0)) / w_sum
        e_step = (w_e * max(float(rr.normalized_energy_cost), 0.0)) / w_sum
        g_step = (w_c * max(float(rr.normalized_carbon_emission), 0.0)) / w_sum

        gas_w = sum(max(float(b.natural_gas_heating_energy_rate), 0.0) for b in ri.boiler_reward_infos.values())
        pump_w = sum(abs(float(b.pump_electrical_energy_rate)) for b in ri.boiler_reward_infos.values())
        fan_w = sum(abs(float(a.blower_electrical_energy_rate)) for a in ri.air_handler_reward_infos.values())
        chill_w = sum(abs(float(a.air_conditioning_electrical_energy_rate)) for a in ri.air_handler_reward_infos.values())

        usd_gas = float(gc.cost(ts_start, ts_end, gas_w)) if gas_w > 0 else 0.0
        usd_chill = float(ec.cost(ts_start, ts_end, chill_w)) if chill_w > 0 else 0.0
        usd_fan = float(ec.cost(ts_start, ts_end, fan_w)) if fan_w > 0 else 0.0
        usd_pump = float(ec.cost(ts_start, ts_end, pump_w)) if pump_w > 0 else 0.0
        tot_usd = max(usd_gas + usd_chill + usd_fan + usd_pump, 1e-12)

        kg_gas = float(gc.carbon(ts_start, ts_end, gas_w)) if gas_w > 0 else 0.0
        kg_chill = float(ec.carbon(ts_start, ts_end, chill_w)) if chill_w > 0 else 0.0
        kg_fan = float(ec.carbon(ts_start, ts_end, fan_w)) if fan_w > 0 else 0.0
        kg_pump = float(ec.carbon(ts_start, ts_end, pump_w)) if pump_w > 0 else 0.0
        tot_kg = max(kg_gas + kg_chill + kg_fan + kg_pump, 1e-12)

        sg = e_step * (usd_gas / tot_usd) + g_step * (kg_gas / tot_kg)
        sc_ = e_step * (usd_chill / tot_usd) + g_step * (kg_chill / tot_kg)
        sf = e_step * (usd_fan / tot_usd) + g_step * (kg_fan / tot_kg)

        s_tot[st] = c_step + e_step + g_step
        s_gas[st] = sg
        s_chill[st] = sc_
        s_fan[st] = sf
        s_comf[st] = c_step
        gas_kwh_arr[st] = gas_w * DT_SEC / 3.6e6
        chill_kwh_arr[st] = chill_w * DT_SEC / 3.6e6

        # Per-zone actual flows & reheat/cooling shares from simulator
        z_flows = np.array([float(v.flow_rate_demand) for v in vavs], dtype=np.float64)
        z_damps = np.array([float(v.damper_setting) for v in vavs], dtype=np.float64)
        z_valves = np.array([float(v.reheat_valve_setting) for v in vavs], dtype=np.float64)
        disc = act["discrete_action"]

        # Approximate per-zone share of gas, chiller, and fan on this step
        q_rh_z = policy.pending_u1[2] if policy.pending_u1 is not None else np.zeros(V)
        tot_qrh = float(np.sum(q_rh_z))
        tot_fl = float(np.sum(z_flows))

        # Idea #2: Unreleased empty zones during occupied hours (N_true > 0)
        if ri_occ_tot[st] > 0.5:
            empty_m = n_v < 0.5
            unrel_empty = empty_m & (~rel)
            if hr < 13.0:
                morn_occ_zsteps += V
                morn_empty_zsteps += int(np.sum(empty_m))
                morn_unrel_empty_zsteps += int(np.sum(unrel_empty))
            else:
                aft_occ_zsteps += V
                aft_empty_zsteps += int(np.sum(empty_m))
                aft_unrel_empty_zsteps += int(np.sum(unrel_empty))

            # Share of heating/cooling/fan going to unreleased empty zones
            z_gas_sh = float(np.sum(q_rh_z[unrel_empty])) / max(tot_qrh, 1e-6) if tot_qrh > 10.0 else 0.0
            z_fl_sh = float(np.sum(z_flows[unrel_empty])) / max(tot_fl, 1e-6) if tot_fl > 1e-4 else 0.0
            step_unrel_s = sg * z_gas_sh + (sc_ + sf) * z_fl_sh
            if hr < 13.0:
                score_unrel_empty_morn += step_unrel_s
            else:
                score_unrel_empty_aft += step_unrel_s

            # Idea #4: Deadband hugging for held (~released) zones
            held = ~rel
            if np.any(held):
                if gas_w > 1000.0 or float(np.mean(oat_ahu)) < policy.comfort_lo - 5.0:
                    hm = float(np.mean(t_ri[held] - policy.comfort_lo))
                    heat_margin_all.append(hm)
                    if 18.5 <= hr < 19.0:
                        heat_margin_last30.append(hm)
                else:
                    cmg = float(np.mean(policy.comfort_hi - t_ri[held]))
                    cool_margin_all.append(cmg)
                    if 18.5 <= hr < 19.0:
                        cool_margin_last30.append(cmg)

        # Idea #3: AHU duty cycling, MIN_DAMPER OA leak, and night purge
        ahu_chill_list = [abs(float(a.air_conditioning_electrical_energy_rate)) for a in ri.air_handler_reward_infos.values()]
        tot_chill_w = max(sum(ahu_chill_list), 1e-9)
        for k in range(K):
            zpos = policy.ahu_zones[k]
            if len(zpos) == 0:
                continue
            if int(disc[k]) > 0:
                ahu_on_cnt += 1
                fl_k = z_flows[zpos]
                dm_k = z_damps[zpos]
                vl_k = z_valves[zpos]
                tr_k = t_ri[zpos]
                idle_m = (dm_k <= MIN_DAMPER + 0.005) | rel[zpos]
                tot_k = float(np.sum(fl_k))
                idle_k = float(np.sum(fl_k[idle_m]))
                tot_ahu_flow_on += tot_k
                idle_ahu_flow_on += idle_k

                # <=20% active zones check
                frac_above_damp = float(np.mean(dm_k > MIN_DAMPER + 0.005))
                if frac_above_damp <= 0.20:
                    ahu_le20_damp_cnt += 1
                cond_req = (dm_k > MIN_DAMPER + 0.005) | (vl_k > 0.01)
                if float(np.mean(cond_req)) <= 0.20:
                    ahu_le20_active_cnt += 1

                # 30% OA thermal load caused specifically by idle_m zones
                oa_frac = max(1.0 - float(ahus[k].recirculation), 0.0)
                if gas_w > 100.0 and oat_ahu[k] < float(np.mean(tr_k)):
                    oa_w = float(np.sum(oa_frac * RHO_CP_AIR * fl_k[idle_m] * np.maximum(tr_k[idle_m] - oat_ahu[k], 0.0)))
                    oa_leak_gas_kwh += oa_w * DT_SEC / 3.6e6
                    oa_leak_score += sg * min(oa_w / max(gas_w, 1.0), 1.0)
                elif chill_w > 100.0 and oat_ahu[k] > float(np.mean(tr_k)):
                    oa_elec_w = float(np.sum(oa_frac * RHO_CP_AIR * fl_k[idle_m] * np.maximum(oat_ahu[k] - tr_k[idle_m], 0.0))) / CHILLER_COP
                    oa_leak_chill_kwh += oa_elec_w * DT_SEC / 3.6e6
                    oa_leak_score += sc_ * min(oa_elec_w / max(chill_w, 1.0), 1.0)
            else:
                if (not cm) or ri_occ_tot[st] < 0.5:
                    night_off_ahu_steps += 1
                    t_ret_k = float(np.mean(t_ri[zpos]))
                    dt_purge = t_ret_k - float(oat_ahu[k])
                    if dt_purge > 0.64:
                        night_purge_ok_steps += 1
                        night_purge_dt_sum += dt_purge
                        # Cooling thermal potential at 200 Pa minimum flow
                        f_200 = len(zpos) * 0.632  # ~sqrt(0.1)*2.0 m3/s max per VAV at 200 Pa
                        night_purge_cool_pot_kwh += (RHO_CP_AIR * min(f_200, 8.67) * dt_purge / CHILLER_COP) * DT_SEC / 3.6e6

        if term or trunc:
            break

    n = max(n_run, 1)
    tot_score_sum = float(np.sum(s_tot[:n]))
    tot_gas_kwh = float(np.sum(gas_kwh_arr[:n]))
    tot_chill_kwh = float(np.sum(chill_kwh_arr[:n]))
    tot_plant_kwh = max(tot_gas_kwh + tot_chill_kwh, 1e-9)

    # --- Idea #1: Workday arrival/departure/holiday analysis ---
    workdays_info = []
    holidays_detected = []
    pre_arr_score = 0.0
    pre_arr_0006_score = 0.0
    pre_arr_06_arr_score = 0.0
    post_dep_score = 0.0
    pre_arr_plant_kwh = 0.0
    post_dep_plant_kwh = 0.0

    for d_i in sorted(set(day_idxs[:n].tolist())):
        m = day_idxs[:n] == d_i
        idx = np.flatnonzero(m)
        if len(idx) < 100:
            continue
        dow_d = int(np.median(dows[idx]))
        cm_idx = idx[cm_now[idx]]
        occ_idx = idx[ri_occ_tot[idx] > 0.5]
        obs_occ_idx = idx[obs_occ[idx] > 0.5]
        if dow_d < 5:
            if len(occ_idx) == 0:
                holidays_detected.append({"day_idx": int(d_i), "dow": dow_d, "cm_steps": int(len(cm_idx))})
            else:
                first_arr_s = int(occ_idx[0])
                last_dep_s = int(occ_idx[-1])
                cm_start_hr = round(float(hrs[cm_idx[0]]), 2) if len(cm_idx) else None
                cm_end_hr = round(float(hrs[cm_idx[-1]]), 2) if len(cm_idx) else None
                workdays_info.append(
                    {
                        "day_idx": int(d_i),
                        "dow": dow_d,
                        "first_arr_hr": round(float(hrs[first_arr_s]), 2),
                        "last_dep_hr": round(float(hrs[last_dep_s]), 2),
                        "obs_first_arr_hr": round(float(hrs[obs_occ_idx[0]]), 2) if len(obs_occ_idx) else None,
                        "cm_start_hr": cm_start_hr,
                        "cm_end_hr": cm_end_hr,
                    }
                )
                before_m = idx[idx < first_arr_s]
                after_m = idx[idx > last_dep_s]
                before_0006 = before_m[hrs[before_m] < 6.0]
                before_06arr = before_m[hrs[before_m] >= 6.0]
                pre_arr_score += float(np.sum(s_tot[before_m]))
                pre_arr_0006_score += float(np.sum(s_tot[before_0006]))
                pre_arr_06_arr_score += float(np.sum(s_tot[before_06arr]))
                post_dep_score += float(np.sum(s_tot[after_m]))
                pre_arr_plant_kwh += float(np.sum(gas_kwh_arr[before_m] + chill_kwh_arr[before_m]))
                post_dep_plant_kwh += float(np.sum(gas_kwh_arr[after_m] + chill_kwh_arr[after_m]))

    # --- Idea #4: Exact sensor lag verification ---
    # 1) obs_occ[t] vs ri_occ_tot[t + lag]
    occ_lag_corr: dict[int, float] = {}
    for lag in range(-3, 4):
        if lag < 0:
            a, b = obs_occ[-lag:n], ri_occ_tot[: n + lag]
        elif lag > 0:
            a, b = obs_occ[: n - lag], ri_occ_tot[lag:n]
        else:
            a, b = obs_occ[:n], ri_occ_tot[:n]
        occ_lag_corr[lag] = round(float(np.mean(np.abs(a - b))), 3)

    # 2) dT_obs(t + lag) vs q_cmd_z(t) (using step-to-step changes)
    dT_obs = np.diff(t_obs_arr[:n], axis=0, prepend=t_obs_arr[:1])
    dq_cmd = np.diff(q_cmd_z[:n], axis=0, prepend=0.0)
    temp_lag_corr: dict[int, float] = {}
    for lag in range(0, 4):
        a = dT_obs[lag:n].ravel()
        b = dq_cmd[: n - lag].ravel()
        if np.std(a) > 1e-8 and np.std(b) > 1e-8:
            temp_lag_corr[lag] = round(float(np.corrcoef(a, b)[0, 1]), 4)
        else:
            temp_lag_corr[lag] = 0.0

    # Occupied ratio N/V
    occ_steps_m = ri_occ_tot[:n] > 0.5
    mean_occ_per_zone = float(np.mean(ri_occ_tot[:n][occ_steps_m]) / V) if np.any(occ_steps_m) else 0.0

    return {
        "scenario": sc,
        "V": V,
        "K": K,
        "steps": n,
        "wall_s": time.perf_counter() - t0,
        "score": tot_score_sum / n,
        "tot_gas_kwh": tot_gas_kwh,
        "tot_chill_kwh": tot_chill_kwh,
        "idea1_schedule": {
            "workdays": workdays_info,
            "weekday_holidays": holidays_detected,
            "pre_arr_plant_pct": pre_arr_plant_kwh / tot_plant_kwh,
            "post_dep_plant_pct": post_dep_plant_kwh / tot_plant_kwh,
            "pre_arr_score_pct": pre_arr_score / max(tot_score_sum, 1e-12),
            "pre_arr_0006_score_pct": pre_arr_0006_score / max(tot_score_sum, 1e-12),
            "pre_arr_06_to_arr_score_pct": pre_arr_06_arr_score / max(tot_score_sum, 1e-12),
            "post_dep_score_pct": post_dep_score / max(tot_score_sum, 1e-12),
        },
        "idea2_empty_zones": {
            "morn_empty_pct": morn_empty_zsteps / max(morn_occ_zsteps, 1),
            "morn_unrel_empty_pct": morn_unrel_empty_zsteps / max(morn_occ_zsteps, 1),
            "aft_empty_pct": aft_empty_zsteps / max(aft_occ_zsteps, 1),
            "aft_unrel_empty_pct": aft_unrel_empty_zsteps / max(aft_occ_zsteps, 1),
            "mean_occ_over_zones": mean_occ_per_zone,
            "unrel_empty_morn_score_pct": score_unrel_empty_morn / max(tot_score_sum, 1e-12),
            "unrel_empty_aft_score_pct": score_unrel_empty_aft / max(tot_score_sum, 1e-12),
            "unrel_empty_total_score_pct": (score_unrel_empty_morn + score_unrel_empty_aft) / max(tot_score_sum, 1e-12),
            "floor_plan_meta": meta_geom,
        },
        "idea3_ahu_cycling_purge": {
            "idle_flow_frac_of_ahu_on": idle_ahu_flow_on / max(tot_ahu_flow_on, 1e-9),
            "oa_leak_gas_pct": oa_leak_gas_kwh / max(tot_gas_kwh, 1e-9) if tot_gas_kwh > 1.0 else 0.0,
            "oa_leak_chill_pct": oa_leak_chill_kwh / max(tot_chill_kwh, 1e-9) if tot_chill_kwh > 1.0 else 0.0,
            "oa_leak_score_pct": oa_leak_score / max(tot_score_sum, 1e-12),
            "ahu_on_le20_above_mindamp_pct": ahu_le20_damp_cnt / max(ahu_on_cnt, 1),
            "ahu_on_le20_cond_req_pct": ahu_le20_active_cnt / max(ahu_on_cnt, 1),
            "night_off_purge_gt064_pct": night_purge_ok_steps / max(night_off_ahu_steps, 1),
            "night_purge_mean_dt_k": night_purge_dt_sum / max(night_purge_ok_steps, 1),
            "night_purge_pot_kwh": night_purge_cool_pot_kwh,
        },
        "idea4_lag_deadband": {
            "occ_obs_vs_ri_mae_by_lag": occ_lag_corr,
            "dT_obs_vs_dq_cmd_corr_by_lag": temp_lag_corr,
            "heat_mean_T_minus_lo_K": float(np.mean(heat_margin_all)) if heat_margin_all else None,
            "heat_last30_T_minus_lo_K": float(np.mean(heat_margin_last30)) if heat_margin_last30 else None,
            "cool_mean_hi_minus_T_K": float(np.mean(cool_margin_all)) if cool_margin_all else None,
            "cool_last30_hi_minus_T_K": float(np.mean(cool_margin_last30)) if cool_margin_last30 else None,
        },
    }


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scenarios", nargs="+", default=list(DEFAULT_SCENARIOS))
    ap.add_argument("--steps", type=int, default=2016)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--save-json", type=Path, default=PROJECT_ROOT / "results" / "probe_structural_ceilings.json")
    args = ap.parse_args()

    t0 = time.perf_counter()
    print(f"Running Read-Only Oracle Ceiling Audit on {len(args.scenarios)} scenarios x {args.steps} steps (workers={args.workers})...", flush=True)
    res: list[dict[str, Any]] = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker) as pool:
        futs = {pool.submit(probe_one, (sc, args.steps)): sc for sc in args.scenarios}
        for fut in concurrent.futures.as_completed(futs):
            r = fut.result()
            res.append(r)
            print(f"  done {r['scenario']} (score={r['score']:.5f}, wall={r['wall_s']:.1f}s)", flush=True)
    res.sort(key=lambda x: args.scenarios.index(x["scenario"]))

    print("\n=== ORACLE STRUCTURAL CEILING AUDIT (v2_slab65_cool, 7d) ===", flush=True)
    for r in res:
        i1, i2, i3, i4 = r["idea1_schedule"], r["idea2_empty_zones"], r["idea3_ahu_cycling_purge"], r["idea4_lag_deadband"]
        print(f"\n--- {r['scenario']} (V={r['V']}, K={r['K']}, score={r['score']:.5f}) ---", flush=True)
        print(
            f"  [Idea 1] Pre-arr plant={100*i1['pre_arr_plant_pct']:.1f}% (score={100*i1['pre_arr_score_pct']:.1f}%: "
            f"00-06={100*i1['pre_arr_0006_score_pct']:.1f}%, 06-arr={100*i1['pre_arr_06_to_arr_score_pct']:.1f}%) | "
            f"Post-dep plant={100*i1['post_dep_plant_pct']:.1f}% (score={100*i1['post_dep_score_pct']:.1f}%) | "
            f"Weekday holidays={len(i1['weekday_holidays'])}",
            flush=True,
        )
        for wd in i1["workdays"]:
            print(
                f"    day{wd['day_idx']}(dow={wd['dow']}): arr={wd['first_arr_hr']:05.2f}h (obs={wd['obs_first_arr_hr']}), "
                f"dep={wd['last_dep_hr']:05.2f}h, cm={wd['cm_start_hr']}-{wd['cm_end_hr']}h",
                flush=True,
            )
        print(
            f"  [Idea 2] Unrel empty: morn={100*i2['morn_unrel_empty_pct']:.1f}% (tot empty {100*i2['morn_empty_pct']:.1f}%), "
            f"aft={100*i2['aft_unrel_empty_pct']:.1f}% (tot empty {100*i2['aft_empty_pct']:.1f}%) | "
            f"N/V={i2['mean_occ_over_zones']:.2f} | "
            f"Score on unrel empty={100*i2['unrel_empty_total_score_pct']:.1f}% "
            f"(morn={100*i2['unrel_empty_morn_score_pct']:.1f}%, aft={100*i2['unrel_empty_aft_score_pct']:.1f}%)",
            flush=True,
        )
        print(f"    Floor meta: {i2['floor_plan_meta']}", flush=True)
        print(
            f"  [Idea 3] Idle MIN_DAMPER flow={100*i3['idle_flow_frac_of_ahu_on']:.1f}% of AHU ON | "
            f"30% OA leak: gas={100*i3['oa_leak_gas_pct']:.1f}%, chill={100*i3['oa_leak_chill_pct']:.1f}%, "
            f"score={100*i3['oa_leak_score_pct']:.1f}% | "
            f"AHU<=20% active: damp={100*i3['ahu_on_le20_above_mindamp_pct']:.1f}%, cond={100*i3['ahu_on_le20_cond_req_pct']:.1f}% | "
            f"Night OFF purge (dT>0.64K)={100*i3['night_off_purge_gt064_pct']:.1f}% (mean dT={i3['night_purge_mean_dt_k']:.2f}K)",
            flush=True,
        )
        print(
            f"  [Idea 4] occ_MAE(obs vs ri)={i4['occ_obs_vs_ri_mae_by_lag']} | "
            f"dT_obs vs dq_cmd corr={i4['dT_obs_vs_dq_cmd_corr_by_lag']} | "
            f"heat(T-lo)={i4['heat_mean_T_minus_lo_K']} (last30={i4['heat_last30_T_minus_lo_K']}) | "
            f"cool(hi-T)={i4['cool_mean_hi_minus_T_K']} (last30={i4['cool_last30_hi_minus_T_K']})",
            flush=True,
        )

    args.save_json.parent.mkdir(parents=True, exist_ok=True)
    args.save_json.write_text(json.dumps({"steps": args.steps, "wall_s": time.perf_counter() - t0, "results": res}, indent=2), encoding="utf-8")
    print(f"\nSaved to {args.save_json} (wall={time.perf_counter()-t0:.1f}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
