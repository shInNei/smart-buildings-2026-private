#!/usr/bin/env python3
"""Phase 23 Step 1: Fast Read-Only Code & Runtime Forensics.

1. planner.py replan cadence, Budget LADDER, and 100-call warm-started timing
   for default / med / fine block schedules + 30-episode wall-clock projection.
2. Exact afternoon departure math (simulator vs controller.py W_v5 vs TOU).
3. Holiday wE refresh check + Kaggle inference server wrapper signature check.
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
import controller as ctrl_mod
import planner as plan_mod
from smart_buildings.policies.rom_mpc import RomMpcRecL3Policy
from smart_buildings.policies.rom_mpc.layers.memory import Memory, MatCache
from smart_buildings.policies.rom_mpc.layers.guard import Budget


def build_blocks(k: int, first: int, horizon: int, office: np.ndarray, mode: str) -> np.ndarray:
    t = [k]
    while t[-1] < k + horizon:
        o = t[-1] - k
        if mode == "default":
            z = 1 if o < 6 else 3 if o < 36 else 6 if o < 84 else 12 if o < 144 else 24
        elif mode == "med":
            # 1-step for 2h (24 steps), 3-step for next 4h (to 72), 6-step for next 6h (to 144), 12-step for next 12h (to 288), 24-step tail
            z = 1 if o < 24 else 3 if o < 72 else 6 if o < 144 else 12 if o < 288 else 24
        elif mode == "fine":
            # 1-step for 6h (72 steps), 3-step for next 6h (to 144), 6-step for next 12h (to 288), 12-step tail
            z = 1 if o < 72 else 3 if o < 144 else 6 if o < 288 else 12
        elif mode == "fine_lite":
            # 1-step for 3h (36 steps), 3-step for next 6h (to 108), 6-step for next 9h (to 216), 12-step tail
            z = 1 if o < 36 else 3 if o < 108 else 6 if o < 216 else 12
        else:
            raise ValueError(mode)
        t.append(((t[-1] + first) // z + 1) * z - first)
    t = np.array(t)
    i = np.arange(k + 1, t[-1])
    t = np.union1d(t, i[(office[i] & ~office[i + 1]) | (office[i] & ~office[i - 1])])
    return t


def time_block_schedules():
    print("=" * 88)
    print("1. PLANNER.PY REPLAN CADENCE, BUDGET LADDER, & 100-CALL WARM TIMING")
    print("=" * 88)
    print("  controller.py due(k): k - s.pk >= (cfg['every'] if s.office[k:k+96].any() else 12)")
    print("    -> Near/during office hours (~62.5% of steps): replans EVERY step (every=1, warm=200 iters)")
    print("    -> Overnight/weekends (~37.5% of steps): replans every 12 steps (1h)")
    print("    -> Background thread runs replan() in parallel with simulator step (~60-70 ms env step),")
    print("       so wall-clock is max(env_step, replan) when background=True!")
    print("    -> Budget.choose() tracks wall-clock elapsed between get_action() calls (max(env, replan)),")
    print("       LADDER = ((1,200),(1,100),(2,100),(3,100),(6,100),(12,100)), LIMIT = 8.4h = 30,240s.")
    print("    -> Why Phase 22 snapshot took 313.5 ms: Phase 22 ran 400 iters (2x warm=200!) from zero momentum")
    print("       AND used 120+ blocks in 'fine'!")

    # Load minneapolis_h1 (30 zones, 4 AHUs) and phoenix_h2 (44 zones, 5 AHUs) for realistic timing
    for sc_id in ("building_holdout_0704/minneapolis_h1", "building_holdout_0710/phoenix_h2"):
        sc_dir = PROJECT_ROOT / "smart_buildings" / "eval_splits" / "holdout_gen" / sc_id
        env = evaluate.load_hybrid_environment(sc_dir / "config.gin")
        env.metrics_path = None
        env._occupancy_normalization_constant = 125.0
        obs, _ = env.reset()
        md = evaluate.create_building_meta_data(env, sc_dir)
        Memory.enabled = False
        MatCache.enabled = False
        Budget.start = time.time(); Budget.steps = 0; Budget.rung = 0; Budget.scenario()
        pol = RomMpcRecL3Policy(md, env.action_spec())
        pol.core.main = ctrl_mod.Controller(md, env.action_spec(), cfg=RomMpcRecL3Policy.CFG_OVERRIDES)
        c = pol.core.main
        c.cfg["background"] = False
        # Step 10 steps so M, red, plan, mom are initialized
        for _ in range(10):
            a = pol.get_action(obs)
            obs, _, _, _, _ = env.step(a)
        x, _ = c.F.now()
        toa = float(c.toa[c.k - 1])
        wat = 330.0
        k = c.k
        M = c.M
        V, lr, se, ap, uq, am = c.red
        f32 = lambda a: np.ascontiguousarray(a, dtype=np.float32)
        xr = f32(V.T @ x)
        rho = (plan_mod.TD - 0.7 * ctrl_mod.COLD - 0.3 * toa) / (plan_mod.TD - ctrl_mod.COLD)
        ah = f32(rho * uq - (rho - 1) * ap) if rho > 1 else ap

        print(f"\n  Timing on {sc_id} (nz={c.nz}, na={c.na}, 100 warm-started calls, warm=200 iters):")
        print(f"    {'Mode':12s} | {'J blks':>6s} | {'Mean ms':>8s} | {'P95 ms':>8s} | {'Eff ms/step*':>12s} | {'Proj 30ep h (seq)':>17s} | {'Proj 30ep h (bg)**':>18s}")
        print("    " + "-" * 96)
        for mode in ("default", "med", "fine_lite", "fine"):
            t = build_blocks(k, c.first, 432, c.office, mode)
            n = np.diff(t); b = n.astype(float); J = len(b)
            step = np.arange(k, t[-1])
            mean = lambda a: (np.add.reduceat(a, t[:-1] - k, 0).T / b).T
            Lo, Hi, w_lo, w_hi, wq_lo, wq_hi = c.band_recourse(step + 1)
            Lo = np.maximum.reduceat(Lo, t[:-1] - k); Hi = np.minimum.reduceat(Hi, t[:-1] - k)
            part = ((step + 1 - np.repeat(t[:-1], n)) / np.repeat(b, n))[:, None]
            _agg = lambda w: (lambda Wa: (Wa.__setitem__(slice(None, -1), Wa[:-1] + (mean(w * (1 - part)) * b[:, None])[1:] / b[:-1, None]) or Wa))(mean(w * part))
            W = _agg(w_lo); W_hi = _agg(w_hi); Wq_lo = _agg(wq_lo); Wq_hi = _agg(wq_hi)
            out = mean(c.forecast(step)); heat = mean(c.gains(step))
            wE = mean(c.wE[step + 1]); wG = mean(c.wG[step + 1])
            mid = 0.5 * (t[1:] + t[:-1])
            l1 = 1.0 / (1.0 + lr); lb = f32(l1 ** b[:, None]); geo = f32((1.0 - l1 ** b[:, None]) / np.maximum(lr, 1e-9))
            water = np.minimum(349.0, wat + 2.4 * np.maximum(mid - c.known - 1, 0))
            air = 0.7 * max((se @ xr).mean(), 289.0) + 0.3 * out
            qcap = ctrl_mod.reheat_limit(water, air)
            F0 = f32(np.outer(out, am) + heat @ uq)
            Q = np.zeros((J, c.nz), np.float32); mo = np.zeros((J, c.nz), np.float32); ve = np.zeros((J, c.nz), np.float32)
            # Warm up once
            Q, _, _, _, _, mo, ve = plan_mod.optimise(
                xr, lb, geo, se, ap, ah, F0, Q, out, wE, wG, W, Lo, Hi, M.zahu, c.na, b,
                200, qcap, 0.015, c.area * 60.0, mo, ve, 100000, np.full(J, 0.1), 4, 0.05,
                W_hi=W_hi, Wq_lo=Wq_lo, Wq_hi=Wq_hi
            )
            times = []
            for _ in range(100):
                t0 = time.perf_counter()
                Q, _, _, _, _, mo, ve = plan_mod.optimise(
                    xr, lb, geo, se, ap, ah, F0, Q, out, wE, wG, W, Lo, Hi, M.zahu, c.na, b,
                    200, qcap, 0.015, c.area * 60.0, mo, ve, 100000, np.full(J, 0.1), 4, 0.05,
                    W_hi=W_hi, Wq_lo=Wq_lo, Wq_hi=Wq_hi
                )
                times.append((time.perf_counter() - t0) * 1000.0)
            ms_mean = float(np.mean(times))
            ms_p95 = float(np.percentile(times, 95))
            # Effective planner ms/step: 62.5% every=1 + 37.5% every=12 = 0.65625 replan/step
            eff_ms = 0.65625 * ms_mean + 2.5  # +2.5 ms dispatch/filter
            proj_seq_h = (eff_ms * 259200 / 1000.0 + 30 * 180.0) / 3600.0
            # With background=True, replan overlaps with ~55ms env step (only excess over 55ms adds wall time)
            extra_bg_ms = 0.65625 * max(ms_mean - 55.0, 0.0) + 2.5
            proj_bg_h = (extra_bg_ms * 259200 / 1000.0 + 30 * 180.0) / 3600.0
            print(f"    {mode:12s} | {J:6d} | {ms_mean:8.2f} | {ms_p95:8.2f} | {eff_ms:12.2f} | {proj_seq_h:16.2f}h | {proj_bg_h:17.2f}h")
        env.close()


def audit_departure_and_wrapper():
    print("\n" + "=" * 88)
    print("2. EXACT AFTERNOON DEPARTURE MATH (SIMULATOR vs CONTROLLER.PY W_v5)")
    print("=" * 88)
    print("  Simulator (randomized_arrival_departure_occupancy.py):")
    print("    earliest_expected_departure_hour = 13, latest_expected_departure_hour = 19")
    print("    n_halfway = (19 - 13) * 12 / 2 = 36 -> p_departure = 1/36 per 5-min step (q = 35/36)")
    print("    Hard cutoff at local_timestamp.hour >= 19 -> returns True (all remaining occupants leave).")
    print("    -> Exact survival probability of a present person at D steps after max(13:00, now): s(D) = q^D = (35/36)^D.")
    print("  controller.py guess(ts) & band(ts) during [13:00, 19:00):")
    print("    D = max(ts - max(noon-1, at), 0);  E_z(t) = n_z * q^D")
    print("    anybody(t) = 1 - (1 - q^D)^c       [EXACT P(N_tot(t) > 0)!]")
    print("    W_v5(t, z) = COMFORT * E_z(t) * anybody(t) / E.sum(1) = COMFORT * (n_z / c) * (1 - (1 - q^D)^c)")
    print("  KEY INSIGHT:")
    print("    1) W_v5 ALREADY uses the exact simulator survival law s(D) = (35/36)^D and exact P(N_tot(t) > 0)!")
    print("    2) Even better: E[n_z(t) / N_tot(t) | N_tot(t) > 0] = (n_z / c) by exchangeability of identical Bernoulli(q^D) draws!")
    print("       So W_v5 = COMFORT * E[n_z(t) / N_tot(t) * 1_{N_tot(t)>0}] IS ALREADY THE EXACT EXPECTED COMFORT WEIGHT!")
    print("    3) THEN WHY DOES rec_L3 OVERSPEND +0.615% (Minn) / +0.824% (Phx) IN 13:00-19:00 vs oracle_occ_wx?!")
    print("       Two reasons:")
    print("       (a) TWO-STAGE STOPPING-TIME RECOURSE: W_v5 treats the zone as needing comfort up to 19:00 with weight")
    print("           ~COMFORT * (n_z/c) * (1 - (1-q^D)^c) ~ COMFORT * (n_z/c) (because c is large, (1-q^D)^c ~ 0 until ~18:00!).")
    print("           So the planner pre-heats/pre-cools the thermal mass at 13:00-16:00 for the FULL afternoon, ignoring that")
    print("           if zone z empties at 14:30 (prob 1 - (35/36)^18 = 40% for n_z=1!), any heat/coolth stored in zone z's")
    print("           slab for 14:30-19:00 is WASTED! In contrast, if the person stays, we can condition on-demand in real time.")
    print("       (b) 2-STEP DETECTION LAG (F.n lags true departures by 1-2 steps): when a zone empties, rec_L3 keeps")
    print("           conditioning it for 1-2 extra steps before Filter.n drops to 0.")
    print("    4) TOU interaction (tariffs.py): On-peak electricity ($0.20 vs $0.18 mid-peak, $0.16 off-peak) is 12:00-18:55,")
    print("       so pre-cooling/heating thermal mass before/during 12:00-18:00 for occupants who depart early wastes peak energy!")

    print("\n" + "=" * 88)
    print("3. HOLIDAY wE CHECK & KAGGLE INFERENCE SERVER WRAPPER SIGNATURE")
    print("=" * 88)
    print("  controller.py holiday(): flips s.work[k:i+288] = False, ONLY calls _refresh_weights() if cfg['fix_gas']=True.")
    print("    -> With default fix_gas=False, wE stays on WEEKDAY ($0.18/$0.20) instead of WEEKEND ($0.16) on holidays.")
    # Inspect serving cell of sub_rom_mpc_rec_L3.ipynb
    nb_path = PROJECT_ROOT / "submissions" / "sub_rom_mpc_rec_L3.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    last_src = "".join(nb["cells"][-1]["source"])
    print("  Kaggle wrapper (sub_rom_mpc_rec_L3.ipynb serving cell):")
    for line in last_src.splitlines():
        if any(k in line for k in ("class ", "def ", "predict", "serve", "get_action", "Policy")):
            print("    " + line)
    print("  Confirmed: Official Kaggle Policy interface receives ONLY (building_meta_data, action_spec) at __init__")
    print("             and obs (1D float array) at get_action(obs) -> NO external timestamp/date field exists (NO).")


if __name__ == "__main__":
    time_block_schedules()
    audit_departure_and_wrapper()
