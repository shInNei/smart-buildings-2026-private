#!/usr/bin/env python3
"""Phase 24 Step 1: Solver Probe, sbsim Exact Interface Audit, and 3-Day/Day-2 Anchors."""
from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
_NUMBA_CACHE = PROJECT_ROOT / ".cache" / "numba"
_NUMBA_CACHE.mkdir(parents=True, exist_ok=True)
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("NUMBA_CACHE_DIR", str(_NUMBA_CACHE))

import importlib
import json
import sys
import numpy as np

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from smart_buildings import evaluate


def probe_solvers():
    print("=" * 84)
    print("1. INSTALLED SOLVERS")
    print("=" * 84)
    for mod_name in ("scipy", "highspy", "cvxpy", "ortools", "pulp", "torch", "jax", "casadi"):
        try:
            m = importlib.import_module(mod_name)
            ver = getattr(m, "__version__", "installed")
            extra = ""
            if mod_name == "scipy":
                from scipy.optimize import milp
                extra = " (scipy.optimize.milp HiGHS available)"
            print(f"  {mod_name:12s}: {ver}{extra}")
        except Exception as e:
            print(f"  {mod_name:12s}: NOT installed ({type(e).__name__})")


def probe_sbsim():
    print("\n" + "=" * 84)
    print("2. SBSIM EXACT INTERFACES & FDM SPARSE STRUCTURE")
    print("=" * 84)
    for sc_id in ("building_holdout_0704/minneapolis_h1", "building_holdout_0710/phoenix_h2"):
        sc_dir = PROJECT_ROOT / "smart_buildings" / "eval_splits" / "holdout_gen" / sc_id
        env = evaluate.load_hybrid_environment(sc_dir / "config.gin")
        env.metrics_path = None
        env._occupancy_normalization_constant = 125.0
        obs, _ = env.reset()
        md = evaluate.create_building_meta_data(env, sc_dir)
        aspec = env.action_spec()
        sim = env.building.simulator
        slv = sim._solver
        bld = sim.building
        hvac = sim._hvac
        hws = hvac._hot_water_system
        blr = getattr(hws, "_heat_source", getattr(hws, "_boiler", None))
        pmp = getattr(hws, "_pump", None)
        ahus = list(hvac.air_handlers.values()) if hasattr(hvac, "air_handlers") else [hvac.air_handler]

        print(f"\n  Scenario: {sc_id}")
        print(f"    action_spec: cont={aspec['continuous_action'].shape} [{aspec['continuous_action'].low[0]}, {aspec['continuous_action'].high[0]}], "
              f"disc={aspec['discrete_action'].shape}")
        print(f"    nz={len(md['zone_action_indices'])}, na={len(md['ahu_zone_assignments'])}, "
              f"nc={md['n_continuous_action']}, nd={md['n_discrete_action']}")
        print(f"    FDM grid shape={bld.temp.shape}, N_cv={bld.temp.size}, active_interior={(bld.floor_plan==0).sum()}")
        print(f"    Solver attrs: {[k for k in vars(slv).keys() if not k.startswith('__')]}")
        if hasattr(slv, "_A"):
            print(f"    slv._A: shape={slv._A.shape}, nnz={slv._A.nnz}")
        for attr in ("_system_matrix", "_matrix", "_factor", "_inv_dt_c", "_L", "_C", "_M", "_K", "_ambient_coeff", "_air_applied", "_air_sensed"):
            if hasattr(slv, attr):
                v = getattr(slv, attr)
                sh = getattr(v, "shape", type(v).__name__)
                nnz = f" nnz={v.nnz}" if hasattr(v, "nnz") else ""
                print(f"    slv.{attr}: {sh}{nnz}")
        a0 = ahus[0]
        if hasattr(a0, "_air_handlers"):
            a0 = list(a0._air_handlers.values())[0]
        print(f"    AHU[0]: type={type(a0).__name__}, max_flow={getattr(a0, '_max_air_flow_rate', None)}, "
              f"min_P={getattr(a0, '_min_supply_air_static_pressure', None)}, "
              f"fan_eff={getattr(a0, '_fan_efficiency', None)}, "
              f"max_rec={getattr(a0, '_max_recirculation', None)}, COP={getattr(a0, '_cooling_cop', None)}")
        if blr is not None:
            print(f"    Boiler: V_tank={getattr(blr, '_water_capacity', None)} m3, heat_rate={getattr(blr, '_heating_rate', None)} K/min, "
                  f"energy_balance={getattr(blr, 'energy_balance', None)}")
        if pmp is not None:
            print(f"    Pump: attrs={[k for k in vars(pmp).keys() if not k.startswith('__')][:10]}")
        env.close()


def print_anchors():
    print("\n" + "=" * 84)
    print("3. EXACT DAY-2 & DAYS 1-3 ANCHORS (FROM results/phase22_oracle_decomp.json)")
    print("=" * 84)
    p22 = json.loads((PROJECT_ROOT / "results" / "phase22_oracle_decomp.json").read_text(encoding="utf-8"))
    for sc in ("building_holdout_0704/minneapolis_h1", "building_holdout_0710/phoenix_h2"):
        print(f"\n  {sc}:")
        for mode in ("rec_L3", "oracle_occ_wx"):
            r = p22[f"{sc}__{mode}"]
            # days["i"]["tot"] is sum(tot_arr[m]) / 2016; 1 day has 288 steps -> day_mean = tot * 7
            d1 = r["days"]["1"]
            d1_tot, d1_c, d1_eg = d1["tot"] * 7.0, d1["C"] * 7.0, d1["EG"] * 7.0
            d012_tot = sum(r["days"][str(i)]["tot"] for i in range(3)) * 7.0 / 3.0
            d012_c = sum(r["days"][str(i)]["C"] for i in range(3)) * 7.0 / 3.0
            d012_eg = sum(r["days"][str(i)]["EG"] for i in range(3)) * 7.0 / 3.0
            print(f"    {mode:14s} | Day2 (288..575): tot={d1_tot:.6f} (C={d1_c:.5f}, E+G={d1_eg:.5f}) "
                  f"| Days1-3 (0..863): tot={d012_tot:.6f} (C={d012_c:.5f}, E+G={d012_eg:.5f}) "
                  f"| 7d={r['score']:.6f} PL={r['ahu_partload_pct']:.1f}%")


if __name__ == "__main__":
    probe_solvers()
    probe_sbsim()
    print_anchors()
