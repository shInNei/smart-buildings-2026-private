#!/usr/bin/env python3
"""Phase 5 Step 1 — Read-only cross-scenario repetition audit on holdout_gen."""

from __future__ import annotations

import hashlib
import os
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from smart_buildings import evaluate

HOLDOUT_DIR = ROOT / "smart_buildings" / "eval_splits" / "holdout_gen"

MAT_PATTERNS = [
    ("exterior_cv_conductivity", r"exterior_cv_conductivity\s*=\s*([0-9.eE+-]+)"),
    ("exterior_cv_density", r"exterior_cv_density\s*=\s*([0-9.eE+-]+)"),
    ("interior_wall_cv_conductivity", r"interior_wall_cv_conductivity\s*=\s*([0-9.eE+-]+)"),
    ("interior_wall_cv_density", r"interior_wall_cv_density\s*=\s*([0-9.eE+-]+)"),
    ("interior_mass_cv_density", r"interior_mass_cv_density\s*=\s*([0-9.eE+-]+)"),
    ("interior_mass_cv_conductivity", r"interior_mass_cv_conductivity\s*=\s*([0-9.eE+-]+)"),
    ("convection_coefficient", r"convection_coefficient\s*=\s*([0-9.eE+-]+)"),
    ("occupants_per_zone", r"occupants_per_zone\s*=\s*([0-9.eE+-]+)"),
    ("max_occupants", r"max_occupants\s*=\s*([0-9.eE+-]+)"),
    ("seed", r"seed\s*=\s*([0-9]+)"),
]


def parse_gin_fields(txt: str) -> dict[str, str]:
    out = {}
    m_ts = re.search(r"start_timestamp\s*=\s*['\"]([^'\"]+)['\"]", txt)
    out["start_timestamp"] = m_ts.group(1) if m_ts else "?"
    for name, pat in MAT_PATTERNS:
        hits = re.findall(pat, txt)
        if hits:
            out[name] = hits[0] if len(set(hits)) == 1 else str(hits)
    # Also capture any *conductivity*, *density*, *capacity*, *convection* lines
    for m in re.finditer(r"([A-Za-z0-9_.]*(?:conduct|densit|heat_capac|convect|occupan)[A-Za-z0-9_]*)\s*=\s*([^\n#]+)", txt):
        k, v = m.group(1).strip(), m.group(2).strip()
        if k not in out:
            out[k] = v
    return out


def extract_7d_workday_occupancy(env) -> tuple[list[np.ndarray], list[str]]:
    """Query occupancy chronologically for 7 days (2016 steps) without mutating twice."""
    occ = env.building._occupancy
    zones = [z.zone_id for z in env.building.zones]
    t0 = env.building.current_timestamp
    dt = pd.Timedelta(minutes=5)
    # Collect per-day 288-step total N_t vectors
    # Align to calendar days starting from midnight of t0's day
    day0_mid = pd.Timestamp(year=t0.year, month=t0.month, day=t0.day, tz=t0.tz)
    first_step = int(round((t0 - day0_mid).total_seconds() / 300.0))
    n_steps = 2016
    nt = np.zeros(n_steps, dtype=np.int32)
    for k in range(n_steps):
        ts = t0 + k * dt
        te = ts + dt
        tot = 0.0
        for z in zones:
            tot += occ.average_zone_occupancy(z, ts, te)
        nt[k] = int(round(tot))

    # Bucket into calendar days (only full/observed days with max N_t > 0)
    total_days = (first_step + n_steps + 287) // 288
    full = np.full((total_days, 288), -1, dtype=np.int32)
    idx = np.arange(n_steps) + first_step
    full[idx // 288, idx % 288] = nt

    workdays = []
    labels = []
    for d in range(total_days):
        row = full[d]
        if row.max() > 0:
            day_date = (day0_mid + pd.Timedelta(days=d)).strftime("%Y-%m-%d (%a)")
            workdays.append(row)
            labels.append(day_date)
    return workdays, labels


def main() -> None:
    groups: dict[str, list[dict]] = defaultdict(list)
    gins = sorted(HOLDOUT_DIR.glob("*/*/config.gin"))
    print(f"Scanning {len(gins)} holdout_gen scenarios...\n")

    for gp in gins:
        sc = f"{gp.parents[1].name}/{gp.parent.name}"
        txt = gp.read_text(encoding="utf-8")
        fields = parse_gin_fields(txt)
        env = evaluate.load_hybrid_environment(gp)
        env.reset()
        meta = evaluate.create_building_meta_data(env, gp.parent)
        key = hashlib.md5(
            np.asarray(meta["floor_plan"]).tobytes() + np.asarray(meta["zone_map"]).tobytes()
        ).hexdigest()

        # Also read live simulator material values directly from env.building.simulator.building
        b = env.building.simulator.building
        live_mats = {}
        for attr in (
            "exterior_cv_conductivity",
            "exterior_cv_density",
            "exterior_cv_heat_capacity",
            "interior_wall_cv_conductivity",
            "interior_wall_cv_density",
            "interior_wall_cv_heat_capacity",
            "interior_mass_cv_conductivity",
            "interior_mass_cv_density",
            "interior_mass_cv_heat_capacity",
            "_inside_air_conductivity",
            "_inside_wall_conductivity",
            "_outside_wall_conductivity",
            "_inside_air_heat_capacity",
            "_inside_wall_heat_capacity",
            "_outside_wall_heat_capacity",
            "inside_air_properties",
            "inside_wall_properties",
            "outside_wall_properties",
        ):
            if hasattr(b, attr):
                val = getattr(b, attr)
                live_mats[attr] = repr(val)
        # Also read actual convection_coefficient at t0
        wc = env.building.simulator._weather_controller
        live_mats["conv_h_t0"] = round(float(wc.get_air_convection_coefficient(env.building.current_timestamp)), 6)
        # Also read occupancy object attributes
        occ = env.building._occupancy
        occ_info = {k: getattr(occ, k) for k in dir(occ) if not k.startswith("__") and not callable(getattr(occ, k)) and any(w in k.lower() for w in ("occ", "seed", "prob", "max", "per", "zone"))}

        workdays, day_labels = extract_7d_workday_occupancy(env)
        ts = pd.Timestamp(fields["start_timestamp"])
        groups[key].append(
            {
                "scenario": sc,
                "start_timestamp": fields["start_timestamp"],
                "dow": ts.day_name()[:3],
                "hour": ts.hour + ts.minute / 60.0,
                "fields": fields,
                "live_mats": live_mats,
                "occ_info": {k: repr(v)[:60] for k, v in occ_info.items()},
                "workdays": workdays,
                "day_labels": day_labels,
                "n_zones": len(meta["zone_temp_indices"]),
            }
        )

    print(f"Found {len(groups)} unique md5(floor_plan + zone_map) building keys across {len(gins)} scenarios:\n")
    for key, items in groups.items():
        bname = items[0]["scenario"].split("/")[0]
        print(f"=== Group {bname} | md5={key[:12]}... | n_scenarios={len(items)} | n_zones={items[0]['n_zones']} ===")
        for it in items:
            print(
                f"  {it['scenario']:<36} start={it['start_timestamp']} ({it['dow']}, h={it['hour']:.1f}) "
                f"workdays_7d={len(it['workdays'])} {it['day_labels']}"
            )
            print(f"    occ_info: {it['occ_info']}")
        if len(items) < 2:
            print()
            continue

        # Compare material parameters across scenarios in group
        all_mat_keys = sorted(set().union(*(it["live_mats"].keys() for it in items)))
        diffs = []
        for mk in all_mat_keys:
            vals = [it["live_mats"].get(mk) for it in items]
            if len(set(vals)) > 1:
                diffs.append((mk, vals))
        gin_mat_keys = sorted(
            k for k in set().union(*(it["fields"].keys() for it in items))
            if k != "start_timestamp" and any(w in k.lower() for w in ("conduct", "densit", "capac", "convect", "occupan", "seed"))
        )
        gin_diffs = []
        for gk in gin_mat_keys:
            vals = [it["fields"].get(gk) for it in items]
            if len(set(vals)) > 1:
                gin_diffs.append((gk, vals))

        print(f"  Live material attrs checked ({len(all_mat_keys)}): {'ALL IDENTICAL' if not diffs else f'{len(diffs)} DIFFER'}")
        for mk, vals in diffs:
            print(f"    DIFF {mk}: {vals}")
        print(f"  Gin material/occ params checked ({len(gin_mat_keys)}): {'ALL IDENTICAL' if not gin_diffs else f'{len(gin_diffs)} DIFFER'}")
        for gk, vals in gin_diffs:
            print(f"    DIFF {gk}: {vals}")

        # Compare working-day N_t alignment across pairs in group
        ref = items[0]
        for other in items[1:]:
            nd = min(len(ref["workdays"]), len(other["workdays"]))
            total_valid = 0
            total_match = 0
            first_mm = None
            for d in range(nd):
                r_row = ref["workdays"][d]
                o_row = other["workdays"][d]
                valid = (r_row >= 0) & (o_row >= 0)
                if not valid.any():
                    continue
                eq = r_row[valid] == o_row[valid]
                total_valid += int(valid.sum())
                total_match += int(eq.sum())
                if first_mm is None and not eq.all():
                    bad_q = int(np.where(valid & (r_row != o_row))[0][0])
                    first_mm = (d, bad_q, int(r_row[bad_q]), int(o_row[bad_q]))
            pct = (total_match / max(total_valid, 1)) * 100.0
            print(
                f"  Workday N_t match ({ref['scenario']} vs {other['scenario']}, {nd} workdays): "
                f"{total_match}/{total_valid} ({pct:.2f}%)"
                + (f" | first mismatch: workday={first_mm[0]}, q={first_mm[1]} (hr={first_mm[1]/12:.2f}), ref={first_mm[2]} vs other={first_mm[3]}" if first_mm else " | 100% IDENTICAL!")
            )
        print()


if __name__ == "__main__":
    main()
