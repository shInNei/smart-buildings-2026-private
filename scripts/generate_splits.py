#!/usr/bin/env python3
"""Generate unseen local validation splits without touching train30.

Creates:
  - smart_buildings/eval_splits/holdout_gen/  (12 scenarios: dev / ablation)
  - smart_buildings/eval_splits/stress_gen/   ( 6 scenarios: harder/larger/cold, never tuned on)

Uses the official competition generators (`run_floor_generator.build_config`,
`materials.draw_materials`, `check_zone_floor_areas`, `load_scenario_from_parts`,
`generate_scenario_from_config`), shrinking `holdout_gen` footprints to match
the shipped `train30` zone-count distribution (30-85 zones), and including the
unused 6th weather station (`minneapolis`) plus shifted 2023 start windows that
do not match any shipped `smart_buildings/weather/*.yaml` preset.
"""

from __future__ import annotations

import hashlib
import random
import sys
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from smart_buildings import run_floor_generator
from smart_buildings.smart_control.utils.materials import (
    draw_materials,
    envelope_capacity,
    facade_u,
)
from smart_buildings.smart_control.utils.scenario_generator import (
    CONTROL_VOLUME_CM,
    _check_generated_zone_areas,
    _create_floor_plan_generator,
    generate_scenario_from_config,
    load_scenario_from_parts,
    scenario_config_from_dict,
)
import numpy as np

SPLITS_ROOT = PROJECT_ROOT / "smart_buildings" / "eval_splits"
WEATHER_DIR = PROJECT_ROOT / "smart_buildings" / "weather"


def station_convection_coeffs() -> dict[str, float]:
    out: dict[str, float] = {}
    for st in ("atlanta", "denver", "fairbanks", "minneapolis", "phoenix", "singapore"):
        raw = yaml.safe_load((WEATHER_DIR / f"{st}_1.yaml").read_text())
        out[st] = float(raw["convection_coefficient"])
    return out


def sample_valid_buildings(
    prefix: str,
    candidate_seeds: list[int],
    n_needed: int,
    width_range: tuple[int, int],
    height_range: tuple[int, int],
    zone_range: tuple[int, int],
    out_dir: Path,
    override_materials: list[dict[str, float]] | None = None,
) -> list[dict[str, Any]]:
    """Sample `n_needed` valid buildings using official generators + shrunk footprints."""
    out_dir.mkdir(parents=True, exist_ok=True)

    # First collect valid geometry seeds (material-independent)
    valid_cfgs: list[tuple[int, dict[str, Any], int]] = []
    for seed in candidate_seeds:
        if len(valid_cfgs) >= n_needed:
            break
        name = f"{prefix}_{seed:04d}"
        cfg = run_floor_generator.build_config(seed, name, "composite", materials=None)
        rng = random.Random(seed * 9973 + 17)
        # Shrink width/height into target range while keeping realistic aspect ratio
        cfg["floor_plan"]["width"] = rng.randint(width_range[0], width_range[1])
        cfg["floor_plan"]["height"] = rng.randint(height_range[0], height_range[1])
        sc = scenario_config_from_dict(cfg)
        random.seed(sc.seed)
        np.random.seed(sc.seed)
        gen = _create_floor_plan_generator(sc.floor_plan)
        gen.generate()
        try:
            _check_generated_zone_areas(gen, CONTROL_VOLUME_CM, sc.seed)
        except ValueError:
            continue
        labels, room_info = gen.get_room_labels()
        num_rooms = (
            len(room_info)
            if isinstance(room_info, (list, tuple, set, dict))
            else int(room_info)
        )
        if not (zone_range[0] <= num_rooms <= zone_range[1]):
            continue
        valid_cfgs.append((seed, cfg, num_rooms))

    if len(valid_cfgs) < n_needed:
        raise RuntimeError(
            f"Only found {len(valid_cfgs)}/{n_needed} valid buildings for {prefix}"
        )

    seeds_used = [s for s, _, _ in valid_cfgs]
    if override_materials is not None:
        mats_list = override_materials
    else:
        digest = hashlib.sha256(repr(seeds_used).encode()).digest()
        mats_list = draw_materials(
            random.Random(int.from_bytes(digest[:8], "big")), len(valid_cfgs)
        )

    saved: list[dict[str, Any]] = []
    for (seed, cfg, num_rooms), mats in zip(valid_cfgs, mats_list):
        cfg["materials"] = mats
        yaml_path = out_dir / f"{cfg['name']}.yaml"
        with open(yaml_path, "w") as f:
            yaml.dump(cfg, f, default_flow_style=False, sort_keys=False)
        saved.append(
            {
                "name": cfg["name"],
                "seed": seed,
                "yaml_path": yaml_path,
                "width": cfg["floor_plan"]["width"],
                "height": cfg["floor_plan"]["height"],
                "num_floors": cfg["floor_plan"]["num_floors"],
                "num_rooms": num_rooms,
                "facade_u": round(facade_u(mats), 3),
                "env_cap_MJ": round(envelope_capacity(mats) / 1e6, 3),
            }
        )
    return saved


def write_weather_yaml(
    name: str,
    station: str,
    start_timestamp: str,
    conv_coeffs: dict[str, float],
    out_dir: Path,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}.yaml"
    payload = {
        "name": name,
        "weather_csv": f"csv/{station}.csv",
        "convection_coefficient": conv_coeffs[station],
        "start_timestamp": start_timestamp,
    }
    with open(path, "w") as f:
        yaml.dump(payload, f, default_flow_style=False, sort_keys=False)
    return path


def normalize_gin_paths(gin_path: Path) -> None:
    """Replace Windows backslashes in path literals inside config.gin with POSIX '/'."""
    txt = gin_path.read_text(encoding="utf-8")
    fixed_lines = []
    for line in txt.splitlines(keepends=True):
        if any(
            k in line
            for k in (
                "filepath",
                "csv_path",
                "weather_csv",
                "metrics_path",
                "floor_plan.npy",
                "zone_map.npy",
                ".csv",
            )
        ):
            line = line.replace("\\", "/")
        fixed_lines.append(line)
    gin_path.write_text("".join(fixed_lines), encoding="utf-8")


def main() -> int:
    conv_coeffs = station_convection_coeffs()
    custom_weather_dir = SPLITS_ROOT / "weather_custom"

    # ------------------------------------------------------------------
    # 1. holdout_gen: 4 unseen buildings (30-82 zones, matching train30)
    #    x 3 shifted weather windows each = 12 scenarios across all 6 stations
    # ------------------------------------------------------------------
    holdout_bldgs = sample_valid_buildings(
        prefix="building_holdout",
        candidate_seeds=list(range(700, 760)),
        n_needed=4,
        width_range=(320, 420),
        height_range=(190, 285),
        zone_range=(30, 82),
        out_dir=SPLITS_ROOT / "buildings_holdout",
    )

    # Shifted 2023 start windows (none match shipped *_1..8.yaml dates)
    holdout_weathers = [
        # (weather_name, station, start_timestamp)
        ("fairbanks_h1", "fairbanks", "2023-01-19 06:00"),
        ("minneapolis_h1", "minneapolis", "2023-02-01 06:00"),
        ("phoenix_h1", "phoenix", "2023-06-22 06:00"),
        ("denver_h1", "denver", "2023-03-18 06:00"),
        ("atlanta_h1", "atlanta", "2023-05-05 06:00"),
        ("singapore_h1", "singapore", "2023-05-18 06:00"),
        ("minneapolis_h2", "minneapolis", "2023-10-10 06:00"),
        ("phoenix_h2", "phoenix", "2023-08-08 06:00"),
        ("fairbanks_h2", "fairbanks", "2023-09-28 06:00"),
        ("denver_h2", "denver", "2023-11-18 06:00"),
        ("atlanta_h2", "atlanta", "2023-07-26 06:00"),
        ("singapore_h2", "singapore", "2023-09-21 06:00"),
    ]

    holdout_dir = SPLITS_ROOT / "holdout_gen"
    print("=== Generating holdout_gen (12 scenarios) ===")
    holdout_manifest: list[dict[str, Any]] = []
    for idx, (w_name, station, ts) in enumerate(holdout_weathers):
        b = holdout_bldgs[idx % len(holdout_bldgs)]
        w_path = write_weather_yaml(w_name, station, ts, conv_coeffs, custom_weather_dir)
        sc_cfg = load_scenario_from_parts(
            str(b["yaml_path"]), str(w_path), output_base_dir=str(holdout_dir)
        )
        res = generate_scenario_from_config(sc_cfg)
        normalize_gin_paths(Path(res["gin_config_path"]))
        entry = {
            "building": b["name"],
            "weather": w_name,
            "station": station,
            "start_timestamp": ts,
            "zones": res["num_rooms"],
            "ahus": res["num_ahus"],
            "floors": b["num_floors"],
            "facade_u": b["facade_u"],
            "env_cap_MJ": b["env_cap_MJ"],
        }
        holdout_manifest.append(entry)
        print(
            f"  [holdout_gen] {b['name']} / {w_name:<15} ({ts}) -> "
            f"zones={res['num_rooms']:>3}, ahus={res['num_ahus']:>2}, "
            f"floors={b['num_floors']}, U={b['facade_u']:.2f}, C={b['env_cap_MJ']:.2f}MJ"
        )

    # ------------------------------------------------------------------
    # 2. stress_gen: 3 harder/larger unseen buildings (65-115 zones)
    #    x 2 extreme/cold weather windows each = 6 scenarios (NEVER tuned on)
    # ------------------------------------------------------------------
    stress_bldgs = sample_valid_buildings(
        prefix="building_stress",
        candidate_seeds=list(range(900, 960)),
        n_needed=3,
        width_range=(430, 540),
        height_range=(280, 360),
        zone_range=(65, 115),
        out_dir=SPLITS_ROOT / "buildings_stress",
    )

    stress_weathers = [
        ("fairbanks_s1", "fairbanks", "2023-01-25 06:00"),     # Deep Arctic winter
        ("minneapolis_s1", "minneapolis", "2023-01-22 06:00"), # Polar vortex cold
        ("denver_s1", "denver", "2023-01-27 06:00"),           # High-swing cold snap
        ("fairbanks_s2", "fairbanks", "2023-11-15 06:00"),     # Early winter deep freeze
        ("minneapolis_s2", "minneapolis", "2023-11-25 06:00"), # Late-autumn/winter freeze
        ("phoenix_s1", "phoenix", "2023-07-05 06:00"),         # Peak desert heat wave
    ]

    stress_dir = SPLITS_ROOT / "stress_gen"
    print("\n=== Generating stress_gen (6 scenarios) ===")
    stress_manifest: list[dict[str, Any]] = []
    for idx, (w_name, station, ts) in enumerate(stress_weathers):
        b = stress_bldgs[idx % len(stress_bldgs)]
        w_path = write_weather_yaml(w_name, station, ts, conv_coeffs, custom_weather_dir)
        sc_cfg = load_scenario_from_parts(
            str(b["yaml_path"]), str(w_path), output_base_dir=str(stress_dir)
        )
        res = generate_scenario_from_config(sc_cfg)
        normalize_gin_paths(Path(res["gin_config_path"]))
        entry = {
            "building": b["name"],
            "weather": w_name,
            "station": station,
            "start_timestamp": ts,
            "zones": res["num_rooms"],
            "ahus": res["num_ahus"],
            "floors": b["num_floors"],
            "facade_u": b["facade_u"],
            "env_cap_MJ": b["env_cap_MJ"],
        }
        stress_manifest.append(entry)
        print(
            f"  [stress_gen]  {b['name']} / {w_name:<15} ({ts}) -> "
            f"zones={res['num_rooms']:>3}, ahus={res['num_ahus']:>2}, "
            f"floors={b['num_floors']}, U={b['facade_u']:.2f}, C={b['env_cap_MJ']:.2f}MJ"
        )

    manifest_path = SPLITS_ROOT / "splits_manifest.yaml"
    with open(manifest_path, "w") as f:
        yaml.dump(
            {
                "holdout_gen": holdout_manifest,
                "stress_gen": stress_manifest,
            },
            f,
            default_flow_style=False,
            sort_keys=False,
        )
    print(f"\nWrote manifest to {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
