#!/usr/bin/env python3
"""Compare two harness JSON result files (and optionally merge sharded JSONs).

Usage:
    # Paired comparison (baseline vs candidate; negative delta = improvement)
    python scripts/compare.py results/holdout_v1_base.json results/holdout_v1_analytic.json

    # Filter if a JSON holds multiple policies
    python scripts/compare.py a.json b.json --policy-a v1_base --policy-b v1_analytic

    # Merge sharded harness JSONs into one file
    python scripts/compare.py --merge shard0.json shard1.json shard2.json -o merged.json
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

COLD_STATIONS = ("fairbanks", "minneapolis", "denver")
WARM_STATIONS = ("phoenix", "singapore", "atlanta")


def _station_of(scenario_key: str) -> str:
    weather = scenario_key.split("/", 1)[-1]
    return weather.split("_", 1)[0].lower()


def _load_policy_rows(path: Path, policy_filter: str | None = None) -> tuple[str, dict[str, dict[str, Any]]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    rows = data.get("results", [])
    policies = sorted({r["policy"] for r in rows})
    if policy_filter is not None:
        pol = policy_filter
    elif len(policies) == 1:
        pol = policies[0]
    else:
        raise ValueError(
            f"{path} contains multiple policies {policies}; specify --policy-a / --policy-b."
        )
    by_scen = {r["scenario"]: r for r in rows if r["policy"] == pol}
    return pol, by_scen


def merge_jsons(paths: list[Path], out_path: Path) -> None:
    merged_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    meta_first: dict[str, Any] = {}
    total_wall = 0.0
    for idx, p in enumerate(paths):
        d = json.loads(p.read_text(encoding="utf-8"))
        if idx == 0:
            meta_first = {k: v for k, v in d.items() if k not in ("results", "baseline_returns", "shard", "wall_clock_total_s")}
        total_wall += float(d.get("wall_clock_total_s", 0.0))
        for r in d.get("results", []):
            merged_by_key[(r["scenario"], r["policy"])] = r

    results = [merged_by_key[k] for k in sorted(merged_by_key)]
    baseline_returns: dict[str, dict[str, float]] = defaultdict(dict)
    for r in results:
        baseline_returns[r["scenario"]][r["policy"]] = r["total_reward"]

    payload = {
        **meta_first,
        "shard": f"merged({len(paths)})",
        "wall_clock_total_s": total_wall,
        "results": results,
        "baseline_returns": dict(baseline_returns),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Merged {len(paths)} file(s) -> {len(results)} row(s) written to {out_path}")


def compare_files(
    path_a: Path,
    path_b: Path,
    policy_a: str | None = None,
    policy_b: str | None = None,
    tie_eps: float = 1e-6,
) -> int:
    pol_a, map_a = _load_policy_rows(path_a, policy_a)
    pol_b, map_b = _load_policy_rows(path_b, policy_b)

    shared = sorted(set(map_a) & set(map_b))
    only_a = sorted(set(map_a) - set(map_b))
    only_b = sorted(set(map_b) - set(map_a))
    if not shared:
        print(f"ERROR: No shared scenarios between {path_a} ({pol_a}) and {path_b} ({pol_b}).")
        return 1
    if only_a or only_b:
        print(f"WARNING: Scenario mismatch: only in A={len(only_a)}, only in B={len(only_b)}. Comparing {len(shared)} shared.")

    print(f"\n{'=' * 96}")
    print(f"PAIRED COMPARISON:  A = {pol_a} ({path_a.name})   vs   B = {pol_b} ({path_b.name})")
    print(f"Shared scenarios: {len(shared)}   (negative delta = B improves over A, lower score is better)")
    print(f"{'=' * 96}")

    rows = []
    for sc in shared:
        ra, rb = map_a[sc], map_b[sc]
        sa, sb = float(ra["score"]), float(rb["score"])
        delta = sb - sa
        pct = 100.0 * delta / max(sa, 1e-12)
        rows.append(
            {
                "scenario": sc,
                "station": _station_of(sc),
                "sa": sa,
                "sb": sb,
                "delta": delta,
                "pct": pct,
                "ca": float(ra["comfort_loss"]),
                "cb": float(rb["comfort_loss"]),
                "ea": float(ra["energy_loss"]),
                "eb": float(rb["energy_loss"]),
                "ga": float(ra["carbon_loss"]),
                "gb": float(rb["carbon_loss"]),
                "pms_a": float(ra["policy_ms_per_step"]),
                "pms_b": float(rb["policy_ms_per_step"]),
            }
        )

    hdr = (
        f"{'scenario':<36} {'A_score':>8} {'B_score':>8} {'delta':>9} {'%chg':>8} "
        f"{'dComf':>8} {'dEner':>8} {'dCarb':>8}"
    )
    print("\n" + hdr)
    print("-" * len(hdr))
    for r in sorted(rows, key=lambda x: x["delta"]):
        print(
            f"{r['scenario']:<36} {r['sa']:>8.5f} {r['sb']:>8.5f} {r['delta']:>+9.5f} "
            f"{r['pct']:>+7.1f}% {r['cb'] - r['ca']:>+8.5f} "
            f"{r['eb'] - r['ea']:>+8.5f} {r['gb'] - r['ga']:>+8.5f}"
        )

    def _agg(subset: list[dict[str, Any]], label: str) -> None:
        if not subset:
            return
        ma = float(np.mean([x["sa"] for x in subset]))
        mb = float(np.mean([x["sb"] for x in subset]))
        dm = mb - ma
        pct = 100.0 * dm / max(ma, 1e-12)
        wins = sum(1 for x in subset if x["delta"] < -tie_eps)
        losses = sum(1 for x in subset if x["delta"] > tie_eps)
        ties = len(subset) - wins - losses
        dc = float(np.mean([x["cb"] - x["ca"] for x in subset]))
        de = float(np.mean([x["eb"] - x["ea"] for x in subset]))
        dg = float(np.mean([x["gb"] - x["ga"] for x in subset]))
        print(
            f"  {label:<16} (n={len(subset):>2}): A={ma:.5f} -> B={mb:.5f} | "
            f"delta={dm:+.5f} ({pct:+.2f}%) | W/L/T={wins}/{losses}/{ties} | "
            f"dC={dc:+.5f}, dE={de:+.5f}, dG={dg:+.5f}"
        )

    print("\n--- SUMMARY ---")
    _agg(rows, "ALL")
    cold_rows = [r for r in rows if r["station"] in COLD_STATIONS]
    warm_rows = [r for r in rows if r["station"] in WARM_STATIONS]
    _agg(cold_rows, "COLD stations")
    _agg(warm_rows, "WARM stations")

    worst_reg = max(rows, key=lambda x: x["delta"])
    best_imp = min(rows, key=lambda x: x["delta"])
    print(
        f"  Best improvement : {best_imp['scenario']} ({best_imp['sa']:.5f} -> {best_imp['sb']:.5f}, "
        f"{best_imp['delta']:+.5f} / {best_imp['pct']:+.1f}%)"
    )
    print(
        f"  Worst regression : {worst_reg['scenario']} ({worst_reg['sa']:.5f} -> {worst_reg['sb']:.5f}, "
        f"{worst_reg['delta']:+.5f} / {worst_reg['pct']:+.1f}%)"
    )

    pms_a = float(np.mean([r["pms_a"] for r in rows]))
    pms_b = float(np.mean([r["pms_b"] for r in rows]))
    print(f"  Policy latency   : A={pms_a:.3f} ms/step -> B={pms_b:.3f} ms/step ({pms_b - pms_a:+.3f} ms/step)")

    ca_m, cb_m = float(np.mean([r["ca"] for r in rows])), float(np.mean([r["cb"] for r in rows]))
    ea_m, eb_m = float(np.mean([r["ea"] for r in rows])), float(np.mean([r["eb"] for r in rows]))
    ga_m, gb_m = float(np.mean([r["ga"] for r in rows])), float(np.mean([r["gb"] for r in rows]))
    print(
        f"  Sub-term means   : Comfort {ca_m:.5f}->{cb_m:.5f} ({cb_m - ca_m:+.5f}) | "
        f"Energy {ea_m:.5f}->{eb_m:.5f} ({eb_m - ea_m:+.5f}) | "
        f"Carbon {ga_m:.5f}->{gb_m:.5f} ({gb_m - ga_m:+.5f})"
    )
    print(f"{'=' * 96}\n")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="*", type=Path, help="Two harness JSON files: baseline.json candidate.json")
    ap.add_argument("--policy-a", default=None)
    ap.add_argument("--policy-b", default=None)
    ap.add_argument("--merge", nargs="+", type=Path, default=None, help="Sharded JSON files to merge.")
    ap.add_argument("-o", "--output", type=Path, default=None, help="Output path for --merge.")
    args = ap.parse_args()

    if args.merge:
        if args.output is None:
            ap.error("--merge requires -o / --output")
        merge_jsons(args.merge, args.output)
        return 0

    if len(args.files) != 2:
        ap.error("Provide exactly two JSON files (baseline.json candidate.json), or use --merge.")
    return compare_files(args.files[0], args.files[1], args.policy_a, args.policy_b)


if __name__ == "__main__":
    raise SystemExit(main())
