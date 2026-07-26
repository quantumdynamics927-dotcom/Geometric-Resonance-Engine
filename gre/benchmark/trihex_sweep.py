"""Tri-hex Sierpinski focused benchmark.

Runs the 18-combination grid: 3 coins x 1 route x 3 levels x 2 models.
Tests whether the honeycomb macro topology breaks the golden/silver near-degeneracy
observed in s2/s3 on triangular-lattice routes.

Usage:
    python -m gre.benchmark.trihex_sweep
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

from gre.compiler.compiler import GeometryCompiler

# ── Constants ─────────────────────────────────────────────────────────────────
ROOT = Path(__file__).parent.parent.parent
OUT_DIR = ROOT / "tests" / "test_compiler_fixtures_data"
OUT_DIR.mkdir(exist_ok=True)

ROUTES = ["trihex"]
LEVELS = [2, 3, 4]
ANGLES = ["golden", "silver", "bronze"]
WALK_MODELS = ["coined", "staggered"]

WALK_STEPS = 20
INITIAL_NODE = 0


# ── Helpers ───────────────────────────────────────────────────────────────────

def _print_table(rows):
    if not rows:
        return
    widths = [max(len(str(row[i])) for row in rows) for i in range(len(rows[0]))]
    for row in rows:
        print("  ".join(str(v).ljust(w) for v, w in zip(row, widths)))


# ── Main sweep ───────────────────────────────────────────────────────────────

def run_sweep():
    compiler = GeometryCompiler()
    all_results = []

    total = len(ANGLES) * len(ROUTES) * len(LEVELS) * len(WALK_MODELS)
    print(f"Tri-hex Sierpinski benchmark — {total} combinations")
    print(f"  angles   : {ANGLES}")
    print(f"  routes   : {ROUTES}")
    print(f"  levels   : {LEVELS}")
    print(f"  models   : {WALK_MODELS}")
    print()

    count = 0
    for angle in ANGLES:
        for route in ROUTES:
            for level in LEVELS:
                for walk_model in WALK_MODELS:
                    count += 1
                    strategies = [walk_model]
                    t0 = time.perf_counter()

                    try:
                        result = compiler.compile(
                            "trihex_sierpinski",
                            level=level,
                            route=route,
                            strategies=strategies,
                            coin=angle,
                            emit_circuits=False,
                            walk_steps=WALK_STEPS,
                            initial_node=INITIAL_NODE,
                        )
                        elapsed_ms = (time.perf_counter() - t0) * 1000

                        rd = result.resonance_descriptor
                        att = result.attractor_signature
                        wr = result.walk_results[walk_model].walk_result

                        record = {
                            "angle": angle,
                            "route": route,
                            "level": level,
                            "walk_model": walk_model,
                            "compile_time_ms": elapsed_ms,
                            "resonance_descriptor": {
                                "spectral_gap": rd.spectral_gap if rd else None,
                                "eigenvalue_spacing_ratio": (
                                    rd.eigenvalue_spacing_ratio if rd else None
                                ),
                                "eigenphase_spacing_ratio": (
                                    rd.eigenphase_spacing_ratio if rd else None
                                ),
                            },
                            "attractor_signature": {
                                "attractor_label": (
                                    att.attractor_label if att else None
                                ),
                                "participation_ratio_final": (
                                    att.participation_ratio_final if att else None
                                ),
                                "transfer_class": att.transfer_class if att else None,
                            },
                            "state_transfer_fidelity": (
                                wr.state_transfer_fidelity if wr else None
                            ),
                            "optimal_transfer_steps": (
                                wr.optimal_transfer_steps if wr else None
                            ),
                        }
                        status = "OK"

                    except Exception as exc:
                        elapsed_ms = (time.perf_counter() - t0) * 1000
                        record = {
                            "angle": angle,
                            "route": route,
                            "level": level,
                            "walk_model": walk_model,
                            "compile_time_ms": elapsed_ms,
                            "error": str(exc),
                        }
                        status = f"ERR: {exc}"

                    all_results.append(record)
                    epr = record.get("resonance_descriptor", {}).get("eigenphase_spacing_ratio")
                    epr_str = f"{epr:.4f}" if epr is not None else "N/A"
                    sg = record.get("resonance_descriptor", {}).get("spectral_gap")
                    sg_str = f"{sg:.4f}" if sg is not None else "N/A"
                    tf = record.get("state_transfer_fidelity")
                    tf_str = f"{tf:.4f}" if tf is not None else "N/A"
                    print(
                        f"  [{count:2d}/{total:2d}] {angle:7s} {route:7s} L{level}"
                        f" {walk_model:9s}  s2/s3={epr_str}  spec_gap={sg_str}"
                        f"  fid={tf_str}  ({elapsed_ms:.0f}ms)  {status}"
                    )

    return all_results


# ── Analysis ───────────────────────────────────────────────────────────────────

def analyse(results):
    """Analyse trihex sweep results, focusing on coin sensitivity of s2/s3."""
    valid = [r for r in results if "error" not in r]
    failed = [r for r in results if "error" in r]

    if failed:
        print(f"\n{len(failed)} combinations failed.")

    from collections import defaultdict

    # Group by angle and walk_model for s2/s3 comparison
    by_angle_model = defaultdict(list)
    for r in valid:
        key = (r["angle"], r["walk_model"])
        epr = r.get("resonance_descriptor", {}).get("eigenphase_spacing_ratio")
        if epr is not None:
            by_angle_model[key].append(epr)

    print()
    print("=" * 70)
    print("TRIHEX SWEEP — KEY QUESTION: does honeycomb break golden/silver degeneracy?")
    print("=" * 70)

    print()
    print("s2/s3 by angle and walk model (coined only — staggered has no s2/s3):")
    print()
    header = ["angle", "coined_mean_s2s3", "coined_std_s2s3", "n_coined"]
    rows = [header]
    for angle in ANGLES:
        vals = by_angle_model.get((angle, "coined"), [])
        if vals:
            rows.append([
                angle,
                f"{np.mean(vals):.6f}",
                f"{np.std(vals):.6f}",
                str(len(vals)),
            ])
        else:
            rows.append([angle, "N/A", "N/A", "0"])
    _print_table(rows)

    print()
    print("s2/s3 discrimination: golden vs silver vs bronze on honeycomb lattice")
    print()

    coined_eprs = {angle: by_angle_model.get((angle, "coined"), []) for angle in ANGLES}
    for angle in ANGLES:
        vals = coined_eprs[angle]
        if vals:
            mean_val = np.mean(vals)
            print(f"  {angle:7s}: mean s2/s3 = {mean_val:.6f}  (n={len(vals)})")

    # Key test: does bronze separate from golden/silver on this topology?
    print()
    bronze_vals = coined_eprs.get("bronze", [])
    golden_vals = coined_eprs.get("golden", [])
    silver_vals = coined_eprs.get("silver", [])

    if bronze_vals and (golden_vals or silver_vals):
        bronze_mean = np.mean(bronze_vals)
        golden_mean = np.mean(golden_vals) if golden_vals else None
        silver_mean = np.mean(silver_vals) if silver_vals else None

        if golden_mean:
            ratio_bg = golden_mean / bronze_mean if bronze_mean != 0 else float("inf")
            print(f"  golden/bronze s2/s3 ratio: {ratio_bg:.2f}x")
        if silver_mean:
            ratio_sb = silver_mean / bronze_mean if bronze_mean != 0 else float("inf")
            print(f"  silver/bronze s2/s3 ratio: {ratio_sb:.2f}x")

        if golden_mean and golden_mean > bronze_mean * 2:
            print("  -> Bronze IS separated from golden on honeycomb topology")
        else:
            print("  -> Bronze is NOT clearly separated from golden on honeycomb")

    # Compare to triangular-lattice results
    print()
    print("Comparison to triangular-lattice (ifs) baseline:")
    print("  ifs route, coined, bronze: s2/s3 ≈ 0.488 (Poisson spacing)")
    print("  ifs route, coined, golden: s2/s3 ≈ 1e10 (near-degenerate)")
    print("  ifs route, coined, silver: s2/s3 ≈ 1e10 (near-degenerate)")
    if bronze_vals:
        bronze_mean = np.mean(bronze_vals)
        if bronze_mean < 1.0:
            print(f"  trihex bronze s2/s3 = {bronze_mean:.4f}  <- similar to triangular lattice")
        else:
            print(f"  trihex bronze s2/s3 = {bronze_mean:.4f}  <- different from triangular lattice!")

    summary = {
        "total": len(results),
        "successful": len(valid),
        "failed": len(failed),
        "coined_s2s3_by_angle": {
            angle: float(np.mean(vals)) if vals else None
            for angle, vals in coined_eprs.items()
        },
        "coined_s2s3_std_by_angle": {
            angle: float(np.std(vals)) if vals else None
            for angle, vals in coined_eprs.items()
        },
    }
    return summary


def main():
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    sweep_path = OUT_DIR / "trihex_sweep.json"
    summary_path = OUT_DIR / "trihex_sweep_summary.json"

    print("Running trihex_sierpinski benchmark sweep...")
    results = run_sweep()

    with open(sweep_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSweep data saved to {sweep_path}")

    summary = analyse(results)

    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"Summary saved to {summary_path}")

    print(f"\nDone.  Total: {summary['total']}  "
          f"Successful: {summary['successful']}  Failed: {summary['failed']}")


if __name__ == "__main__":
    main()
