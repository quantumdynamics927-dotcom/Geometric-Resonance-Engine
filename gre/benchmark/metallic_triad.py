"""Metallic-angle triad benchmark — silver, bronze, golden across geometry routes.

Runs the full grid: 3 angles × 4 routes × 2 levels × 2 walk models = 48
combinations. For each, records spectral gap, eigenvalue spacing ratio, von
Neumann entropy, and participation ratio.

Usage:
    python -m gre.benchmark.metallic_triad
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from gre.compiler.compiler import GeometryCompiler
from gre.fractals.registry import FractalRegistry

# ── Constants ────────────────────────────────────────────────────────────────────
ROOT = Path(__file__).parent.parent.parent
OUT_DIR = ROOT / "tests" / "test_compiler_fixtures_data"
OUT_DIR.mkdir(exist_ok=True)

ROUTES = ["ifs", "pascal_mod2", "rule90", "hanoi"]
LEVELS = [4, 5]
ANGLES = ["golden", "silver", "bronze"]
WALK_MODELS = ["staggered", "coined"]

WALK_STEPS = 20
INITIAL_NODE = 0

# Canonical angle labels and constants (for reference)
ANGLE_LABELS = {
    "golden": "(3-sqrt(5))*pi ~ 2.400 rad",
    "silver": "pi*(2-sqrt(2)) ~ 1.840 rad",
    "bronze": "2*pi*(1-1/(2+cbrt(3))) ~ 2.471 rad",
}


# ── Helpers ────────────────────────────────────────────────────────────────────

def _print_table(rows):
    """Print a plain-text alignment-padded table."""
    if not rows:
        return
    widths = [max(len(str(row[i])) for row in rows) for i in range(len(rows[0]))]
    for row in rows:
        print("  ".join(str(v).ljust(w) for v, w in zip(row, widths)))


# ── Main sweep ────────────────────────────────────────────────────────────────

def run_sweep():
    """Run the full (angle × route × level × model) sweep and return results."""
    compiler = GeometryCompiler()
    all_results: list[dict] = []

    total = len(ANGLES) * len(ROUTES) * len(LEVELS) * len(WALK_MODELS)
    print(f"Metallic-angle triad benchmark — {total} combinations")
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
                            "sierpinski",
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
                        record: dict[str, Any] = {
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
                    flat_sg = record.get("resonance_descriptor", {}).get("spectral_gap")
                    flat_pr = record.get("attractor_signature", {}).get("participation_ratio_final")
                    sg = f"{flat_sg:.4f}" if flat_sg is not None else "N/A"
                    pr = f"{flat_pr:.4f}" if flat_pr is not None else "N/A"
                    tc = record.get("attractor_signature", {}).get("transfer_class") or "N/A"
                    print(f"  [{count:2d}/{total:2d}] {angle:7s} {route:13s} L{level} {walk_model:9s}"
                          f"  spec_gap={sg}  PR={pr}  {tc}  ({elapsed_ms:.0f}ms)  {status}")

    return all_results


# ── Analysis ───────────────────────────────────────────────────────────────────

def _compute_entropy(evals):
    """Von Neumann entropy of eigenvalue distribution: H = -sum(p_i log2 p_i)."""
    evals = np.abs(evals)
    total = evals.sum()
    if total == 0:
        return 0.0
    p = evals / total
    p = p[p > 0]
    return float(-np.sum(p * np.log2(p)))


def _rank_by_metric_angle(results, metric, higher=True):
    """Return [(angle, value)] ranked by metric across all results, highest first."""
    from collections import defaultdict
    by_angle = defaultdict(list)
    for r in results:
        angle = r["angle"]
        if metric == "spec_gap":
            v = r.get("resonance_descriptor", {}).get("spectral_gap")
        elif metric == "ev_spacing":
            v = r.get("resonance_descriptor", {}).get("eigenvalue_spacing_ratio")
        elif metric == "evphase_spacing":
            v = r.get("resonance_descriptor", {}).get("eigenphase_spacing_ratio")
        elif metric == "part_ratio":
            v = r.get("attractor_signature", {}).get("participation_ratio_final")
        elif metric == "transfer_fid":
            v = r.get("state_transfer_fidelity")
        elif metric == "optimal_steps":
            v = r.get("optimal_transfer_steps")
        else:
            v = None
        if v is not None:
            by_angle[angle].append(v)

    pairs = []
    for angle, vals in by_angle.items():
        pairs.append((angle, float(np.mean(vals))))
    return sorted(pairs, key=lambda x: x[1], reverse=higher)


def analyse(results):
    """Derive rankings and comparative summaries from sweep results."""
    valid = [r for r in results if "error" not in r]
    failed = [r for r in results if "error" in r]

    if failed:
        print(f"\n{len(failed)} combinations failed -- see errors in JSON output.")

    from collections import defaultdict
    by_angle = defaultdict(list)
    for r in valid:
        by_angle[r["angle"]].append(r)

    summary = {
        "total": len(results),
        "successful": len(valid),
        "failed": len(failed),
        "angle_averages": {},
        "rankings": {},
    }

    for angle, records in by_angle.items():
        sg_vals, es_vals, epr_vals, pr_vals, tf_vals, ot_vals = [], [], [], [], [], []
        for r in records:
            rd = r.get("resonance_descriptor", {})
            att = r.get("attractor_signature", {})
            sg = rd.get("spectral_gap")
            es = rd.get("eigenvalue_spacing_ratio")
            epr = rd.get("eigenphase_spacing_ratio")
            pr = att.get("participation_ratio_final")
            tf = r.get("state_transfer_fidelity")
            ot = r.get("optimal_transfer_steps")
            if sg is not None:
                sg_vals.append(sg)
            if es is not None:
                es_vals.append(es)
            if epr is not None:
                epr_vals.append(epr)
            if pr is not None:
                pr_vals.append(pr)
            if tf is not None:
                tf_vals.append(tf)
            if ot is not None:
                ot_vals.append(ot)

        def mean(vals):
            return float(np.mean(vals)) if vals else None

        # Entropy not available in saved data (eigenvalues not persisted), skip
        summary["angle_averages"][angle] = {
            "spec_gap":   mean(sg_vals),
            "ev_spacing": mean(es_vals),
            "evphase_spacing": mean(epr_vals),
            "entropy":    None,
            "part_ratio": mean(pr_vals),
            "transfer_fid": mean(tf_vals),
            "optimal_steps": mean(ot_vals),
            "n_samples":  len(records),
        }

    for metric in ["spec_gap", "ev_spacing", "evphase_spacing",
                   "part_ratio", "transfer_fid", "optimal_steps"]:
        ranked = _rank_by_metric_angle(valid, metric, higher=True)
        summary["rankings"][metric] = ranked

    return summary


def print_analysis(summary):
    """Print the analysis summary to console."""
    print()
    print("=" * 70)
    print("METALLIC-ANGLE TRIAD BENCHMARK -- SUMMARY")
    print("=" * 70)

    print()
    print("Angle averages across all (route, level, model) combinations:")
    print()
    header = ["angle", "spec_gap", "L2/L3", "s2/s3", "transfer_fid",
              "opt_steps", "particip_ratio", "n"]
    data_rows = []
    for angle, av in summary["angle_averages"].items():
        data_rows.append([
            angle,
            f"{av['spec_gap']:.5f}" if av['spec_gap'] is not None else "N/A",
            f"{av['ev_spacing']:.5f}" if av['ev_spacing'] is not None else "N/A",
            f"{av['evphase_spacing']:.5f}" if av.get('evphase_spacing') is not None else "N/A",
            f"{av['transfer_fid']:.5f}" if av.get('transfer_fid') is not None else "N/A",
            f"{av['optimal_steps']:.1f}" if av.get('optimal_steps') is not None else "N/A",
            f"{av['part_ratio']:.5f}" if av['part_ratio'] is not None else "N/A",
            str(av["n_samples"]),
        ])
    _print_table([header] + data_rows)

    print()
    print("Rankings (best -> worst, averaged across all geometries):")
    print()
    for metric, ranked in summary["rankings"].items():
        label = {
            "spec_gap":   "spectral gap (L2, Laplacian)",
            "ev_spacing": "eigenvalue spacing ratio (L2/L3) — Laplacian",
            "evphase_spacing": "eigenphase spacing ratio (s2/s3) — U operator",
            "part_ratio": "participation ratio",
            "transfer_fid": "state transfer fidelity |amp|^2",
            "optimal_steps": "optimal transfer step count",
        }.get(metric, metric)
        print(f"  {label}:")
        if not ranked:
            print("    (no data)")
        else:
            for i, (angle, val) in enumerate(ranked, 1):
                if metric == "optimal_steps":
                    print(f"    {i}. {angle:7s}  {val:.1f}")
                else:
                    print(f"    {i}. {angle:7s}  {val:.5f}")
        print()


def main():
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    sweep_path = OUT_DIR / "metallic_triad_sweep.json"
    summary_path = OUT_DIR / "metallic_triad_summary.json"

    print("Running metallic-triad benchmark sweep...")
    results = run_sweep()

    with open(sweep_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSweep data saved to {sweep_path}")

    summary = analyse(results)

    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"Summary saved to {summary_path}")

    print_analysis(summary)

    print(f"\nDone.  Total: {summary['total']}  "
          f"Successful: {summary['successful']}  "
          f"Failed: {summary['failed']}")


if __name__ == "__main__":
    main()
