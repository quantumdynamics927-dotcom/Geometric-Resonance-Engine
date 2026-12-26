"""Phase-2 a priori spectral audit runner.

Usage::

    python3.12 -m gre.benchmark.phase2_audit

Outputs
-------
``out/gre_phase2_audit_results.json``
``out/gre_phase2_audit_report.html``
"""

from __future__ import annotations

import json
import platform
import time
from pathlib import Path
from typing import Dict, List

import numpy as np

import gre
from gre.audit.spectral_crypt import (
    SCHEMA_VERSION,
    AuditReport,
    run_spectral_audit,
)

OUT_DIR = Path(__file__).resolve().parents[2] / "out"
SEED = 42
N_PAIRS = 1500
MESSAGE_LENGTH = 16
HAAR_COIN_PAIRS = 15


def _jsonable(value):
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


def _best_point(report: AuditReport) -> dict:
    fast = report.fast_analysis or {}
    return {
        "best_descriptor": fast.get("best_fast_descriptor"),
        "best_rho": fast.get("best_fast_rho"),
        "bootstrap_ci95": fast.get("best_fast_bootstrap_ci95"),
        "top10_overlap": fast.get("best_fast_top10_overlap"),
        "verdict": report.verdict,
        "empirical_seconds": report.timings_seconds.get(
            "empirical_seconds"
        ),
        "fast_seconds": fast.get("fast_total_seconds"),
    }


def _build_report_html(payload: dict, path: Path) -> None:
    import plotly.graph_objects as go
    import plotly.offline as poff

    report = payload["audit"]
    configs = [
        c for c in report["configs"] if c.get("empirical") is not None
    ]
    correlations = report["correlations"]

    figures = []

    # Figure 1: Spearman rho per descriptor.
    ordered = sorted(correlations, key=lambda c: abs(c["rho"]))
    names = [c["descriptor"] for c in ordered]
    rhos = [c["rho"] for c in ordered]
    colors = [
        "#0a7d32" if c["significant"] else "#8a8aa0"
        for c in ordered
    ]
    fig = go.Figure(
        go.Bar(
            x=rhos,
            y=names,
            orientation="h",
            marker_color=colors,
            text=[f"{r:.3f}" for r in rhos],
            textposition="outside",
        )
    )
    fig.add_vline(x=0.65, line_dash="dash", line_color="#b3261e")
    fig.add_vline(x=-0.65, line_dash="dash", line_color="#b3261e")
    fig.update_layout(
        title="Phase 2 — Spearman rho: a priori descriptor vs empirical degradation",
        xaxis_title="Spearman rho (green = significant after BH-FDR)",
        template="plotly_white",
        height=520,
    )
    figures.append(("correlations", fig))

    # Figure 1b: fast O(nnz) descriptor correlations.
    fast = report.get("fast_analysis", {})
    fast_rows = fast.get("descriptors", {})
    if fast_rows:
        names = list(fast_rows.keys())
        fig = go.Figure(
            go.Bar(
                x=[fast_rows[name]["rho"] for name in names],
                y=names,
                orientation="h",
                marker_color=[
                    "#0a7d32"
                    if fast_rows[name]["strict_supported"]
                    else "#8a8aa0"
                    for name in names
                ],
                text=[f"{fast_rows[name]['rho']:.3f}" for name in names],
                textposition="outside",
            )
        )
        fig.add_vline(x=0.65, line_dash="dash", line_color="#b3261e")
        fig.add_vline(x=-0.65, line_dash="dash", line_color="#b3261e")
        fig.update_layout(
            title="Phase 2b — fast O(nnz) descriptors vs degradation",
            xaxis_title="Spearman rho (green = strict supported)",
            template="plotly_white",
            height=320,
        )
        figures.append(("fast_correlations", fig))

        best_fast_name = fast.get("best_fast_descriptor")
        if best_fast_name:
            fig = go.Figure()
            for family in sorted(
                {c["graph"]["family"] for c in configs}
            ):
                group = [
                    c for c in configs
                    if c["graph"]["family"] == family
                ]
                fig.add_trace(
                    go.Scatter(
                        x=[c["fast"][best_fast_name] for c in group],
                        y=[c["degradation"] for c in group],
                        mode="markers",
                        name=family,
                        text=[c["config_id"] for c in group],
                        hoverinfo="text+x+y",
                        marker=dict(size=8, opacity=0.75),
                    )
                )
            fig.update_layout(
                title=(
                    f"Phase 2b — fast descriptor {best_fast_name} vs "
                    "empirical degradation (U0 != U1)"
                ),
                xaxis_title=best_fast_name,
                yaxis_title="empirical degradation",
                template="plotly_white",
            )
            figures.append(("fast_best", fig))

    # Figure 2: best descriptor vs degradation.
    best = report.get("best_descriptor") or "chi_static_mean"
    def descriptor_value(config):
        spectral = config["spectral"]
        chi = {
            key: spectral[key]["chi_bar_norm"]
            for key in ("U0", "U1", "U0U1", "U1U0")
        }
        deg = {
            key: spectral[key]["degeneracy_fraction"]
            for key in ("U0", "U1", "U0U1", "U1U0")
        }
        values = {
            "chi_static_mean": 0.5 * (chi["U0"] + chi["U1"]),
            "chi_word_mean": 0.5 * (chi["U0U1"] + chi["U1U0"]),
            "chi_U0": chi["U0"],
            "chi_U1": chi["U1"],
            "chi_U0U1": chi["U0U1"],
            "chi_U1U0": chi["U1U0"],
            "deg_static_mean": 0.5 * (deg["U0"] + deg["U1"]),
            "deg_word_mean": 0.5 * (deg["U0U1"] + deg["U1U0"]),
            "deg_U0": deg["U0"],
            "deg_U1": deg["U1"],
            "deg_U0U1": deg["U0U1"],
            "deg_U1U0": deg["U1U0"],
        }
        if best in values:
            return values[best]
        return config["initial_state_sensitivity"][
            "localized_vs_uniform_tv"
        ]

    fig = go.Figure()
    families = {}
    for config in configs:
        family = config["graph"]["family"]
        if family not in families:
            families[family] = []
        families[family].append(config)
    for family, group in families.items():
        fig.add_trace(
            go.Scatter(
                x=[descriptor_value(c) for c in group],
                y=[c["degradation"] for c in group],
                mode="markers",
                name=family,
                text=[
                    f"{c['config_id']}<br>coin0={c['coin0']['name']}"
                    f"<br>coin1={c['coin1']['name']}"
                    for c in group
                ],
                hoverinfo="text+x+y",
                marker=dict(size=8, opacity=0.75),
            )
        )
    fig.update_layout(
        title=f"Phase 2 — {best} vs empirical degradation",
        xaxis_title=f"a priori descriptor: {best}",
        yaxis_title="empirical degradation (higher = weaker)",
        template="plotly_white",
    )
    figures.append(("best_descriptor", fig))

    # Figure 3: sorted degradation across configs.
    ordered_configs = sorted(
        configs, key=lambda c: c["degradation"], reverse=True
    )
    fig = go.Figure(
        go.Bar(
            x=list(range(len(ordered_configs))),
            y=[c["degradation"] for c in ordered_configs],
            marker_color=[
                "#b3261e" if i < 5 or i >= len(ordered_configs) - 5
                else "#5b6ee1"
                for i in range(len(ordered_configs))
            ],
            text=[c["config_id"] for c in ordered_configs],
            hoverinfo="text+y",
        )
    )
    fig.update_layout(
        title="Phase 2 — empirical degradation by configuration "
        "(red = weak/strong extremes)",
        xaxis_title="configuration rank",
        yaxis_title="degradation",
        template="plotly_white",
    )
    figures.append(("degradation_rank", fig))

    # Figure 4: controls summary.
    controls = report.get("controls_summary", {})
    if controls:
        names = list(controls.keys())
        fig = go.Figure(
            go.Bar(
                x=names,
                y=[controls[n]["mean_degradation"] for n in names],
                marker_color="#5b6ee1",
                text=[
                    f"{controls[n]['mean_degradation']:.3f}"
                    for n in names
                ],
                textposition="outside",
            )
        )
        fig.update_layout(
            title="Phase 2 — control-group mean degradation",
            yaxis_title="mean degradation",
            template="plotly_white",
        )
        figures.append(("controls", fig))

    summary = (
        f"schema_version={report['schema_version']}<br>"
        f"seed={report['seed']}<br>"
        f"verdict=<b>{report['verdict']}</b><br>"
        f"slow best={report['best_descriptor']} "
        f"rho={report['best_rho']:.4f} "
        f"p_BH={report['best_p_bh']:.3g}<br>"
        f"message_length={report['message_length']} "
        f"n_pairs={report['n_pairs']}<br>"
        f"empirical_seconds={report['timings_seconds']['empirical_seconds']}"
    )
    if report.get("alternation_effect"):
        summary += f"<br>alternation: {report['alternation_effect']}"
    fast = report.get("fast_analysis", {})
    if fast:
        summary += (
            f"<br>status=<b>{fast.get('status')}</b>"
            f"<br>valid U0!=U1 configs={fast.get('valid_config_count')}"
            f" (rejected identical={fast.get('rejected_identical_count')})"
            f"<br>slow bootstrap95={fast.get('slow_best_bootstrap_ci95')}"
            f"<br>best fast={fast.get('best_fast_descriptor')} "
            f"rho={fast.get('best_fast_rho')} "
            f"bootstrap95={fast.get('best_fast_bootstrap_ci95')}"
            f" top10={fast.get('best_fast_top10_overlap')}"
            f"<br>fast CPU={fast.get('fast_total_seconds')}s vs "
            f"empirical={fast.get('empirical_seconds')}s "
            f"(faster={fast.get('fast_faster_than_empirical')})"
        )
    robustness = payload.get("verdict_robustness", {})
    if robustness:
        summary += (
            f"<br>robust across 1000-2000 pairs: "
            f"{robustness.get('robust_across_1000_2000')}"
            f" ({robustness.get('sensitivity_verdicts')})"
        )

    plotly_js = poff.get_plotlyjs()
    parts = [
        "<!doctype html><html><head><meta charset='utf-8'>",
        "<title>GRE Phase 2 — spectral crypt audit</title>",
        "<style>body{font-family:system-ui,-apple-system,Segoe UI,sans-serif;"
        "margin:0;padding:24px;background:#f7f7fa;color:#1c1c22;}"
        ".wrap{max-width:1180px;margin:0 auto;}"
        "h1{font-size:1.7rem;margin:0 0 6px;}"
        ".sub{color:#555;margin-bottom:18px;}"
        ".card{background:white;border-radius:10px;padding:8px 12px;"
        "box-shadow:0 1px 3px rgba(0,0,0,.08);margin:14px 0;}"
        "pre{background:#1c1c22;color:#e8e8f0;padding:14px;border-radius:8px;"
        "overflow:auto;font-size:.85rem;}</style></head><body><div class='wrap'>",
        "<h1>Geometric Resonance Engine — Phase 2</h1>",
        "<div class='sub'>A priori spectral audit for QWHF. "
        "Classical CPU simulation only; no hardware.</div>",
        f"<pre>{summary}</pre>",
        "<h2>Weak and strong configurations</h2>",
        "<pre>weak: " + json.dumps(report["weak_configs"], indent=2),
        "strong: " + json.dumps(report["strong_configs"], indent=2) + "</pre>",
    ]
    for key, fig in figures:
        parts.append("<div class='card'>")
        parts.append(
            fig.to_html(
                full_html=False, include_plotlyjs=False, div_id=key
            )
        )
        parts.append("</div>")
    parts.append("<h2>Correlation detail</h2><pre>")
    parts.append(json.dumps(report["correlations"], indent=2))
    parts.append("</pre>")
    parts.append("</div>")
    parts.append(f"<script type='text/javascript'>{plotly_js}</script>")
    parts.append("</body></html>")
    path.write_text("".join(parts), encoding="utf-8")


def main() -> dict:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    started = time.time()

    official = run_spectral_audit(
        seed=SEED,
        n_pairs=N_PAIRS,
        message_length=MESSAGE_LENGTH,
        haar_coin_pairs=HAAR_COIN_PAIRS,
    )

    # Threshold sensitivity: the |rho| >= 0.65 criterion is borderline for
    # this family of descriptors, so report the same audit at the ends of
    # the allowed 1000-2000 pair range as well.
    sensitivity = []
    for n_pairs in (1000, 2000):
        run = run_spectral_audit(
            seed=SEED,
            n_pairs=n_pairs,
            message_length=MESSAGE_LENGTH,
            haar_coin_pairs=HAAR_COIN_PAIRS,
            descriptor_only_graph_names=[],
            compute_slow_descriptors=False,
        )
        sensitivity.append({"n_pairs": n_pairs, **_best_point(run)})

    payload = {
        "schema_version": SCHEMA_VERSION,
        "status": "experimental",
        "seed": SEED,
        "execution": "classical_simulation",
        "hardware_device": "none",
        "entropy_estimator": "spatial_min_entropy_not_90B",
        "measurement_clean": True,
        "is_fallback": False,
        "gre_version": gre.__version__,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "elapsed_seconds": None,
        "audit": official.model_dump(),
        "threshold_sensitivity": sensitivity,
        "verdict_robustness": {
            "robust_across_1000_2000": len(
                {item["verdict"] for item in sensitivity}
            )
            == 1,
            "sensitivity_verdicts": {
                str(item["n_pairs"]): item["verdict"]
                for item in sensitivity
            },
            "official_n_pairs": N_PAIRS,
            "note": (
                "Fast-descriptor verdicts across the allowed 1000-2000 "
                "pair range: "
                + ", ".join(
                    f"{item['n_pairs']}={item['verdict']} "
                    f"(rho={item['best_rho']:.4f}, "
                    f"top10={item['top10_overlap']:.2f})"
                    for item in sensitivity
                )
                + ". The strict rule requires bootstrap |rho| lower > "
                "0.65, top-10 overlap >= 0.70 and fast CPU < empirical CPU."
            ),
        },
        "verdict": official.verdict,
    }
    payload["elapsed_seconds"] = round(time.time() - started, 2)

    json_path = OUT_DIR / "gre_phase2_audit_results.json"
    json_path.write_text(
        json.dumps(_jsonable(payload), indent=2), encoding="utf-8"
    )

    html_path = OUT_DIR / "gre_phase2_audit_report.html"
    _build_report_html(_jsonable(payload), html_path)
    return payload


if __name__ == "__main__":
    main()
