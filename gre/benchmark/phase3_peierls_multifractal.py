"""Phase-3 runner: Peierls/Aharonov-Bohm and IFS multifractality.

Usage::

    python3.12 -m gre.benchmark.phase3_peierls_multifractal
"""

from __future__ import annotations

import json
import platform
import time
from pathlib import Path

import numpy as np

import gre
from gre.audit.peierls_multifractal import (
    multifractal_experiment,
    peierls_experiment,
)

OUT_DIR = Path(__file__).resolve().parents[2] / "out"
SEED = 42
FLUX = np.pi / 2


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
    if isinstance(value, complex):
        return {"real": float(value.real), "imag": float(value.imag)}
    return value


def _build_html(payload: dict, path: Path) -> None:
    import plotly.graph_objects as go
    import plotly.offline as poff

    figures = []
    peierls = payload["peierls"]
    multi = payload["multifractal"]
    coins = list(peierls["coins"].keys())

    # Peierls <r>.
    fig = go.Figure()
    cases = ["Sierpinski Φ=π/2", "Sierpinski Φ=0", "random 3-regular Φ=π/2"]
    for index, case in enumerate(cases):
        if index == 0:
            values = [
                peierls["coins"][coin]["r_peierls"] for coin in coins
            ]
        elif index == 1:
            values = [
                peierls["coins"][coin]["r_zero"] for coin in coins
            ]
        else:
            values = [
                peierls["controls"]["random_3_regular_flux"][coin][
                    "r_peierls"
                ]
                for coin in coins
            ]
        fig.add_trace(
            go.Bar(name=case, x=coins, y=values)
        )
    fig.add_hline(y=0.53, line_dash="dash", line_color="#b3261e")
    fig.add_hline(y=0.57, line_dash="dot", line_color="#0a7d32")
    fig.update_layout(
        title="Phase 3 — Peierls ⟨r⟩ (dashed 0.53, dotted 0.57 CUE)",
        yaxis_title="⟨r⟩",
        barmode="group",
        template="plotly_white",
    )
    figures.append(("peierls_r", fig))

    # Peierls Loschmidt echo and drop.
    fig = go.Figure()
    for coin in coins:
        echo = peierls["coins"][coin]["loschmidt_peierls"][
            "mean_loschmidt"
        ]
        zero = peierls["coins"][coin]["loschmidt_zero"][
            "mean_loschmidt"
        ]
        control = peierls["controls"]["random_3_regular_flux"][coin][
            "loschmidt"
        ]["mean_loschmidt"]
        fig.add_trace(
            go.Bar(
                name=f"{coin}: Φ=π/2",
                x=["Sierpinski", "Φ=0", "random Φ=π/2"],
                y=[echo, zero, control],
            )
        )
    fig.update_layout(
        title="Phase 3 — Loschmidt echo L (1-bit flip)",
        yaxis_title="mean L",
        barmode="group",
        template="plotly_white",
    )
    figures.append(("peierls_loschmidt", fig))

    # Multifractal D1/D2/ΔD.
    fig = go.Figure()
    for coin in coins:
        main = multi["coins"][coin]["main"]
        fig.add_trace(
            go.Bar(
                name=f"{coin} D1",
                x=["D1", "D2", "ΔD"],
                y=[main["median_D1"], main["median_D2"],
                   main["median_delta_D"]],
            )
        )
    fig.update_layout(
        title="Phase 3 — IFS multifractal dimensions (Sierpinski L5)",
        yaxis_title="median dimension",
        barmode="group",
        template="plotly_white",
    )
    figures.append(("multifractal_dimensions", fig))

    # ΔD with 95 % CI against controls.
    fig = go.Figure()
    for coin in coins:
        main = multi["coins"][coin]["main"]
        comparisons = multi["coins"][coin]["comparisons"]
        names = ["Sierpinski", "permutation", "configuration", "triangular"]
        medians = [main["median_delta_D"]
                   ] + [comparisons[name]["median_delta_D"] for name in
                        ("permutation", "configuration_model",
                         "triangular_lattice")]
        lows = [main["ci95_delta_D"][0]] + [
            comparisons[name]["ci95_delta_D"][0] for name in
            ("permutation", "configuration_model", "triangular_lattice")
        ]
        highs = [main["ci95_delta_D"][1]] + [
            comparisons[name]["ci95_delta_D"][1] for name in
            ("permutation", "configuration_model", "triangular_lattice")
        ]
        fig.add_trace(
            go.Bar(
                name=coin,
                x=names,
                y=medians,
                error_y=dict(
                    type="data",
                    array=[h - m for h, m in zip(highs, medians)],
                    arrayminus=[m - l for l, m in zip(lows, medians)],
                ),
            )
        )
    fig.update_layout(
        title="Phase 3 — ΔD median with 95 % bootstrap CI",
        yaxis_title="median ΔD",
        barmode="group",
        template="plotly_white",
    )
    figures.append(("multifractal_delta", fig))

    summary = (
        f"schema_version={payload['schema_version']} seed={payload['seed']}<br>"
        f"Peierls verdict=<b>{payload['verdicts']['peierls']}</b><br>"
        f"Multifractal verdict=<b>{payload['verdicts']['multifractal']}</b><br>"
    )
    for coin in coins:
        p = peierls["coins"][coin]
        summary += (
            f"{coin}: ⟨r⟩={p['r_peierls']:.4f}, L={p['loschmidt_peierls']['mean_loschmidt']:.4f}, "
            f"drop={p['loschmidt_drop_fraction']:.2%}, collisions={p['loschmidt_peierls']['collisions']}<br>"
        )
    for coin in coins:
        m = multi["coins"][coin]["main"]
        summary += (
            f"{coin}: D1={m['median_D1']:.4f}, D2={m['median_D2']:.4f}, "
            f"ΔD={m['median_delta_D']:.4f}, R²={m['median_R2']:.4f}<br>"
        )

    plotly_js = poff.get_plotlyjs()
    parts = [
        "<!doctype html><html><head><meta charset='utf-8'>",
        "<title>GRE Phase 3 — Peierls and multifractality</title>",
        "<style>body{font-family:system-ui,-apple-system,Segoe UI,sans-serif;"
        "margin:0;padding:24px;background:#f7f7fa;color:#1c1c22;}"
        ".wrap{max-width:1180px;margin:0 auto;}h1{font-size:1.7rem;}"
        ".card{background:white;border-radius:10px;padding:8px 12px;"
        "box-shadow:0 1px 3px rgba(0,0,0,.08);margin:14px 0;}"
        "pre{background:#1c1c22;color:#e8e8f0;padding:14px;border-radius:8px;"
        "overflow:auto;font-size:.85rem;}</style></head><body><div class='wrap'>",
        "<h1>Geometric Resonance Engine — Phase 3</h1>",
        "<div>Exact 2|E| arc-space simulations. Classical CPU only.</div>",
        f"<pre>{summary}</pre>",
    ]
    for key, fig in figures:
        parts.append("<div class='card'>")
        parts.append(
            fig.to_html(
                full_html=False, include_plotlyjs=False, div_id=key
            )
        )
        parts.append("</div>")
    parts.append("<h2>Verdict detail</h2><pre>")
    parts.append(json.dumps(payload["verdicts"], indent=2))
    parts.append("</pre></div>")
    parts.append(f"<script type='text/javascript'>{plotly_js}</script>")
    parts.append("</body></html>")
    path.write_text("".join(parts), encoding="utf-8")


def main() -> dict:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    started = time.time()

    peierls = peierls_experiment(
        level=5,
        flux=FLUX,
        coins=("grover", "hadamard"),
        n_pairs=100,
        message_length=8,
        seed=SEED,
    )
    multifractal = multifractal_experiment(
        level=5,
        coins=("hadamard", "grover"),
        max_k=4,
        seed=SEED,
    )

    payload = {
        "schema_version": "1.0",
        "seed": SEED,
        "execution": "classical_simulation",
        "hardware_device": "none",
        "entropy_estimator": "spatial_min_entropy_not_90B",
        "measurement_clean": True,
        "is_fallback": False,
        "gre_version": gre.__version__,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "elapsed_seconds": round(time.time() - started, 2),
        "peierls": peierls,
        "multifractal": multifractal,
        "verdicts": {
            "peierls": peierls["overall_verdict"],
            "multifractal": multifractal["overall_verdict"],
        },
    }

    json_path = OUT_DIR / "gre_phase3_peierls_multifractal.json"
    json_path.write_text(
        json.dumps(_jsonable(payload), indent=2), encoding="utf-8"
    )
    html_path = OUT_DIR / "gre_phase3_report.html"
    _build_html(_jsonable(payload), html_path)
    return payload


if __name__ == "__main__":
    main()
