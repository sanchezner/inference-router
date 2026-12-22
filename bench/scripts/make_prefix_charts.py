#!/usr/bin/env python3
"""Write SVG charts from a prefix result file. Charts are never hand-edited."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

COLORS = {
    "roundrobin": "#1f4e79",
    "leastload": "#2f6f4e",
    "consistenthash": "#b85c38",
    "prefixaware": "#6b4c9a",
    "W3-K1": "#1f4e79",
    "W3-K4": "#2f6f4e",
    "W3-K16": "#b85c38",
    "W4": "#6b4c9a",
    "W5": "#555555",
}


def polyline(points: list[tuple[float, float]]) -> str:
    return " ".join(f"{x:.1f},{y:.1f}" for x, y in points)


def chart(title: str, xlabel: str, ylabel: str, series: dict[str, list[tuple[float, float]]], path: Path) -> None:
    width, height = 720, 420
    left, right, top, bottom = 70, 20, 40, 50
    xs = [x for pts in series.values() for x, _ in pts]
    ys = [y for pts in series.values() for _, y in pts]
    if not xs or not ys:
        raise ValueError(f"{title}: no points")
    xmin, xmax = min(xs), max(xs)
    ymin, ymax = 0.0, max(ys) * 1.1 if max(ys) > 0 else 1.0
    if xmax == xmin:
        xmax = xmin + 1

    def sx(x: float) -> float:
        return left + (x - xmin) / (xmax - xmin) * (width - left - right)

    def sy(y: float) -> float:
        return height - bottom - (y - ymin) / (ymax - ymin) * (height - top - bottom)

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#fff"/>',
        f'<text x="{width/2:.1f}" y="24" text-anchor="middle" font-size="16" font-family="sans-serif">{title}</text>',
        f'<text x="16" y="{height/2:.1f}" transform="rotate(-90 16 {height/2:.1f})" text-anchor="middle" font-size="12" font-family="sans-serif">{ylabel}</text>',
        f'<text x="{width/2:.1f}" y="{height-12}" text-anchor="middle" font-size="12" font-family="sans-serif">{xlabel}</text>',
        f'<line x1="{left}" y1="{top}" x2="{left}" y2="{height-bottom}" stroke="#222"/>',
        f'<line x1="{left}" y1="{height-bottom}" x2="{width-right}" y2="{height-bottom}" stroke="#222"/>',
    ]
    for i in range(5):
        yv = ymin + (ymax - ymin) * i / 4
        y = sy(yv)
        parts.append(f'<line x1="{left}" y1="{y:.1f}" x2="{width-right}" y2="{y:.1f}" stroke="#eee"/>')
        parts.append(
            f'<text x="{left-8}" y="{y+4:.1f}" text-anchor="end" font-size="11" font-family="sans-serif">{yv:.3g}</text>'
        )
    legend_y = top + 8
    for name, pts in series.items():
        color = COLORS.get(name, "#333")
        mapped = [(sx(x), sy(y)) for x, y in sorted(pts)]
        parts.append(f'<polyline fill="none" stroke="{color}" stroke-width="2" points="{polyline(mapped)}"/>')
        for x, y in mapped:
            parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3" fill="{color}"/>')
        parts.append(f'<rect x="{width-right-170}" y="{legend_y}" width="10" height="10" fill="{color}"/>')
        parts.append(
            f'<text x="{width-right-154}" y="{legend_y+10}" font-size="12" font-family="sans-serif">{name}</text>'
        )
        legend_y += 16
    for x in sorted({x for pts in series.values() for x, _ in pts}):
        label = f"{x:.0f}" if float(x) >= 2 else f"{x:.2f}"
        parts.append(
            f'<text x="{sx(x):.1f}" y="{height-bottom+18}" text-anchor="middle" font-size="11" font-family="sans-serif">{label}</text>'
        )
    parts.append("</svg>\n")
    path.write_text("\n".join(parts))


def med(cell: dict, *path: str) -> float:
    node = cell["metrics"]
    for part in path:
        node = node[part]
    return float(node)


def series_by(cells: list[dict], key_name: str, x_name: str, *metric: str) -> dict[str, list[tuple[float, float]]]:
    out: dict[str, list[tuple[float, float]]] = {}
    for cell in cells:
        out.setdefault(cell[key_name], []).append((float(cell[x_name]), med(cell, *metric)))
    return out


def write_family(
    out_dir: Path,
    stem: str,
    title: str,
    xlabel: str,
    cells: list[dict],
    key_name: str,
    x_name: str,
    metrics: list[tuple[str, str, tuple[str, ...]]],
) -> None:
    for suffix, ylabel, path in metrics:
        chart(title, xlabel, ylabel, series_by(cells, key_name, x_name, *path), out_dir / f"{stem}-{suffix}.svg")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--in", dest="src", type=Path, required=True)
    args = parser.parse_args()
    data = json.loads(args.src.read_text())
    out_dir = args.src.with_suffix("")
    out_dir.mkdir(parents=True, exist_ok=True)
    testbed = data["testbed"]
    comparison: dict[str, list[dict]] = {}
    slack: dict[str, list[dict]] = {}
    chunk: dict[str, list[dict]] = {}
    for cell in data["summary"]:
        if cell["phase"] == "comparison":
            comparison.setdefault(cell["workload"], []).append(cell)
        elif cell["phase"] == "slack":
            slack.setdefault(cell["workload"], []).append(cell)
        elif cell["phase"] == "chunk":
            chunk.setdefault(cell["workload"], []).append(cell)

    load_metrics = [
        ("ttft-p50", "TTFT p50 (ms)", ("ttft_ms", "p50", "median")),
        ("ttft-p99", "TTFT p99 (ms)", ("ttft_ms", "p99", "median")),
        ("cache-hit", "token cache-hit rate", ("cache_hit_rate", "median")),
        ("imbalance", "routing imbalance (CV)", ("imbalance_cv", "median")),
    ]
    for workload, cells in comparison.items():
        write_family(
            out_dir,
            workload.lower(),
            f"{workload} policies ({testbed})",
            "offered load as a fraction of measured capacity",
            cells,
            "policy",
            "load",
            load_metrics,
        )
    sweep_metrics = [
        ("ttft-p50", "TTFT p50 (ms)", ("ttft_ms", "p50", "median")),
        ("cache-hit", "token cache-hit rate", ("cache_hit_rate", "median")),
        ("imbalance", "routing imbalance (CV)", ("imbalance_cv", "median")),
        ("precision", "prediction precision", ("prediction_precision", "median")),
    ]
    if slack:
        cells = [cell for group in slack.values() for cell in group]
        write_family(
            out_dir,
            "slack",
            f"affinity slack ({testbed})",
            "affinity slack",
            cells,
            "workload",
            "affinity_slack",
            sweep_metrics,
        )
    if chunk:
        cells = [cell for group in chunk.values() for cell in group]
        write_family(
            out_dir,
            "chunk",
            f"chunk size ({testbed})",
            "chunk size (chars)",
            cells,
            "workload",
            "chunk_chars",
            sweep_metrics,
        )
    print(f"wrote charts under {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
