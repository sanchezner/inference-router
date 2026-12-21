#!/usr/bin/env python3
"""Write SVG charts from a policies result file. Charts are never hand-edited."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

COLORS = {
    "roundrobin": "#1f4e79",
    "leastinflight": "#b85c38",
    "leastload": "#2f6f4e",
    "p2c": "#6b4c9a",
}


def polyline(points: list[tuple[float, float]]) -> str:
    return " ".join(f"{x:.1f},{y:.1f}" for x, y in points)


def chart(title: str, ylabel: str, series: dict[str, list[tuple[float, float]]], path: Path) -> None:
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
        f'<text x="{width/2:.1f}" y="{height-12}" text-anchor="middle" font-size="12" font-family="sans-serif">offered load as a fraction of measured capacity</text>',
        f'<line x1="{left}" y1="{top}" x2="{left}" y2="{height-bottom}" stroke="#222"/>',
        f'<line x1="{left}" y1="{height-bottom}" x2="{width-right}" y2="{height-bottom}" stroke="#222"/>',
    ]
    for i in range(5):
        yv = ymin + (ymax - ymin) * i / 4
        y = sy(yv)
        parts.append(f'<line x1="{left}" y1="{y:.1f}" x2="{width-right}" y2="{y:.1f}" stroke="#eee"/>')
        parts.append(
            f'<text x="{left-8}" y="{y+4:.1f}" text-anchor="end" font-size="11" font-family="sans-serif">{yv:.1f}</text>'
        )
    legend_y = top + 8
    for name, pts in series.items():
        color = COLORS.get(name, "#333")
        mapped = [(sx(x), sy(y)) for x, y in pts]
        parts.append(f'<polyline fill="none" stroke="{color}" stroke-width="2" points="{polyline(mapped)}"/>')
        for x, y in mapped:
            parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3" fill="{color}"/>')
        parts.append(f'<rect x="{width-right-150}" y="{legend_y}" width="10" height="10" fill="{color}"/>')
        parts.append(
            f'<text x="{width-right-134}" y="{legend_y+10}" font-size="12" font-family="sans-serif">{name}</text>'
        )
        legend_y += 16
    for x in sorted({x for pts in series.values() for x, _ in pts}):
        parts.append(
            f'<text x="{sx(x):.1f}" y="{height-bottom+18}" text-anchor="middle" font-size="11" font-family="sans-serif">{x:.2f}</text>'
        )
    parts.append("</svg>\n")
    path.write_text("\n".join(parts))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--in", dest="src", type=Path, required=True)
    args = parser.parse_args()
    data = json.loads(args.src.read_text())
    out_dir = args.src.with_suffix("")
    out_dir.mkdir(parents=True, exist_ok=True)
    groups: dict[tuple[str, int], list[dict]] = {}
    for cell in data["summary"]:
        groups.setdefault((cell["workload"], cell["workers"]), []).append(cell)
    testbed = data["testbed"]
    for (workload, n), cells in groups.items():
        ttft: dict[str, list[tuple[float, float]]] = {}
        goodput: dict[str, list[tuple[float, float]]] = {}
        for cell in cells:
            policy = cell["policy"]
            ttft.setdefault(policy, []).append((cell["load"], cell["metrics"]["ttft_ms"]["p99"]["median"]))
            goodput.setdefault(policy, []).append((cell["load"], cell["metrics"]["goodput"]["median"]))
        for series in (ttft, goodput):
            for policy in series:
                series[policy].sort()
        chart(
            f"{workload} N={n} TTFT p99 ({testbed})",
            "TTFT p99 (ms)",
            ttft,
            out_dir / f"{workload.lower()}-n{n}-ttft-p99.svg",
        )
        chart(
            f"{workload} N={n} goodput ({testbed})",
            "goodput (req/s meeting SLO)",
            goodput,
            out_dir / f"{workload.lower()}-n{n}-goodput.svg",
        )
    print(f"wrote charts under {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
