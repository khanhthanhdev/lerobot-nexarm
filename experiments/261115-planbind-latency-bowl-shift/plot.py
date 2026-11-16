"""Success vs latency, one panel per shift size, one line per commit rule, from summarize.py's summary.json.

usage: uv run python experiments/261115-planbind-latency-bowl-shift/plot.py <grid dir>  # writes success_vs_latency.html
The page is self-contained HTML with inline SVG (the venv has no matplotlib).
"""

import json
import sys
from pathlib import Path

W, H, PAD = 300, 240, 40
COLORS = {"latency": "#2563eb", "none": "#dc2626"}


def panel(rows: list[dict], shift: float) -> str:
    """One SVG panel: success vs latency for one shift size."""
    latencies = sorted({r["latency"] for r in rows})
    x = lambda latency: PAD + (W - 2 * PAD) * latency / max(latencies)  # noqa: E731
    y = lambda pct: H - PAD - (H - 2 * PAD) * pct / 100  # noqa: E731
    parts = [f'<svg width="{W}" height="{H}" font-family="sans-serif" font-size="11">']
    parts.append(
        f'<text x="{W / 2}" y="16" text-anchor="middle" font-weight="bold">shift {shift * 100:g} cm</text>'
    )
    for pct in (0, 25, 50, 75, 100):
        parts.append(f'<line x1="{PAD}" x2="{W - PAD}" y1="{y(pct)}" y2="{y(pct)}" stroke="#e5e7eb"/>')
        parts.append(f'<text x="{PAD - 4}" y="{y(pct) + 4}" text-anchor="end">{pct}</text>')
    for latency in latencies:
        parts.append(
            f'<text x="{x(latency)}" y="{H - PAD + 14}" text-anchor="middle">{latency} ({round(latency * 1000 / 30)} ms)</text>'
        )
    parts.append(f'<text x="{W / 2}" y="{H - 6}" text-anchor="middle">latency, frames (ms at 30 fps)</text>')
    for i, (commit, color) in enumerate(COLORS.items()):
        # L=0 is one run shared by both rules.
        pts = sorted(
            (r for r in rows if r["commit"] == commit or r["latency"] == 0), key=lambda r: r["latency"]
        )
        dx = (i - 0.5) * 6
        path = " ".join(f"{x(r['latency']) + dx},{y(r['success'])}" for r in pts)
        parts.append(f'<polyline points="{path}" fill="none" stroke="{color}" stroke-width="2"/>')
        for r in pts:
            cx = x(r["latency"]) + dx
            lo, hi = r["ci95"]
            parts.append(
                f'<line x1="{cx}" x2="{cx}" y1="{y(lo)}" y2="{y(hi)}" stroke="{color}" opacity="0.5"/>'
            )
            parts.append(
                f'<circle cx="{cx}" cy="{y(r["success"])}" r="3.5" fill="{color}">'
                f"<title>{commit} L={r['latency']}: {r['success']:.0f}% ({lo:.0f}-{hi:.0f}), n={r['n']}</title></circle>"
            )
    parts.append("</svg>")
    return "".join(parts)


def main() -> None:
    """Write success_vs_latency.html next to summary.json."""
    grid = Path(sys.argv[1])
    rows = json.loads((grid / "summary.json").read_text(encoding="utf-8"))
    shifts = sorted({r["shift_m"] for r in rows})
    panels = "".join(panel([r for r in rows if r["shift_m"] == s], s) for s in shifts)
    legend = " ".join(
        f'<span style="color:{c};font-weight:bold">&#9632; commit={k}</span>' for k, c in COLORS.items()
    )
    html = (
        '<!doctype html><html><head><meta charset="utf-8"><title>Phase 0: success vs latency</title></head>'
        '<body style="font-family:sans-serif;margin:16px">'
        '<h3 style="margin:0 0 4px">Plan-Bind D1, stack bowls: success (%) vs inference latency</h3>'
        f'<div style="font-size:12px;color:#555;margin-bottom:8px">{legend} &nbsp; bars: 95% Wilson interval; '
        f"{rows[0]['n']} episodes per cell, same seeds in every cell</div>"
        f'<div style="display:flex;flex-wrap:wrap;gap:8px">{panels}</div></body></html>'
    )
    (grid / "success_vs_latency.html").write_text(html, encoding="utf-8")


if __name__ == "__main__":
    main()
