"""Generate deterministic, live-rheon SVG charts for documentation (`docs/assets/*.svg`).

Usage:

    OMP_NUM_THREADS=1 python scripts/generate_doc_charts.py
    OMP_NUM_THREADS=1 python scripts/generate_doc_charts.py --check

Pure Python + stdlib + ``numpy`` + ``polars`` + ``rheon`` (zero plotting
dependencies). Every chart runs live ``rheon`` models with fixed seeds and
renders onto an explicit rounded white card so it stays legible on both GitHub
light and dark themes.
"""

from __future__ import annotations

import argparse
import html
import math
import sys
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from rheon import polars as rp

REPO = Path(__file__).resolve().parent.parent
ASSETS_DIR = REPO / "docs" / "assets"

FONT = "-apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif"
MONO = "ui-monospace, SFMono-Regular, 'SF Mono', Menlo, Consolas, monospace"

# Colorblind-safe GitHub / Okabe-Ito palette with high contrast on white cards.
BG = "#ffffff"
BORDER = "#d0d7de"
GRID = "#e6ebf1"
AXIS = "#8c959f"
TEXT = "#1f2328"
MUTED = "#59636e"

BLUE = "#0969da"
CRIMSON = "#cf222e"
GREEN = "#1a7f37"
AMBER = "#9a6700"
PURPLE = "#8250df"
SLATE = "#6e7781"


def _esc(text: str) -> str:
    return html.escape(text, quote=True)


def _fmt(v: float) -> str:
    s = f"{v:.1f}"
    if s == "-0.0":
        return "0"
    return s[:-2] if s.endswith(".0") else s


def _downsample_series(
    n: int,
    step: int,
    arr: np.ndarray,
    *,
    keep: tuple[int, ...] = (),
) -> list[int]:
    """Subsample ``0..n-1`` for one series, keeping endpoints, explicit
    ``keep`` indices, and per-bin min/max extrema so spikes stay exact."""
    chosen: set[int] = {0, n - 1}
    chosen.update(i for i in keep if 0 <= i < n)
    for start in range(0, n, step):
        end = min(n, start + step)
        seg = arr[start:end]
        finite = np.flatnonzero(np.isfinite(seg))
        if finite.size:
            chosen.add(start + int(finite[int(np.argmin(seg[finite]))]))
            chosen.add(start + int(finite[int(np.argmax(seg[finite]))]))
    return sorted(chosen)


@dataclass
class SvgDoc:
    width: int
    height: int
    title: str
    subtitle: str
    aria_label: str
    defs: list[str] = field(default_factory=list)
    body: list[str] = field(default_factory=list)

    def add_def(self, snippet: str) -> None:
        self.defs.append(snippet)

    def add(self, snippet: str) -> None:
        self.body.append(snippet)

    def text(
        self,
        x: float,
        y: float,
        content: str,
        *,
        size: float = 11.0,
        weight: str = "400",
        fill: str = TEXT,
        anchor: str = "start",
        family: str = FONT,
        rotate: float | None = None,
    ) -> None:
        attrs = [
            f'x="{_fmt(x)}"',
            f'y="{_fmt(y)}"',
            f'font-size="{size:g}"',
            f'fill="{fill}"',
        ]
        if weight != "400":
            attrs.append(f'font-weight="{weight}"')
        if anchor != "start":
            attrs.append(f'text-anchor="{anchor}"')
        if family != FONT:
            attrs.append(f'font-family="{_esc(family)}"')
        if rotate is not None:
            attrs.append(f'transform="rotate({rotate:g} {_fmt(x)} {_fmt(y)})"')
        self.body.append(f"<text {' '.join(attrs)}>{_esc(content)}</text>")

    def pill(
        self,
        x: float,
        y: float,
        label: str,
        *,
        fill: str = "#ffffff",
        stroke: str = BORDER,
        text_fill: str = TEXT,
        size: float = 10.0,
        weight: str = "500",
        pad_x: float = 7.0,
        height: float = 19.0,
        anchor: str = "start",
        opacity: float = 0.95,
    ) -> None:
        est_w = max(32.0, len(label) * size * 0.56 + 2 * pad_x)
        rx = x if anchor == "start" else x - est_w / 2 if anchor == "middle" else x - est_w
        ry = y - height / 2
        self.body.append(
            f'<rect x="{_fmt(rx)}" y="{_fmt(ry)}" width="{_fmt(est_w)}" '
            f'height="{_fmt(height)}" rx="4" fill="{fill}" fill-opacity="{opacity:g}" '
            f'stroke="{stroke}" stroke-width="0.9"/>'
        )
        tx = rx + est_w / 2
        self.text(
            tx,
            y + size * 0.35,
            label,
            size=size,
            weight=weight,
            fill=text_fill,
            anchor="middle",
        )

    def render(self) -> str:
        lines = [
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {self.width} {self.height}" '
            f'width="{self.width}" height="{self.height}" role="img" '
            f'aria-label="{_esc(self.aria_label)}" '
            f'font-family="{_esc(FONT)}">',
        ]
        if self.defs:
            lines.append("  <defs>")
            lines.extend(f"    {d}" for d in self.defs)
            lines.append("  </defs>")
        lines.append(
            f'  <rect x="0.5" y="0.5" width="{self.width - 1}" height="{self.height - 1}" '
            f'rx="8" fill="{BG}" stroke="{BORDER}" stroke-width="1"/>'
        )
        lines.append(
            f'  <text x="20" y="27" font-size="15" font-weight="600" fill="{TEXT}">'
            f"{_esc(self.title)}</text>"
        )
        lines.append(
            f'  <text x="20" y="45" font-size="11.5" fill="{MUTED}">{_esc(self.subtitle)}</text>'
        )
        lines.extend(f"  {item}" for item in self.body)
        lines.append("</svg>")
        return "\n".join(lines) + "\n"


@dataclass
class Panel:
    doc: SvgDoc
    x: float
    y: float
    w: float
    h: float
    xmin: float
    xmax: float
    ymin: float
    ymax: float
    clip_id: str
    y2min: float | None = None
    y2max: float | None = None

    def __post_init__(self) -> None:
        self.doc.add_def(
            f'<clipPath id="{self.clip_id}">'
            f'<rect x="{_fmt(self.x)}" y="{_fmt(self.y)}" '
            f'width="{_fmt(self.w)}" height="{_fmt(self.h)}"/>'
            f"</clipPath>"
        )

    def sx(self, v: float) -> float:
        return self.x + (v - self.xmin) / (self.xmax - self.xmin) * self.w

    def sy(self, v: float) -> float:
        return self.y + self.h - (v - self.ymin) / (self.ymax - self.ymin) * self.h

    def sy2(self, v: float) -> float:
        assert self.y2min is not None and self.y2max is not None
        return self.y + self.h - (v - self.y2min) / (self.y2max - self.y2min) * self.h

    def draw_axes(
        self,
        xticks: list[float],
        yticks: list[float],
        *,
        xfmt: Any = None,
        yfmt: Any = None,
        y2ticks: list[float] | None = None,
        y2fmt: Any = None,
        y_color: str = MUTED,
        y2_color: str = MUTED,
        vgrid: bool = False,
        show_x_labels: bool = True,
    ) -> None:
        xfmt = xfmt or (lambda v: f"{v:g}")
        yfmt = yfmt or (lambda v: f"{v:g}")
        for yt in yticks:
            py = self.sy(yt)
            self.doc.add(
                f'<line x1="{_fmt(self.x)}" y1="{_fmt(py)}" '
                f'x2="{_fmt(self.x + self.w)}" y2="{_fmt(py)}" '
                f'stroke="{GRID}" stroke-width="1"/>'
            )
            self.doc.text(self.x - 8, py + 3.5, yfmt(yt), size=10, fill=y_color, anchor="end")
        for xt in xticks:
            px = self.sx(xt)
            if vgrid:
                self.doc.add(
                    f'<line x1="{_fmt(px)}" y1="{_fmt(self.y)}" '
                    f'x2="{_fmt(px)}" y2="{_fmt(self.y + self.h)}" '
                    f'stroke="{GRID}" stroke-width="1"/>'
                )
            self.doc.add(
                f'<line x1="{_fmt(px)}" y1="{_fmt(self.y + self.h)}" '
                f'x2="{_fmt(px)}" y2="{_fmt(self.y + self.h + 4)}" '
                f'stroke="{AXIS}" stroke-width="1"/>'
            )
            if show_x_labels:
                self.doc.text(
                    px, self.y + self.h + 16, xfmt(xt), size=10, fill=MUTED, anchor="middle"
                )
        self.doc.add(
            f'<line x1="{_fmt(self.x)}" y1="{_fmt(self.y)}" '
            f'x2="{_fmt(self.x)}" y2="{_fmt(self.y + self.h)}" '
            f'stroke="{AXIS}" stroke-width="1"/>'
        )
        self.doc.add(
            f'<line x1="{_fmt(self.x)}" y1="{_fmt(self.y + self.h)}" '
            f'x2="{_fmt(self.x + self.w)}" y2="{_fmt(self.y + self.h)}" '
            f'stroke="{AXIS}" stroke-width="1"/>'
        )
        if y2ticks is not None:
            y2fmt = y2fmt or (lambda v: f"{v:g}")
            rx = self.x + self.w
            self.doc.add(
                f'<line x1="{_fmt(rx)}" y1="{_fmt(self.y)}" '
                f'x2="{_fmt(rx)}" y2="{_fmt(self.y + self.h)}" '
                f'stroke="{AXIS}" stroke-width="1"/>'
            )
            for yt in y2ticks:
                py = self.sy2(yt)
                self.doc.add(
                    f'<line x1="{_fmt(rx)}" y1="{_fmt(py)}" '
                    f'x2="{_fmt(rx + 4)}" y2="{_fmt(py)}" '
                    f'stroke="{AXIS}" stroke-width="1"/>'
                )
                self.doc.text(rx + 8, py + 3.5, y2fmt(yt), size=10, fill=y2_color, anchor="start")

    def polyline(
        self,
        xs: list[float] | np.ndarray,
        ys: list[float] | np.ndarray,
        *,
        stroke: str,
        width: float = 2.0,
        dash: str = "",
        opacity: float = 1.0,
        secondary: bool = False,
    ) -> None:
        yfn = self.sy2 if secondary else self.sy
        segments: list[list[str]] = []
        current: list[str] = []
        for xv, yv in zip(xs, ys, strict=True):
            if math.isfinite(float(xv)) and math.isfinite(float(yv)):
                current.append(f"{_fmt(self.sx(float(xv)))},{_fmt(yfn(float(yv)))}")
            elif current:
                segments.append(current)
                current = []
        if current:
            segments.append(current)
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        op_attr = f' stroke-opacity="{opacity:g}"' if opacity < 1.0 else ""
        for seg in segments:
            if len(seg) < 2:
                continue
            pts = " ".join(seg)
            self.doc.add(
                f'<polyline clip-path="url(#{self.clip_id})" fill="none" '
                f'stroke="{stroke}" stroke-width="{width:g}" stroke-linejoin="round" '
                f'stroke-linecap="round"{dash_attr}{op_attr} points="{pts}"/>'
            )


# ---------------------------------------------------------------------------
# Chart 1: decay-vs-window.svg
# ---------------------------------------------------------------------------


def chart_decay_vs_window() -> tuple[str, dict[str, Any]]:
    # Live rheon verification of steady-state weight_sum and gap_cap retention.
    rng = np.random.default_rng(7)
    n = 400
    df = pl.DataFrame(
        {
            "t": np.arange(n, dtype=float),
            "x": rng.standard_normal(n),
            "y": rng.standard_normal(n),
        }
    )
    specs = [
        rp.spec.ewridge(
            "exp", targets=["y"], features=["x"], clock="t", half_life=50.0, gap_cap=300.0
        ),
        rp.spec.ewridge(
            "dw",
            targets=["y"],
            features=["x"],
            clock="t",
            half_life=50.0,
            window_size=150.0,
            gap_cap=300.0,
        ),
        rp.spec.ewridge(
            "fw",
            targets=["y"],
            features=["x"],
            clock="t",
            half_life=float("inf"),
            window_size=150.0,
            gap_cap=300.0,
        ),
    ]
    tail = rp.ModelBank(specs).fit_predict(df).tail(1)
    w_exp = float(tail["exp"].struct.field("weight_sum")[0])
    w_dw = float(tail["dw"].struct.field("weight_sum")[0])
    w_fw = float(tail["fw"].struct.field("weight_sum")[0])

    # Verify gap_cap=40 single-step retention live in rheon across a 180-unit gap.
    # Row 0 learns weight 1.0 at t=0; row 1 decays row 0 across dt=180 and adds 1.0;
    # row 2's pre-update weight_sum minus 1.0 equals the exact retained fraction of row 0.
    gap_df = pl.DataFrame({"t": [0.0, 180.0, 180.0], "x": [1.0, 1.0, 1.0], "y": [1.0, 1.0, 1.0]})
    capped = rp.spec.ewridge(
        "capped", targets=["y"], features=["x"], clock="t", half_life=50.0, gap_cap=40.0
    )
    uncapped = rp.spec.ewridge(
        "uncapped", targets=["y"], features=["x"], clock="t", half_life=50.0, gap_cap=300.0
    )
    gap_out = rp.ModelBank([capped, uncapped]).fit_predict(gap_df)
    ret_capped = float(gap_out["capped"].struct.field("weight_sum")[2]) - 1.0
    ret_uncapped = float(gap_out["uncapped"].struct.field("weight_sum")[2]) - 1.0

    doc = SvgDoc(
        width=860,
        height=378,
        title="Exponential decay, hard windows, and gap_cap",
        subtitle=(
            "Past-row weight w(Δt) = 2^(−Δt / H) alongside live rheon weight_sum "
            "and single-step gap clamping"
        ),
        aria_label=(
            "Two-panel chart comparing exponential decay, decayed hard window, "
            "flat hard window, and gap_cap single-step retention"
        ),
    )

    # Left panel: weight vs clock age dt in [0, 240].
    p_left = Panel(
        doc, x=58, y=82, w=454, h=208, xmin=0, xmax=240, ymin=0.0, ymax=1.08, clip_id="c1l"
    )
    doc.text(
        58, 70, "Row weight vs. clock age (half_life=50, window_size=150)", size=12, weight="600"
    )
    p_left.draw_axes(
        xticks=[0, 50, 100, 150, 200, 240],
        yticks=[0.0, 0.25, 0.5, 0.75, 1.0],
        yfmt=lambda v: f"{v:.2f}",
    )

    ages = np.linspace(0.0, 240.0, 81)
    y_exp = 0.5 ** (ages / 50.0)
    ages_cut = np.concatenate([np.linspace(0.0, 150.0, 51), np.array([150.0, 240.0])])
    y_dw = np.concatenate([0.5 ** (np.linspace(0.0, 150.0, 51) / 50.0), np.array([0.0, 0.0])])
    ages_fw = np.array([0.0, 150.0, 150.0, 240.0])
    y_fw = np.array([1.0, 1.0, 0.0, 0.0])

    x150 = p_left.sx(150.0)
    doc.add(
        f'<line x1="{_fmt(x150)}" y1="{_fmt(p_left.y)}" x2="{_fmt(x150)}" '
        f'y2="{_fmt(p_left.y + p_left.h)}" stroke="{CRIMSON}" stroke-width="1.1" '
        f'stroke-dasharray="4,3" stroke-opacity="0.65"/>'
    )
    x50, y50 = p_left.sx(50.0), p_left.sy(0.5)
    doc.add(
        f'<line x1="{_fmt(p_left.x)}" y1="{_fmt(y50)}" x2="{_fmt(x50)}" y2="{_fmt(y50)}" '
        f'stroke="{BLUE}" stroke-width="1" stroke-dasharray="3,3" stroke-opacity="0.55"/>'
    )
    doc.add(
        f'<line x1="{_fmt(x50)}" y1="{_fmt(y50)}" x2="{_fmt(x50)}" '
        f'y2="{_fmt(p_left.y + p_left.h)}" stroke="{BLUE}" stroke-width="1" '
        f'stroke-dasharray="3,3" stroke-opacity="0.55"/>'
    )

    p_left.polyline(ages_fw, y_fw, stroke=GREEN, width=2.2)
    p_left.polyline(ages, y_exp, stroke=BLUE, width=2.4)
    p_left.polyline(ages_cut, y_dw, stroke=CRIMSON, width=2.2, dash="6,3")

    doc.add(
        f'<circle cx="{_fmt(x50)}" cy="{_fmt(y50)}" r="3.8" fill="{BLUE}" '
        f'stroke="{BG}" stroke-width="1.3"/>'
    )
    y150 = p_left.sy(0.125)
    doc.add(
        f'<circle cx="{_fmt(x150)}" cy="{_fmt(y150)}" r="3.8" fill="{CRIMSON}" '
        f'stroke="{BG}" stroke-width="1.3"/>'
    )
    doc.pill(
        x50 + 10,
        y50 - 8,
        "half_life = 50 → weight 0.50",
        stroke=BLUE,
        text_fill=BLUE,
        size=9.6,
    )
    doc.pill(
        x150 + 8,
        p_left.sy(0.42),
        "window_size = 150",
        stroke=CRIMSON,
        text_fill=CRIMSON,
        size=9.6,
        weight="600",
    )
    doc.text(x150 + 10, p_left.sy(0.28), "Evicts 0.125 → 0", size=9.6, fill=MUTED)
    doc.text(
        p_left.x + p_left.w / 2,
        324,
        "Elapsed clock age Δt",
        size=11,
        weight="600",
        anchor="middle",
    )
    doc.text(
        18,
        p_left.y + p_left.h / 2,
        "Row weight w(Δt)",
        size=11,
        weight="600",
        anchor="middle",
        rotate=-90,
    )

    # Right panel: gap_cap = 40 clamp across single-step gaps dt in [0, 180].
    p_right = Panel(
        doc, x=568, y=82, w=268, h=208, xmin=0, xmax=180, ymin=0.0, ymax=1.08, clip_id="c1r"
    )
    doc.text(568, 70, "Single-step retention (gap_cap=40)", size=12, weight="600")
    x40 = p_right.sx(40.0)
    doc.add(
        f'<rect x="{_fmt(x40)}" y="{_fmt(p_right.y)}" '
        f'width="{_fmt(p_right.x + p_right.w - x40)}" height="{_fmt(p_right.h)}" '
        f'fill="#fff8c5" fill-opacity="0.55"/>'
    )
    p_right.draw_axes(
        xticks=[0, 40, 90, 135, 180],
        yticks=[0.0, 0.25, 0.5, 0.75, 1.0],
        yfmt=lambda v: f"{v:.2f}",
    )
    doc.add(
        f'<line x1="{_fmt(x40)}" y1="{_fmt(p_right.y)}" x2="{_fmt(x40)}" '
        f'y2="{_fmt(p_right.y + p_right.h)}" stroke="{AMBER}" stroke-width="1.1" '
        f'stroke-dasharray="4,3"/>'
    )

    gaps = np.linspace(0.0, 180.0, 61)
    y_uncap = 0.5 ** (gaps / 50.0)
    y_cap = 0.5 ** (np.minimum(gaps, 40.0) / 50.0)
    p_right.polyline(gaps, y_uncap, stroke=SLATE, width=1.9, dash="5,3")
    p_right.polyline(gaps, y_cap, stroke=AMBER, width=2.5)

    x180 = p_right.sx(180.0)
    doc.add(
        f'<circle cx="{_fmt(x180)}" cy="{_fmt(p_right.sy(ret_capped))}" r="3.8" '
        f'fill="{AMBER}" stroke="{BG}" stroke-width="1.3"/>'
    )
    doc.add(
        f'<circle cx="{_fmt(x180)}" cy="{_fmt(p_right.sy(ret_uncapped))}" r="3.5" '
        f'fill="{SLATE}" stroke="{BG}" stroke-width="1.2"/>'
    )
    doc.pill(
        p_right.sx(116.0),
        p_right.sy(0.76),
        f"Clamped: {ret_capped:.3f}",
        stroke=AMBER,
        text_fill=AMBER,
        size=9.6,
        weight="600",
        anchor="middle",
    )
    doc.pill(
        p_right.sx(130.0),
        p_right.sy(0.37),
        f"Uncapped at 180: {ret_uncapped:.3f}",
        stroke=SLATE,
        text_fill=MUTED,
        size=9.3,
        anchor="middle",
    )
    doc.text(
        p_right.x + p_right.w / 2,
        324,
        "Raw single-step gap Δt",
        size=11,
        weight="600",
        anchor="middle",
    )

    # Bottom legend bar (spacious and zero overlap).
    ly = 355.0
    legend_items = [
        (24.0, BLUE, "", f"Exponential H=50 (W={w_exp:.1f})"),
        (206.0, CRIMSON, "6,3", f"Decayed window H=50, w=150 (W={w_dw:.1f})"),
        (446.0, GREEN, "", f"Flat window H=∞, w=150 (W={w_fw:.0f})"),
        (658.0, AMBER, "", "gap_cap=40"),
        (756.0, SLATE, "5,3", "Uncapped"),
    ]
    for lx, col, dash, lbl in legend_items:
        d_attr = f' stroke-dasharray="{dash}"' if dash else ""
        doc.add(
            f'<line x1="{_fmt(lx)}" y1="{_fmt(ly - 3.5)}" x2="{_fmt(lx + 16)}" '
            f'y2="{_fmt(ly - 3.5)}" stroke="{col}" stroke-width="2.4"{d_attr}/>'
        )
        doc.text(lx + 21, ly, lbl, size=9.8, fill=TEXT)

    return doc.render(), {
        "w_exp": round(w_exp, 2),
        "w_dw": round(w_dw, 2),
        "w_fw": round(w_fw, 2),
        "ret_capped": round(ret_capped, 3),
        "ret_uncapped": round(ret_uncapped, 3),
    }


# ---------------------------------------------------------------------------
# Chart 2: causal-embargo-timeline.svg
# ---------------------------------------------------------------------------


def chart_causal_embargo_timeline() -> tuple[str, dict[str, Any]]:
    rng = np.random.default_rng(11)
    n = 41
    t_vals = np.arange(n, dtype=float)
    df = pl.DataFrame(
        {
            "t": t_vals,
            "x": rng.standard_normal(n),
            "y": rng.standard_normal(n),
        }
    )
    fwd = rp.ops.ewm_mean(
        "y", half_life=float("inf"), window_size=10.0, reverse=True, closed="left"
    ).alias("fwd_y")
    spec = rp.spec.ewridge(
        "emb",
        targets=[fwd],
        features=["x"],
        clock="t",
        half_life=50.0,
        gap_cap=50.0,
        embargo=10.0,
        emit_clocks=True,
    )
    out = df.rheon.fit_predict([spec]).rheon.unnest([spec])
    scored = out["scored_clock"].to_numpy()
    learned_raw = out["learned_clock"].to_list()
    learned = np.array([np.nan if v is None else float(v) for v in learned_raw])
    n_null_learned = sum(v is None for v in learned_raw)
    first_release = next(i for i, v in enumerate(learned_raw) if v is not None)

    doc = SvgDoc(
        width=860,
        height=430,
        title="Causal embargo timeline for forward-looking targets",
        subtitle=(
            "Live rheon emit_clocks=True fit (window_size=10, embargo=10): "
            "predict immediately, buffer until forward window closes, then learn"
        ),
        aria_label=(
            "Two-band causal embargo diagram showing sample row lifecycles above "
            "and live scored_clock versus learned_clock timestamps below"
        ),
    )

    tx0, tw = 74.0, 616.0
    tmax = 35.0

    def sx_top(v: float) -> float:
        return tx0 + (v / tmax) * tw

    doc.text(
        20,
        70,
        "1. Row lifecycle under window_size = 10, embargo = 10 (snapshot at clock t = 20)",
        size=12,
        weight="600",
    )
    doc.add(
        f'<rect x="{_fmt(tx0)}" y="80" width="{_fmt(tw)}" height="100" rx="4" '
        f'fill="#f6f8fa" stroke="{GRID}" stroke-width="1"/>'
    )
    for tick in range(0, 36, 5):
        px = sx_top(tick)
        doc.add(
            f'<line x1="{_fmt(px)}" y1="80" x2="{_fmt(px)}" y2="180" '
            f'stroke="{GRID}" stroke-width="1"/>'
        )
    x20 = sx_top(20.0)
    doc.add(
        f'<line x1="{_fmt(x20)}" y1="78" x2="{_fmt(x20)}" y2="182" '
        f'stroke="{CRIMSON}" stroke-width="1.5" stroke-dasharray="4,3"/>'
    )
    doc.pill(
        x20,
        85,
        "Now: t = 20",
        fill="#ffebe9",
        stroke=CRIMSON,
        text_fill=CRIMSON,
        size=9.5,
        weight="600",
        anchor="middle",
    )

    lanes = [
        (110.0, 5.0, 15.0, "Row t=5", "Learned before t=20", GREEN),
        (138.0, 10.0, 20.0, "Row t=10", "Releases at t=20", GREEN),
        (166.0, 15.0, 25.0, "Row t=15", "Held (zero leakage)", AMBER),
    ]
    for ly, t_start, t_end, row_lbl, status_lbl, st_col in lanes:
        doc.text(tx0 - 8, ly + 3.5, row_lbl, size=10, weight="600", fill=TEXT, anchor="end")
        p0, p1 = sx_top(t_start), sx_top(t_end)
        doc.add(
            f'<rect x="{_fmt(p0)}" y="{_fmt(ly - 6.5)}" width="{_fmt(p1 - p0)}" height="13" '
            f'rx="3" fill="#fff8c5" stroke="{AMBER}" stroke-width="1.2"/>'
        )
        doc.text(
            (p0 + p1) / 2,
            ly + 3.2,
            f"hold [{int(t_start)}, {int(t_end)}]",
            size=9.2,
            fill=AMBER,
            weight="500",
            anchor="middle",
        )
        doc.add(
            f'<circle cx="{_fmt(p0)}" cy="{_fmt(ly)}" r="5" fill="{BLUE}" '
            f'stroke="{BG}" stroke-width="1.3"/>'
        )
        d = 5.6
        pts = (
            f"{_fmt(p1)},{_fmt(ly - d)} {_fmt(p1 + d)},{_fmt(ly)} "
            f"{_fmt(p1)},{_fmt(ly + d)} {_fmt(p1 - d)},{_fmt(ly)}"
        )
        doc.add(f'<polygon points="{pts}" fill="{GREEN}" stroke="{BG}" stroke-width="1.2"/>')
        doc.text(tx0 + tw + 12, ly + 3.5, status_lbl, size=10, weight="600", fill=st_col)

    # Legend strip between bands.
    doc.add(f'<circle cx="74" cy="197" r="4.5" fill="{BLUE}"/>')
    doc.text(84, 200.5, "Predict immediately from learned state (≤ t − 10)", size=10, fill=TEXT)
    doc.add(
        f'<rect x="358" y="192" width="16" height="10" rx="2" fill="#fff8c5" '
        f'stroke="{AMBER}" stroke-width="1.1"/>'
    )
    doc.text(380, 200.5, "Held while forward target accumulates", size=10, fill=TEXT)
    px_d, py_d, dd = 610.0, 197.0, 5.0
    doc.add(
        f'<polygon points="{_fmt(px_d)},{_fmt(py_d - dd)} {_fmt(px_d + dd)},{_fmt(py_d)} '
        f'{_fmt(px_d)},{_fmt(py_d + dd)} {_fmt(px_d - dd)},{_fmt(py_d)}" fill="{GREEN}"/>'
    )
    doc.text(620, 200.5, "Released into learning at t + 10", size=10, fill=TEXT)

    # Bottom band: live rheon emit_clocks=True plot.
    p_bot = Panel(doc, x=74, y=236, w=746, h=146, xmin=0, xmax=35, ymin=0, ymax=36, clip_id="c2b")
    doc.text(
        20,
        226,
        "2. Live rheon emit_clocks=True output: scored_clock vs. learned_clock",
        size=12,
        weight="600",
    )

    doc.add(
        f'<rect clip-path="url(#c2b)" x="{_fmt(p_bot.sx(0))}" y="{_fmt(p_bot.y)}" '
        f'width="{_fmt(p_bot.sx(10) - p_bot.sx(0))}" height="{_fmt(p_bot.h)}" fill="#f6f8fa"/>'
    )
    mask = (t_vals >= 10) & (t_vals <= 35)
    ts_m, sc_m, ln_m = t_vals[mask], scored[mask], learned[mask]
    poly_pts = [f"{_fmt(p_bot.sx(x))},{_fmt(p_bot.sy(y))}" for x, y in zip(ts_m, sc_m, strict=True)]
    poly_pts += [
        f"{_fmt(p_bot.sx(x))},{_fmt(p_bot.sy(y))}"
        for x, y in zip(ts_m[::-1], ln_m[::-1], strict=True)
    ]
    doc.add(
        f'<polygon clip-path="url(#c2b)" fill="#fff8c5" fill-opacity="0.72" '
        f'points="{" ".join(poly_pts)}"/>'
    )

    p_bot.draw_axes(xticks=[0, 5, 10, 15, 20, 25, 30, 35], yticks=[0, 10, 20, 30], vgrid=True)
    sub = t_vals <= 35
    p_bot.polyline(t_vals[sub], scored[sub], stroke=BLUE, width=2.4)
    p_bot.polyline(t_vals[sub], learned[sub], stroke=GREEN, width=2.4)

    x25 = p_bot.sx(25.0)
    y25_top, y25_bot = p_bot.sy(25.0), p_bot.sy(15.0)
    doc.add(
        f'<line x1="{_fmt(x25)}" y1="{_fmt(y25_top)}" x2="{_fmt(x25)}" y2="{_fmt(y25_bot)}" '
        f'stroke="{AMBER}" stroke-width="1.9"/>'
    )
    doc.add(f'<circle cx="{_fmt(x25)}" cy="{_fmt(y25_top)}" r="3.5" fill="{BLUE}"/>')
    doc.add(f'<circle cx="{_fmt(x25)}" cy="{_fmt(y25_bot)}" r="3.5" fill="{GREEN}"/>')
    doc.pill(
        x25 + 8,
        p_bot.sy(21.2),
        "10-unit embargo",
        fill="#fff8c5",
        stroke=AMBER,
        text_fill=AMBER,
        size=9.4,
        weight="600",
        pad_x=5.5,
        height=17.5,
    )
    doc.pill(
        p_bot.sx(5.0),
        p_bot.sy(20.5),
        "learned_clock = null",
        stroke=BORDER,
        text_fill=MUTED,
        size=9.4,
        anchor="middle",
    )
    doc.text(p_bot.sx(11.8), p_bot.sy(23.5), "scored_clock = t", size=10.5, weight="600", fill=BLUE)
    doc.text(
        p_bot.sx(24.0), p_bot.sy(7.0), "learned_clock = t − 10", size=10.5, weight="600", fill=GREEN
    )

    doc.text(p_bot.x + p_bot.w / 2, 416, "Stream clock t", size=11, weight="600", anchor="middle")
    doc.text(
        22, p_bot.y + p_bot.h / 2, "Clock value", size=11, weight="600", anchor="middle", rotate=-90
    )

    return doc.render(), {
        "n_rows": n,
        "n_null_learned": n_null_learned,
        "first_release_t": float(t_vals[first_release]),
        "t20_learned": float(learned[20]),
        "t30_learned": float(learned[30]),
    }


# ---------------------------------------------------------------------------
# Chart 3: regime-break-monitoring.svg
# ---------------------------------------------------------------------------


def chart_regime_break_monitoring() -> tuple[str, dict[str, Any]]:
    rng = np.random.default_rng(5)
    n, shift_at = 4_000, 2_000
    idx = np.arange(n, dtype=float)
    after = idx >= shift_at
    x0, x1, eps = rng.standard_normal((3, n))
    x0_s, x1_s = 0.5 * x0, 0.5 * x1
    # Planted regime shift at row 2,000: slope flip (+1 -> -1), level shift, and 1.5x noise jump.
    y = (
        np.where(after, 3.0, 0.0)
        + 0.6 * x0_s
        + np.where(after, -1.0, 1.0) * x1_s
        + eps * np.where(after, 0.6, 0.4)
    )
    df = pl.DataFrame({"row": idx, "x0": x0_s, "x1": x1_s, "y": y})
    specs = [
        rp.spec.ewridge(
            "reg",
            targets=["y"],
            features=["x0", "x1"],
            half_life=150.0,
            emit_breaks=True,
            conformal=0.9,
        ),
        rp.spec.bocpd(
            "cp",
            features=["y"],
            hazard_rows=1000.0,
            degrees_of_freedom_prior=10.0,
            covariance_prior=[2.5],
        ),
    ]
    out = df.rheon.fit_predict(specs)
    reg = out["reg"].struct
    cp = out["cp"].struct

    bw = reg.field("break_wald_y").to_numpy().astype(float)
    width = (reg.field("hi_y") - reg.field("lo_y")).to_numpy().astype(float)
    run_mode = cp.field("run_mode").to_numpy().astype(float)
    p_change = cp.field("p_change").to_numpy().astype(float)

    bw_thresh = 21.1
    bw_cross = int(np.flatnonzero((idx >= shift_at) & (bw > bw_thresh))[0])
    bw_peak = float(np.nanmax(bw[shift_at : shift_at + 500]))
    w_pre = float(np.nanmean(width[1200:2000]))
    w_peak = float(np.nanmax(width[2000:2400]))
    w_post = float(np.nanmean(width[3000:4000]))
    pc_shift = float(p_change[shift_at])
    rm_before = int(run_mode[shift_at])
    rm_after = int(run_mode[shift_at + 1])

    doc = SvgDoc(
        width=860,
        height=466,
        title="Streaming regime-break monitoring: ewridge diagnostics and bocpd",
        subtitle=(
            "Live rheon run (4,000 rows): planted slope flip, level shift, "
            "and 1.5× noise jump at row 2,000"
        ),
        aria_label=(
            "Two stacked panels showing ewridge break_wald and 90% conformal interval width "
            "above, and bocpd run_mode and p_change below, across a regime shift at row 2,000"
        ),
    )

    keep_rows = (1999, 2000, 2001, 2002, 2005)
    ds_bw = _downsample_series(n, 36, bw, keep=keep_rows)
    ds_w = _downsample_series(n, 36, width, keep=keep_rows)
    ds_rm = _downsample_series(n, 160, run_mode, keep=keep_rows)
    ds_pc = _downsample_series(n, 36, p_change, keep=keep_rows)

    # Top panel: break_wald (left axis) & 90% conformal width (right axis).
    p_top = Panel(
        doc,
        x=66,
        y=84,
        w=720,
        h=144,
        xmin=0,
        xmax=4000,
        ymin=0,
        ymax=1040,
        y2min=0,
        y2max=10.4,
        clip_id="c3t",
    )
    doc.text(
        66,
        72,
        "ewridge (half_life=150): break_wald & adaptive 90% conformal interval width",
        size=12,
        weight="600",
    )
    p_top.draw_axes(
        xticks=[0, 500, 1000, 1500, 2000, 2500, 3000, 3500, 4000],
        yticks=[0, 300, 600, 900],
        y2ticks=[0, 3, 6, 9],
        xfmt=lambda v: f"{int(v):,}",
        yfmt=lambda v: f"{int(v)}",
        y2fmt=lambda v: f"{v:.0f}",
        y_color=BLUE,
        y2_color=PURPLE,
        show_x_labels=False,
    )

    y_crit = p_top.sy(bw_thresh)
    doc.add(
        f'<line x1="{_fmt(p_top.x)}" y1="{_fmt(y_crit)}" '
        f'x2="{_fmt(p_top.x + p_top.w)}" y2="{_fmt(y_crit)}" '
        f'stroke="{CRIMSON}" stroke-width="1.1" stroke-dasharray="3,3" stroke-opacity="0.75"/>'
    )
    x_shift = p_top.sx(shift_at)
    doc.add(
        f'<line x1="{_fmt(x_shift)}" y1="{_fmt(p_top.y)}" '
        f'x2="{_fmt(x_shift)}" y2="{_fmt(p_top.y + p_top.h)}" '
        f'stroke="{CRIMSON}" stroke-width="1.3" stroke-dasharray="4,3"/>'
    )

    p_top.polyline(idx[ds_w], width[ds_w], stroke=PURPLE, width=1.9, secondary=True)
    p_top.polyline(idx[ds_bw], bw[ds_bw], stroke=BLUE, width=2.2)

    doc.pill(
        x_shift,
        p_top.sy(970),
        "Planted shift (row 2,000)",
        fill="#ffebe9",
        stroke=CRIMSON,
        text_fill=CRIMSON,
        size=9.5,
        weight="600",
        anchor="middle",
    )
    doc.pill(
        p_top.sx(3220),
        p_top.sy(850),
        f"break_wald > 21.1 at row {bw_cross:,} (peak {bw_peak:.0f})",
        stroke=BLUE,
        text_fill=BLUE,
        size=9.4,
        anchor="middle",
    )
    doc.pill(
        p_top.sx(3330),
        p_top.sy2(5.1),
        f"90% width: {w_pre:.2f} → {w_post:.2f} ({w_post / w_pre:.2f}×)",
        stroke=PURPLE,
        text_fill=PURPLE,
        size=9.4,
        anchor="middle",
    )

    doc.add(
        f'<rect x="78" y="92" width="234" height="44" rx="4" '
        f'fill="{BG}" fill-opacity="0.95" stroke="{BORDER}" stroke-width="0.9"/>'
    )
    doc.add(f'<line x1="88" y1="106" x2="106" y2="106" stroke="{BLUE}" stroke-width="2.2"/>')
    doc.text(112, 109.5, "break_wald_y (left; 0.01% χ² = 21.1)", size=9.6, fill=TEXT)
    doc.add(f'<line x1="88" y1="124" x2="106" y2="124" stroke="{PURPLE}" stroke-width="2.0"/>')
    doc.text(112, 127.5, "90% conformal width (right axis)", size=9.6, fill=TEXT)

    doc.text(
        18,
        p_top.y + p_top.h / 2,
        "break_wald",
        size=10.5,
        weight="600",
        fill=BLUE,
        anchor="middle",
        rotate=-90,
    )
    doc.text(
        838,
        p_top.y + p_top.h / 2,
        "90% width",
        size=10.5,
        weight="600",
        fill=PURPLE,
        anchor="middle",
        rotate=90,
    )

    # Bottom panel: bocpd run_mode (left axis) & p_change (right axis).
    p_bot = Panel(
        doc,
        x=66,
        y=266,
        w=720,
        h=144,
        xmin=0,
        xmax=4000,
        ymin=0,
        ymax=2250,
        y2min=0.0,
        y2max=0.75,
        clip_id="c3b",
    )
    doc.text(
        66,
        254,
        "bocpd (hazard_rows=1000): posterior run_mode & changepoint probability p_change",
        size=12,
        weight="600",
    )
    p_bot.draw_axes(
        xticks=[0, 500, 1000, 1500, 2000, 2500, 3000, 3500, 4000],
        yticks=[0, 500, 1000, 1500, 2000],
        y2ticks=[0.0, 0.25, 0.50, 0.75],
        xfmt=lambda v: f"{int(v):,}",
        yfmt=lambda v: f"{int(v):,}",
        y2fmt=lambda v: f"{v:.2f}",
        y_color=GREEN,
        y2_color=CRIMSON,
    )
    doc.add(
        f'<line x1="{_fmt(x_shift)}" y1="{_fmt(p_bot.y)}" '
        f'x2="{_fmt(x_shift)}" y2="{_fmt(p_bot.y + p_bot.h)}" '
        f'stroke="{CRIMSON}" stroke-width="1.3" stroke-dasharray="4,3"/>'
    )

    p_bot.polyline(
        idx[ds_pc], p_change[ds_pc], stroke=CRIMSON, width=1.6, opacity=0.85, secondary=True
    )
    p_bot.polyline(idx[ds_rm], run_mode[ds_rm], stroke=GREEN, width=2.3)

    doc.add(
        f'<circle cx="{_fmt(p_bot.sx(shift_at))}" cy="{_fmt(p_bot.sy2(pc_shift))}" r="4.0" '
        f'fill="{CRIMSON}" stroke="{BG}" stroke-width="1.2"/>'
    )
    doc.pill(
        p_bot.sx(2920),
        p_bot.sy2(0.63),
        f"Row 2,000 → 2,001: p_change={pc_shift:.2f}, run_mode {rm_before:,} → {rm_after}",
        fill="#ffebe9",
        stroke=CRIMSON,
        text_fill=CRIMSON,
        size=9.4,
        weight="600",
        anchor="middle",
    )

    doc.add(
        f'<rect x="78" y="274" width="212" height="44" rx="4" '
        f'fill="{BG}" fill-opacity="0.95" stroke="{BORDER}" stroke-width="0.9"/>'
    )
    doc.add(f'<line x1="88" y1="288" x2="106" y2="288" stroke="{GREEN}" stroke-width="2.3"/>')
    doc.text(112, 291.5, "run_mode (left axis)", size=9.6, fill=TEXT)
    doc.add(f'<line x1="88" y1="306" x2="106" y2="306" stroke="{CRIMSON}" stroke-width="1.8"/>')
    doc.text(112, 309.5, "p_change (right axis)", size=9.6, fill=TEXT)

    doc.text(
        18,
        p_bot.y + p_bot.h / 2,
        "run_mode",
        size=10.5,
        weight="600",
        fill=GREEN,
        anchor="middle",
        rotate=-90,
    )
    doc.text(
        838,
        p_bot.y + p_bot.h / 2,
        "p_change",
        size=10.5,
        weight="600",
        fill=CRIMSON,
        anchor="middle",
        rotate=90,
    )
    doc.text(p_bot.x + p_bot.w / 2, 448, "Row index", size=11, weight="600", anchor="middle")

    return doc.render(), {
        "bw_cross": bw_cross,
        "bw_peak": round(bw_peak, 1),
        "width_pre": round(w_pre, 2),
        "width_peak": round(w_peak, 2),
        "width_post": round(w_post, 2),
        "p_change_2000": round(pc_shift, 3),
        "run_mode_drop": f"{rm_before}->{rm_after}",
    }


# ---------------------------------------------------------------------------
# Chart 4: ring-anomalies.svg
# ---------------------------------------------------------------------------


def chart_ring_anomalies() -> tuple[str, dict[str, Any]]:
    rng = np.random.default_rng(14)
    n = 4_000
    ang = rng.uniform(0.0, 2.0 * np.pi, n)
    u = 3.0 * np.cos(ang) + 0.22 * rng.standard_normal(n)
    v = 3.0 * np.sin(ang) + 0.22 * rng.standard_normal(n)

    inner_idx = [1500, 2000, 2500, 3000, 3400, 3800]
    outer_idx = [1700, 2200, 2700, 3200, 3600, 3900]
    for k, i in enumerate(inner_idx):
        a = 2.0 * np.pi * k / len(inner_idx)
        u[i], v[i] = 0.42 * np.cos(a), 0.42 * np.sin(a)
    for k, i in enumerate(outer_idx):
        a = 2.0 * np.pi * k / len(outer_idx) + 0.42
        u[i], v[i] = 5.0 * np.cos(a), 5.0 * np.sin(a)

    df = pl.DataFrame({"row": np.arange(n), "u": u, "v": v})
    specs = [
        rp.spec.ew_cov(
            "mv", features=["u", "v"], half_life=1000.0, stats=["mahal"], precision_prior=1e-6
        ),
        rp.spec.random_cut_forest(
            "rcf", features=["u", "v"], n_trees=40, tree_size=256, min_weight=32.0, seed=1
        ),
    ]
    out = df.rheon.fit_predict(specs)
    mahal = out["mv"].struct.field("mahal").to_numpy().astype(float)
    rcf = out["rcf"].struct.field("score").to_numpy().astype(float)

    anom_set = set(inner_idx + outer_idx)
    norm_mask = np.array([(i >= 500 and i not in anom_set) for i in range(n)])
    mv_p99 = float(np.nanquantile(mahal[norm_mask], 0.99))
    rcf_p99 = float(np.nanquantile(rcf[norm_mask], 0.99))

    mv_in = [float(mahal[i]) for i in inner_idx]
    mv_out = [float(mahal[i]) for i in outer_idx]
    rcf_in = [float(rcf[i]) for i in inner_idx]
    rcf_out = [float(rcf[i]) for i in outer_idx]

    mv_in_hit = sum(val > mv_p99 for val in mv_in)
    mv_out_hit = sum(val > mv_p99 for val in mv_out)
    rcf_in_hit = sum(val > rcf_p99 for val in rcf_in)
    rcf_out_hit = sum(val > rcf_p99 for val in rcf_out)

    # Compact deterministic subsample of normal ring points rendered as one SVG path.
    normal_indices = [i for i in range(500, n, 11) if i not in anom_set]

    doc = SvgDoc(
        width=860,
        height=462,
        title="Ring-shaped stream: parametric ew_cov vs. streaming random_cut_forest",
        subtitle=(
            "Live rheon run (4,000 rows, radius 3 ring): 6 interior center-hole anomalies "
            "and 6 exterior anomalies scored against normal p99"
        ),
        aria_label=(
            "Side-by-side scatter plots showing ew_cov Mahalanobis distance missing all "
            "center-hole anomalies while random_cut_forest flags all interior and "
            "exterior anomalies"
        ),
    )

    # Unified legend bar above both panels.
    doc.add(f'<circle cx="136" cy="64" r="3.2" fill="{SLATE}" fill-opacity="0.55"/>')
    doc.text(145, 67.5, "Normal ring rows", size=10.5, fill=TEXT)
    px_d, py_d, dd = 278.0, 64.0, 5.2
    doc.add(
        f'<polygon points="{_fmt(px_d)},{_fmt(py_d - dd)} {_fmt(px_d + dd)},{_fmt(py_d)} '
        f'{_fmt(px_d)},{_fmt(py_d + dd)} {_fmt(px_d - dd)},{_fmt(py_d)}" '
        f'fill="{CRIMSON}" stroke="{BG}" stroke-width="1"/>'
    )
    doc.text(289, 67.5, "Planted anomaly flagged (> normal p99)", size=10.5, fill=TEXT)
    doc.add(f'<circle cx="534" cy="64" r="5" fill="#fff8c5" stroke="{AMBER}" stroke-width="2.1"/>')
    doc.text(545, 67.5, "Planted anomaly missed (≤ normal p99)", size=10.5, fill=TEXT)

    panels_cfg = [
        (
            "c4l",
            72.0,
            f"ew_cov (mahal) — center {mv_in_hit}/6, outer {mv_out_hit}/6",
            mahal,
            mv_p99,
            (
                f"p99 = {mv_p99:.2f} | center mean = {np.mean(mv_in):.2f} (missed) | "
                f"outer mean = {np.mean(mv_out):.2f}"
            ),
            True,
        ),
        (
            "c4r",
            488.0,
            f"random_cut_forest — center {rcf_in_hit}/6, outer {rcf_out_hit}/6",
            rcf,
            rcf_p99,
            (
                f"p99 = {rcf_p99:.1f} | center mean = {np.mean(rcf_in):.1f} (flagged) | "
                f"outer mean = {np.mean(rcf_out):.1f}"
            ),
            False,
        ),
    ]

    for clip_id, px0, ptitle, scores, thresh, footer_txt, is_mahal in panels_cfg:
        panel = Panel(
            doc,
            x=px0,
            y=100,
            w=296,
            h=296,
            xmin=-6.2,
            xmax=6.2,
            ymin=-6.2,
            ymax=6.2,
            clip_id=clip_id,
        )
        doc.text(px0 + 148, 90, ptitle, size=12, weight="600", anchor="middle")
        panel.draw_axes(xticks=[-6, -3, 0, 3, 6], yticks=[-6, -3, 0, 3, 6], vgrid=True)
        if is_mahal:
            r_px = (3.45 / 12.4) * 296.0
            doc.add(
                f'<circle clip-path="url(#{clip_id})" cx="{_fmt(panel.sx(0))}" '
                f'cy="{_fmt(panel.sy(0))}" r="{_fmt(r_px)}" fill="{BLUE}" '
                f'fill-opacity="0.06" stroke="{BLUE}" stroke-width="1.1" stroke-dasharray="4,3"/>'
            )

        # Single compact SVG path with round linecaps renders crisp scatter dots cleanly.
        d_cmds = "".join(
            f"M{_fmt(panel.sx(u[i]))},{_fmt(panel.sy(v[i]))}h0.1" for i in normal_indices
        )
        doc.add(
            f'<path clip-path="url(#{clip_id})" fill="none" stroke="{SLATE}" '
            f'stroke-opacity="0.48" stroke-width="4.0" stroke-linecap="round" d="{d_cmds}"/>'
        )

        for i in inner_idx + outer_idx:
            cx, cy = panel.sx(u[i]), panel.sy(v[i])
            if scores[i] > thresh:
                d = 5.4
                pts = (
                    f"{_fmt(cx)},{_fmt(cy - d)} {_fmt(cx + d)},{_fmt(cy)} "
                    f"{_fmt(cx)},{_fmt(cy + d)} {_fmt(cx - d)},{_fmt(cy)}"
                )
                doc.add(
                    f'<polygon clip-path="url(#{clip_id})" points="{pts}" '
                    f'fill="{CRIMSON}" stroke="{BG}" stroke-width="1.1"/>'
                )
            else:
                doc.add(
                    f'<circle clip-path="url(#{clip_id})" cx="{_fmt(cx)}" cy="{_fmt(cy)}" '
                    f'r="5.0" fill="#fff8c5" stroke="{AMBER}" stroke-width="2.0"/>'
                )

        if is_mahal:
            doc.pill(
                panel.sx(0),
                panel.sy(1.42),
                "Missed: lowest mahal",
                fill="#fff8c5",
                stroke=AMBER,
                text_fill=AMBER,
                size=8.8,
                weight="600",
                pad_x=5.0,
                height=16.5,
                anchor="middle",
            )
        else:
            doc.pill(
                panel.sx(0),
                panel.sy(1.42),
                "All 6 isolated (> p99)",
                fill="#ffebe9",
                stroke=CRIMSON,
                text_fill=CRIMSON,
                size=8.8,
                weight="600",
                pad_x=5.0,
                height=16.5,
                anchor="middle",
            )

        doc.text(px0 + 148, 426, "Feature u", size=10.5, weight="600", anchor="middle")
        doc.text(
            px0 - 40,
            panel.y + panel.h / 2,
            "Feature v",
            size=10.5,
            weight="600",
            anchor="middle",
            rotate=-90,
        )
        doc.text(px0 + 148, 446, footer_txt, size=9.6, fill=MUTED, anchor="middle")

    return doc.render(), {
        "mv_p99": round(mv_p99, 3),
        "mv_inner_flagged": f"{mv_in_hit}/6",
        "mv_outer_flagged": f"{mv_out_hit}/6",
        "rcf_p99": round(rcf_p99, 2),
        "rcf_inner_flagged": f"{rcf_in_hit}/6",
        "rcf_outer_flagged": f"{rcf_out_hit}/6",
    }


# ---------------------------------------------------------------------------
# Chart 5: drift-tracking-comparison.svg
# ---------------------------------------------------------------------------


def chart_drift_tracking_comparison() -> tuple[str, dict[str, Any]]:
    rng = np.random.default_rng(19)
    n = 3_000
    t = np.arange(n, dtype=float)
    # Ramp (+0.5 -> +1.5), abrupt regime jump at row 1,500 (-0.5 -> -0.2), plus outlier shocks.
    true_slope = np.where(t < 1500, 0.5 + 1.0 * (t / 1500.0), -0.5 + 0.3 * ((t - 1500.0) / 1500.0))
    x = rng.standard_normal(n) * np.where(t < 1500, 0.65, 1.25)
    y = 0.2 + true_slope * x + 0.5 * rng.standard_normal(n)

    # Scattered heavy target outliers + concentrated outlier burst around rows 920-931.
    outlier_idx = rng.choice(np.arange(250, n), size=36, replace=False)
    y[outlier_idx] += rng.choice([-1.0, 1.0], size=36) * rng.uniform(9.5, 14.0, size=36)
    burst = np.arange(920, 932)
    x[burst] = np.abs(x[burst]) + 1.0
    y[burst] += 10.8

    df = pl.DataFrame({"t": t, "x": x, "y": y})
    specs = [
        rp.spec.ewridge("inf", targets=["y"], features=["x"], half_life=float("inf"), coef_every=0),
        rp.spec.ewridge("ew", targets=["y"], features=["x"], half_life=150.0, coef_every=0),
        rp.spec.kalman(
            "kf",
            targets=["y"],
            features=["x"],
            half_life=float("inf"),
            coef_half_life=150.0,
            coef_every=0,
        ),
        rp.spec.huber("hb", targets=["y"], features=["x"], half_life=150.0, coef_every=0),
    ]
    out = df.rheon.fit_predict(specs)

    slopes: dict[str, np.ndarray] = {}
    rmses: dict[str, float] = {}
    for key in ("inf", "ew", "kf", "hb"):
        coef_col = out[key].struct.field("coef")
        arr = np.array([np.nan if c is None else float(c[1]) for c in coef_col])
        arr[:40] = np.nan
        slopes[key] = arr
        rmses[key] = float(np.sqrt(np.nanmean((arr[200:] - true_slope[200:]) ** 2)))

    keep = (919, 925, 931, 935, 1499, 1500, 1501, 1560, 1650)
    ds_inf = _downsample_series(n, 40, slopes["inf"], keep=keep)
    ds_ew = _downsample_series(n, 36, slopes["ew"], keep=keep)
    ds_kf = _downsample_series(n, 36, slopes["kf"], keep=keep)
    ds_hb = _downsample_series(n, 36, slopes["hb"], keep=keep)
    ds_true = [0, 1499, 1500, n - 1]

    doc = SvgDoc(
        width=860,
        height=426,
        title="Tracking a drifting slope across outliers and a regime jump",
        subtitle=(
            "Live rheon run (3,000 rows): smooth ramp, outlier burst (rows 920–931), "
            "and abrupt jump at row 1,500"
        ),
        aria_label=(
            "Line chart comparing true slope against ewridge(half_life=inf), "
            "ewridge(half_life=150), kalman(coef_half_life=150), and huber(half_life=150)"
        ),
    )

    ly = 68.0
    legend = [
        (24.0, TEXT, "5,3", "True slope"),
        (124.0, SLATE, "", "ewridge (half_life=inf)"),
        (290.0, BLUE, "", "ewridge (half_life=150)"),
        (464.0, GREEN, "7,3", "kalman (coef_half_life=150)"),
        (676.0, CRIMSON, "", "huber (half_life=150)"),
    ]
    for lx, col, dash, lbl in legend:
        d_attr = f' stroke-dasharray="{dash}"' if dash else ""
        doc.add(
            f'<line x1="{_fmt(lx)}" y1="{_fmt(ly - 3.5)}" x2="{_fmt(lx + 18)}" '
            f'y2="{_fmt(ly - 3.5)}" stroke="{col}" stroke-width="2.3"{d_attr}/>'
        )
        doc.text(lx + 23, ly, lbl, size=10, fill=TEXT)

    p = Panel(doc, x=64, y=86, w=768, h=280, xmin=0, xmax=3000, ymin=-0.8, ymax=2.85, clip_id="c5")

    bx0, bx1 = p.sx(920), p.sx(932)
    doc.add(
        f'<rect clip-path="url(#c5)" x="{_fmt(bx0 - 2)}" y="{_fmt(p.y)}" '
        f'width="{_fmt(max(6.0, bx1 - bx0 + 4))}" height="{_fmt(p.h)}" '
        f'fill="#fff8c5" stroke="{AMBER}" stroke-width="0.8" stroke-opacity="0.6"/>'
    )
    p.draw_axes(
        xticks=[0, 500, 1000, 1500, 2000, 2500, 3000],
        yticks=[-0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 2.5],
        xfmt=lambda v: f"{int(v):,}",
        yfmt=lambda v: f"{v:.1f}",
    )

    doc.add(
        f'<line x1="{_fmt(p.x)}" y1="{_fmt(p.sy(0.0))}" '
        f'x2="{_fmt(p.x + p.w)}" y2="{_fmt(p.sy(0.0))}" '
        f'stroke="{AXIS}" stroke-width="0.9" stroke-opacity="0.5"/>'
    )
    x1500 = p.sx(1500)
    doc.add(
        f'<line x1="{_fmt(x1500)}" y1="{_fmt(p.y)}" x2="{_fmt(x1500)}" '
        f'y2="{_fmt(p.y + p.h)}" stroke="{CRIMSON}" stroke-width="1.3" stroke-dasharray="4,3"/>'
    )

    p.polyline(t[ds_inf], slopes["inf"][ds_inf], stroke=SLATE, width=1.9)
    p.polyline(t[ds_ew], slopes["ew"][ds_ew], stroke=BLUE, width=2.0)
    p.polyline(t[ds_kf], slopes["kf"][ds_kf], stroke=GREEN, width=2.0, dash="7,3")
    p.polyline(t[ds_hb], slopes["hb"][ds_hb], stroke=CRIMSON, width=2.3)
    p.polyline(t[ds_true], true_slope[ds_true], stroke=TEXT, width=2.0, dash="5,3")

    ew_burst = float(np.nanmax(slopes["ew"][920:960]))
    hb_burst = float(slopes["hb"][935])
    doc.pill(
        76.0,
        p.sy(2.58),
        f"Burst: ewridge → {ew_burst:.2f}, huber {hb_burst:.2f}",
        fill="#fff8c5",
        stroke=AMBER,
        text_fill=AMBER,
        size=9.3,
        weight="600",
        anchor="start",
    )
    doc.pill(
        p.sx(2180),
        p.sy(2.58),
        "Abrupt jump at row 1,500 (+1.5 → −0.5)",
        fill="#ffebe9",
        stroke=CRIMSON,
        text_fill=CRIMSON,
        size=9.5,
        weight="600",
        anchor="middle",
    )
    doc.text(
        p.sx(2380), p.sy(0.45), "ewridge(inf) lags far behind", size=9.8, weight="600", fill=SLATE
    )

    # Compact live RMSE box inside empty lower-left space (clear of row-920 burst band).
    doc.add(
        f'<rect x="76" y="274" width="212" height="82" rx="5" '
        f'fill="{BG}" fill-opacity="0.95" stroke="{BORDER}" stroke-width="0.9"/>'
    )
    doc.text(86, 290, "Slope RMSE (rows 200–2,999)", size=9.8, weight="600", fill=TEXT)
    rows_box = [
        ("huber (half_life=150)", rmses["hb"], CRIMSON),
        ("kalman (coef_half_life=150)", rmses["kf"], GREEN),
        ("ewridge (half_life=150)", rmses["ew"], BLUE),
        ("ewridge (half_life=inf)", rmses["inf"], SLATE),
    ]
    for k, (lbl, val, col) in enumerate(rows_box):
        ry = 306 + k * 14.5
        doc.text(86, ry, lbl, size=9.2, fill=col, weight="500")
        doc.text(
            278, ry, f"{val:.3f}", size=9.2, fill=TEXT, weight="600", anchor="end", family=MONO
        )

    doc.text(p.x + p.w / 2, 406, "Row index", size=11, weight="600", anchor="middle")
    doc.text(
        20,
        p.y + p.h / 2,
        "Estimated slope on x",
        size=11,
        weight="600",
        anchor="middle",
        rotate=-90,
    )

    return doc.render(), {
        "rmse_hb": round(rmses["hb"], 3),
        "rmse_kf": round(rmses["kf"], 3),
        "rmse_ew": round(rmses["ew"], 3),
        "rmse_inf": round(rmses["inf"], 3),
        "ew_burst_peak": round(ew_burst, 2),
        "hb_at_935": round(hb_burst, 2),
    }


CHARTS = [
    ("decay-vs-window.svg", chart_decay_vs_window),
    ("causal-embargo-timeline.svg", chart_causal_embargo_timeline),
    ("regime-break-monitoring.svg", chart_regime_break_monitoring),
    ("ring-anomalies.svg", chart_ring_anomalies),
    ("drift-tracking-comparison.svg", chart_drift_tracking_comparison),
]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify committed SVGs match generated output byte-for-byte without writing.",
    )
    args = parser.parse_args(argv)

    t0 = time.perf_counter()
    mismatches: list[str] = []
    if not args.check:
        ASSETS_DIR.mkdir(parents=True, exist_ok=True)

    for filename, builder in CHARTS:
        svg, stats = builder()
        ET.fromstring(svg)
        target = ASSETS_DIR / filename
        size = len(svg.encode("utf-8"))
        if args.check:
            if not target.exists():
                mismatches.append(f"{filename}: missing ({target})")
            elif target.read_text(encoding="utf-8") != svg:
                mismatches.append(f"{filename}: differs from freshly generated SVG")
            else:
                print(f"OK    {filename:34s} {size:6,d} B  {stats}")
        else:
            target.write_text(svg, encoding="utf-8")
            print(f"WROTE {filename:34s} {size:6,d} B  {stats}")

    elapsed = time.perf_counter() - t0
    if mismatches:
        for msg in mismatches:
            print(f"FAIL  {msg}", file=sys.stderr)
        print(
            f"Chart check failed ({len(mismatches)} mismatch(es)) in {elapsed:.2f}s",
            file=sys.stderr,
        )
        return 1
    mode = "Verified" if args.check else "Generated"
    print(f"{mode} {len(CHARTS)} SVG charts in {elapsed:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
