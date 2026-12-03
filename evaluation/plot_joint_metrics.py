"""
Visualize and compare a per-joint metric (PCK or MPJPE) and its std dev on a 13-joint skeleton.

One or more metrics files can be given (e.g. one per model or training run); all of them must hold the
same metric. Each input is a "series" with its own color, and every joint gets one glyph per series:
a filled circle sized after the metric and a lighter, symmetric annulus spanning [metric - std, metric + std]
around the circle edge.

How the series share a joint is chosen with --layout:
 - sectors (default): the joint is split into one pie sector per series, clockwise from 12 o'clock in input
   order, so neither circles nor std bands overlap and every series stays visible;
 - concentric: circles share the joint center and are stacked by size, the largest at the back and the smallest
   at the front, so radii are compared directly; a series whose value is within ~1 px of a larger one is reduced
   to its outline, so prefer it when the inputs differ clearly.

Sizes are shared by all the series, so they are comparable:
 - MPJPE is expressed in pixels: scale is 1:1 (radius = error in px on a skeleton
   laid out in pixels, see --skeleton-height).
 - PCK is unitless, so sizes are autoscaled such that the largest (metric + std) over all the series
   gets --max-radius pixels. With --pck-scale area (default) the circle area is
   proportional to the value, which is how readers perceive size; with
   --pck-scale radius the radius is proportional instead (exaggerates differences).
   The band edges are the same mapping applied to metric -/+ std.

Metrics files are the ones produced by evaluate_hpe.py (tabulate format), e.g.
evaluations/MoveENet_EROS_first_run/{pck_0.2,pck_0.2_std,mpjpe,mpjpe_std}.txt

Example usage:
    # single input
    python evaluation/plot_joint_metrics.py \
        --metrics evaluations/MoveENet_EROS_first_run/pck_0.2.txt \
        --std evaluations/MoveENet_EROS_first_run/pck_0.2_std.txt \
        --title "PCK@0.2 per joint" --subtitle "MoveENet on EROS, first run" --pck --dark \
        --output evaluations/MoveENet_EROS_first_run/pck_0.2_skeleton.png

    # comparison of N inputs: --std and --names, if given, must list one entry per --metrics file
    python evaluation/plot_joint_metrics.py \
        --metrics evaluations/mpii_pretrained_h36m_scarf_finetuned_e38_trained_s1_s8/mpjpe.txt evaluations/MoveENet_EROS_fourth_run/mpjpe.txt \
        --std evaluations/MoveENet_EROS_fourth_run/mpjpe_std.txt evaluations/mpii_pretrained_h36m_scarf_finetuned_e38_trained_s1_s8/mpjpe_std.txt \
        --title "MPJPE per joint [px]" --subtitle "EROS vs SCARF finetuning" --mpjpe --names "SCARF-finetuned MoveENet" "EROS-finetuned MoveENet" \
        --layout sectors --colors '#f4a6c0' '#8ecae6'
"""

import argparse
import math
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.lines import Line2D
from matplotlib.offsetbox import AnnotationBbox, DrawingArea, HPacker, OffsetBox, TextArea, VPacker
from matplotlib.patches import Circle, Wedge
from matplotlib.ticker import MultipleLocator

Point = Tuple[float, float]
RGB = Tuple[float, float, float]
JointValues = Dict[str, float]

# ----------------------------------------------------------------------------------------------------------------------
# Skeleton geometry
# ----------------------------------------------------------------------------------------------------------------------

# Joint positions on a unit-height canvas: (x, y) with x in [-0.5, 0.5] and y in [0, 1], y pointing down
# (image convention). The subject faces the viewer, so the subject's right is on the viewer's left.
JOINTS = {
    'head':           (0.00, 0.06),
    'shoulder_right': (-0.14, 0.22),
    'shoulder_left':  (0.14, 0.22),
    'elbow_right':    (-0.22, 0.42),
    'elbow_left':     (0.22, 0.42),
    'wrist_right':    (-0.25, 0.60),
    'wrist_left':     (0.25, 0.60),
    'hip_right':      (-0.09, 0.58),
    'hip_left':       (0.09, 0.58),
    'knee_right':     (-0.10, 0.78),
    'knee_left':      (0.10, 0.78),
    'ankle_right':    (-0.11, 0.97),
    'ankle_left':     (0.11, 0.97),
}

BONES = [
    ('head', 'neck'),  # 'neck' is not a joint: it is the midpoint between the shoulders
    ('shoulder_right', 'shoulder_left'),
    ('shoulder_right', 'elbow_right'), ('elbow_right', 'wrist_right'),
    ('shoulder_left', 'elbow_left'), ('elbow_left', 'wrist_left'),
    ('shoulder_right', 'hip_right'), ('shoulder_left', 'hip_left'),
    ('hip_right', 'hip_left'),
    ('hip_right', 'knee_right'), ('knee_right', 'ankle_right'),
    ('hip_left', 'knee_left'), ('knee_left', 'ankle_left'),
]


def skeleton_positions(height: float) -> Dict[str, Point]:
    """Joint (and virtual neck) positions in pixels for a skeleton `height` pixels tall."""
    pos = {j: (x * height, y * height) for j, (x, y) in JOINTS.items()}
    pos['neck'] = tuple((a + b) / 2 for a, b in zip(pos['shoulder_right'], pos['shoulder_left']))
    return pos


# ----------------------------------------------------------------------------------------------------------------------
# Styling
# ----------------------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Theme:
    background: str
    foreground: str  # skeleton, text
    grid: str
    palette: Tuple[str, ...]  # categorical series colors, assigned in this fixed order


# Categorical series colors: pastel tones that read well on both backgrounds. Not tuned for color-vision deficiencies.
PASTEL_PALETTE = ('#8ecae6',  # blue
                  '#f4a6c0',  # pink
                  '#b5d99c',  # green
                  '#f6c28b',  # peach
                  '#c3aed6',  # lavender
                  '#9fd8cb',  # mint
                  '#f2e394',  # butter
                  '#f4a3a3')  # salmon

LIGHT_THEME = Theme(background='white', foreground='#3a3a3a', grid='#e3e3e3', palette=PASTEL_PALETTE)
DARK_THEME = Theme(background='black', foreground='white', grid='#2b2b2b', palette=PASTEL_PALETTE)


@dataclass(frozen=True)
class GlyphStyle:
    fill_alpha: float = 0.85  # < 1 so the inner half of the std band shows through the mean circle
    band_alpha: float = 0.35
    outline_width: float = 0.8  # [pt] concentric layout: mean circles outline, in the series color
    separator_width: float = 0.8  # [pt] sectors layout: background-colored outline that keeps the sectors apart
    joint_marker_size: float = 2.5  # [pt]
    bone_width: float = 1.8  # [pt]
    label_fontsize: float = 8.
    label_gap: float = 0.012  # value labels distance from the glyphs, as a fraction of the skeleton height


# ----------------------------------------------------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Series:
    """One input to plot: per-joint mean and std of the metric, plus how it is presented."""
    name: str
    mean: JointValues
    std: JointValues
    color: RGB
    has_std: bool

    def band(self, joint: str) -> Tuple[float, float]:
        """[mean - std, mean + std] of a joint, clipped at 0."""
        return max(self.mean[joint] - self.std[joint], 0.), self.mean[joint] + self.std[joint]


def read_metrics(path: Path) -> JointValues:
    """Parse a tabulate-style metrics file into {joint: value}; the 'avg' row is ignored."""
    values = {}
    for line in Path(path).read_text().splitlines():
        tokens = line.split()
        if len(tokens) < 2 or tokens[0] not in JOINTS:
            continue
        values[tokens[0]] = float(tokens[-1])

    missing = [j for j in JOINTS if j not in values]
    if missing:
        raise ValueError(f'{path}: missing joints {missing}')
    return values


def default_names(paths: Sequence[Path]) -> List[str]:
    """Series names from the inputs paths: parent folders (i.e. run names) if they tell the files apart, else stems."""
    for candidates in ([p.parent.name for p in paths], [p.stem for p in paths]):
        if len(set(candidates)) == len(candidates):
            return candidates
    return [f'input {i + 1}' for i in range(len(paths))]


def load_series(metrics: Sequence[Path], stds: Optional[Sequence[Path]], names: Sequence[str],
                colors: Sequence[str]) -> List[Series]:
    series = []
    for i, path in enumerate(metrics):
        mean = read_metrics(path)
        std = read_metrics(stds[i]) if stds else {j: 0. for j in JOINTS}
        series.append(Series(names[i], mean, std, mcolors.to_rgb(colors[i]), has_std=bool(stds)))
    return series


# ----------------------------------------------------------------------------------------------------------------------
# Value -> radius scales
# ----------------------------------------------------------------------------------------------------------------------

class RadiusScale(ABC):
    """Maps a metric value to a circle radius in pixels."""

    @abstractmethod
    def __call__(self, value: float) -> float:
        ...

    @property
    @abstractmethod
    def description(self) -> str:
        """Human-readable note on how sizes encode values."""


class PixelScale(RadiusScale):
    """1:1, for metrics already expressed in pixels."""

    def __call__(self, value: float) -> float:
        return value

    @property
    def description(self) -> str:
        return 'radius in pixels (1:1 scale)'


class LinearRadiusScale(RadiusScale):
    """Radius proportional to the value; `top` is mapped to `max_radius`."""

    def __init__(self, top: float, max_radius: float):
        self.px_per_unit = max_radius / top

    def __call__(self, value: float) -> float:
        return self.px_per_unit * value

    @property
    def description(self) -> str:
        return f'radius proportional to value (autoscaled, 1 unit = {self.px_per_unit:.1f} px)'


class AreaScale(RadiusScale):
    """Area proportional to the value; `top` is mapped to `max_radius`."""

    def __init__(self, top: float, max_radius: float):
        self.factor = max_radius / math.sqrt(top)

    def __call__(self, value: float) -> float:
        return self.factor * math.sqrt(value)

    @property
    def description(self) -> str:
        return 'area proportional to value (autoscaled)'


@dataclass(frozen=True)
class MetricKind:
    value_format: str  # format spec of the value labels
    autoscaled: bool  # False if values are already in pixels


METRIC_KINDS = {
    'pck': MetricKind('.2f', autoscaled=True),
    'mpjpe': MetricKind('.1f', autoscaled=False),
}


def build_scale(kind: MetricKind, series: Sequence[Series], max_radius: float, mode: str) -> RadiusScale:
    """A scale shared by all the series, so that their sizes are comparable."""
    if not kind.autoscaled:
        return PixelScale()
    top = max(s.band(j)[1] for s in series for j in JOINTS)
    return {'area': AreaScale, 'radius': LinearRadiusScale}[mode](top, max_radius)


# ----------------------------------------------------------------------------------------------------------------------
# Joint glyphs: how the series of one joint are drawn
# ----------------------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class RenderContext:
    ax: Axes
    theme: Theme
    style: GlyphStyle
    scale: RadiusScale


class JointGlyph(ABC):
    """Strategy drawing every series of one joint. To add a layout, subclass it and register it in GLYPHS.

    Glyphs use z in [Z_BASE, Z_BASE + Z_SPAN): the std bands in the lower half and the mean shapes in the upper one,
    so that a band never covers a mean.
    """

    Z_BASE = 2.  # above the bones (z=1)
    Z_SPAN = 1.

    @abstractmethod
    def draw(self, ctx: RenderContext, center: Point, joint: str, series: Sequence[Series]):
        ...

    def _band_z(self, depth: int, n: int) -> float:
        return self.Z_BASE + 0.5 * self.Z_SPAN * depth / n

    def _mean_z(self, depth: int, n: int) -> float:
        return self.Z_BASE + 0.5 * self.Z_SPAN * (1 + depth / n)

    @staticmethod
    def _draw_band(ctx: RenderContext, center: Point, joint: str, s: Series, theta1: float, theta2: float, z: float):
        """Annulus (sector) spanning [mean - std, mean + std] over the angles [theta1, theta2]."""
        r_in, r_out = (ctx.scale(v) for v in s.band(joint))
        if r_out > r_in:
            ctx.ax.add_patch(Wedge(center, r_out, theta1, theta2, width=r_out - r_in,
                                   facecolor=(*s.color, ctx.style.band_alpha), edgecolor='none', zorder=z))

    @staticmethod
    def _draw_mean(ctx: RenderContext, center: Point, joint: str, s: Series, theta1: float, theta2: float, z: float,
                   edgecolor, linewidth: float):
        ctx.ax.add_patch(Wedge(center, ctx.scale(s.mean[joint]), theta1, theta2,
                               facecolor=(*s.color, ctx.style.fill_alpha), edgecolor=edgecolor, linewidth=linewidth,
                               zorder=z))


class ConcentricGlyph(JointGlyph):
    """Circles share the joint center; larger ones go to the back so that every edge stays visible.

    Each mean circle is outlined in its own color: when another circle is only slightly smaller, the outline is what
    is left visible of the larger one.
    """

    def draw(self, ctx, center, joint, series):
        n = len(series)
        for depth, s in enumerate(sorted(series, key=lambda s: s.band(joint)[1], reverse=True)):
            self._draw_band(ctx, center, joint, s, 0, 360, self._band_z(depth, n))
        for depth, s in enumerate(sorted(series, key=lambda s: s.mean[joint], reverse=True)):
            self._draw_mean(ctx, center, joint, s, 0, 360, self._mean_z(depth, n),
                            edgecolor=s.color, linewidth=ctx.style.outline_width)


class SectorGlyph(JointGlyph):
    """The joint is split into one equal pie sector per series, clockwise from 12 o'clock in input order."""

    def draw(self, ctx, center, joint, series):
        span = 360 / len(series)
        for i, s in enumerate(series):
            # the y axis points down, so angles grow clockwise on screen and 270 deg is 12 o'clock
            theta1 = 270 + i * span
            self._draw_band(ctx, center, joint, s, theta1, theta1 + span, self._band_z(0, 1))
            self._draw_mean(ctx, center, joint, s, theta1, theta1 + span, self._mean_z(0, 1),
                            edgecolor=ctx.theme.background, linewidth=ctx.style.separator_width)


GLYPHS = {
    'concentric': ConcentricGlyph,
    'sectors': SectorGlyph,
}


# ----------------------------------------------------------------------------------------------------------------------
# Annotations: value labels and legend, built from offset boxes so that they are laid out in points
# ----------------------------------------------------------------------------------------------------------------------

def circle_swatch(color, size: float, alpha: float = 1., ring_color=None) -> DrawingArea:
    """A `size` pt circle; with `ring_color`, a lighter annulus around it as for the std band."""
    area = DrawingArea(size, size)
    c = size / 2
    if ring_color is not None:
        area.add_artist(Circle((c, c), c, facecolor=ring_color, edgecolor='none'))
        c_inner = 0.62 * c
    else:
        c_inner = c
    area.add_artist(Circle((c, c), c_inner, facecolor=color, alpha=alpha, edgecolor='none'))
    return area


def line_swatch(color, width: float, length: float = 14.) -> DrawingArea:
    area = DrawingArea(length, 8)
    area.add_artist(Line2D([0, length], [4, 4], color=color, linewidth=width))
    return area


def legend_entry(swatch: DrawingArea, text: str, color, fontsize: float) -> HPacker:
    label = TextArea(text, textprops=dict(color=color, fontsize=fontsize))
    return HPacker(children=[swatch, label], align='center', pad=0, sep=4)


def rows_of(entries: Sequence[OffsetBox], per_row: int, sep: float = 14.) -> VPacker:
    rows = [HPacker(children=list(entries[i:i + per_row]), align='center', pad=0, sep=sep)
            for i in range(0, len(entries), per_row)]
    return VPacker(children=rows, align='center', pad=0, sep=4)


def place_box(ax: Axes, box: OffsetBox, xy: Point, alignment: Point, xycoords='data', z: float = 5.):
    """Anchor `box` at `xy` so that the box point at `alignment` (fractions of its size) lies on xy."""
    ab = AnnotationBbox(box, xy, xycoords=xycoords, box_alignment=alignment, frameon=False, pad=0,
                        annotation_clip=False, zorder=z)
    ax.add_artist(ab)


# Where the value label of a joint goes; joints not listed get 'outside', i.e. beside the glyph, away from the body.
#  - 'above': centered on top of the glyph;
#  - 'midline': the two joints of MIDLINE_PAIR share one label centered on the body midline, on top of their glyphs:
#    a column of values per joint, each on its own side, with the series dots in between. Used by the hips, whose
#    outer side is taken by the wrists and right above which run the torso bones.
LABEL_PLACEMENT = {'head': 'above', 'hip_right': 'midline', 'hip_left': 'midline'}
MIDLINE_PAIR = ('hip_right', 'hip_left')  # (viewer's left, viewer's right)

FIGURE_SPACE = '\u2007'  # as wide as a digit: pads values to the same width, so that columns line up


def label_placement(joint: str) -> str:
    return LABEL_PLACEMENT.get(joint, 'outside')


def value_label_anchor(joint: str, center: Point, outer_radius: float, gap: float) -> Tuple[Point, Point]:
    """(xy, box alignment) of the value label of a single joint, see LABEL_PLACEMENT. The y axis points down."""
    x, y = center
    if label_placement(joint) == 'above':
        return (x, y - outer_radius - gap), (0.5, 0.)
    side = 1 if x > 0 else -1
    return (x + side * (outer_radius + gap), y), (0. if side > 0 else 1., 0.5)


def value_text(ctx: RenderContext, value: float, fmt: str, width: int = 0) -> TextArea:
    text = f'{value:{fmt}}'.rjust(width, FIGURE_SPACE)
    return TextArea(text, textprops=dict(color=ctx.theme.foreground, fontsize=ctx.style.label_fontsize,
                                         fontweight='bold'))


def series_dot(ctx: RenderContext, s: Series, visible: bool = True) -> DrawingArea:
    size = 0.7 * ctx.style.label_fontsize
    return circle_swatch(s.color, size) if visible else DrawingArea(size, size)


def value_label_box(ctx: RenderContext, joint: str, series: Sequence[Series], fmt: str) -> OffsetBox:
    """The values of a joint, one row per series in input order; with several series each gets its dot."""
    rows = [HPacker(children=[series_dot(ctx, s), value_text(ctx, s.mean[joint], fmt)], align='center', pad=0, sep=2)
            if len(series) > 1 else value_text(ctx, s.mean[joint], fmt) for s in series]
    return VPacker(children=rows, align='right', pad=0, sep=1)  # right-aligned values line up their decimals


def midline_pair_box(ctx: RenderContext, series: Sequence[Series], fmt: str) -> OffsetBox:
    """Rows of '<value of the viewer's left joint> <dot> <value of the viewer's right joint>', one per series."""
    width = max(len(f'{s.mean[j]:{fmt}}') for s in series for j in MIDLINE_PAIR)
    left, right = MIDLINE_PAIR
    rows = [HPacker(children=[value_text(ctx, s.mean[left], fmt, width), series_dot(ctx, s, visible=len(series) > 1),
                              value_text(ctx, s.mean[right], fmt, width)], align='center', pad=0, sep=2)
            for s in series]
    return VPacker(children=rows, align='center', pad=0, sep=1)


def draw_value_labels(ctx: RenderContext, positions: Dict[str, Point], series: Sequence[Series], fmt: str,
                      gap: float):
    """One label per joint listing every series value; with several series, a color dot tells them apart."""
    def outer_radius(joint: str) -> float:
        return max(ctx.scale(s.band(joint)[1]) for s in series)

    for j in JOINTS:
        if label_placement(j) != 'midline':
            xy, alignment = value_label_anchor(j, positions[j], outer_radius(j), gap)
            place_box(ctx.ax, value_label_box(ctx, j, series, fmt), xy, alignment)

    top = min(positions[j][1] - outer_radius(j) for j in MIDLINE_PAIR)  # the y axis points down
    place_box(ctx.ax, midline_pair_box(ctx, series, fmt), (0., top - 0.5 * gap), (0.5, 0.))


def draw_legend(ctx: RenderContext, series: Sequence[Series], grid_step: float, show_grid_entry: bool,
                max_row_chars: int = 60):
    """Below the axes: one entry per series, then the key of the encoding (std band, grid), then the size note."""
    fg, fs = ctx.theme.foreground, 9.
    series_entries = [legend_entry(circle_swatch(s.color, 10, alpha=ctx.style.fill_alpha), s.name, fg, fs)
                      for s in series]
    per_row = max(1, max_row_chars // (max(len(s.name) for s in series) + 4))
    blocks = [rows_of(series_entries, per_row)]

    neutral = mcolors.to_rgba(fg, ctx.style.band_alpha)
    key = [legend_entry(circle_swatch(fg, 12, alpha=ctx.style.fill_alpha, ring_color=neutral), 'mean ± std dev',
                        fg, fs - 1)] if any(s.has_std for s in series) else []
    if show_grid_entry:
        key.append(legend_entry(line_swatch(ctx.theme.grid, 1.5), f'grid: {grid_step:g} px', fg, fs - 1))
    if key:
        blocks.append(rows_of(key, len(key)))
    blocks.append(TextArea(ctx.scale.description, textprops=dict(color=fg, fontsize=8, alpha=0.7)))

    place_box(ctx.ax, VPacker(children=blocks, align='center', pad=0, sep=8), (0.5, -0.02), (0.5, 1.),
              xycoords='axes fraction')


def draw_title(ctx: RenderContext, title: str, subtitle: Optional[str] = None, gap: float = 10.):
    """Title, and an optional smaller and dimmer subtitle under it, centered `gap` pt above the axes."""
    fg = ctx.theme.foreground
    lines = [TextArea(title, textprops=dict(color=fg, fontsize=14))]
    if subtitle:
        lines.append(TextArea(subtitle, textprops=dict(color=fg, fontsize=9.5, alpha=0.7)))
    lines.append(DrawingArea(0, gap))  # spacer between the block and the axes
    place_box(ctx.ax, VPacker(children=lines, align='center', pad=0, sep=4), (0.5, 1.), (0.5, 0.),
              xycoords='axes fraction')


# ----------------------------------------------------------------------------------------------------------------------
# Figure assembly
# ----------------------------------------------------------------------------------------------------------------------

def draw_skeleton(ctx: RenderContext, positions: Dict[str, Point]):
    for a, b in BONES:
        ctx.ax.plot([positions[a][0], positions[b][0]], [positions[a][1], positions[b][1]], color=ctx.theme.foreground,
                    linewidth=ctx.style.bone_width, solid_capstyle='round', zorder=1)


def draw_joints(ctx: RenderContext, positions: Dict[str, Point], series: Sequence[Series], glyph: JointGlyph):
    for j in JOINTS:
        glyph.draw(ctx, positions[j], j, series)
        ctx.ax.plot(*positions[j], marker='o', markersize=ctx.style.joint_marker_size, color='black',
                    zorder=JointGlyph.Z_BASE + JointGlyph.Z_SPAN)


def style_axes(ctx: RenderContext, positions: Dict[str, Point], margin: float, label_room: float, top_room: float,
               grid_step: float):
    ax, theme = ctx.ax, ctx.theme
    xs, ys = [x for x, _ in positions.values()], [y for _, y in positions.values()]
    half_width = max(abs(x) for x in xs)
    ax.set_xlim(-half_width - margin - label_room, half_width + margin + label_room)
    ax.set_ylim(max(ys) + margin, min(ys) - margin - top_room)  # y down
    ax.set_aspect('equal')
    ax.set_facecolor(theme.background)

    # the subject faces the viewer: subject's right is on the viewer's left
    for text, x, ha in (('R', 0.02, 'left'), ('L', 0.98, 'right')):
        ax.text(x, 0.99, text, transform=ax.transAxes, ha=ha, va='top', color=theme.foreground, fontsize=16,
                fontweight='bold', alpha=0.8)

    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(length=0, labelbottom=False, labelleft=False)
    if grid_step > 0:
        ax.xaxis.set_major_locator(MultipleLocator(grid_step))
        ax.yaxis.set_major_locator(MultipleLocator(grid_step))
        ax.set_axisbelow(True)
        ax.grid(True, color=theme.grid, linewidth=0.3)


def plot(series: Sequence[Series], kind: MetricKind, glyph: JointGlyph, scale: RadiusScale, theme: Theme,
         title: str, subtitle: Optional[str], skeleton_height: float, grid_step: float, show_values: bool,
         style: GlyphStyle = GlyphStyle()):
    h = skeleton_height
    positions = skeleton_positions(h)
    fig, ax = plt.subplots(figsize=(4.5, 6), facecolor=theme.background)
    ctx = RenderContext(ax, theme, style, scale)

    draw_title(ctx, title, subtitle)
    draw_skeleton(ctx, positions)
    draw_joints(ctx, positions, series, glyph)
    if show_values:
        draw_value_labels(ctx, positions, series, kind.value_format, gap=style.label_gap * h)
    draw_legend(ctx, series, grid_step, show_grid_entry=grid_step > 0 and not kind.autoscaled)

    max_outer_radius = max(scale(s.band(j)[1]) for s in series for j in JOINTS)
    style_axes(ctx, positions, margin=max_outer_radius + 0.02 * h,
               label_room=0.1 * h if show_values else 0.,  # space for the value labels beside the outermost joints
               top_room=(0.04 + 0.03 * len(series)) * h if show_values else 0.,  # head label
               grid_step=grid_step)
    return fig


# ----------------------------------------------------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--metrics', required=True, nargs='+', type=Path,
                        help='one or more metrics files of the same metric (pck_*.txt or mpjpe.txt)')
    parser.add_argument('--std', default=None, nargs='+', type=Path,
                        help='optional metrics std dev files, one per --metrics file and in the same order')
    parser.add_argument('--names', default=None, nargs='+',
                        help='legend names, one per --metrics file (default: the files parent folder names)')
    parser.add_argument('--title', required=True, help='illustration title')
    parser.add_argument('--subtitle', default=None,
                        help='optional subtitle, shown under the title in a smaller and dimmer font')
    parser.add_argument('--output', default=None, type=Path,
                        help='output image path (default: <first metrics file stem>_skeleton.png, or '
                             '_comparison.png for several inputs, next to the first metrics file)')
    parser.add_argument('--show', action='store_true', help='also open an interactive window')
    parser.add_argument('--dark', action='store_true', help='black background and white skeleton')
    parser.add_argument('--colors', default=None, nargs='+',
                        help='series colors, any matplotlib color, one per --metrics file (default: a '
                             'pastel palette); the std annulus uses the same color with lower opacity')
    parser.add_argument('--layout', choices=sorted(GLYPHS), default='sectors',
                        help='how several series share a joint: one pie sector each (default) or concentric circles '
                             'stacked by size, which hides a series whose value is very close to a larger one')
    parser.add_argument('--no-values', dest='show_values', action='store_false',
                        help='do not write the metric values beside the joints')
    parser.add_argument('--skeleton-height', type=float, default=260.,
                        help='skeleton height in pixels, i.e. the 1:1 reference for MPJPE (default: 260)')
    parser.add_argument('--max-radius', type=float, default=20.,
                        help='PCK only: pixel radius of the largest (metric + std) after autoscaling (default: 20)')
    parser.add_argument('--pck-scale', choices=['area', 'radius'], default='area',
                        help='PCK only: make circle area (default) or circle radius proportional to the value')
    parser.add_argument('--grid-step', type=float, default=5.,
                        help='background grid spacing in pixels, 0 to disable (default: 5)')
    parser.add_argument('--dpi', type=int, default=400)

    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--pck', action='store_true', help='metrics are PCK values (autoscaled)')
    group.add_argument('--mpjpe', action='store_true', help='metrics are MPJPE values in pixels (1:1 scale)')

    args = parser.parse_args()
    n = len(args.metrics)
    for option in ('std', 'names', 'colors'):
        given = getattr(args, option)
        if given is not None and len(given) != n:
            parser.error(f'--{option} needs one entry per --metrics file ({n}), got {len(given)}')
    for metrics, std in zip(args.metrics, args.std or []):
        if metrics.resolve() == std.resolve():
            parser.error(f'{std} is given both as metrics and as its std dev file')
    return args


def series_colors(requested: Optional[Sequence[str]], theme: Theme, n: int) -> Sequence[str]:
    if requested:
        return requested
    if n > len(theme.palette):  # generated or recycled hues would no longer be distinguishable
        raise ValueError(f'{n} inputs but only {len(theme.palette)} default colors: pass --colors or split the plot')
    return theme.palette[:n]


def default_output(metrics: Sequence[Path]) -> Path:
    suffix = '_skeleton.png' if len(metrics) == 1 else '_comparison.png'
    return metrics[0].with_name(metrics[0].stem + suffix)


def main():
    args = parse_args()
    if not args.show:
        matplotlib.use('Agg')

    theme = DARK_THEME if args.dark else LIGHT_THEME
    kind = METRIC_KINDS['pck' if args.pck else 'mpjpe']
    series = load_series(args.metrics, args.std, args.names or default_names(args.metrics),
                         series_colors(args.colors, theme, len(args.metrics)))
    scale = build_scale(kind, series, args.max_radius, args.pck_scale)

    fig = plot(series, kind, GLYPHS[args.layout](), scale, theme, args.title, args.subtitle, args.skeleton_height,
               args.grid_step, args.show_values)

    out = args.output or default_output(args.metrics)
    fig.savefig(out, dpi=args.dpi, facecolor=theme.background, bbox_inches='tight')
    print(f'saved {out}')
    if args.show:
        plt.show()


if __name__ == '__main__':
    main()
