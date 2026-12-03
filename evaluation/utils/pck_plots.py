"""
Figure of the average PCK over the joints as a function of the PCK threshold, one curve per algorithm.

Shared by evaluate_hpe.py, which draws it from the metrics it computes, and plot_pck_auc.py, which redraws it from the
tables saved by evaluate_hpe.py and adds the area under each curve (AUC). The figure is assembled from independent
layers (AUC areas, std bands, curves, AUC values, legend), so that one layer can be restyled, or a new one added,
without touching the others.
"""

from dataclasses import dataclass
from typing import Any, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.offsetbox import AnnotationBbox, HPacker, TextArea, VPacker

from evaluation.utils import plots as plots_utils
from evaluation.utils.pck_curves import PCK_MAX, PCK_MIN, PckCurve
from evaluation.utils.style import series_colors, series_markers

# display name (after plots_utils.RENAMING) of the reference algorithm, which is always drawn with a solid line
REFERENCE_LABEL = 'moveEnet'
# dash patterns [on, off, ...] of the other algorithms, assigned in this order
DASH_PATTERNS = ((4, 2), (1, 2), (4, 2, 1, 2), (6, 2, 1, 2, 1, 2))
# text glyph of each matplotlib marker, to repeat the marker of a curve next to its AUC value
MARKER_GLYPHS = {'o': '●', 's': '■', 'D': '◆', '^': '▲', 'v': '▼', 'P': '✚', 'X': '✖', 'h': '⬢'}


@dataclass(frozen=True)
class CurveStyle:
    label: str
    color: Any  # any matplotlib color
    dashes: Optional[Tuple[float, ...]]  # None for a solid line
    marker: str = 'o'


@dataclass(frozen=True)
class FigureStyle:
    size: Tuple[float, float] = (2048 / 96, 900 / 96)  # [in]
    dpi: int = 96
    padding: float = 10.  # around the axes [fraction of the font size]
    line_width: float = 4.
    marker_size: float = 10.
    band_alpha: float = .15
    # opacity of the area under the curves, lighter than the std band, so that the band stands out from the area;
    # shared by the curves, whose areas overlap, so that their common part does not get darker with more curves
    area_alpha: float = .07
    max_upright_ticks: int = 10  # past this many thresholds, tick labels are rotated so that they do not collide
    text_color: str = '.15'  # same ink as the seaborn axis labels
    label_size: float = 32.
    tick_size: float = 24.
    legend_size: float = 24.
    legend_title_size: float = 20.
    auc_size: float = 26.
    # fraction of the threshold range spanned by the block of AUC values, which must stay below every curve
    auc_block_width: float = .4


def algorithm_styles(algorithms: Sequence[str]) -> List[CurveStyle]:
    """
    Display name, color and dashes of each algorithm, following the conventions of evaluation.utils.plots: known
    algorithms get their own color, the others the next spare color; the reference algorithm is solid, the others
    dashed.
    """
    spare_colors = list()
    spare_dashes = list(DASH_PATTERNS)
    styles = list()
    for algo in algorithms:
        label = plots_utils.RENAMING.get(algo, algo)

        color = plots_utils.ALGO_COLORS.get(algo)
        if color is None:
            # copy, so that popping colors does not consume the module-level list
            spare_colors = spare_colors or list(plots_utils.OTHER_COLORS)
            color = spare_colors.pop()

        if label == REFERENCE_LABEL:
            dashes = None
        else:
            dashes = spare_dashes.pop(0) if spare_dashes else DASH_PATTERNS[0]

        styles.append(CurveStyle(label, color, dashes))
    return styles


def input_styles(labels: Sequence[str], colors: Optional[Sequence[str]] = None) -> List[CurveStyle]:
    """
    Style of each compared input, by position rather than by algorithm, so that two runs of the same algorithm stay
    apart: palette slot i (unless colors[i] overrides it, see evaluation.utils.style), the first input solid and the
    others dashed, and a marker of its own, so that identity never relies on color alone.
    """
    dashes = (None,) + DASH_PATTERNS
    if len(labels) > len(dashes):
        raise ValueError(f'{len(labels)} inputs but only {len(dashes)} line styles: split the comparison')
    return [CurveStyle(label, color, dash, marker) for label, color, dash, marker in
            zip(labels, series_colors(len(labels), colors), dashes, series_markers(len(labels)))]


# ----------------------------------------------------------------------------------------------------------------------
# Layers, from back to front
# ----------------------------------------------------------------------------------------------------------------------

def _area_top(curve: PckCurve, show_std: bool) -> np.ndarray:
    """Upper edge of the area under the curve: the lower edge of the std band if drawn, so that the two never overlap
    and the band keeps the same shade along its whole height."""
    return curve.band()[0] if show_std else curve.mean


def draw_auc_areas(ax: Axes, curves: Sequence[PckCurve], styles: Sequence[CurveStyle], fig_style: FigureStyle,
                   show_std: bool) -> None:
    alpha = fig_style.area_alpha / len(curves)
    for curve, style in zip(curves, styles):
        ax.fill_between(curve.thresholds, PCK_MIN, _area_top(curve, show_std), color=style.color, alpha=alpha,
                        linewidth=0)


def draw_std_bands(ax: Axes, curves: Sequence[PckCurve], styles: Sequence[CurveStyle],
                   fig_style: FigureStyle) -> None:
    for curve, style in zip(curves, styles):
        if curve.std is not None:
            ax.fill_between(curve.thresholds, *curve.band(), color=style.color, alpha=fig_style.band_alpha,
                            linewidth=0)


def draw_curves(ax: Axes, curves: Sequence[PckCurve], styles: Sequence[CurveStyle], fig_style: FigureStyle) -> None:
    for curve, style in zip(curves, styles):
        line_style = dict(linestyle='-') if style.dashes is None else dict(dashes=style.dashes)
        ax.plot(curve.thresholds, curve.mean, color=style.color, label=style.label, linewidth=fig_style.line_width,
                marker=style.marker, markersize=fig_style.marker_size, markeredgecolor='w', markeredgewidth=.75,
                **line_style)


def auc_text(curve: PckCurve, show_std: bool) -> str:
    std = f' ± {curve.auc_std:.1f}' if show_std and curve.auc_std is not None else ''
    return f'AUC {curve.auc:.1f}{std} %'


def draw_auc_values(ax: Axes, curves: Sequence[PckCurve], styles: Sequence[CurveStyle], fig_style: FigureStyle,
                    show_std: bool) -> None:
    """
    The AUC of every curve, written inside the area under the curves: one line per curve, ranked by AUC, centered in
    the threshold range and halfway up the lowest area beneath it. With several curves, each line names its algorithm
    and starts with the curve's marker, in the curve's color, so that the text itself keeps the text color.
    """
    lines = list()
    for curve, style in sorted(zip(curves, styles), key=lambda cs: cs[0].auc, reverse=True):
        text = auc_text(curve, show_std)
        if len(curves) == 1:
            lines.append(TextArea(text, textprops=dict(color=fig_style.text_color, size=fig_style.auc_size)))
            continue
        marker = TextArea(MARKER_GLYPHS.get(style.marker, '●'), textprops=dict(color=style.color,
                                                                               size=fig_style.auc_size * .7))
        label = TextArea(f'{style.label}  {text}', textprops=dict(color=fig_style.text_color,
                                                                  size=fig_style.auc_size))
        lines.append(HPacker(children=[marker, label], align='center', pad=0, sep=8))
    block = VPacker(children=lines, align='left', pad=0, sep=6)

    # the block must lie below every curve across the part of the range it spans
    first, last = curves[0].thresholds[0], curves[0].thresholds[-1]
    center = (first + last) / 2
    half_width = fig_style.auc_block_width * (last - first) / 2
    spanned = np.linspace(center - half_width, center + half_width, 50)
    floor = min(np.min(np.interp(spanned, c.thresholds, _area_top(c, show_std))) for c in curves)

    ax.add_artist(AnnotationBbox(block, (center, (PCK_MIN + floor) / 2), frameon=False, box_alignment=(.5, .5),
                                 annotation_clip=False))


def style_axes(ax: Axes, thresholds: Sequence[float], fig_style: FigureStyle) -> None:
    # one tick for each threshold
    ax.set_xticks(thresholds)
    ax.set_xticklabels([f'{th:g}' for th in thresholds],
                       rotation=45 if len(thresholds) > fig_style.max_upright_ticks else 0)

    # small margin, so that the markers of the first and last thresholds are not clipped
    x_margin = 0.02 * (thresholds[-1] - thresholds[0]) or 0.05
    ax.set_xlim([thresholds[0] - x_margin, thresholds[-1] + x_margin])
    ax.set_ylim([PCK_MIN, PCK_MAX])

    ax.set_xlabel('PCK thresholds', fontsize=fig_style.label_size)
    ax.set_ylabel('Average PCK %', fontsize=fig_style.label_size, labelpad=5)
    ax.tick_params(axis='both', which='major', labelsize=fig_style.tick_size)


def draw_legend(ax: Axes, fig_style: FigureStyle, show_std: bool) -> None:
    ax.legend(fontsize=fig_style.legend_size, loc='lower right', title='± 1 std over sequences' if show_std else None,
              title_fontsize=fig_style.legend_title_size)


# ----------------------------------------------------------------------------------------------------------------------
# Figure
# ----------------------------------------------------------------------------------------------------------------------

def plot_pck_curves(curves: Sequence[PckCurve], styles: Sequence[CurveStyle], show_std: bool = True,
                    show_auc: bool = False, figure_name: Optional[str] = None,
                    fig_style: FigureStyle = FigureStyle()) -> Figure:
    """
    Average PCK over the thresholds of each curve, with a +-1 std band if show_std and the std is available, and with
    the area under the curve and its value if show_auc. The curves must share their thresholds.
    """
    show_std = show_std and any(curve.std is not None for curve in curves)

    with sns.axes_style('whitegrid'):
        fig = plt.figure(num=figure_name, figsize=fig_style.size, dpi=fig_style.dpi)
        ax = fig.add_subplot(111)
    fig.tight_layout(pad=fig_style.padding)

    if show_auc:
        draw_auc_areas(ax, curves, styles, fig_style, show_std)
    if show_std:
        draw_std_bands(ax, curves, styles, fig_style)
    draw_curves(ax, curves, styles, fig_style)
    style_axes(ax, curves[0].thresholds.tolist(), fig_style)
    if show_auc:
        draw_auc_values(ax, curves, styles, fig_style, show_std)
    draw_legend(ax, fig_style, show_std)
    return fig
