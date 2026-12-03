"""
Redraw the average PCK vs threshold figure of evaluate_hpe.py output folders, adding the area under each curve (AUC)
+- its std, and write the AUC values inside the area.

 - One input folder: one curve per algorithm evaluated in it (or per algorithm chosen with --algorithms), styled like
   in evaluate_hpe.py.
 - Several input folders (comparison): one curve per folder, each with its own color, line style and marker, on the
   thresholds evaluated by every folder. A folder holding several algorithms needs --algorithms to choose one.

Nothing is evaluated again: the curves are read from the global pck_<th>.txt and pck_<th>_std.txt tables saved in the
folders, and drawn by the same code as evaluate_hpe.py (see evaluation.utils.pck_plots). The AUC is normalized by the
threshold range, i.e. it is the mean PCK over the evaluated thresholds [%]; its std is the normalized area under the
std curve, i.e. half the area of the +-1 std band (see evaluation.utils.pck_curves.PckCurve.auc_std).

Run from the hpe-core root, e.g.:
    python -m evaluation.plot_pck_auc -i evaluations/MoveENet_EROS_fourth_run

    python -m evaluation.plot_pck_auc \
        -i evaluations/MoveENet_EROS_fourth_run evaluations/mpii_pretrained_h36m_scarf_finetuned_e38_trained_s1_s8 \
        -n "EROS-finetuned MoveENet" "SCARF-finetuned MoveENet"
"""

import argparse
import os
from dataclasses import dataclass
from pathlib import Path
from typing import List, Sequence

import matplotlib
import matplotlib.pyplot as plt
from tabulate import tabulate

from evaluation.utils.comparison import default_names, load_compared_curves, warn
from evaluation.utils.pck_curves import PckCurve, load_pck_curves
from evaluation.utils.pck_plots import CurveStyle, algorithm_styles, input_styles, plot_pck_curves
from evaluation.utils.results import EvaluationFolder
from evaluation.utils.style import DEFAULT_COLOR

# placeholder accepted in --algorithms, in a comparison, to read the only algorithm of that input
AUTO_ALGORITHM = 'auto'
# default output: in the input folder, or in the common parent of the compared folders
DEFAULT_OUTPUT_NAME = 'global_pck_auc.png'
DEFAULT_COMPARISON_OUTPUT_NAME = 'pck_auc_comparison.png'


@dataclass(frozen=True)
class Plot:
    """What to draw and where to save it."""
    curves: List[PckCurve]
    styles: List[CurveStyle]
    figure_name: str
    default_output: Path


def single_folder_plot(path: Path, algorithms: Sequence[str]) -> Plot:
    """One curve per algorithm of the folder, styled like in evaluate_hpe.py."""
    folder = EvaluationFolder(path)
    curves = load_pck_curves(folder, algorithms)
    if any(curve.std is None for curve in curves):
        warn(f'{folder.path}: std tables missing, drawing the AUC without its std')
    return Plot(curves, algorithm_styles([curve.name for curve in curves]), f'{folder.name}, Average PCK and AUC',
                folder.path / DEFAULT_OUTPUT_NAME)


def comparison_plot(paths: Sequence[Path], args: argparse.Namespace) -> Plot:
    """One curve per folder, styled by position."""
    folders = [EvaluationFolder(p) for p in paths]
    labels = args.names or default_names(folders)
    algorithms = [None if a == AUTO_ALGORITHM else a for a in args.algorithms] if args.algorithms else None
    curves = load_compared_curves(folders, labels, algorithms)
    common_parent = Path(os.path.commonpath([f.path.resolve().parent for f in folders]))
    return Plot(curves, input_styles(labels, args.colors), 'Average PCK and AUC comparison',
                common_parent / DEFAULT_COMPARISON_OUTPUT_NAME)


def auc_table(curves: Sequence[PckCurve], styles: Sequence[CurveStyle]) -> str:
    """The plotted AUC values as text, one row per curve."""
    rows = [[style.label, curve.auc, curve.auc_std] for curve, style in zip(curves, styles)]
    first, last = curves[0].thresholds[[0, -1]]
    return tabulate(rows, headers=['curve', f'AUC [%], thresholds {first:g}-{last:g}', 'std [%]'],
                    tablefmt='simple', floatfmt='.2f', missingval='-')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('-i', '--inputs', '--input', required=True, nargs='+', type=Path,
                        help='output folder(s) of evaluate_hpe.py; several folders are compared, one curve each, in '
                             'legend order')
    parser.add_argument('-a', '--algorithms', nargs='+', default=None,
                        help='algorithms (prediction files stems) to draw. One input: any of its algorithms, in legend '
                             f'order (default: all). Several inputs: one per input, "{AUTO_ALGORITHM}" to pick the '
                             'only one, needed only for inputs evaluating several algorithms')
    parser.add_argument('-n', '--names', nargs='+', default=None,
                        help='several inputs only: legend names, one per input (default: the folder names)')
    parser.add_argument('-c', '--colors', nargs='+', default=None,
                        help='several inputs only: curve colors, one per input: any matplotlib color, or '
                             f'"{DEFAULT_COLOR}" to keep the default color of that input')
    parser.add_argument('-o', '--output', type=Path, default=None,
                        help=f'output image path (default: {DEFAULT_OUTPUT_NAME} in the input folder, or '
                             f'{DEFAULT_COMPARISON_OUTPUT_NAME} in the common parent of the compared folders)')
    parser.add_argument('--no-std', dest='show_std', action='store_false',
                        help='draw neither the ±1 std bands nor the std of the AUC')
    parser.add_argument('--dpi', type=int, default=None, help='output resolution (default: the figure dpi, 96)')
    parser.add_argument('--show', action='store_true', help='also open an interactive window')

    args = parser.parse_args()
    n = len(args.inputs)
    if n == 1:
        for option in ('names', 'colors'):
            if getattr(args, option) is not None:
                parser.error(f'--{option} applies only to a comparison of several inputs')
    else:
        for option in ('names', 'colors', 'algorithms'):
            given = getattr(args, option)
            if given is not None and len(given) != n:
                parser.error(f'--{option} needs one entry per input ({n}), got {len(given)}')
    return args


def main() -> None:
    args = parse_args()
    if not args.show:
        matplotlib.use('Agg')

    if len(args.inputs) == 1:
        plot = single_folder_plot(args.inputs[0], args.algorithms)
    else:
        plot = comparison_plot(args.inputs, args)

    fig = plot_pck_curves(plot.curves, plot.styles, show_std=args.show_std, show_auc=True,
                          figure_name=plot.figure_name)
    print(auc_table(plot.curves, plot.styles))

    output = args.output or plot.default_output
    fig.savefig(str(output.resolve()), dpi=args.dpi or fig.dpi)
    print(f'saved {output}')
    if args.show:
        plt.show()


if __name__ == '__main__':
    main()
