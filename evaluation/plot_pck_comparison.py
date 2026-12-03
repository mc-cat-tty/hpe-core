"""
Compare the average PCK vs threshold of N evaluations of the same dataset in one figure, drawn like the PCK figure of
evaluate_hpe.py (see evaluation.utils.pck_plots).

Each input is an output folder of evaluate_hpe.py run with -pck; nothing is evaluated again, the curves are read from
the pck_<th>.txt and pck_<th>_std.txt tables saved in the folders. Every input becomes one curve with its own color,
line style and marker, and a band of +-1 std over the sequences. Only the thresholds evaluated by every input are
compared, and a warning is printed if the inputs were not evaluated on the same sequences.

Run from the hpe-core root, e.g.:
    python -m evaluation.plot_pck_comparison \
        -i evaluations/MoveENet_EROS_fourth_run evaluations/mpii_pretrained_h36m_scarf_finetuned_e38_trained_s1_s8 \
        -n "EROS-finetuned MoveENet" "SCARF-finetuned MoveENet" \
        -c auto tab:red \
        -t "Average PCK" -s "H36M test set, EROS vs SCARF finetuning"
"""

import argparse
import os
from pathlib import Path
from typing import Optional

import matplotlib
import matplotlib.pyplot as plt
from matplotlib.figure import Figure

from evaluation.utils.comparison import default_names, load_compared_curves
from evaluation.utils.pck_plots import FigureStyle, input_styles, plot_pck_curves
from evaluation.utils.results import EvaluationFolder
from evaluation.utils.style import DEFAULT_COLOR

# placeholder accepted in --algorithms, to read the only algorithm of that input
AUTO_ALGORITHM = 'auto'
DEFAULT_OUTPUT_NAME = 'pck_comparison.png'


def draw_titles(fig: Figure, title: Optional[str], subtitle: Optional[str],
                fig_style: FigureStyle = FigureStyle()) -> None:
    """Title, and a smaller and lighter subtitle under it, centered in the top margin of the figure."""
    if title:
        fig.suptitle(title, fontsize=fig_style.label_size, color=fig_style.text_color, y=.97)
    if subtitle:
        fig.text(.5, .97 if not title else .90, subtitle, ha='center', va='top', fontsize=fig_style.tick_size,
                 color='.4')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('-i', '--inputs', required=True, nargs='+', type=Path,
                        help='output folders of evaluate_hpe.py to compare, one curve each, in legend order')
    parser.add_argument('-n', '--names', nargs='+', default=None,
                        help='legend names, one per input (default: the input folder names)')
    parser.add_argument('-c', '--colors', nargs='+', default=None,
                        help=f'curve colors, one per input: any matplotlib color, or "{DEFAULT_COLOR}" to keep the '
                             'default color of that input')
    parser.add_argument('-a', '--algorithms', nargs='+', default=None,
                        help=f'algorithm (prediction file stem) to read from each input, one per input, '
                             f'"{AUTO_ALGORITHM}" to pick the only one; needed only for inputs evaluating several '
                             'algorithms')
    parser.add_argument('-t', '--title', default=None, help='optional figure title')
    parser.add_argument('-s', '--subtitle', default=None, help='optional subtitle, under the title')
    parser.add_argument('-o', '--output', default=None, type=Path,
                        help=f'output image path (default: {DEFAULT_OUTPUT_NAME} in the common parent of the inputs)')
    parser.add_argument('--no-std', dest='show_std', action='store_false', help='do not draw the ±1 std bands')
    parser.add_argument('--auc', dest='show_auc', action='store_true',
                        help='also shade the area under each curve and write its value')
    parser.add_argument('--dpi', type=int, default=None, help='output resolution (default: the figure dpi, 96)')
    parser.add_argument('--show', action='store_true', help='also open an interactive window')

    args = parser.parse_args()
    n = len(args.inputs)
    for option in ('names', 'colors', 'algorithms'):
        given = getattr(args, option)
        if given is not None and len(given) != n:
            parser.error(f'--{option} needs one entry per input ({n}), got {len(given)}')
    return args


def main() -> None:
    args = parse_args()
    if not args.show:
        matplotlib.use('Agg')

    folders = [EvaluationFolder(p) for p in args.inputs]
    labels = args.names or default_names(folders)
    algorithms = [None if a == AUTO_ALGORITHM else a for a in args.algorithms] if args.algorithms else None
    curves = load_compared_curves(folders, labels, algorithms)

    fig = plot_pck_curves(curves, input_styles(labels, args.colors), show_std=args.show_std, show_auc=args.show_auc,
                          figure_name=args.title or 'Average PCK comparison')
    draw_titles(fig, args.title, args.subtitle)

    output = args.output or Path(os.path.commonpath([f.path.resolve().parent for f in folders])) / DEFAULT_OUTPUT_NAME
    fig.savefig(str(output.resolve()), dpi=args.dpi or fig.dpi)
    print(f'saved {output}')
    if args.show:
        plt.show()


if __name__ == '__main__':
    main()
