"""
Colors and markers of the inputs of a comparative plot.

Identity follows the input, never its rank: input i always gets slot i of the palette and of the markers, so
overriding the color of one input (or removing one) never repaints the others.
"""

from typing import Optional, Sequence, Tuple

# placeholder accepted in place of a color, to keep the default color of that input
DEFAULT_COLOR = 'auto'

# matplotlib's categorical colors, as used elsewhere in the evaluation plots (see evaluation.utils.plots)
PALETTE = ('tab:blue', 'tab:orange', 'tab:green', 'tab:red', 'tab:purple', 'tab:brown', 'tab:pink', 'tab:gray')

# secondary encoding of the inputs, so that identity never relies on color alone
MARKERS = ('o', 's', 'D', '^', 'v', 'P', 'X', 'h')


def series_colors(n: int, overrides: Optional[Sequence[str]] = None,
                  palette: Sequence[str] = PALETTE) -> Tuple[str, ...]:
    """Colors of n inputs: palette slot i for input i, unless overrides[i] is given and is not DEFAULT_COLOR."""
    overrides = overrides or [DEFAULT_COLOR] * n
    if len(overrides) != n:
        raise ValueError(f'{len(overrides)} colors given for {n} inputs')
    if any(c == DEFAULT_COLOR for c in overrides[len(palette):]):  # recycled hues would no longer tell inputs apart
        raise ValueError(f'{n} inputs but only {len(palette)} default colors: give an explicit color to every input '
                         f'past the {len(palette)}th, or split the comparison')
    return tuple(palette[i] if c == DEFAULT_COLOR else c for i, c in enumerate(overrides))


def series_markers(n: int) -> Tuple[str, ...]:
    if n > len(MARKERS):
        raise ValueError(f'{n} inputs but only {len(MARKERS)} markers: split the comparison')
    return MARKERS[:n]
