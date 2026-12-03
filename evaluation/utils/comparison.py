"""
Load N output folders of evaluate_hpe.py to compare them: one PCK curve per folder, on the thresholds that every folder
evaluated. Warnings are printed when the comparison is not like for like (dropped thresholds, different sequences).
"""

from typing import List, Optional, Sequence

from evaluation.utils.pck_curves import PckCurve, load_pck_curves
from evaluation.utils.results import EvaluationFolder

WARNING = '\x1b[1;33;20m{}\x1b[0m'


def warn(message: str) -> None:
    print(WARNING.format(message))


def pick_algorithm(folder: EvaluationFolder, requested: Optional[str]) -> Optional[str]:
    """The algorithm (table column) to read: the requested one, else the only one evaluated in the folder.
    None if the folder has no PCK tables, which load_pck_curves reports."""
    if requested is not None:
        return requested
    available = folder.algorithms()
    if len(available) > 1:
        raise ValueError(f'{folder.path} holds several algorithms {available}: choose one with --algorithms')
    return available[0] if available else None


def load_input_curve(folder: EvaluationFolder, label: str, algorithm: Optional[str] = None) -> PckCurve:
    """The PCK curve of one input; `label` names the input in the warnings."""
    algorithm = pick_algorithm(folder, algorithm)
    curve, = load_pck_curves(folder, [algorithm] if algorithm else None)
    if curve.std is None:
        warn(f'{folder.path}: std tables missing, "{label}" is drawn without its std band')
    return curve


def common_thresholds(curves: Sequence[PckCurve], labels: Sequence[str]) -> List[float]:
    """Thresholds evaluated by every input; warns about the ones that are dropped."""
    shared = set.intersection(*(set(c.thresholds.tolist()) for c in curves))
    for c, label in zip(curves, labels):
        dropped = sorted(set(c.thresholds.tolist()) - shared)
        if dropped:
            warn(f'"{label}": thresholds {dropped} are not evaluated by every input, ignored')
    if not shared:
        raise ValueError('the inputs have no PCK threshold in common')
    return sorted(shared)


def warn_if_different_sequences(folders: Sequence[EvaluationFolder], names: Sequence[str]) -> None:
    """The comparison is fair only if every input was evaluated on the same sequences."""
    sequences = [f.sequences() for f in folders]
    shared = set.intersection(*sequences)
    for name, seqs in zip(names, sequences):
        extra = sorted(seqs - shared)
        if extra:
            warn(f'"{name}": {len(extra)} of its {len(seqs)} sequences are not evaluated by every input '
                 f'(e.g. {extra[0]}): the inputs are not evaluated on the same data')


def default_names(folders: Sequence[EvaluationFolder]) -> List[str]:
    """Folder names, extended with the parent folder name if they do not tell the inputs apart."""
    names = [f.name for f in folders]
    if len(set(names)) < len(names):
        names = [f'{f.path.parent.name}/{f.name}' for f in folders]
    return names


def load_compared_curves(folders: Sequence[EvaluationFolder], labels: Sequence[str],
                         algorithms: Optional[Sequence[Optional[str]]] = None) -> List[PckCurve]:
    """
    One curve per folder, restricted to the thresholds shared by all of them.
    Parameters:
        labels: name of each input in the warnings
        algorithms: algorithm to read from each folder, None to pick the only one it holds; default: all None
    """
    warn_if_different_sequences(folders, labels)
    algorithms = algorithms or [None] * len(folders)
    curves = [load_input_curve(f, label, algo) for f, label, algo in zip(folders, labels, algorithms)]
    thresholds = common_thresholds(curves, labels)
    return [curve.restricted_to(thresholds) for curve in curves]
