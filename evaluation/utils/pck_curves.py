"""
Curves of the average PCK over the joints as a function of the PCK threshold, and the area under them (AUC).

A curve is built either from the PCK metrics computed by evaluate_hpe.py or from the tables it saves in its output
folder (see evaluation.utils.results), so that the figure and the AUC are computed by the same code in both cases.
"""

from dataclasses import dataclass, replace
from typing import Any, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from evaluation.utils.results import PCK_AVERAGE_ROW, EvaluationFolder

# range of the PCK [%]
PCK_MIN, PCK_MAX = 0., 100.


def normalized_auc(x: np.ndarray, y: np.ndarray) -> float:
    """Area under the piecewise linear curve y(x), divided by the x range, i.e. the mean of y over the range."""
    if len(x) < 2:
        raise ValueError('the area under the curve needs at least two thresholds')
    return float(np.sum((y[1:] + y[:-1]) / 2 * np.diff(x)) / (x[-1] - x[0]))


@dataclass(frozen=True)
class PckCurve:
    """Average PCK over the joints [%] of one algorithm at each PCK threshold, and its std over the sequences [%]."""
    name: str  # algorithm, i.e. stem of the predictions files
    thresholds: np.ndarray  # sorted
    mean: np.ndarray
    std: Optional[np.ndarray] = None  # None if not available

    @property
    def auc(self) -> float:
        """Normalized area under the curve, i.e. the mean PCK over the threshold range [%]."""
        return normalized_auc(self.thresholds, self.mean)

    @property
    def auc_std(self) -> Optional[float]:
        """
        Normalized area under the std curve [%], so that the AUC of the curves mean +- std is auc +- auc_std.

        It is an upper bound of the std over the sequences of the per-sequence AUC, reached when the PCKs of a sequence
        at all thresholds deviate from the mean together: this is nearly the case, since they are computed on the same
        predictions. The exact value would need the per-sequence curves, which the global tables do not hold.
        """
        return None if self.std is None else normalized_auc(self.thresholds, self.std)

    def restricted_to(self, thresholds: Sequence[float]) -> 'PckCurve':
        """The same curve, keeping only the given thresholds (e.g. those shared with the curves it is compared to)."""
        keep = np.isin(self.thresholds, thresholds)
        return replace(self, thresholds=self.thresholds[keep], mean=self.mean[keep],
                       std=None if self.std is None else self.std[keep])

    def band(self) -> Tuple[np.ndarray, np.ndarray]:
        """Lower and upper edges of the +-1 std band, within the PCK range; the curve itself if std is missing."""
        std = np.zeros_like(self.mean) if self.std is None else self.std
        return np.clip(self.mean - std, PCK_MIN, PCK_MAX), np.clip(self.mean + std, PCK_MIN, PCK_MAX)


def pck_curves_from_metrics(pck_results: Mapping[float, Mapping[str, Any]],
                            pck_std: Optional[Mapping[float, Mapping[str, Any]]] = None) -> List[PckCurve]:
    """
    One curve per algorithm, in order of appearance, from the metrics computed by evaluate_hpe.py.
    Parameters:
        pck_results: {threshold: {algorithm: metrics.PCK}}
        pck_std: {threshold: {algorithm: metrics.SequencesWeightedStd}}, the std over sequences of pck_results
    """
    thresholds = sorted(pck_results)
    algorithms = list(dict.fromkeys(algo for th in thresholds for algo in pck_results[th]))

    def average_over_joints(results: Mapping[float, Mapping[str, Any]], algo: str) -> np.ndarray:
        return np.array([results[th][algo].get_value()[1] for th in thresholds]) * 100

    return [PckCurve(algo, np.array(thresholds), average_over_joints(pck_results, algo),
                     average_over_joints(pck_std, algo) if pck_std else None)
            for algo in algorithms]


def load_pck_curves(folder: EvaluationFolder, algorithms: Optional[Sequence[str]] = None) -> List[PckCurve]:
    """
    One curve per algorithm, read from the global PCK tables of an output folder of evaluate_hpe.py; the std is None
    if the std tables are missing.
    Parameters:
        algorithms: the algorithms to read, in this order; default: every algorithm in the tables
    """
    thresholds = folder.pck_thresholds()
    if not thresholds:
        raise ValueError(f'{folder.path}: no PCK tables, was evaluate_hpe.py run with -pck?')

    available = folder.algorithms()
    algorithms = list(algorithms or available)
    unknown = [algo for algo in algorithms if algo not in available]
    if unknown:
        raise ValueError(f'{folder.path}: algorithms {unknown} not found, available: {available}')

    mean_tables = [folder.pck_table(th) for th in thresholds]
    std_tables = [folder.pck_table(th, std=True) for th in thresholds]
    has_std = all(table is not None for table in std_tables)

    def average_over_joints(tables: list, algo: str) -> np.ndarray:
        return np.array([table.value(PCK_AVERAGE_ROW, algo) for table in tables]) * 100

    return [PckCurve(algo, np.array(thresholds), average_over_joints(mean_tables, algo),
                     average_over_joints(std_tables, algo) if has_std else None)
            for algo in algorithms]
