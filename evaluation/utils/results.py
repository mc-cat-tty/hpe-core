"""
Read back the results that evaluate_hpe.py saves in its output folder, so that they can be compared or re-plotted
without evaluating the predictions again.

Layout of an output folder (see evaluate_hpe.main):
    <folder>/
        pck_<th>.txt, pck_<th>_std.txt      global PCK at threshold <th> and its std over sequences
        mpjpe.txt, mpjpe_std.txt, ...       other global metrics
        <sequence>/                         one subfolder per evaluated sequence
"""

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Set

# row of the PCK tables holding the PCK averaged over the joints
PCK_AVERAGE_ROW = 'avg PCK'


@dataclass(frozen=True)
class Table:
    """A metrics table as written by tabulate: one row per joint (plus averages), one column per algorithm."""
    columns: List[str]
    rows: Dict[str, List[float]]

    def value(self, row: str, column: str) -> float:
        return self.rows[row][self.columns.index(column)]


def read_table(path: Path) -> Table:
    """Parse a table saved by evaluate_hpe.py in tabulate's 'simple' format (.txt), e.g.

        Joint             movenet_eventCount
        --------------  --------------------
        head                            0.96
        avg PCK                         0.84

    The dashed rule gives the width of each column, so row labels may contain spaces.
    """
    lines = [line for line in Path(path).read_text().splitlines() if line.strip()]
    rule_index = next((i for i, line in enumerate(lines) if re.fullmatch(r'[-\s]*-[-\s]*', line)), None)
    if rule_index is None or rule_index == 0:
        raise ValueError(f'{path}: not a table in tabulate "simple" format')

    spans = [m.span() for m in re.finditer(r'-+', lines[rule_index])]
    header = lines[rule_index - 1]
    columns = [header[start:end].strip() for start, end in spans[1:]]
    label_end = spans[0][1]

    rows = dict()
    for line in lines[rule_index + 1:]:
        values = line[label_end:].split()
        if len(values) != len(columns):
            raise ValueError(f'{path}: expected {len(columns)} values in row "{line.strip()}"')
        rows[line[:label_end].strip()] = [float(v) for v in values]
    return Table(columns, rows)


class EvaluationFolder:
    """An output folder of evaluate_hpe.py, i.e. the evaluation of one predictions folder."""

    _PCK_FILE = re.compile(r'pck_(?P<threshold>\d+(?:\.\d+)?)\.txt')

    def __init__(self, path: Path):
        self.path = Path(path)
        if not self.path.is_dir():
            raise FileNotFoundError(f'{self.path} is not an evaluation folder')

    @property
    def name(self) -> str:
        return self.path.name

    def sequences(self) -> Set[str]:
        """Names of the evaluated sequences."""
        return {p.name for p in self.path.iterdir() if p.is_dir()}

    def _pck_paths(self) -> Dict[float, Path]:
        """{threshold: path} of the global PCK tables; the path keeps the threshold as spelled in the file name."""
        matches = ((p, self._PCK_FILE.fullmatch(p.name)) for p in self.path.glob('pck_*.txt'))
        return {float(m['threshold']): p for p, m in matches if m}

    def pck_thresholds(self) -> List[float]:
        """Thresholds of the global PCK tables in the folder, sorted."""
        return sorted(self._pck_paths())

    def pck_table(self, threshold: float, std: bool = False) -> Optional[Table]:
        """Global PCK table at `threshold` (or its std over sequences), None if the folder does not hold it."""
        path = self._pck_paths().get(threshold)
        if path is not None and std:
            path = path.with_name(f'{path.stem}_std.txt')
        return read_table(path) if path is not None and path.exists() else None

    def algorithms(self) -> List[str]:
        """Algorithms (i.e. prediction files stems) evaluated in this folder, read from the first PCK table."""
        thresholds = self.pck_thresholds()
        return self.pck_table(thresholds[0]).columns if thresholds else []
