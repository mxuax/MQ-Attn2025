"""SAS context length: SASRec cap 200, shortened only if the file is shorter.

Rule, applied to the longest raw user sequence (complete, pre-split):
  max <= 50  -> T=50
  max <= 100 -> T=100
  otherwise  -> T=200
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent
SEQUENCE_DIR = ROOT / "data" / "sequences"


def sequence_lengths(path: Path) -> list[int]:
    lengths = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        lengths.append(len(line.split()) - 1)
    if not lengths:
        raise ValueError(f"no sequences in {path}")
    return lengths


def choose_maxlen(max_length: int) -> int:
    if max_length <= 50:
        return 50
    if max_length <= 100:
        return 100
    return 200


def maxlen_for_dataset(data_name: str, data_dir: str | Path | None = None) -> int:
    path = Path(data_dir or SEQUENCE_DIR) / f"{data_name}.txt"
    return choose_maxlen(max(sequence_lengths(path)))


def batch_size_for(max_seq_length: int) -> int:
    return 128 if max_seq_length >= 100 else 256


def architecture_length_suffix(max_seq_length: int) -> str:
    return "" if max_seq_length == 50 else f"-t{max_seq_length}"


def architecture_id(
    model: str,
    hidden_size: int,
    max_seq_length: int,
    num_queries: int | None = None,
    seed: int = 42,
) -> str:
    length = architecture_length_suffix(max_seq_length)
    if model == "sas_miq":
        return f"sas_miq_q{num_queries}-h{hidden_size}{length}-seed{seed}"
    return f"{model}-h{hidden_size}{length}-seed{seed}"


def length_report(data_dir: Path | None = None) -> list[dict]:
    rows = []
    for path in sorted((data_dir or SEQUENCE_DIR).glob("*.txt")):
        lengths = sequence_lengths(path)
        mx = max(lengths)
        rows.append(
            {
                "dataset": path.stem,
                "n": len(lengths),
                "mean": sum(lengths) / len(lengths),
                "max": mx,
                "n_gt_50": sum(x > 50 for x in lengths),
                "n_gt_100": sum(x > 100 for x in lengths),
                "n_gt_200": sum(x > 200 for x in lengths),
                "maxlen": choose_maxlen(mx),
            }
        )
    return rows


if __name__ == "__main__":
    print(f"{'dataset':40} {'n':>5} {'mean':>6} {'max':>5} {'>50':>4} {'>100':>5} {'>200':>5}  T")
    for row in length_report():
        print(
            f"{row['dataset']:40} {row['n']:5d} {row['mean']:6.1f} {row['max']:5d} "
            f"{row['n_gt_50']:4d} {row['n_gt_100']:5d} {row['n_gt_200']:5d}  T={row['maxlen']}"
        )
