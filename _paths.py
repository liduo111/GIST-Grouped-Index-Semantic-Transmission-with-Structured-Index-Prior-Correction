from pathlib import Path


def find_workspace_root(start: Path | None = None) -> Path:
    current = Path(__file__).resolve() if start is None else Path(start).resolve()
    if current.is_file():
        current = current.parent
    for parent in (current, *current.parents):
        if (parent / "gdun_visualize_16x16.py").is_file() and (parent / "paper_ieee_jscc").is_dir():
            return parent
    raise RuntimeError(f"Could not locate DUN-JSCC workspace from {current}")


WORKSPACE_ROOT = find_workspace_root()
EXPERIMENTS_ROOT = WORKSPACE_ROOT / "paper_ieee_jscc" / "experiments"
RAW_METRICS_ROOT = EXPERIMENTS_ROOT / "raw_metrics"
TABLES_ROOT = EXPERIMENTS_ROOT / "tables"
FIGURES_ROOT = EXPERIMENTS_ROOT / "figures"
PLOTS_ROOT = EXPERIMENTS_ROOT / "plots"
KODAK24_DIR = WORKSPACE_ROOT / "_tmp_kodak24"


def dense_snr_list(include_clean: bool = True) -> list[int | None]:
    values: list[int | None] = list(range(16))
    if include_clean:
        values.append(None)
    return values
