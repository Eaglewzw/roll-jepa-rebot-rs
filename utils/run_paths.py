"""Output layout shared by training, MuJoCo and hardware sessions."""
from itertools import count
from pathlib import Path

RUNS = Path(__file__).resolve().parents[1] / "runs"


def new_run(parent: Path, name: str) -> Path:
    """Reserve a fresh run atomically. Concurrent jobs cannot overwrite each other."""
    if not name or Path(name).name != name or name in (".", ".."):
        raise ValueError("Use a single directory name for the run")
    for n in count(1):
        path = parent / (name if n == 1 else f"{name}{n}")
        try:
            path.mkdir(parents=True)
        except FileExistsError:
            continue
        return path


def training_dir(checkpoint: Path) -> Path:
    """Accept both the weights/ layout and flat legacy checkpoints."""
    parent = checkpoint.parent
    return parent.parent if parent.name == "weights" else parent
