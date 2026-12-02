"""Dataset dataclass + DatasetRegistry.load() from configs/datasets.yaml."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from tact.config import REPO_ROOT, load_datasets_config


@dataclass(frozen=True)
class Dataset:
    name: str
    root_path: Path
    ground_truth_path: Path | None
    description: str


class DatasetRegistry:
    def __init__(self, datasets: dict[str, Dataset]):
        self._datasets = datasets

    @classmethod
    def load(cls) -> "DatasetRegistry":
        raw = load_datasets_config()
        datasets = {
            name: Dataset(
                name=name,
                root_path=REPO_ROOT / cfg["root_path"],
                ground_truth_path=(
                    REPO_ROOT / cfg["ground_truth_path"] if cfg.get("ground_truth_path") else None
                ),
                description=(cfg.get("description") or "").strip(),
            )
            for name, cfg in raw.items()
        }
        return cls(datasets)

    def get(self, name: str) -> Dataset:
        try:
            return self._datasets[name]
        except KeyError:
            raise KeyError(f"Unknown dataset {name!r}; known datasets: {self.names()}") from None

    def names(self) -> list[str]:
        return sorted(self._datasets)
