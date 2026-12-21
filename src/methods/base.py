"""Method interface shared by `ours` and wrapped baselines.

A method object is created per (category, shot, seed). `run.py` calls
`fit()` on the selected normal images (skip for shot=0) and `predict()` on the
frozen test entries, then expects:

  {"image_scores": np.ndarray (N,), "anomaly_maps": np.ndarray (N, H, W)}

Higher score = more anomalous. Map resolution is free; run.py resizes to
eval_size before saving.
"""

from __future__ import annotations

from pathlib import Path


class AnomalyMethod:
    name = "base"
    requires_fit = True

    def __init__(
        self,
        category: str,
        shot: int,
        seed: int,
        device: str = "auto",
        train_cfg: dict | None = None,
        method_cfg: dict | None = None,
    ) -> None:
        self.category = category
        self.shot = int(shot)
        self.seed = int(seed)
        self.device = device
        self.train_cfg = dict(train_cfg or {})
        self.method_cfg = dict(method_cfg or {})

    def fit(self, train_normal_files: list[str], data_root: Path) -> None:
        """Adapt on `self.shot` normal images (relative paths under data_root)."""
        return None

    def predict(self, test_entries: list[dict], data_root: Path) -> dict:
        raise NotImplementedError
