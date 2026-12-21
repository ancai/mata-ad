"""Offline self-check for the Paper 3 skeleton (no torch, no data, no GPU).

Verifies:
  1. scripts/stats.py pure-Python fallbacks
  2. src/metrics.py AUROC / AP / AUPRO (AUPRO skipped if scipy is absent)
  3. run-matrix generation matches expected_runs and unique ids
  4. deterministic few-shot selection (select_shots)
  5. prepare_data parsers on tiny synthetic MVTec AD and VisA layouts
  6. aggregate.aggregate_records mean/sd + paired test plumbing

Run: python scripts/selfcheck.py
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import aggregate  # noqa: E402
import common  # noqa: E402
import gen_matrix  # noqa: E402
import prepare_data  # noqa: E402
import stats  # noqa: E402
from src import metrics  # noqa: E402


def check_metrics() -> None:
    labels = [0, 0, 0, 1, 1, 1]
    assert abs(metrics.auroc([0.1, 0.2, 0.3, 0.7, 0.8, 0.9], labels) - 1.0) < 1e-12
    assert abs(metrics.auroc([0.9, 0.8, 0.7, 0.3, 0.2, 0.1], labels) - 0.0) < 1e-12
    assert abs(metrics.auroc([0.5] * 6, labels) - 0.5) < 1e-12
    assert abs(metrics.auroc([0.2, 0.4, 0.1, 0.3, 0.5, 0.6], labels) - 8 / 9) < 1e-12
    assert abs(metrics.average_precision([0.1, 0.2, 0.3, 0.7, 0.8, 0.9], labels) - 1.0) < 1e-12
    assert abs(metrics.average_precision([0.6, 0.5, 0.4, 0.3, 0.2, 0.1], labels) - (0.25 + 0.4 + 0.5) / 3) < 1e-9
    try:
        import numpy as np
    except ImportError:
        print("[selfcheck] numpy missing: AUPRO skipped")
    else:
        maps = np.zeros((2, 4, 4), dtype=np.float32)
        maps[1, 1:3, 1:3] = 1.0
        try:
            value = metrics.auprom(maps, (maps > 0.5).astype(np.uint8), max_fpr=0.3, num_thresholds=10)
            assert abs(value - 1.0) < 1e-6, value
        except RuntimeError:
            print("[selfcheck] scipy missing: AUPRO skipped")
    print("[selfcheck] metrics ok")


def check_matrix() -> None:
    matrix = common.load_matrix()
    methods = common.load_methods()
    manifest = gen_matrix.build(matrix, methods)
    assert manifest["meta"]["run_count"] == int(matrix["expected_runs"]), manifest["meta"]["run_count"]
    ids = [r["id"] for r in manifest["runs"]]
    assert len(ids) == len(set(ids))
    assert all(r["dataset"] in matrix["datasets"] for r in manifest["runs"])
    print(f"[selfcheck] matrix ok: {len(ids)} runs")


def check_shots() -> None:
    files = [f"cat/train/good/{i:03d}.png" for i in range(10)]
    a = common.select_shots(files, 2, 42, category="cat")
    b = common.select_shots(files, 2, 42, category="cat")
    assert len(a) == 2 and a == b and a == sorted(a)
    assert common.select_shots(files, 0, 42, category="cat") == []
    try:
        common.select_shots(files, 11, 42, category="cat")
        raise AssertionError("expected ValueError for shot > available")
    except ValueError:
        pass
    print("[selfcheck] shot selection ok")


def check_prepare_data() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        cat = root / "bottle"
        for rel in ("train/good/000.png", "test/good/000.png", "test/broken/000.png"):
            path = cat / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"\x89PNG\r\n\x1a\n")
        mask = cat / "ground_truth" / "broken" / "000_mask.png"
        mask.parent.mkdir(parents=True, exist_ok=True)
        mask.write_bytes(b"\x89PNG\r\n\x1a\n")
        mvtec = prepare_data.build_mvtec(root, ["bottle"])
        info = mvtec["categories"]["bottle"]
        assert info["train_normal"] == ["bottle/train/good/000.png"]
        assert len(info["test"]) == 2
        anomaly = [e for e in info["test"] if e["label"] == 1]
        assert len(anomaly) == 1 and anomaly[0]["mask"] == "bottle/ground_truth/broken/000_mask.png"

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        files = {
            "candle/Data/Images/Normal/000.JPG": b"x",
            "candle/Data/Images/Anomaly/000.JPG": b"x",
            "candle/Data/Masks/Anomaly/000.png": b"x",
            "split_csv/1cls.csv": (
                "object,split,label,image,mask\n"
                "candle,train,normal,candle/Data/Images/Normal/000.JPG,\n"
                "candle,test,normal,candle/Data/Images/Normal/000.JPG,\n"
                "candle,test,anomaly,candle/Data/Images/Anomaly/000.JPG,candle/Data/Masks/Anomaly/000.png\n"
            ).encode(),
        }
        for rel, payload in files.items():
            path = root / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(payload)
        visa = prepare_data.build_visa(root)
        info = visa["categories"]["candle"]
        assert len(info["train_normal"]) == 1 and len(info["test"]) == 2
        assert sorted(e["label"] for e in info["test"]) == [0, 1]
        anomaly_entry = next(e for e in info["test"] if e["label"] == 1)
        assert anomaly_entry["mask"] == "candle/Data/Masks/Anomaly/000.png"
    print("[selfcheck] prepare_data parsers ok")


def check_aggregate() -> None:
    def rec(method: str, seed: int, value: float) -> dict:
        summary = {
            m: {"mean": value, "std": 0.0, "n": 2}
            for m in ("image_auroc", "pixel_auroc", "pixel_ap", "pixel_auprom")
        }
        return {
            "id": f"d__{method}__k1__s{seed:03d}", "dataset": "d", "method": method,
            "shot": 1, "seed": seed, "categories": 2,
            "summary": summary,
            "per_category": {
                "c1": {"image_auroc": value, "pixel_auroc": value, "pixel_ap": value, "pixel_auprom": value},
                "c2": {"image_auroc": value, "pixel_auroc": value, "pixel_ap": value, "pixel_auprom": value},
            },
        }

    records = [rec("ours", s, v) for s, v in zip([42, 0, 1], [0.90, 0.92, 0.91])]
    records += [rec("base", s, v) for s, v in zip([42, 0, 1], [0.80, 0.85, 0.86])]
    agg = aggregate.aggregate_records(records, reference="ours")
    entry = agg["summary"]["d"]["1"]["ours"]
    assert abs(entry["image_auroc"]["mean"] - 0.91) < 1e-12
    assert abs(entry["image_auroc"]["std"] - 0.01) < 1e-12
    paired = [p for p in agg["paired"] if p["metric"] == "image_auroc"]
    assert len(paired) == 1
    p = paired[0]
    assert p["baseline"] == "base" and p["n_pairs"] == 3
    assert abs(p["mean_diff"] - 0.07333333333333333) < 1e-9
    assert p["p_t"] is not None and p["p_holm"] is not None and 0.0 <= p["p_t"] <= 1.0
    assert p["seed_wins"] == 3
    print("[selfcheck] aggregate ok")


def main() -> int:
    stats.self_test()
    check_metrics()
    check_matrix()
    check_shots()
    check_prepare_data()
    check_aggregate()
    print("[selfcheck] ALL PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
