"""Draw main metric-vs-shot curves from results/tables/summary.json.

Output: results/figures/{metric}_{dataset}.{png,pdf}
Needs matplotlib (optional dependency).
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import common  # noqa: E402

METRIC_KEYS = ["image_auroc", "pixel_auroc", "pixel_ap", "pixel_auprom"]
METRIC_LABELS = {
    "image_auroc": "Image AUROC",
    "pixel_auroc": "Pixel AUROC",
    "pixel_ap": "Pixel AP",
    "pixel_auprom": "AUPRO",
}
DATASET_LABELS = {
    "mvtec-ad": "MVTec AD",
    "visa": "VisA",
}
METHOD_LABELS = {
    "ours": "MATA",
    "patchcore": "PatchCore",
    "winclip": "WinCLIP",
}


def main() -> int:
    summary_path = common.TABLES_DIR / "summary.json"
    if not summary_path.exists():
        print(f"[error] missing {common.rel(summary_path)}; run scripts/aggregate.py first")
        return 1
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[error] matplotlib not installed (pip install matplotlib)")
        return 1

    payload = common.read_json(summary_path)
    summary = payload["summary"]
    common.FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    saved = 0
    for ds in sorted(summary):
        for metric in METRIC_KEYS:
            fig, ax = plt.subplots(figsize=(4.2, 3.2))
            any_line = False
            for method in sorted({m for s in summary[ds].values() for m in s}):
                xs, ys, errs = [], [], []
                for shot in sorted(summary[ds], key=lambda s: int(s)):
                    entry = summary[ds][shot].get(method)
                    if not entry:
                        continue
                    item = entry.get(metric) or {}
                    if item.get("mean") is None:
                        continue
                    xs.append(int(shot))
                    ys.append(item["mean"])
                    errs.append(item.get("std") or 0.0)
                if not xs:
                    continue
                any_line = True
                ax.errorbar(
                    xs,
                    ys,
                    yerr=errs,
                    marker="o",
                    capsize=3,
                    label=METHOD_LABELS.get(method, method),
                    linewidth=1.5,
                )
            if not any_line:
                plt.close(fig)
                continue
            ax.set_xlabel("shot (normal images per category)")
            ax.set_ylabel(METRIC_LABELS.get(metric, metric))
            ax.set_xticks([0, 1, 2, 4, 8])
            ax.set_title(f"{DATASET_LABELS.get(ds, ds)} — {METRIC_LABELS.get(metric, metric)}")
            ax.grid(alpha=0.3)
            ax.legend(frameon=False, fontsize=7)
            fig.tight_layout()
            for ext in ("png", "pdf"):
                fig.savefig(common.FIGURES_DIR / f"{metric}_{ds}.{ext}", dpi=300)
            plt.close(fig)
            saved += 1
    if saved == 0:
        print("[figures] summary has no metric values yet")
        return 0
    print(f"[figures] saved {saved} figure(s) to {common.rel(common.FIGURES_DIR)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
