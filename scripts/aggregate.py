"""Aggregate seed-level metrics into tables with paired tests.

Input:  results/metrics/<run_id>.json (from scripts/evaluate.py)
Output: results/tables/summary.json, summary.md, paired_tests.json/.md,
        seed_level.csv, per_category.csv

Statistics: per-category metric -> mean over
categories (one run's value) -> mean +- sd over seeds; paired t-test, Wilcoxon
signed-rank, Cohen's dz, bootstrap CI on same (dataset, shot, seed) pairs vs the
reference method (`ours`), with Holm correction within each (dataset, shot,
metric) family across baselines.

Examples:
  python scripts/aggregate.py
  python scripts/aggregate.py --require-complete
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import common  # noqa: E402
import stats  # noqa: E402

METRIC_KEYS = ["image_auroc", "pixel_auroc", "pixel_ap", "pixel_auprom"]
METRIC_LABELS = {
    "image_auroc": "Image AUROC",
    "pixel_auroc": "Pixel AUROC",
    "pixel_ap": "Pixel AP",
    "pixel_auprom": "AUPRO",
}


def collect_records(metrics_dir: Path = common.METRICS_DIR) -> list[dict]:
    records = []
    if not metrics_dir.is_dir():
        return records
    for path in sorted(metrics_dir.glob("*.json")):
        records.append(common.read_json(path))
    return records


def _seed_values(records: list[dict]) -> dict[tuple, dict]:
    """(dataset, method, shot) -> {seed -> {metric -> run_value}} (dataset mean over categories)."""
    out: dict[tuple, dict] = defaultdict(dict)
    for rec in records:
        key = (rec["dataset"], rec["method"], int(rec["shot"]))
        vals = {}
        for metric in METRIC_KEYS:
            item = rec.get("summary", {}).get(metric)
            vals[metric] = None if item is None else item.get("mean")
        out[key][int(rec["seed"])] = vals
    return out


def aggregate_records(records: list[dict], reference: str = "ours", alpha: float = 0.05,
                      do_holm: bool = True) -> dict:
    seed_map = _seed_values(records)

    summary: dict[str, dict] = {}
    category_summary: dict[str, dict] = {}
    paired: list[dict] = []

    datasets = sorted({rec["dataset"] for rec in records})
    methods = sorted({rec["method"] for rec in records})

    # per-seed category values for category_summary and seed_level.csv
    seed_rows = []
    cat_seed_vals: dict[tuple, dict] = defaultdict(lambda: defaultdict(dict))  # (ds, method, shot, cat, metric) -> seed -> val
    for rec in records:
        for cat, res in rec.get("per_category", {}).items():
            for metric in METRIC_KEYS:
                value = res.get(metric)
                if value is not None:
                    cat_seed_vals[(rec["dataset"], rec["method"], int(rec["shot"]), cat, metric)][int(rec["seed"])] = float(value)
        for metric in METRIC_KEYS:
            item = rec.get("summary", {}).get(metric)
            if item is not None and item.get("mean") is not None:
                seed_rows.append({
                    "dataset": rec["dataset"], "method": rec["method"], "shot": int(rec["shot"]),
                    "seed": int(rec["seed"]), "metric": metric, "value": float(item["mean"]),
                })

    for ds in datasets:
        summary[ds] = {}
        category_summary[ds] = {}
        shots = sorted({key[2] for key in seed_map if key[0] == ds})
        for shot in shots:
            summary[ds][str(shot)] = {}
            category_summary[ds][str(shot)] = {}
            for method in methods:
                seeds_map = seed_map.get((ds, method, shot))
                if not seeds_map:
                    continue
                seeds_sorted = sorted(seeds_map)
                entry: dict = {"n_seeds": len(seeds_sorted), "seeds": seeds_sorted}
                for metric in METRIC_KEYS:
                    vals = [seeds_map[s][metric] for s in seeds_sorted if seeds_map[s][metric] is not None]
                    if vals:
                        entry[metric] = {"mean": stats.mean(vals), "std": stats.stdev(vals)}
                    else:
                        entry[metric] = {"mean": None, "std": None}
                summary[ds][str(shot)][method] = entry

            # category-level summary over seeds
            cats = sorted({key[3] for key in cat_seed_vals if key[0] == ds and key[2] == shot})
            for cat in cats:
                for method in methods:
                    cat_entry = {}
                    any_val = False
                    for metric in METRIC_KEYS:
                        seed_dict = cat_seed_vals.get((ds, method, shot, cat, metric), {})
                        vals = list(seed_dict.values())
                        if vals:
                            any_val = True
                            cat_entry[metric] = {"mean": stats.mean(vals), "std": stats.stdev(vals), "n": len(vals)}
                        else:
                            cat_entry[metric] = {"mean": None, "std": None, "n": 0}
                    if any_val:
                        category_summary[ds][str(shot)].setdefault(method, {})[cat] = cat_entry

    # paired comparisons vs reference within same (dataset, shot, seed)
    pvalue_families: dict[tuple, dict[str, float]] = defaultdict(dict)
    for ds in datasets:
        shots = sorted({key[2] for key in seed_map if key[0] == ds})
        for shot in shots:
            ref_seeds = seed_map.get((ds, reference, shot), {})
            if not ref_seeds:
                continue
            for method in methods:
                if method == reference:
                    continue
                seeds_map = seed_map.get((ds, method, shot), {})
                common_seeds = sorted(set(ref_seeds) & set(seeds_map))
                if len(common_seeds) < 2:
                    continue
                for metric in METRIC_KEYS:
                    x = [ref_seeds[s][metric] for s in common_seeds if ref_seeds[s][metric] is not None and seeds_map[s][metric] is not None]
                    y = [seeds_map[s][metric] for s in common_seeds if ref_seeds[s][metric] is not None and seeds_map[s][metric] is not None]
                    if len(x) < 2:
                        continue
                    t_res = stats.paired_t_test(x, y)
                    w_res = stats.wilcoxon_signed_rank(x, y)
                    diffs = stats.paired_diff(x, y)
                    ci_lo, ci_hi = stats.bootstrap_ci_mean(diffs, n_boot=10000, alpha=alpha, seed=0)
                    item = {
                        "dataset": ds, "shot": shot, "metric": metric,
                        "reference": reference, "baseline": method,
                        "n_pairs": len(x),
                        "mean_ref": stats.mean(x), "mean_baseline": stats.mean(y),
                        "mean_diff": t_res["mean_diff"],
                        "ci_low": ci_lo, "ci_high": ci_hi,
                        "t": t_res["t"], "p_t": t_res["p"],
                        "wilcoxon_p": w_res["p"],
                        "cohens_dz": stats.cohens_dz(x, y),
                        "seed_wins": int(sum(1 for d in diffs if d > 0)),
                        "seed_losses": int(sum(1 for d in diffs if d < 0)),
                    }
                    paired.append(item)
                    if do_holm and t_res["p"] is not None:
                        pvalue_families[(ds, shot, metric)][method] = float(t_res["p"])

    if do_holm:
        adjusted: dict[tuple, float] = {}
        for family, pvals in pvalue_families.items():
            for method, p_adj in stats.holm(pvals).items():
                if p_adj is not None:
                    adjusted[(family[0], family[1], family[2], method)] = float(p_adj)
        for item in paired:
            item["p_holm"] = adjusted.get((item["dataset"], item["shot"], item["metric"], item["baseline"]))
    else:
        for item in paired:
            item["p_holm"] = None

    return {
        "meta": {
            "reference": reference, "alpha": alpha, "holm": do_holm,
            "n_records": len(records), "metrics": METRIC_KEYS,
            "generated_by": "scripts/aggregate.py",
        },
        "summary": summary,
        "category_summary": category_summary,
        "paired": paired,
        "seed_rows": seed_rows,
    }


def _fmt_cell(entry: dict | None, metric: str) -> str:
    if not entry or entry.get(metric, {}).get("mean") is None:
        return "--"
    m = entry[metric]["mean"]
    s = entry[metric]["std"] or 0.0
    return f"{m:.4f}±{s:.4f}"


def write_tables(agg: dict, out_dir: Path = common.TABLES_DIR) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = agg["summary"]
    ref = agg["meta"]["reference"]

    common.write_json(out_dir / "summary.json", {
        "meta": agg["meta"],
        "summary": summary,
        "category_summary": agg["category_summary"],
        "paired": agg["paired"],
    })

    lines = ["# Paper 3 summary (mean ± sd over seeds; per-seed value = mean over categories)", ""]
    for ds in sorted(summary):
        lines.append(f"## {ds}")
        lines.append("")
        shots = sorted(summary[ds], key=lambda s: int(s))
        for shot in shots:
            rows = summary[ds][shot]
            if not rows:
                continue
            lines.append(f"### shot = {shot}")
            lines.append("")
            header = "| method | n | " + " | ".join(METRIC_LABELS[m] for m in METRIC_KEYS) + " |"
            sep = "|---|---:|" + "---|" * len(METRIC_KEYS)
            lines.append(header)
            lines.append(sep)
            for method in sorted(rows):
                entry = rows[method]
                cells = " | ".join(_fmt_cell(entry, m) for m in METRIC_KEYS)
                star = " (ref)" if method == ref else ""
                lines.append(f"| {method}{star} | {entry['n_seeds']} | {cells} |")
            lines.append("")
    (out_dir / "summary.md").write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")

    paired = agg["paired"]
    common.write_json(out_dir / "paired_tests.json", {"meta": agg["meta"], "paired": paired})
    plines = ["# Paired comparisons vs reference (same dataset, shot and seed)", ""]
    if paired:
        plines.append("| dataset | shot | metric | ref | baseline | n | Δ (ref-baseline) | 95% CI | t | p | p_holm | wins |")
        plines.append("|---|---:|---|---|---|---:|---:|---|---:|---:|---:|---:|")
        for it in paired:
            ci = f"[{it['ci_low']:.4f}, {it['ci_high']:.4f}]"
            t = "--" if it["t"] is None else f"{it['t']:.2f}"
            p = "--" if it["p_t"] is None else f"{it['p_t']:.4g}"
            ph = "--" if it.get("p_holm") is None else f"{it['p_holm']:.4g}"
            plines.append(
                f"| {it['dataset']} | {it['shot']} | {it['metric']} | {it['reference']} | {it['baseline']} | "
                f"{it['n_pairs']} | {it['mean_diff']:+.4f} | {ci} | {t} | {p} | {ph} | {it['seed_wins']}/{it['n_pairs']} |"
            )
    else:
        plines.append("No paired entries (need >=2 shared seeds between reference and baseline).")
    (out_dir / "paired_tests.md").write_text("\n".join(plines) + "\n", encoding="utf-8")

    seed_rows = agg.get("seed_rows", [])
    with (out_dir / "seed_level.csv").open("w", newline="", encoding="utf-8") as handle:
        fields = ["dataset", "method", "shot", "seed", "metric", "value"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in seed_rows:
            writer.writerow(row)

    # per-category long table (mean ± sd over seeds)
    cat_rows = []
    for ds in sorted(agg["category_summary"]):
        for shot in sorted(agg["category_summary"][ds], key=lambda s: int(s)):
            for method in sorted(agg["category_summary"][ds][shot]):
                for cat, charges in sorted(agg["category_summary"][ds][shot][method].items()):
                    for metric in METRIC_KEYS:
                        item = charges.get(metric)
                        if item and item.get("mean") is not None:
                            cat_rows.append({
                                "dataset": ds, "method": method, "shot": shot, "category": cat,
                                "metric": metric, "mean": item["mean"], "std": item["std"], "n": item["n"],
                            })
    with (out_dir / "per_category.csv").open("w", newline="", encoding="utf-8") as handle:
        fields = ["dataset", "method", "shot", "category", "metric", "mean", "std", "n"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in cat_rows:
            writer.writerow(row)


def main() -> int:
    parser = argparse.ArgumentParser(description="Aggregate Paper 3 metrics")
    parser.add_argument("--require-complete", action="store_true",
                        help="fail if any run in configs/runs.yaml has no metrics JSON")
    args = parser.parse_args()

    manifest = common.load_manifest()
    expected_ids = [run["id"] for run in manifest["runs"]]
    records = collect_records()
    present_ids = {rec["id"] for rec in records}

    if args.require_complete:
        missing = [rid for rid in expected_ids if rid not in present_ids]
        if missing:
            print(f"[error] {len(missing)} runs have no metrics; first: {missing[:3]}")
            return 1

    if not records:
        print("[error] no metrics found under results/metrics/; run evaluate.py first")
        return 1

    eval_cfg = common.load_eval_cfg()
    agg_cfg = eval_cfg.get("aggregation", {})
    reference = str(agg_cfg.get("reference", "ours"))
    alpha = float(agg_cfg.get("alpha", 0.05))
    do_holm = bool(agg_cfg.get("holm", True))
    agg = aggregate_records(records, reference=reference, alpha=alpha, do_holm=do_holm)
    write_tables(agg)

    print(f"[aggregate] records={len(records)}/{len(expected_ids)}  reference={reference}")
    print(f"[saved] {common.rel(common.TABLES_DIR / 'summary.md')}")
    print(f"[saved] {common.rel(common.TABLES_DIR / 'summary.json')}")
    print(f"[saved] {common.rel(common.TABLES_DIR / 'paired_tests.md')}")
    print(f"[saved] {common.rel(common.TABLES_DIR / 'seed_level.csv')}")
    print(f"[saved] {common.rel(common.TABLES_DIR / 'per_category.csv')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
