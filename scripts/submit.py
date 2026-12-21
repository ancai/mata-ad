"""Queue runner for the Paper 3 matrix: run -> evaluate, skip completed, retry.

  python scripts/submit.py --dry-run                       # inspect plan
  python scripts/submit.py                                 # run everything pending
  python scripts/submit.py --datasets mvtec-ad --limit 3   # subset
  python scripts/submit.py --methods ours --shots 0 1      # zero/few-shot smoke
  python scripts/submit.py --limit 1 --limit-categories 1 # end-to-end smoke

A run is complete when results/metrics/<id>.json exists. If its scores exist
but metrics do not, only evaluation is queued.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import common  # noqa: E402


def is_done(run_id: str) -> bool:
    return (common.METRICS_DIR / f"{run_id}.json").exists()


def has_scores(run_id: str) -> bool:
    score_dir = common.RUNS_DIR / run_id / "scores"
    return score_dir.is_dir() and any(score_dir.glob("*.npz"))


def _call(cmd: list[str]) -> int:
    print("+ " + " ".join(cmd), flush=True)
    return subprocess.run(cmd).returncode


def main() -> int:
    parser = argparse.ArgumentParser(description="Queue pending Paper 3 runs")
    parser.add_argument("--dry-run", action="store_true", help="print what would run")
    parser.add_argument("--limit", type=int, default=0, help="process at most N pending runs (0 = all)")
    parser.add_argument("--datasets", nargs="+", default=None, help="filter datasets")
    parser.add_argument("--methods", nargs="+", default=None, help="filter methods")
    parser.add_argument("--shots", nargs="+", type=int, default=None, help="filter shots")
    parser.add_argument("--seeds", nargs="+", type=int, default=None, help="filter seeds")
    parser.add_argument("--device", default=common.default_device(), help="auto | cuda:0 | mps | cpu")
    parser.add_argument("--retries", type=int, default=1, help="retries per run on failure")
    parser.add_argument("--force", action="store_true", help="re-run/re-evaluate even if completed")
    parser.add_argument("--limit-categories", type=int, default=0,
                        help="debug: restrict to first K categories per run (implies --allow-partial eval)")
    args = parser.parse_args()

    manifest = common.load_manifest()
    runs = list(manifest["runs"])
    if args.datasets:
        runs = [r for r in runs if r["dataset"] in set(args.datasets)]
    if args.methods:
        runs = [r for r in runs if r["method"] in set(args.methods)]
    if args.shots is not None:
        runs = [r for r in runs if int(r["shot"]) in set(args.shots)]
    if args.seeds is not None:
        runs = [r for r in runs if int(r["seed"]) in set(args.seeds)]

    done = [r for r in runs if is_done(r["id"]) and not args.force]
    pending = [r for r in runs if r["id"] not in {d["id"] for d in done}]
    if args.limit > 0:
        pending = pending[: args.limit]

    print(f"[queue] selected={len(runs)}  done={len(done)}  pending={len(pending)}")
    if args.dry_run:
        for run in pending:
            action = "evaluate" if (has_scores(run["id"]) and not args.force) else "run+evaluate"
            print(f"  {run['id']:42s} {action}")
        return 0

    py = sys.executable
    failures: list[str] = []
    for index, run in enumerate(pending, start=1):
        rid = run["id"]
        print(f"\n[{index}/{len(pending)}] {rid}", flush=True)
        rc = 0
        need_run = args.force or not has_scores(rid)
        if need_run:
            cmd = [py, str(ROOT / "scripts" / "run.py"), "--run-id", rid, "--device", args.device]
            if args.force:
                cmd.append("--force")
            if args.limit_categories:
                cmd += ["--limit-categories", str(args.limit_categories)]
            rc = 1
            for attempt in range(1 + max(0, args.retries)):
                rc = _call(cmd)
                if rc == 0:
                    break
                print(f"[retry {attempt + 1}/{args.retries}] {rid} failed (rc={rc})", flush=True)
        if rc != 0:
            failures.append(rid)
            continue

        eval_cmd = [py, str(ROOT / "scripts" / "evaluate.py"), "--run-id", rid, "--force"]
        if args.limit_categories:
            eval_cmd.append("--allow-partial")
        rc = _call(eval_cmd)
        if rc != 0:
            failures.append(rid)

    if failures:
        print(f"\n[failed] {len(failures)} run(s): {', '.join(failures[:10])}", file=sys.stderr)
        return 1
    print(f"\n[ok] processed {len(pending)} run(s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
