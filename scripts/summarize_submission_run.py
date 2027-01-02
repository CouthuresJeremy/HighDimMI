#!/usr/bin/env python3
"""Merge per-suite submission CSVs and generate a Markdown evaluation report.

Used by .github/workflows/evaluate-submission.yml after parallel suite jobs finish,
and usable locally to merge per-suite outputs from scripts/run_submission.py --output.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from run_submission import (  # noqa: E402
    RANKINGS,
    SUITE_ORDER,
    _key,
    _rmse,
    compare_fresh,
    find_differences,
    write_rows,
)


def _read_csv(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def load_suite_dir(directory: Path | None) -> list[dict[str, Any]]:
    """Read and merge per-suite CSVs from a directory in canonical suite order."""
    if directory is None or not directory.exists():
        return []
    by_suite: dict[str, list[dict[str, Any]]] = {}
    for csv_path in sorted(directory.glob("*.csv")):
        for row in _read_csv(csv_path):
            by_suite.setdefault(row["suite"], []).append(row)
    ordered_suites = [s for s in SUITE_ORDER if s in by_suite] + [
        s for s in sorted(by_suite) if s not in SUITE_ORDER
    ]
    rows: list[dict[str, Any]] = []
    for suite in ordered_suites:
        rows.extend(by_suite[suite])
    return rows


def _suite_metrics(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(row["suite"], []).append(row)
    metrics: dict[str, dict[str, Any]] = {}
    for suite, s_rows in grouped.items():
        null_rows = [r for r in s_rows if float(r["true_mi_nats"]) == 0.0]
        wall_vals = [float(r["wall_time_s"]) for r in s_rows if r.get("wall_time_s")]
        metrics[suite] = {
            "count": len(s_rows),
            "rmse_nats": _rmse(s_rows),
            "null_rmse_nats": _rmse(null_rows) if null_rows else None,
            "wall_time_s": sum(wall_vals) if wall_vals else None,
        }
    return metrics


def format_duration(seconds: float | None) -> str:
    if seconds is None:
        return "—"
    if seconds < 60:
        return f"{seconds:.1f} s"
    minutes, rem = divmod(seconds, 60)
    if minutes < 60:
        return f"{int(minutes)}m {rem:04.1f}s"
    hours, minutes = divmod(minutes, 60)
    return f"{int(hours)}h {int(minutes):02d}m {rem:04.1f}s"


def build_report(
    *,
    meta: dict[str, Any],
    submission: Path,
    mode: str,
    official_rows: list[dict[str, Any]],
    fresh_rows: list[dict[str, Any]],
    fresh_seed: int | None,
    differing: list[tuple[dict[str, Any], float | None]] | None,
    tolerance: float,
    run_url: str | None = None,
) -> str:
    metrics = _suite_metrics(official_rows)
    lines: list[str] = [
        f"## HighDimMI Evaluation: `{meta['id']}` ({meta['name']})",
        "",
        f"- **Submission:** `{submission.as_posix()}`",
        f"- **Author:** {meta.get('author', 'Unknown')}",
        f"- **Mode:** `{mode}`",
    ]
    if fresh_seed is not None and fresh_rows:
        lines.append(f"- **Fresh seed:** `{fresh_seed}`")
    if run_url:
        lines.append(f"- **Workflow run:** {run_url}")

    if mode == "check" and differing is not None:
        reproduced = len(official_rows) - len(differing)
        status = "PASS" if not differing else "FAIL"
        lines.extend(
            [
                "",
                f"### Reproducibility Check (`--check`, tolerance `{tolerance:g}` nats): **{status}**",
                "",
                f"Reproduced **{reproduced}/{len(official_rows)}** saved results.",
            ]
        )
        if differing:
            lines.extend(["", "```text"])
            for row, prev in differing[:20]:
                saved_label = "nothing" if prev is None else f"{prev:.6f}"
                lines.append(
                    f"[DIFF] {'/'.join(_key(row))}: saved {saved_label}, "
                    f"rerun {float(row['mi_nats']):.6f}"
                )
            if len(differing) > 20:
                lines.append(f"... and {len(differing) - 20} more differing rows")
            lines.append("```")

    lines.extend(
        [
            "",
            "### Official Suite Scores",
            "",
            "| Suite | Datasets | RMSE (nats) | Null RMSE (nats) | Compute Time |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for suite in SUITE_ORDER:
        if suite not in metrics:
            continue
        m = metrics[suite]
        null_str = "—" if m["null_rmse_nats"] is None else f"{m['null_rmse_nats']:.4f}"
        lines.append(
            f"| `{suite}` | {m['count']} | {m['rmse_nats']:.4f} | {null_str} | "
            f"{format_duration(m['wall_time_s'])} |"
        )

    for ranking, members in RANKINGS.items():
        if len(members) == 1 or not set(members) <= set(metrics):
            continue
        overall_rmse = math.sqrt(
            sum(metrics[s]["rmse_nats"] ** 2 for s in members) / len(members)
        )
        null_vals = [metrics[s]["null_rmse_nats"] for s in members]
        overall_null = (
            math.sqrt(sum(v * v for v in null_vals) / len(null_vals))
            if all(v is not None for v in null_vals)
            else None
        )
        ranked_count = sum(metrics[s]["count"] for s in members)
        wall_vals = [metrics[s]["wall_time_s"] for s in members]
        ranked_wall = sum(wall_vals) if all(v is not None for v in wall_vals) else None
        overall_null_str = "—" if overall_null is None else f"{overall_null:.4f}"
        lines.append(
            f"| **{ranking} (equal-suite)** | **{ranked_count}** | "
            f"**{overall_rmse:.4f}** | **{overall_null_str}** | "
            f"**{format_duration(ranked_wall)}** |"
        )

    if fresh_rows:
        lines.extend(
            [
                "",
                f"### Fresh-Seed Generalization Check (seed `{fresh_seed}`)",
                "",
                "```text",
                compare_fresh(official_rows, fresh_rows),
                "```",
            ]
        )

    if mode == "evaluate":
        files_hint = "`results.csv`" + (" and `fresh_results.csv`" if fresh_rows else "")
        lines.extend(
            [
                "",
                f"Download {files_hint} from the workflow artifacts to commit them "
                f"into `{submission.as_posix()}/` (or rerun with `publish_to_leaderboard: true` "
                "from `main` to commit and deploy automatically).",
            ]
        )

    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--submission", type=Path, required=True)
    parser.add_argument(
        "--mode",
        choices=("evaluate", "check", "fresh-seed"),
        required=True,
    )
    parser.add_argument("--official-dir", type=Path, default=None)
    parser.add_argument("--fresh-dir", type=Path, default=None)
    parser.add_argument("--fresh-seed", type=int, default=None)
    parser.add_argument("--tolerance", type=float, default=1e-6)
    parser.add_argument("--merged-output", type=Path, default=None)
    parser.add_argument("--merged-fresh-output", type=Path, default=None)
    parser.add_argument("--report-output", type=Path, default=None)
    parser.add_argument("--run-url", type=str, default=None)
    args = parser.parse_args()

    meta = json.loads((args.submission / "metadata.json").read_text(encoding="utf-8"))
    official_merged = load_suite_dir(args.official_dir)
    fresh_merged = load_suite_dir(args.fresh_dir)

    if official_merged and args.merged_output is not None:
        write_rows(args.merged_output, official_merged)
    if fresh_merged and args.merged_fresh_output is not None:
        write_rows(args.merged_fresh_output, fresh_merged)

    results_path = args.submission / "results.csv"
    differing: list[tuple[dict[str, Any], float | None]] | None = None

    if args.mode == "evaluate":
        if not official_merged:
            raise ValueError("No official suite CSV files found to summarize.")
        official_rows = official_merged
    elif args.mode == "check":
        if not results_path.exists():
            raise FileNotFoundError(f"Missing {results_path}")
        if not official_merged:
            raise ValueError("No rerun suite CSV files found for --check.")
        saved_rows = _read_csv(results_path)
        differing = find_differences(saved_rows, official_merged, args.tolerance)
        official_rows = official_merged
    else:
        if not results_path.exists():
            raise FileNotFoundError(f"Missing {results_path}")
        if not fresh_merged:
            raise ValueError("No fresh-seed suite CSV files found to summarize.")
        official_rows = _read_csv(results_path)

    report = build_report(
        meta=meta,
        submission=args.submission,
        mode=args.mode,
        official_rows=official_rows,
        fresh_rows=fresh_merged,
        fresh_seed=args.fresh_seed,
        differing=differing,
        tolerance=args.tolerance,
        run_url=args.run_url or None,
    )
    if args.report_output is not None:
        args.report_output.parent.mkdir(parents=True, exist_ok=True)
        args.report_output.write_text(report, encoding="utf-8")
    print(report, end="")

    return 1 if differing else 0


if __name__ == "__main__":
    sys.exit(main())
