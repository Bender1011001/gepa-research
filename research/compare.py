"""Compare two sets of saved GEPA runs, pairing every task and seed."""

import argparse
import json
import math
import re
import statistics
import sys
from pathlib import Path

RESULTS = Path(__file__).resolve().parent / "results"


def load(tag, directory=RESULTS):
    if not re.fullmatch(r"[A-Za-z0-9_-]+", tag):
        raise ValueError(f"{tag!r}: use a result tag such as heldout_best, without a path or extension")
    path = directory / f"{tag}.json"
    with path.open(encoding="utf-8") as source:
        document = json.load(source)
    rows = document.get("runs") if isinstance(document, dict) else None
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"{path.name}: expected a nonempty runs array")
    runs = {}
    for index, row in enumerate(rows):
        label = f"{path.name} run {index}"
        if not isinstance(row, dict) or not isinstance(row.get("task"), str) or not row["task"]:
            raise ValueError(f"{label}: expected a task name")
        if type(row.get("seed")) is not int:
            raise ValueError(f"{label}: expected an integer seed")
        key = (row["task"], row["seed"])
        if key in runs:
            raise ValueError(f"{label}: duplicate task and seed {key}")
        if type(row.get("test")) not in (int, float) or not math.isfinite(row["test"]):
            raise ValueError(f"{label}: expected a finite test score")
        count = row.get("total_evals")
        if count is not None and (type(count) is not int or count < 0):
            raise ValueError(f"{label}: expected a nonnegative total_evals count or null")
        runs[key] = (row["test"], count)
    return runs


def describe(runs):
    scores, calls = zip(*runs.values(), strict=True)
    return {
        "mean": statistics.mean(scores),
        "mean_evals": statistics.mean(calls) if None not in calls else None,
    }


def compare(before, after):
    if before.keys() != after.keys():
        missing = sorted(before.keys() - after.keys())
        extra = sorted(after.keys() - before.keys())
        raise ValueError(
            f"Task/seed sets differ. Missing from second tag: {missing[:3]}. "
            f"Only in second tag: {extra[:3]}. Compare runs on identical tasks and seeds."
        )
    if len(before) < 2:
        raise ValueError("Supply at least two matched runs to estimate paired variation")
    pairs = [
        {
            "task": task,
            "seed": seed,
            "before": before[task, seed][0],
            "after": after[task, seed][0],
            "delta": after[task, seed][0] - before[task, seed][0],
            "evals_before": before[task, seed][1],
            "evals_after": after[task, seed][1],
        }
        for task, seed in sorted(before)
    ]
    deltas = [row["delta"] for row in pairs]
    mean = statistics.mean(deltas)
    deviation = statistics.stdev(deltas)
    t = mean * math.sqrt(len(pairs)) / deviation if deviation else None
    development = set(before) == {(task, seed) for task in ("ledger", "triage") for seed in range(5)}
    decision = None
    if development and t is not None:
        decision = "KEEP" if mean >= 0.015 and t >= 1.5 else "REVERT"
    tasks = {}
    for task in sorted({k[0] for k in before}):
        tasks[task] = {
            field: statistics.mean(p[field] for p in pairs if p["task"] == task)
            for field in ("before", "after", "delta")
        }
    return {
        "n": len(pairs),
        "before": describe(before),
        "after": describe(after),
        "delta": mean,
        "paired_t": t,
        "wins": sum(d > 0 for d in deltas),
        "ties": sum(d == 0 for d in deltas),
        "development_decision": decision,
        "tasks": tasks,
        "pairs": pairs,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", help="Tag under research/results, for example heldout_upstream")
    parser.add_argument("candidate", help="Second tag, for example heldout_best")
    parser.add_argument("--json", action="store_true", help="Include all matched pairs as JSON")
    args = parser.parse_args()
    try:
        result = compare(load(args.baseline), load(args.candidate))
    except (OSError, ValueError) as error:
        message = str(error)
        print(json.dumps({"error": message}) if args.json else message, file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(result, allow_nan=False))
        return 0
    for row in result["pairs"][:10]:
        print(f"{row['task']:9s} seed={row['seed']}  {row['before']:.4f} -> {row['after']:.4f}  ({row['delta']:+.4f})")
    if result["n"] > 10:
        print(f"{result['n'] - 10} more pairs. Use --json for all pairs.")
    for task, values in result["tasks"].items():
        print(f"{task}: {values['before']:.4f} -> {values['after']:.4f}")
    t = result["paired_t"]
    statistic = f"{t:.2f}" if t is not None else "undefined (constant differences)"
    print(
        f"Mean {result['before']['mean']:.4f} -> {result['after']['mean']:.4f}  delta={result['delta']:+.4f}  "
        f"paired t={statistic}  wins={result['wins']}/{result['n']}"
    )
    left, right = result["before"]["mean_evals"], result["after"]["mean_evals"]
    if left is not None and right is not None:
        print(f"Recorded metric calls per run: {left:g} -> {right:g} (means)")
    if result["development_decision"] is not None:
        print("Development decision:", result["development_decision"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
