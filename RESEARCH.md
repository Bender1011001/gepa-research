# GEPA algorithm research loop

This repository is [gepa-ai/gepa](https://github.com/gepa-ai/gepa) at upstream commit `ce5b0d6`, plus a keep-or-revert
research loop on the optimizer itself. Each experiment changed one thing in `src/gepa/`, ran on the same benchmark and
seeds as the current best, and was kept only if it beat a decision rule fixed before the first experiment.

**Result:** one change survived. The default reflection minibatch size went from 3 to 10
(`src/gepa/api.py`). It raised mean held-out test score from 0.867 to 0.915 on the development tasks and was confirmed
on a task never used for any decision: 0.453 to 0.534 (+0.082, paired t = 3.19, 7 of 8 seeds better).

Full table and reasoning: [`research/LOG.md`](research/LOG.md).

## Why the minibatch matters

GEPA validates every accepted child on the full validation set. In this benchmark that used about 80% of the metric-call
budget (40 rollouts per accepted child), so a run only got about six improvement steps. A larger reflection minibatch
gives each reflection more evidence, so each of those few steps is worth more. Gains stopped at 10 (16 was no better).

## Experiments

| # | Change | Mean test | Decision |
|---|---|---|---|
| 0 | Baseline (upstream `ce5b0d6`) | 0.8667 | — |
| 1 | Reflection prompt asks to preserve and extend prior rules | 0.8681 | revert |
| 2 | Staged validation (screen on 25% of valset first) | 0.8729 | revert |
| 3 | Reflection minibatch 3 → 6 | 0.8983 | **keep** (t = 1.96) |
| 4 | Reflection minibatch 6 → 10 | 0.9148 | **keep** (t = 2.06) |
| 5 | Inner refinement chain before full validation | 0.9123 | revert |
| 6 | Reflection minibatch 10 → 16 | 0.9192 | revert |
| 7 | Contrastive reflection prompt | 0.8956 | revert |
| 8 | Failure-focused minibatches | 0.9071 | revert |

Reverted changes were run and discarded; only kept changes are in the commit history.

## Benchmark

- `research/tasks.py`: synthetic tasks with hidden rules and deterministic graders that give partial credit and
  textual feedback. `triage` (support tickets → LABEL/PRIORITY) and `ledger` (free-text payments → normalized records
  with currency, category and date rules) drive decisions. `shipping` (zone map, per-kg rates, express, fragile and
  member rules) is held out for confirmation only.
- Splits: 30 train / 40 validation / 120 test from a fixed generator seed.
- Models: DeepSeek `deepseek-chat` as task model (temperature 0) and reflection model (temperature 1), disk-cached.
- Metric: test score of GEPA's returned best candidate, 2 tasks × 5 seeds, 300 metric calls per run.
- Decision rule: keep iff mean delta ≥ +0.015 and paired t ≥ 1.5 over the 10 matched runs (`research/compare.py`).

## Reproduce

```powershell
python -m venv .venv
.\.venv\Scripts\pip install -e .
$env:DEEPSEEK_API_KEY = "<your key>"
$env:PYTHONUTF8 = "1"
.\.venv\Scripts\python research/harness.py --tag mine --budget 300 --minibatch 3
.\.venv\Scripts\python research/harness.py --tag mine10 --budget 300
.\.venv\Scripts\python research/compare.py mine mine10
```

`research/results/` holds every run record: test score, the best prompt found, validation scores and the candidate tree.
A 10-run experiment costs about $0.35 in API calls. `research/local_lm.py` is an optional local-GPU task model with a
VRAM cap; it was not used for the reported results.

## Limits

Synthetic hidden-rule tasks, one task/reflection model, 300-call budgets and 5–8 seeds per comparison. The held-out
confirmation is one task. Larger budgets, other models and real tasks may change the best minibatch size.
