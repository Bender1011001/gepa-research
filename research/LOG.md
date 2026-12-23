# GEPA experiment log

Each trial changed one aspect of the optimizer. The task and seed pairs stayed fixed.
The development comparisons below used the best retained setting at the time.
[Methods and limitations](../RESEARCH.md) · [Saved results](results/)

## Benchmark (`research/harness.py`, `research/tasks.py`)
- Tasks: `triage` (support message -> LABEL/PRIORITY with hidden precedence rules) and `ledger` (free-text payment ->
  `LAST, First | YYYY-MM-DD | amount | CATEGORY`). Deterministic graders with partial credit and textual feedback.
- Splits: 30 train / 40 val / 120 held-out test (fixed generator seed 1234).
- Task LM: DeepSeek `deepseek-chat`, temperature 0. Reflection LM: `deepseek-chat`, temperature 1. Both disk-cached.
- Metric: held-out test score of GEPA's returned best candidate; mean over 2 tasks x 5 seeds, the same configured stopping threshold.

Decision rule (fixed before any experiment): KEEP iff mean delta >= +0.015 and paired t >= 1.5 over the 10 matched
(task, seed) runs (`research/compare.py`). The threshold was 300 metric calls per run. Some runs completed more calls before stopping.

## Results

| # | Change | Mean test | triage | ledger | Decision |
|---|--------|-----------|--------|--------|----------|
| 0 | Baseline (upstream ce5b0d6) | 0.8667 | 0.8142 | 0.9192 | — |
| 1 | E1: reflection prompt asks to preserve/extend prior rules, state general rules + conflicts | 0.8681 | 0.8258 | 0.9104 | REVERT (+0.0015, t=0.04) |
| 2 | E2: staged validation (screen child on 25% of valset vs parent before full eval) | 0.8729 | 0.8258 | 0.9200 | REVERT (+0.0062, t=0.53; screen rarely fired: minibatch-accepted children are mostly true improvements) |
| 3 | E3: default reflection minibatch 3 -> 6 | **0.8983** | 0.8700 | 0.9267 | **KEEP** (+0.0317, t=1.96, 6/10 wins) |
| 4 | E4: default reflection minibatch 6 -> 10 | **0.9148** | 0.9000 | 0.9296 | **KEEP** (+0.0165 vs E3, t=2.06, 6/10 wins) |
| 5 | E5: inner refinement chain (2 extra reflect+test rounds on fresh minibatches before full val) | 0.9123 | 0.8942 | 0.9304 | REVERT (-0.0025 vs E4, t=-0.33) |
| 6 | E6: default reflection minibatch 10 -> 16 | 0.9192 | 0.9108 | 0.9275 | REVERT (+0.0044 vs E4, t=0.34; gains plateau at 10) |
| 7 | E7: contrastive reflection prompt (conditions per rule, check against already-correct examples) | 0.8956 | 0.8658 | 0.9254 | REVERT (-0.0192 vs E4, t=-1.81) |
| 8 | E8: failure-focused minibatches (swap up to 1/3 recently-solved for recently-failed train examples) | 0.9071 | 0.8967 | 0.9175 | REVERT (-0.0077 vs E4, t=-1.18) |

## Held-out confirmation (task never used for keep/revert decisions)

`shipping` quotes (hidden zone map, per-kg rates, express/fragile/member rules), 8 seeds, threshold 300.
Upstream defaults (minibatch 3) **0.4526** -> current best (minibatch 10) **0.5344**: delta **+0.082**, paired t = 3.19, 7/8 wins.

The two settings averaged 316 and 330 recorded evaluations per run respectively. See the [paired comparison](compare.py) for the per-seed data.
