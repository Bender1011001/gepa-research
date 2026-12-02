# GEPA algorithm research loop

Branch: `research-loop` (local only). Each experiment = one change to `src/gepa/`, run on the same benchmark and seeds as the
current best. **Keep** if mean held-out test score improves by more than the noise margin; otherwise **revert**.

## Benchmark (`research/harness.py`, `research/tasks.py`)
- Tasks: `triage` (support message -> LABEL/PRIORITY with hidden precedence rules) and `ledger` (free-text payment ->
  `LAST, First | YYYY-MM-DD | amount | CATEGORY`). Deterministic graders with partial credit and textual feedback.
- Splits: 30 train / 40 val / 120 held-out test (fixed generator seed 1234).
- Task LM: DeepSeek `deepseek-chat`, temperature 0. Reflection LM: `deepseek-chat`, temperature 1. Both disk-cached.
  (Local GPU is not used: the machine hard-resets under GPU load.)
- Metric: held-out test score of GEPA's returned best candidate; mean over 2 tasks x 5 seeds, fixed metric-call budget.

Decision rule (fixed before any experiment): KEEP iff mean delta >= +0.015 and paired t >= 1.5 over the 10 matched
(task, seed) runs (`research/compare.py`). Budget 300 metric calls per run. Baseline cost ~$0.35 per 10-run experiment.

## Results

| # | Change | Mean test | triage | ledger | Decision |
|---|--------|-----------|--------|--------|----------|
| 0 | Baseline (upstream ce5b0d6) | 0.8667 | 0.8142 | 0.9192 | — |
| 1 | E1: reflection prompt asks to preserve/extend prior rules, state general rules + conflicts | 0.8681 | 0.8258 | 0.9104 | REVERT (+0.0015, t=0.04) |
| 2 | E2: staged validation (screen child on 25% of valset vs parent before full eval) | 0.8729 | 0.8258 | 0.9200 | REVERT (+0.0062, t=0.53; screen rarely fired: minibatch-accepted children are mostly true improvements) |
| 3 | E3: default reflection minibatch 3 -> 6 | **0.8983** | 0.8700 | 0.9267 | **KEEP** (+0.0317, t=1.96, 6/10 wins) |
| 4 | E4: default reflection minibatch 6 -> 10 | **0.9148** | 0.9000 | 0.9296 | **KEEP** (+0.0165 vs E3, t=2.06, 6/10 wins) |
