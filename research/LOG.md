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

## Results

| # | Change | Mean test | triage | ledger | Decision |
|---|--------|-----------|--------|--------|----------|
