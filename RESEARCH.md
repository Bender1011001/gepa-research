# Experiment design

[Results](README.md) · [All decisions](research/LOG.md) · [Machine-readable runs](research/results/)

## Selection and confirmation

Each [task](research/tasks.py) uses a deterministic generator with 30 training, 40 validation and 120 test examples. A grader supplies partial credit and textual feedback. The benchmark reports the mean test score for the candidate returned by the optimizer.

| Stage | Tasks | Seeds per task | Role |
| --- | --- | ---: | --- |
| Development | Support ticket triage and payment normalization | 5 | Decide which changes to keep |
| Confirmation | Shipping quotes with hidden pricing rules | 8 | Compare the selected setting with the original |

The task and reflection model was `deepseek-chat` with temperatures 0 and 1 respectively. The [harness](research/harness.py) caches responses on disk. Repeating a seed with a new service version or empty cache may give a different response.

## Recalculate the decisions without API calls

Run these from the repository root. Each command compares a trial with the best setting available at that point.

```sh
python research/compare.py baseline e3
python research/compare.py e3 e4
python research/compare.py e4 e6
python research/compare.py heldout_upstream heldout_best --json
```

The paired statistic uses the sample standard deviation of the score differences divided by the square root of the number of pairs as its standard error. Constant differences have no defined t statistic. The keep rule applies only to the ten development pairs. It was a selection heuristic across repeated experiments.

[Regression tests](tests/test_research_compare.py) check all eight recorded decisions, pairing, invalid records, the shipping totals and the default sampler size. From a checkout with `uv` installed, run

```sh
uv run --frozen --extra dev python -m pytest tests/test_research_compare.py -q
```

## Running a new comparison

A fresh run calls an external model service and can incur charges. In a separate environment, install this checkout, set `DEEPSEEK_API_KEY` in the environment, and use **new tags**. The harness reuses saved per-seed files for an existing tag. The cost estimate uses historical prices.

```sh
python -m pip install -e . requests
python research/harness.py --tag new3 --tasks shipping --seeds 0,1,2,3,4,5,6,7 --budget 300 --minibatch 3
python research/harness.py --tag new10 --tasks shipping --seeds 0,1,2,3,4,5,6,7 --budget 300 --minibatch 10
python research/compare.py new3 new10
```

The original confirmation used eight workers. Add `--workers 8` to match that setting. To run the development tasks, omit `--tasks` and `--seeds`. The earlier experiments used ten workers. The local model option was outside these runs.

## Boundaries of the evidence

The two shipping records use the same stopping threshold but different numbers of metric calls. The batch-3 runs each recorded 316 calls. Two batch-10 runs recorded 300 and six recorded 340. Call counts are absent from some earlier development records. No cost-normalized benefit is established.

The eight seeds share one generated shipping task. The result does not estimate variation across tasks, other model providers or larger budgets. The upstream AIME replay tests specify their recorded batch size of three. They check replay behavior separately from the research setting.
