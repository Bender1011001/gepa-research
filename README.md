# How many examples should GEPA reflect on?

[GEPA](https://github.com/gepa-ai/gepa) improves a prompt by reviewing examples and trying revised instructions. Each revision spends part of the evaluation budget. Would a larger batch give the optimizer enough useful feedback to justify the extra work?

This research fork compares eight changes to [upstream revision `ce5b0d6`](https://github.com/gepa-ai/gepa/commit/ce5b0d6e3d6af6c6dbec6de2c54536bbb961d309). The change that survived selection was increasing the reflection batch from **3 to 10 examples**.

[Experiment log](research/LOG.md) · [Methods and limitations](RESEARCH.md) · [Saved runs](research/results/) · [Upstream paper](https://arxiv.org/abs/2507.19457)

## What happened on a new task

The optimizer had to infer shipping rules from examples. The shipping task played no part in selecting a batch size. The larger batch improved the mean test score from **0.4526 to 0.5344**, winning seven of eight paired seeds. Seed 7 went the other way.

![Eight paired shipping scores. Batch ten wins seven times. Seed seven loses 0.025.](research/shipping.svg)

Both settings used a stopping threshold of 300 metric calls. Completed runs averaged **316 calls with batch 3 and 330 with batch 10**. The comparison leaves some room for extra evaluations to explain the gain. It covers one synthetic task and one model.

## Check the numbers offline

From this checkout, run the standard-library comparison with Python 3.10 or newer. No API key, installation or model weights are needed.

```sh
python research/compare.py heldout_upstream heldout_best
```

Expected summary from the [batch 3](research/results/heldout_upstream.json) and [batch 10](research/results/heldout_best.json) records

```text
Mean 0.4526 -> 0.5344  delta=+0.0818  paired t=3.19  wins=7/8
Recorded metric calls per run: 316 -> 330 (means)
```

Use `--json` for every matched pair. The script rejects duplicate seeds and unequal sets of task/seed pairs. Run `python research/plot_shipping.py --check` to check the chart against the records.

## How the change was chosen

Two tasks, support ticket triage and payment normalization, drove selection. Each trial used five seeds per task. A change needed both a mean improvement of at least 0.015 and a paired t statistic of at least 1.5 against the best retained setting.

| Reflection batch | Mean development score | Decision |
| ---: | ---: | --- |
| 3 | 0.8667 | Upstream baseline |
| 6 | 0.8983 | Keep |
| 10 | 0.9148 | Keep |
| 16 | 0.9192 | Revert. The 0.0044 gain missed the threshold. |

The development scores were reused to make decisions. The separate shipping comparison above is the check on a new task. The [log](research/LOG.md) also covers rejected changes to prompting, validation and sampling.

## What belongs to this fork

The [task generators](research/tasks.py), [experiment harness](research/harness.py), saved comparisons and the [batch default](src/gepa/api.py) are the research work here. [GEPA and its underlying optimizer](https://github.com/gepa-ai/gepa) are the work of the upstream authors. The default of 10 applies to this checkout's `gepa.optimize` with the epoch-shuffled sampler. Use `reflection_minibatch_size=3` to request the upstream setting.

[Reproduction guide](RESEARCH.md) · [GEPA documentation](https://gepa-ai.github.io/gepa/) · [License](LICENSE)
