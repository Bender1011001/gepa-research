"""The research results are reproducible without model access or a local cache."""

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("compare", ROOT / "research" / "compare.py")
compare = importlib.util.module_from_spec(spec)
spec.loader.exec_module(compare)


def test_shipping_scores_are_paired_by_seed_and_separate_from_selection():
    result = compare.compare(compare.load("heldout_upstream"), compare.load("heldout_best"))
    assert result["n"] == 8
    assert result["wins"] == 7
    assert result["delta"] == pytest.approx(0.0817708333)
    assert result["paired_t"] == pytest.approx(3.19, abs=0.005)
    assert result["before"]["mean_evals"] == 316
    assert result["after"]["mean_evals"] == 330
    assert result["development_decision"] is None
    assert [row["seed"] for row in result["pairs"]] == list(range(8))


@pytest.mark.parametrize(
    "previous, candidate, expected",
    [
        ("baseline", "e1", "REVERT"),
        ("baseline", "e2", "REVERT"),
        ("baseline", "e3", "KEEP"),
        ("e3", "e4", "KEEP"),
        ("e4", "e5", "REVERT"),
        ("e4", "e6", "REVERT"),
        ("e4", "e7", "REVERT"),
        ("e4", "e8", "REVERT"),
    ],
)
def test_original_decision_rule(previous, candidate, expected):
    result = compare.compare(compare.load(previous), compare.load(candidate))
    assert result["development_decision"] == expected


def test_partial_and_constant_pairs():
    left = compare.load("heldout_best")
    right = left.copy()
    right.pop(("shipping", 0))
    with pytest.raises(ValueError, match="sets differ"):
        compare.compare(left, right)
    same = compare.compare(left, left)
    assert same["paired_t"] is None
    assert same["ties"] == 8
    json.dumps(same, allow_nan=False)


@pytest.mark.parametrize("score, expected", [(0.5, "duplicate"), (float("nan"), "finite"), (True, "finite")])
def test_invalid_records_cannot_silently_replace_a_seed(tmp_path, score, expected):
    item = {"task": "shipping", "seed": 1, "test": score}
    (tmp_path / "example.json").write_text(json.dumps({"runs": [item, item]}), encoding="utf-8")
    with pytest.raises(ValueError, match=expected):
        compare.load("example", tmp_path)


@pytest.mark.parametrize("size, expected", [(None, 10), (3, 3)])
def test_reflection_sampler_uses_research_default_or_explicit_override(monkeypatch, size, expected):
    from gepa import api

    class ObservedSamplerError(Exception):
        pass

    def record_size(minibatch_size, rng):
        assert minibatch_size == expected
        raise ObservedSamplerError

    monkeypatch.setattr(api, "EpochShuffledBatchSampler", record_size)
    with pytest.raises(ObservedSamplerError):
        api.optimize(
            seed_candidate={"instructions": "Start"},
            trainset=[{"input": "example", "answer": "example"}],
            task_lm=lambda _: "example",
            reflection_lm=lambda _: "example",
            max_metric_calls=10,
            reflection_minibatch_size=size,
        )
