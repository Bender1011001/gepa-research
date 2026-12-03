"""Benchmark harness: run GEPA on hidden-rule tasks, report held-out test score of the returned best candidate.

Usage: python research/harness.py --tag baseline [--tasks triage,ledger] [--seeds 0,1,2,3,4] [--budget 300]
Task LM: DeepSeek deepseek-chat (temperature 0, disk-cached). Reflection LM: DeepSeek deepseek-chat (disk-cached).
"""

import argparse
import hashlib
import json
import os
import sqlite3
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(__file__))

import requests

import gepa
from gepa.core.adapter import EvaluationBatch
from tasks import TASKS, make_splits

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = sqlite3.connect(os.path.join(HERE, "cache.sqlite"), check_same_thread=False)
CACHE.execute("create table if not exists c (k text primary key, v text)")
LOCK = threading.Lock()
GPU_LOCK = threading.Lock()
STATS = {"refl_calls": 0, "refl_in": 0, "refl_out": 0, "task_gen": 0, "task_in": 0, "task_out": 0}
MAX_COST = [1.5]  # USD per harness invocation; overridden by --max-cost


def spent():
    return (STATS["refl_in"] + STATS["task_in"]) * 0.28e-6 + (STATS["refl_out"] + STATS["task_out"]) * 0.42e-6


def check_budget():
    if spent() > MAX_COST[0]:
        raise SystemExit(f"Spend cap reached (${spent():.2f} > ${MAX_COST[0]:.2f}); stopping.")


def cget(k):
    with LOCK:
        r = CACHE.execute("select v from c where k=?", (k,)).fetchone()
    return r[0] if r else None


def cput(k, v):
    with LOCK:
        CACHE.execute("insert or replace into c values (?,?)", (k, v))
        CACHE.commit()


def h(*parts):
    return hashlib.sha256("\x1f".join(parts).encode()).hexdigest()


class ApiLM:
    """Task model via DeepSeek API (temperature 0, disk-cached). No local GPU use."""

    name = "deepseek-chat"

    def __call__(self, systems, users, max_new_tokens=96):
        from concurrent.futures import ThreadPoolExecutor

        keys = [h("task", self.name, s, u) for s, u in zip(systems, users)]
        outs = [cget(k) for k in keys]
        todo = [i for i, o in enumerate(outs) if o is None]

        def one(i):
            check_budget()
            for attempt in range(6):
                try:
                    r = requests.post(
                        "https://api.deepseek.com/chat/completions",
                        headers={"Authorization": "Bearer " + os.environ["DEEPSEEK_API_KEY"]},
                        json={"model": self.name, "temperature": 0.0, "max_tokens": max_new_tokens,
                              "messages": [{"role": "system", "content": systems[i]},
                                           {"role": "user", "content": users[i]}]},
                        timeout=120)
                    j = r.json()
                    o = j["choices"][0]["message"]["content"].strip()
                    with LOCK:
                        STATS["task_gen"] += 1
                        STATS["task_in"] = STATS.get("task_in", 0) + j["usage"]["prompt_tokens"]
                        STATS["task_out"] = STATS.get("task_out", 0) + j["usage"]["completion_tokens"]
                    return o
                except Exception as e:  # noqa: BLE001
                    print("task retry", attempt, e, file=sys.stderr)
                    time.sleep(3 * (attempt + 1))
            return ""

        with ThreadPoolExecutor(8) as ex:
            for i, o in zip(todo, ex.map(one, todo)):
                outs[i] = o
                cput(keys[i], o)
        return outs


def make_reflection_lm(run_seed):
    def lm(prompt):
        if not isinstance(prompt, str):
            prompt = json.dumps(prompt)
        k = h("refl", str(run_seed), prompt)
        v = cget(k)
        if v is not None:
            return v
        check_budget()
        for attempt in range(6):
            try:
                r = requests.post("https://api.deepseek.com/chat/completions",
                                  headers={"Authorization": "Bearer " + os.environ["DEEPSEEK_API_KEY"]},
                                  json={"model": "deepseek-chat", "messages": [{"role": "user", "content": prompt}],
                                        "temperature": 1.0, "max_tokens": 4000}, timeout=180)
                j = r.json()
                v = j["choices"][0]["message"]["content"]
                STATS["refl_calls"] += 1
                STATS["refl_in"] += j["usage"]["prompt_tokens"]
                STATS["refl_out"] += j["usage"]["completion_tokens"]
                break
            except Exception as e:  # noqa: BLE001
                print("reflection retry", attempt, e, file=sys.stderr)
                time.sleep(5 * (attempt + 1))
        else:
            raise RuntimeError("reflection failed")
        cput(k, v)
        return v
    return lm


class NullLogger:
    def log(self, *a, **k):
        pass


class TaskAdapter:
    propose_new_texts = None

    def __init__(self, lm, task):
        self.lm, self.task = lm, task
        self.score_fn = TASKS[task]["score"]

    def evaluate(self, batch, candidate, capture_traces=False):
        instr = candidate["instructions"]
        outs = self.lm([instr] * len(batch), [d["input"] for d in batch])
        scores, trajs = [], []
        for d, o in zip(batch, outs):
            s, fb = self.score_fn(o, d["answer"])
            scores.append(s)
            trajs.append({"input": d["input"], "output": o, "feedback": fb})
        return EvaluationBatch(outputs=outs, scores=scores, trajectories=trajs if capture_traces else None)

    def make_reflective_dataset(self, candidate, eval_batch, components_to_update):
        recs = [{"Inputs": t["input"], "Generated Outputs": t["output"], "Feedback": t["feedback"]}
                for t in eval_batch.trajectories]
        return {c: recs for c in components_to_update}


def run_one(lm, task, seed, budget, minibatch=None):
    train, val, test = make_splits(task)
    adapter = TaskAdapter(lm, task)
    res = gepa.optimize(
        seed_candidate={"instructions": TASKS[task]["seed"]},
        trainset=train, valset=val, adapter=adapter,
        reflection_lm=make_reflection_lm(seed),
        max_metric_calls=budget, seed=seed, display_progress_bar=False,
        raise_on_exception=False, logger=NullLogger(),
        reflection_minibatch_size=minibatch,
    )
    best = res.best_candidate
    test_scores = adapter.evaluate(test, best).scores
    seed_test = adapter.evaluate(test, {"instructions": TASKS[task]["seed"]}).scores
    return {
        "task": task, "seed": seed, "test": sum(test_scores) / len(test_scores),
        "seed_test": sum(seed_test) / len(seed_test), "val": res.val_aggregate_scores[res.best_idx],
        "n_cand": len(res.candidates), "best_prompt": best["instructions"],
        "val_scores": list(res.val_aggregate_scores), "parents": [list(p) for p in res.parents],
        "total_evals": getattr(res, "total_metric_calls", None),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--tasks", default="triage,ledger")
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--budget", type=int, default=400)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--max-cost", type=float, default=1.5)
    ap.add_argument("--minibatch", type=int, default=None, help="override reflection minibatch size (3 = upstream)")
    a = ap.parse_args()
    MAX_COST[0] = a.max_cost
    import logging
    logging.disable(logging.WARNING)
    run_dir = os.path.join(HERE, "results", a.tag)
    os.makedirs(run_dir, exist_ok=True)
    lm = ApiLM()
    results = []
    t0 = time.time()
    from concurrent.futures import ThreadPoolExecutor, as_completed
    jobs = [(task, int(s)) for task in a.tasks.split(",") for s in a.seeds.split(",")]
    todo = []
    for task, s in jobs:
        p = os.path.join(run_dir, f"{task}_{s}.json")
        if os.path.exists(p):
            results.append(json.load(open(p)))
        else:
            todo.append((task, s))
    print(f"[{a.tag}] {len(results)} runs already done, {len(todo)} to run", flush=True)
    with ThreadPoolExecutor(max(1, min(len(todo), a.workers))) as ex:
        futs = {ex.submit(run_one, lm, task, s, a.budget, a.minibatch): (task, s) for task, s in todo}
        for fu in as_completed(futs):
            task, s = futs[fu]
            r = fu.result()
            results.append(r)
            json.dump(r, open(os.path.join(run_dir, f"{task}_{s}.json"), "w"), indent=1)
            print(f"[{a.tag}] {task} seed={s} test={r['test']:.3f} val={r['val']:.3f} cands={r['n_cand']} "
                  f"seed_test={r['seed_test']:.3f} t={time.time()-t0:.0f}s", flush=True)
    by_task = {}
    for r in results:
        by_task.setdefault(r["task"], []).append(r["test"])
    summary = {t: sum(v) / len(v) for t, v in by_task.items()}
    summary["mean"] = sum(summary.values()) / len(by_task)
    cost = spent()
    print(f"[{a.tag}] SUMMARY {json.dumps({k: round(v, 4) for k, v in summary.items()})} stats={STATS} "
          f"cost~${cost:.3f}", flush=True)
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    with open(os.path.join(HERE, "results", f"{a.tag}.json"), "w") as f:
        json.dump({"summary": summary, "runs": results, "stats": STATS, "args": vars(a)}, f, indent=1)


if __name__ == "__main__":
    main()
